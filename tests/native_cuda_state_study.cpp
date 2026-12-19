// Precision of the stored delta-net state on long texts.
//
// One text is run teacher-forced in several slots at once. Slot 0 keeps the state in
// float32; every other slot rounds its stored state to another format, either after every
// update or only every `save` steps (the rounding a sequence would see if it ran in float32
// and was compressed only when suspended). Batch invariance of the engine makes each
// slot's result independent of the others, so each differs from slot 0 only by its rounding.
//
//   native_cuda_state_study model.gguf text.tokens [--tokens N] [--save S]
#include "housho/native/cuda/model.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

using namespace housho::native;
using namespace housho::native::cuda;

int main(int argc, char ** argv) {
    if (argc < 3) return 2;
    int N = 4096, save = 64;
    bool control_only = false;
    for (int a = 3; a < argc; ++a) {
        const std::string s = argv[a];
        if (s == "--tokens") N = atoi(argv[++a]);
        else if (s == "--save") save = atoi(argv[++a]);
        else if (s == "--control") control_only = true;
    }
    std::vector<int32_t> toks;
    {
        std::ifstream f(argv[2]);
        int32_t t;
        while (f >> t) toks.push_back(t);
    }
    N = std::min(N, (int) toks.size() - 1);
    struct Mode {
        const char * name;
        int sim;
        bool every_step;
    };
    std::vector<Mode> modes = {
        {"float32 (reference)", 0, true},
        {"float16, every step", 1, true},
        {"bfloat16, every step", 2, true},
        {"int8 / 128 values, every step", 3, true},
        {"int8 / 16 values, every step", 4, true},
        {"float16, at save", 1, false},
        {"bfloat16, at save", 2, false},
        {"int8 / 128 values, at save", 3, false},
        {"int8 / 16 values, at save", 4, false},
    };
    if (control_only) modes = {{"float32 (reference)", 0, true}, {"control: last bit cleared, every step", 5, true}, {"float16, every step", 1, true}};
    const int M = (int) modes.size();
    Gguf g(argv[1]);
    EngineOptions o;
    o.max_tokens = M, o.n_slots = M, o.max_positions = N + 64, o.kv_pages = M * ((N + 64) / 64 + 1), o.state_sim = true;
    QwenGpu gpu(g, o);
    const int V = gpu.config().n_vocab;
    printf("%d tokens of %s, teacher-forced; modes marked 'at save' round the state every %d steps and keep float32 in between\n", N, argv[2], save);
    const std::vector<int> edges = {0, 256, 1024, 2048, 4096, 8192, 16384, 1 << 30};
    const int NB = (int) edges.size() - 1;
    struct Acc {
        long n = 0, agree = 0;
        double kl = 0, kl_max = 0, nll = 0, nll_ref = 0;
    };
    std::vector<std::vector<Acc>> acc(M, std::vector<Acc>(NB + 1));
    std::vector<int> slots(M), sim(M);
    for (int m = 0; m < M; ++m) slots[m] = m;
    std::vector<float> lg;
    std::vector<int32_t> am;
    std::vector<double> lp((size_t) M * V);
    for (int p = 0; p < N; ++p) {
        for (int m = 0; m < M; ++m) sim[m] = modes[m].every_step || (p % save == save - 1) ? modes[m].sim : 0;
        gpu.set_state_sim(sim);
        gpu.step(std::vector<int32_t>(M, toks[p]), slots, &am, &lg);
        std::vector<int> top(M);
#pragma omp parallel for
        for (int m = 0; m < M; ++m) {
            const float * l = &lg[(size_t) m * V];
            double mx = l[0];
            int arg = 0;
            for (int i = 1; i < V; ++i)
                if (l[i] > mx) mx = l[i], arg = i;
            double z = 0;
            for (int i = 0; i < V; ++i) z += std::exp((double) l[i] - mx);
            const double lz = mx + std::log(z);
            double * q = &lp[(size_t) m * V];
            for (int i = 0; i < V; ++i) q[i] = (double) l[i] - lz;
            top[m] = arg;
        }
        int bk = 0;
        while (p >= edges[bk + 1]) ++bk;
#pragma omp parallel for
        for (int m = 1; m < M; ++m) {
            const double * r = &lp[0], * q = &lp[(size_t) m * V];
            double kl = 0;
            for (int i = 0; i < V; ++i)
                if (r[i] > -40) kl += std::exp(r[i]) * (r[i] - q[i]);
            for (int b : {bk, NB}) {
                Acc & a = acc[m][b];
                ++a.n, a.agree += top[m] == top[0], a.kl += kl, a.kl_max = std::max(a.kl_max, kl);
                a.nll += -q[toks[p + 1]], a.nll_ref += -r[toks[p + 1]];
            }
        }
        if (p % 512 == 511) fprintf(stderr, "position %d\n", p + 1);
    }
    printf("\nperplexity of the float32 state over all positions: %.4f\n", std::exp(acc[1][NB].nll_ref / acc[1][NB].n));
    printf("\n%-38s %-13s %9s %11s %11s %11s\n", "stored state", "positions", "top-1 =", "mean KL", "max KL", "ppl ratio");
    for (int m = 1; m < M; ++m) {
        for (int b = 0; b <= NB; ++b) {
            const Acc & a = acc[m][b];
            if (!a.n) continue;
            char range[32];
            if (b == NB) snprintf(range, sizeof(range), "all");
            else snprintf(range, sizeof(range), "%d-%d", edges[b], std::min(edges[b + 1], N));
            printf("%-38s %-13s %8.2f%% %11.2e %11.2e %11.4f\n", b == 0 ? modes[m].name : "", range, 100.0 * a.agree / a.n, a.kl / a.n, a.kl_max,
                   std::exp((a.nll - a.nll_ref) / a.n));
        }
    }
    const StateStats & st = gpu.state_stats();
    (void) st;
    return 0;
}
