// GPU expert block of one layer against the native CPU reference, on real activations.
//
// Inputs are dumps of tests/native_moe_dump (router input, router logits, chosen experts
// and block output of one layer at every position of a text). Checks:
//   1. router logits, expert selection and block output against the CPU reference
//   2. batch invariance: every token computed alone, in a batch in another order and in
//      a batch with other tokens gives bitwise the same logits, selection and output
//   3. time per launch of the whole block with the real routing of the text
//
//   native_cuda_moe_check model.gguf layer dump_prefix [dump_prefix ...]
#include "housho/native/cuda/moe.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace housho::native;
using namespace housho::native::cuda;
namespace housho::native::cuda {
extern double g_moe_prof[8];
extern bool g_moe_prof_on;
}

template <class T> static std::vector<T> slurp(const std::string & path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        fprintf(stderr, "cannot read %s\n", path.c_str());
        exit(2);
    }
    std::vector<T> v((size_t) f.tellg() / sizeof(T));
    f.seekg(0);
    f.read((char *) v.data(), v.size() * sizeof(T));
    return v;
}
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
#define CK(x)                                                                  \
    do {                                                                       \
        cudaError_t e_ = (x);                                                  \
        if (e_ != cudaSuccess) {                                               \
            fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_));           \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

struct Out {
    std::vector<float> logits, y, w, margin;
    std::vector<int> sel;
};

int main(int argc, char ** argv) {
    if (argc < 4) return 2;
    const int layer = atoi(argv[2]);
    Gguf g(argv[1]);
    double t0 = now();
    MoeWeights w = moe_upload(g, layer);
    const int d = w.d, ne = w.ne, k = w.k, n_layer = (int) g.u64(g.str("general.architecture") + ".block_count");
    const int Tmax = 128;
    MoeWorkspace ws = moe_workspace(w, Tmax);
    for (const ExpertMat * m : {&w.up, &w.gate, &w.down})
        printf("  expert matrix %d x %d, layout kind %d: %.1f MiB, %.4f bits per weight\n", m->rows, m->cols, m->kind, m->bytes / 1048576.0,
               m->bytes * 8.0 / ((double) m->rows * m->cols * ne));
    printf("layer %d: d %d, ff %d, %d experts, top %d; weights %.3f GiB, workspace for %d tokens %.3f GiB, loaded in %.1f s\n", layer, d, w.nf, ne, k,
           w.bytes / 1073741824.0, Tmax, ws.bytes / 1073741824.0, now() - t0);

    // all positions of all texts
    std::vector<float> x, ref_logits, ref_y;
    std::vector<int> ref_sel;
    std::vector<std::string> names;
    std::vector<int> text_of;
    for (int a = 3; a < argc; ++a) {
        const std::string p = argv[a], lp = p + ".l" + std::to_string(layer);
        auto xi = slurp<float>(lp + ".ffn_in"), lg = slurp<float>(lp + ".router_logits"), yo = slurp<float>(lp + ".moe_out");
        auto ex = slurp<int>(p + ".experts");
        const int n = (int) (xi.size() / d);
        x.insert(x.end(), xi.begin(), xi.end());
        ref_logits.insert(ref_logits.end(), lg.begin(), lg.end());
        ref_y.insert(ref_y.end(), yo.begin(), yo.end());
        for (int i = 0; i < n; ++i) {
            const int * e = &ex[((size_t) i * n_layer + layer) * k];
            ref_sel.insert(ref_sel.end(), e, e + k);
            text_of.push_back(a - 3);
        }
        names.push_back(p);
    }
    const int N = (int) text_of.size();
    printf("%d positions from %zu texts\n", N, names.size());

    float *d_x, *d_y;
    CK(cudaMalloc(&d_x, (size_t) Tmax * d * 4));
    CK(cudaMalloc(&d_y, (size_t) Tmax * d * 4));
    auto run = [&](const std::vector<int> & idx) {
        const int T = (int) idx.size();
        std::vector<float> xb((size_t) T * d);
        for (int i = 0; i < T; ++i) memcpy(&xb[(size_t) i * d], &x[(size_t) idx[i] * d], (size_t) d * 4);
        CK(cudaMemcpy(d_x, xb.data(), xb.size() * 4, cudaMemcpyHostToDevice));
        moe_forward(w, ws, d_x, T, d_y);
        Out o;
        o.logits.resize((size_t) T * ne), o.y.resize((size_t) T * d), o.w.resize((size_t) T * k), o.sel.resize((size_t) T * k), o.margin.resize(T);
        CK(cudaMemcpy(o.logits.data(), ws.logits, o.logits.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(o.y.data(), d_y, o.y.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(o.w.data(), ws.sel_w, o.w.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(o.sel.data(), ws.sel_e, o.sel.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(o.margin.data(), ws.margin, o.margin.size() * 4, cudaMemcpyDeviceToHost));
        return o;
    };

    // ---- 1. every position alone, against the CPU reference
    std::vector<Out> solo(N);
    double worst_logit = 0, worst_y = 0, sum_y = 0;
    int logits_bitwise = 0, sel_same = 0, set_same = 0;
    float min_margin_diff = 1e30f;
    for (int i = 0; i < N; ++i) {
        solo[i] = run({i});
        const Out & o = solo[i];
        double dl = 0;
        for (int e = 0; e < ne; ++e) dl = std::max(dl, (double) std::fabs(o.logits[e] - ref_logits[(size_t) i * ne + e]));
        worst_logit = std::max(worst_logit, dl);
        logits_bitwise += memcmp(o.logits.data(), &ref_logits[(size_t) i * ne], (size_t) ne * 4) == 0;
        const bool same = memcmp(o.sel.data(), &ref_sel[(size_t) i * k], (size_t) k * 4) == 0;
        sel_same += same;
        std::set<int> a(o.sel.begin(), o.sel.end()), b(&ref_sel[(size_t) i * k], &ref_sel[(size_t) i * k] + k);
        set_same += a == b;
        if (a != b) min_margin_diff = std::min(min_margin_diff, o.margin[0]);
        double ym = 0, e2 = 0;
        for (int j = 0; j < d; ++j) {
            ym = std::max(ym, (double) std::fabs(ref_y[(size_t) i * d + j]));
            e2 = std::max(e2, (double) std::fabs(o.y[j] - ref_y[(size_t) i * d + j]));
        }
        if (a == b) {
            worst_y = std::max(worst_y, e2 / ym);
            sum_y += e2 / ym;
        }
    }
    if (const char * dump = getenv("HOUSHO_MOE_OUT")) { // all block outputs, to compare weight layouts bitwise
        std::ofstream f(dump, std::ios::binary);
        for (int p = 0; p < N; ++p) {
            Out o = run({p});
            f.write((const char *) o.y.data(), (std::streamsize) o.y.size() * 4);
        }
        std::vector<int> all;
        for (int i = 0; i < Tmax; ++i) all.push_back((i * 37 + 5) % N);
        Out o = run(all);
        f.write((const char *) o.y.data(), (std::streamsize) o.y.size() * 4);
    }
    printf("\n1. against the CPU reference (float32 activations, float64 accumulation), %d positions\n", N);
    printf("   router logits: bitwise equal at %d/%d positions, max |diff| %.3g\n", logits_bitwise, N, worst_logit);
    printf("   expert selection: same set %d/%d, same order %d/%d", set_same, N, sel_same, N);
    if (set_same < N) printf(" (smallest router margin where the set differs: %.3g)", min_margin_diff);
    printf("\n   block output where the set is the same: max relative error %.3g, mean %.3g (float16 activations)\n", worst_y, sum_y / std::max(1, set_same));

    // ---- 2. batch invariance
    std::mt19937 rng(11);
    long cmp = 0, bad = 0;
    for (int trial = 0; trial < 40; ++trial) {
        const int T = 1 + (int) (rng() % Tmax);
        std::vector<int> idx(T);
        for (auto & v : idx) v = (int) (rng() % N); // repeats allowed: the same token twice in a batch
        const Out o = run(idx);
        for (int i = 0; i < T; ++i) {
            const Out & s = solo[idx[i]];
            ++cmp;
            bad += memcmp(&o.logits[(size_t) i * ne], s.logits.data(), (size_t) ne * 4) != 0 || memcmp(&o.sel[(size_t) i * k], s.sel.data(), (size_t) k * 4) != 0 ||
                   memcmp(&o.w[(size_t) i * k], s.w.data(), (size_t) k * 4) != 0 || memcmp(&o.y[(size_t) i * d], s.y.data(), (size_t) d * 4) != 0;
        }
    }
    printf("\n2. batch invariance: 40 random batches of 1..%d tokens in random order with repeats,\n   %ld token results compared bitwise with the token computed alone: %ld differ\n", Tmax, cmp, bad);

    // ---- 3. time of the whole block with the routing of real text
    printf("\n3. whole block, one launch sequence (10 kernels), tokens drawn from different positions of the texts\n");
    printf("%7s %7s %9s %8s | %10s %10s | synchronized per kernel, us: half router topk group up+gate act down reduce\n", "tokens", "pairs", "experts", "groups", "ms/block", "us/token");
    for (int T : {1, 2, 4, 8, 16, 32, 64, 128}) {
        std::vector<int> idx(T);
        for (int i = 0; i < T; ++i) idx[i] = (int) (((long) i * N) / T + (i * 7) % std::max(1, N / T)) % N;
        const Out o = run(idx);
        std::set<int> distinct(o.sel.begin(), o.sel.end());
        int ng = 0;
        CK(cudaMemcpy(&ng, ws.n_groups, 4, cudaMemcpyDeviceToHost));
        for (int i = 0; i < 10; ++i) moe_forward(w, ws, d_x, T, d_y);
        CK(cudaDeviceSynchronize());
        const int iters = 200;
        const double ts = now();
        for (int i = 0; i < iters; ++i) moe_forward(w, ws, d_x, T, d_y);
        CK(cudaDeviceSynchronize());
        const double ms = (now() - ts) / iters * 1e3;
        printf("%7d %7d %9zu %8d | %10.3f %10.2f |", T, T * k, distinct.size(), ng, ms, ms * 1e3 / T);
        g_moe_prof_on = true;
        memset(g_moe_prof, 0, sizeof(g_moe_prof));
        for (int i = 0; i < iters; ++i) moe_forward(w, ws, d_x, T, d_y);
        g_moe_prof_on = false;
        for (int i = 0; i < 8; ++i) printf(" %5.0f", g_moe_prof[i] / iters * 1e6);
        printf("\n");
    }
    return bad != 0;
}
