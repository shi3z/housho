// The whole model on the GPU.
//   check mode (default): every position of a text through the GPU engine and through the
//     native CPU reference (float32 activations, float16 K/V rows as on the GPU), free
//     running: logits, top-1, KL divergence and perplexity are compared.
//   --bench B S: B sequences decode S tokens each greedily after a short prompt; reports
//     aggregate tokens per second, with fork from one prefilled prompt when --fork is given.
//
//   native_cuda_model_check model.gguf tokens.txt [--tokens N] [--layers L] [--bench B S] [--fork] [--no-cpu]
#include "housho/native/cuda/model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace housho::native;
using namespace housho::native::cuda;

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static double log_softmax_at(const std::vector<double> & lp, int i) { return lp[i]; }
static void log_softmax(const float * l, int n, std::vector<double> & lp) {
    double mx = -1e300;
    for (int i = 0; i < n; ++i) mx = std::max(mx, (double) l[i]);
    double s = 0;
    for (int i = 0; i < n; ++i) s += std::exp((double) l[i] - mx);
    const double lz = mx + std::log(s);
    lp.resize(n);
    for (int i = 0; i < n; ++i) lp[i] = l[i] - lz;
}

int main(int argc, char ** argv) {
    if (argc < 3) return 2;
    int N = 1 << 30, n_layers = -1, B = 0, S = 0;
    bool fork = false, no_cpu = false, fork_test = false;
    std::vector<int> Bs;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--tokens") N = atoi(argv[++i]);
        else if (a == "--layers") n_layers = atoi(argv[++i]);
        else if (a == "--bench") {
            // one or several batch sizes, comma separated, in one process (the load takes minutes)
            std::string list = argv[++i];
            S = atoi(argv[++i]);
            for (size_t at = 0; at < list.size();) {
                const size_t e = list.find(',', at);
                Bs.push_back(atoi(list.substr(at, e - at).c_str()));
                at = e == std::string::npos ? list.size() : e + 1;
            }
            B = *std::max_element(Bs.begin(), Bs.end());
        }
        else if (a == "--fork") fork = true;
        else if (a == "--no-cpu") no_cpu = true;
        else if (a == "--fork-test") fork_test = true;
    }
    std::vector<int32_t> toks;
    {
        std::ifstream f(argv[2]);
        int t;
        while (f >> t && (int) toks.size() < N) toks.push_back(t);
    }
    N = (int) toks.size();
    Gguf g(argv[1]);
    const int slots = fork_test ? 4 : std::max(B, 1), max_pos = N + S + 64;
    const int pages = slots * ((max_pos + 63) / 64) + 16;
    QwenGpu gpu(g, slots, slots, max_pos, pages, n_layers);
    const QwenConfig & c = gpu.config();
    printf("%s\nloaded on the GPU in %.0f s; %d slots, up to %d positions each, %d pages\n", c.describe().c_str(), gpu.load_seconds, slots, max_pos, pages);
    printf("VRAM allocated by the engine:\n%s", gpu.vram().table().c_str());
    fflush(stdout);
    const int V = c.n_vocab;

    if (fork_test) {
        // Whole-model fork: the logits of forked sequences must equal, bit for bit, those of
        // one sequence that was never forked.
        const int F = N / 2 + 5; // inside a page
        std::vector<std::vector<float>> solo(N);
        std::vector<int32_t> am;
        for (int p = 0; p < N; ++p) gpu.step({toks[p]}, {0}, &am, &solo[p]);
        gpu.release(0);
        std::vector<float> lg;
        for (int p = 0; p < F; ++p) gpu.step({toks[p]}, {0}, &am, &lg);
        long cmp = 0, bad = 0, diverged = 0;
        bad += memcmp(lg.data(), solo[F - 1].data(), (size_t) V * 4) != 0, ++cmp; // rerun after release reproduces the run
        gpu.fork(0, 1);
        gpu.fork(0, 2);
        const int shared = gpu.kv().pages_shared(1), used = gpu.kv().pages_in_use();
        const int G = F + (N - F) / 2;
        for (int p = F; p < N; ++p) {
            // slot 1 continues the text, slot 2 gets other tokens; batch order is not slot order
            std::vector<int32_t> tk = {toks[(p * 5 + 3) % N], toks[p]};
            std::vector<int> sl = {2, 1};
            if (p == G) gpu.fork(1, 3); // nested fork of a child
            if (p >= G) tk.push_back(toks[p]), sl.push_back(3);
            gpu.step(tk, sl, &am, &lg);
            bad += memcmp(&lg[(size_t) V], solo[p].data(), (size_t) V * 4) != 0, ++cmp;
            diverged += memcmp(&lg[0], solo[p].data(), (size_t) V * 4) != 0;
            if (p >= G) bad += memcmp(&lg[(size_t) 2 * V], solo[p].data(), (size_t) V * 4) != 0, ++cmp;
        }
        const long cow = gpu.kv().copies_on_write();
        gpu.release(1); // the parent continues after its children wrote past the fork point and one was released
        for (int p = F; p < N; ++p) {
            gpu.step({toks[p]}, {0}, &am, &lg);
            bad += memcmp(lg.data(), solo[p].data(), (size_t) V * 4) != 0, ++cmp;
        }
        gpu.release(0), gpu.release(2);
        const int held = gpu.kv().pages_in_use();
        gpu.release(3);
        printf("\nwhole-model fork test, %d positions, fork at %d into two children, nested fork of a child at %d\n", N, F, G);
        printf("  logit vectors (%d values each) of the text-following child, the nested fork and the parent compared bitwise with the unforked run: %ld compared, %ld differ\n", V, cmp, bad);
        printf("  the diverging child differs from the text's logits at %ld of %d steps (as it should)\n", diverged, N - F);
        printf("  pages shared right after the fork %d of %d; copies on write %ld; pages held by the nested fork after the others were released %d; after release %d\n", shared,
               used, cow, held, gpu.kv().pages_in_use());
        return bad != 0;
    }
    if (B == 0) {
        std::unique_ptr<QwenRef> ref;
        QwenState st;
        if (!no_cpu) {
            if (n_layers >= 0 && n_layers != c.n_layer) {
                fprintf(stderr, "the CPU comparison needs all layers\n");
                return 2;
            }
            ref.reset(new QwenRef(argv[1]));
            ref->f16_cache = true;
            st = ref->new_state();
        }
        std::vector<float> lc(V), lg;
        std::vector<int32_t> am;
        std::vector<double> pc, pg;
        double kl = 0, nll_c = 0, nll_g = 0, worst = 0, tg = 0, tc = 0;
        int top1 = 0, cnt = 0;
        for (int p = 0; p < N; ++p) {
            double t0 = now();
            gpu.step({toks[p]}, {0}, &am, &lg);
            tg += now() - t0;
            log_softmax(lg.data(), V, pg);
            if (p + 1 < N) nll_g -= log_softmax_at(pg, toks[p + 1]);
            if (ref) {
                t0 = now();
                ref->step(st, toks[p], lc.data());
                tc += now() - t0;
                log_softmax(lc.data(), V, pc);
                double k = 0, md = 0;
                for (int i = 0; i < V; ++i) {
                    k += std::exp(pc[i]) * (pc[i] - pg[i]);
                    md = std::max(md, (double) std::fabs(lc[i] - lg[i]));
                }
                const int ac = (int) (std::max_element(lc.begin(), lc.end()) - lc.begin());
                top1 += ac == am[0];
                kl += k;
                worst = std::max(worst, md);
                if (p + 1 < N) nll_c -= log_softmax_at(pc, toks[p + 1]);
                if (p < 4 || p % 16 == 15 || p == N - 1)
                    printf("position %4d: top-1 cpu %6d gpu %6d  KL %.3e  max |logit diff| %.3f\n", p, ac, am[0], k, md), fflush(stdout);
            }
            ++cnt;
        }
        if (ref) {
            printf("\n%d positions, GPU engine vs native CPU reference, free running\n", cnt);
            printf("  top-1 token equal: %d/%d\n  mean KL(cpu || gpu): %.3e nats\n  max |logit difference|: %.3f\n", top1, cnt, kl / cnt, worst);
            printf("  perplexity of the text: cpu %.4f, gpu %.4f (ratio %.4f)\n", std::exp(nll_c / (N - 1)), std::exp(nll_g / (N - 1)), std::exp((nll_g - nll_c) / (N - 1)));
            printf("  time per token: cpu %.2f s, gpu %.4f s (one sequence, includes reading %d logits back)\n", tc / cnt, tg / cnt, V);
        } else {
            printf("perplexity of the text on the GPU: %.4f; %.4f s per token (one sequence, logits read back)\n", std::exp(nll_g / (N - 1)), tg / cnt);
        }
        return 0;
    }

    // ---- throughput: B sequences, greedy decoding
    for (int Bn : Bs) {
        const int B = Bn;
        for (int b = 0; b < slots; ++b) gpu.release(b);
        gpu.synchronize();
        printf("\n== %d sequences\n", B);
        std::vector<int32_t> am;
        double t0 = now();
        if (fork) {
            for (int p = 0; p < N; ++p) gpu.step({toks[p]}, {0}, &am);
            for (int b = 1; b < B; ++b) gpu.fork(0, b);
            gpu.synchronize();
            printf("prompt of %d tokens evaluated once and forked into %d sequences in %.2f s; pages in use %d (%d shared by the last slot), copies on write so far %ld\n", N, B,
                   now() - t0, gpu.kv().pages_in_use(), gpu.kv().pages_shared(B - 1), gpu.kv().copies_on_write());
        } else {
            std::vector<int> sl(B);
            for (int b = 0; b < B; ++b) sl[b] = b;
            for (int p = 0; p < N; ++p) gpu.step(std::vector<int32_t>(B, toks[p]), sl, &am);
            gpu.synchronize();
            printf("prompt of %d tokens evaluated in %d sequences in %.2f s (%.1f tok/s)\n", N, B, now() - t0, (double) N * B / (now() - t0));
        }
        // the sequences diverge: each starts from a different continuation token
        std::vector<int> sl(B);
        std::vector<int32_t> next(B);
        for (int b = 0; b < B; ++b) sl[b] = b, next[b] = toks[(b * 7 + 1) % N];
        const long cow0 = gpu.kv().copies_on_write();
        t0 = now();
        double t_last = t0;
        int since = 0;
        for (int s = 0; s < S; ++s) {
            gpu.step(next, sl, &am);
            next = am;
            ++since;
            if ((s + 1) % 128 == 0 || s + 1 == S) {
                const double t = now();
                printf("  step %5d (%6.1f s): %.1f tok/s over the last %d steps, %.1f tok/s since the start\n", s + 1, t - t0, B * (double) since / (t - t_last), since,
                       B * (double) (s + 1) / (t - t0));
                fflush(stdout);
                t_last = t, since = 0;
            }
        }
        const double dt = now() - t0;
        std::vector<int32_t> uniq(next);
        std::sort(uniq.begin(), uniq.end());
        printf("%d sequences x %d tokens: %.2f s, %.1f tok/s aggregate, %.2f ms per step; copies on write during decoding %ld, pages in use %d; distinct last tokens %zu\n", B,
               S, dt, B * S / dt, dt / S * 1e3, gpu.kv().copies_on_write() - cow0, gpu.kv().pages_in_use(), (size_t) (std::unique(uniq.begin(), uniq.end()) - uniq.begin()));
    }
    return 0;
}
