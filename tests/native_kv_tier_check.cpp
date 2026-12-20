// Positional pages on two tiers (GPU, pinned host memory): correctness and cost of evicting and restoring a
// context, against evaluating its prompt again.
//
// For each context length L: evaluate L tokens in slot 0; take reference logits of 24 greedy steps on a fork;
// evict slot 0 (positional pages and recurrent state) and restore it, timed; continue slot 0 for 16 steps and
// compare the logits bitwise with the reference; evict and restore once more (full pages still have a valid host
// copy); then evaluate a second context of L tokens in a pool that cannot hold both, which evicts slot 0 by
// allocation pressure, and continue slot 0 for 8 more steps against the reference.
//   native_kv_tier_check <model.gguf> <tokens file> [--lengths 4096,8192,16384,32768,65536]
#include "housho/native/cuda/model.h"
#include "housho/native/gguf.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace housho::native;
using namespace housho::native::cuda;

int main(int argc, char ** argv) {
    if (argc < 3) return 2;
    std::vector<int> lengths{4096, 8192, 16384, 32768, 65536};
    for (int i = 3; i + 1 < argc; i += 2)
        if (!strcmp(argv[i], "--lengths")) {
            lengths.clear();
            for (const char * p = argv[i + 1]; *p;) {
                lengths.push_back(atoi(p));
                p = strchr(p, ',');
                if (!p) break;
                ++p;
            }
        }
    std::vector<int32_t> toks;
    {
        std::ifstream f(argv[2]);
        int t;
        while (f >> t) toks.push_back(t);
    }
    if (toks.empty()) return 2;
    auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    int bad = 0;
    try {
        Gguf g(argv[1]);
        for (int L : lengths) {
            const int pages = (L + 63) / 64;
            EngineOptions eo;
            eo.max_tokens = 1024;
            eo.n_slots = 3;
            eo.max_positions = L + 128;
            eo.kv_pages = pages + pages / 4 + 16;       // one context and a quarter: two do not fit
            eo.kv_host_pages = 2 * pages + 32;
            eo.max_outputs = 2;
            QwenGpu gpu(g, eo);
            const int V = gpu.config().n_vocab;
            auto sync = [&] { gpu.synchronize(); cudaDeviceSynchronize(); };
            auto prefill = [&](int slot, size_t off) {
                std::vector<int32_t> am;
                for (int at = 0; at < L;) {
                    const int n = std::min(1024, L - at);
                    std::vector<int32_t> t(n);
                    std::vector<int> s(n, slot);
                    std::vector<char> w(n, 0);
                    for (int i = 0; i < n; ++i) t[i] = toks[(off + at + i) % toks.size()];
                    w[n - 1] = 1;
                    gpu.decode(t, s, w, &am);
                    at += n;
                }
                return am.back();
            };
            sync();
            double t0 = now();
            const int32_t first = prefill(0, 0);
            sync();
            const double t_prefill = now() - t0;
            // reference: 24 greedy steps on a fork
            std::vector<std::vector<float>> ref;
            std::vector<int32_t> fed;
            gpu.fork(0, 1);
            {
                std::vector<int32_t> cur{first}, nx;
                for (int i = 0; i < 24; ++i) {
                    std::vector<float> lg;
                    fed.push_back(cur[0]);
                    gpu.step(cur, {1}, &nx, &lg);
                    ref.push_back(lg);
                    cur = nx;
                }
            }
            gpu.release(1);
            sync();
            int at = 0;
            auto cont = [&](int n, const char * what) {
                double mx = 0;
                sync();
                const double t1 = now();
                for (int i = 0; i < n; ++i, ++at) {
                    std::vector<float> lg;
                    std::vector<int32_t> nx;
                    gpu.step({fed[(size_t) at]}, {0}, &nx, &lg);
                    for (int v = 0; v < V; ++v) mx = std::max(mx, (double) std::fabs(lg[(size_t) v] - ref[(size_t) at][(size_t) v]));
                }
                sync();
                const double dt = now() - t1;
                bad += mx != 0;
                std::printf("RESULT length %d check %s steps %d logit_max_diff %.4g %s decode_ms_per_step %.1f\n", L, what, n, mx, mx == 0 ? "identical" : "DIFFERENT", dt / n * 1e3);
            };
            auto cycle = [&](const char * what) {
                const KvTierStats a = gpu.kv_tier();
                const StateStats sa = gpu.state_stats();
                sync();
                double t1 = now();
                gpu.evict(0);
                const double t_call_e = now() - t1;
                sync();
                const double t_evict = now() - t1;
                const KvTierStats b = gpu.kv_tier();
                t1 = now();
                gpu.prefetch(0);
                const double t_call_r = now() - t1;
                sync();
                const double t_restore = now() - t1;
                const KvTierStats c = gpu.kv_tier();
                const StateStats sc = gpu.state_stats();
                std::printf("RESULT length %d cycle %s evict_ms %.1f (call %.1f) restore_ms %.1f (call %.1f) kv_pages %d to_host_mib %.1f to_gpu_mib %.1f pages_dropped %ld "
                            "state_mib %.1f state_evictions %ld state_reloads %ld reprefill_s %.2f reprefill_over_restore %.0f\n",
                            L, what, t_evict * 1e3, t_call_e * 1e3, t_restore * 1e3, t_call_r * 1e3, pages, (b.bytes_to_host - a.bytes_to_host) / 1048576.0,
                            (c.bytes_to_gpu - b.bytes_to_gpu) / 1048576.0, b.pages_dropped - a.pages_dropped, gpu.state_bytes() / 1048576.0, sc.evictions - sa.evictions,
                            sc.reloads - sa.reloads, t_prefill, t_prefill / t_restore);
            };
            cycle("first");
            cont(16, "after_evict_restore");
            cycle("second");
            // a second context that does not fit beside the first: slot 0 is evicted by allocation pressure
            prefill(2, 1000);
            sync();
            const KvTierStats p = gpu.kv_tier();
            cont(8, "after_pressure_eviction");
            const KvTierStats q = gpu.kv_tier();
            std::printf("RESULT length %d prefill_s %.2f tok_s %.0f pool_mib %.0f host_pinned_mib %.0f auto_evictions %ld restores %ld pages_to_host %ld pages_to_gpu %ld pages_hit %ld\n",
                        L, t_prefill, L / t_prefill, (double) eo.kv_pages * gpu.kv_page_bytes() / 1048576.0, gpu.kv_host_bytes() / 1048576.0, q.auto_evictions, q.restores,
                        q.pages_to_host, q.pages_to_gpu, q.pages_hit);
            (void) p;
        }
    } catch (const std::exception & e) {
        std::printf("FAILED %s\n", e.what());
        return 1;
    }
    std::printf(bad ? "FAILED: %d comparisons differ\n" : "ALL IDENTICAL\n", bad);
    return bad != 0;
}
