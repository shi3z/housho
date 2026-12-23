// Randomized stress of the two-tier positional pages against an engine that never evicts.
//
// Two engines run the same logical operations on the same slots:
//   reference: a pool that holds everything, no host tier, a recurrent-state buffer per slot
//   tested:    a pool that holds only part of the contexts (with --host 1: plus pinned host memory), and extra evict / prefetch calls at random
// Operations: evaluate tokens for one to three slots in one step, fork, release, evict, prefetch; with --abort,
// also release a slot right after its eviction or prefetch was started (a session ending during a transfer).
// A step that the tested pool cannot hold (kv_step_fits) is not submitted to either engine, as the scheduler does.
// After every step the logits of the tested engine must equal the reference bitwise, and after every operation
// the page bookkeeping must pass its invariants (KvManager::check). The CUDA engine needs the quantized
// checkpoint; --layers 4 loads its first four layers (three recurrent, one attention), which keeps two engines in
// memory and is enough for the memory paths. Also under the memory checker:
//   compute-sanitizer --tool memcheck native_kv_stress model.gguf --layers 2 --ops 250
//
//   native_kv_stress <model.gguf> [--ops 2000] [--seed 1] [--host 1] [--slots 8] [--maxlen 512] [--pool-contexts 3]
//                    [--abort 1] [--sync-every 0] [--layers N]
#include "housho/native/cuda/model.h"
#include "housho/native/gguf.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace housho::native;
using namespace housho::native::cuda;

int main(int argc, char ** argv) {
    if (argc < 2) return 2;
    setvbuf(stdout, nullptr, _IOLBF, 0);
    int ops = 2000, host = 1, S = 8, maxlen = 512, pool_ctx = 3, abort_ops = 1, sync_every = 0, layers = -1, disk = 0, poison = 0;   // --poison 1: the tested engine's unwritten positional rows hold NaN
    unsigned seed = 1;
    for (int i = 2; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        const int v = atoi(argv[i + 1]);
        if (a == "--ops") ops = v; else if (a == "--seed") seed = (unsigned) v; else if (a == "--host") host = v; else if (a == "--slots") S = v;
        else if (a == "--maxlen") maxlen = v; else if (a == "--pool-contexts") pool_ctx = v; else if (a == "--abort") abort_ops = v; else if (a == "--disk") disk = v;
        else if (a == "--poison") poison = v; else if (a == "--sync-every") sync_every = v; else if (a == "--layers") layers = v; else return 2;
    }
    long refused = 0, steps = 0, mismatches = 0, forks = 0, releases = 0, evicts = 0, prefetches = 0, aborts = 0;
    int op = 0;
    std::string last;
    try {
        Gguf g(argv[1]);
        const int per = (maxlen + 63) / 64 + 1;
        EngineOptions ro;
        ro.max_tokens = 256;
        ro.n_slots = S;
        ro.max_positions = maxlen + 64;
        ro.kv_pages = S * per + 8;
        ro.max_outputs = 4;
        ro.n_layers = layers;      // the real checkpoint with its first layers only is enough for memory checks and much smaller
        EngineOptions to = ro;
        to.kv_poison = poison != 0;
        if (host) {
            to.kv_pages = pool_ctx * per + 6;        // a step of three slots fits; all slots together do not
            to.kv_host_pages = S * per + 16;
        }
        if (host && disk) {                          // --disk 1: host memory for about two contexts only, the rest on a file
            // --disk 1: host memory for about two contexts, a file for all. --disk 2: host memory for one context and
            // a file for only half of the slots, so that both lower tiers run full and evictions find no room.
            to.kv_host_pages = disk >= 2 ? per + 2 : 2 * per + 4;
            to.kv_disk_pages = disk >= 2 ? (S / 2) * per : S * per + 16;
            const char * dp = getenv("HOUSHO_KV_DISK_PATH");
            to.kv_disk_path = dp ? dp : "/var/tmp/housho-kv-stress.pages";
        }
        QwenGpu ref(g, ro), tst(g, to);
        const int V = ref.config().n_vocab;
        std::mt19937 rng(seed);
        auto rnd = [&](int n) { return (int) (rng() % (unsigned) n); };
        std::vector<int> len((size_t) S, 0);
        std::printf("slots %d maxlen %d host tier %s; tested pool %d pages (%d contexts), reference pool %d pages; vocab %d\n", S, maxlen, host ? "on" : "off", to.kv_pages,
                    host ? pool_ctx : S, ro.kv_pages, V);
        for (op = 0; op < ops; ++op) {
            const int what = rnd(100);
            if (what < 55) {
                // a step: one to three distinct slots, each with some tokens
                std::vector<int> pick;
                const int want_n = 1 + rnd(3);
                for (int tries = 0; tries < 12 && (int) pick.size() < want_n; ++tries) {
                    const int s = rnd(S);
                    if (len[(size_t) s] < maxlen && std::find(pick.begin(), pick.end(), s) == pick.end()) pick.push_back(s);
                }
                if (pick.empty()) continue;
                std::vector<int32_t> t;
                std::vector<int> sl;
                std::vector<char> w;
                std::vector<int> cnt;
                for (int s : pick) {
                    const int n = std::min(maxlen - len[(size_t) s], rnd(4) == 0 ? 1 + rnd(80) : 1 + rnd(6));
                    for (int i = 0; i < n; ++i) { t.push_back(rnd(V)); sl.push_back(s); w.push_back(i == n - 1); }
                    cnt.push_back(n);
                }
                if (!tst.kv_step_fits(pick, cnt)) { ++refused; continue; }     // what the scheduler does: such a step is not submitted
                for (size_t i = 0; i < pick.size(); ++i) len[(size_t) pick[i]] += cnt[i];
                last = "step of " + std::to_string(pick.size()) + " slots, " + std::to_string(t.size()) + " tokens";
                std::vector<int32_t> a1, a2;
                std::vector<float> l1, l2;
                ref.decode(t, sl, w, &a1, &l1);
                tst.decode(t, sl, w, &a2, &l2);
                ++steps;
                if (l1.size() != l2.size() || memcmp(l1.data(), l2.data(), l1.size() * sizeof(float)) != 0 || a1 != a2) {
                    ++mismatches;
                    double mx = 0;
                    for (size_t i = 0; i < std::min(l1.size(), l2.size()); ++i) mx = std::max(mx, (double) std::fabs(l1[i] - l2[i]));
                    if (mismatches <= 5) std::printf("MISMATCH at op %d (%s): largest logit difference %.4g\n", op, last.c_str(), mx);
                }
            } else if (what < 67) {
                std::vector<int> live, empty;
                for (int s = 0; s < S; ++s) (len[(size_t) s] > 0 ? live : empty).push_back(s);
                if (live.empty() || empty.empty()) continue;
                const int a = live[(size_t) rnd((int) live.size())], b = empty[(size_t) rnd((int) empty.size())];
                last = "fork " + std::to_string(a) + " -> " + std::to_string(b);
                ref.fork(a, b);
                tst.fork(a, b);
                len[(size_t) b] = len[(size_t) a];
                ++forks;
            } else if (what < 77) {
                const int s = rnd(S);
                if (len[(size_t) s] == 0) continue;
                last = "release " + std::to_string(s);
                ref.release(s);
                tst.release(s);
                len[(size_t) s] = 0;
                ++releases;
            } else if (what < 90) {
                const int s = rnd(S);
                if (len[(size_t) s] == 0) continue;                              // the scheduler never touches an empty context
                last = "evict " + std::to_string(s);
                tst.evict(s);
                ++evicts;
                if (abort_ops && len[(size_t) s] > 0 && rnd(6) == 0) {         // the session ends while its pages are on their way out
                    last += " then release";
                    ref.release(s);
                    tst.release(s);
                    len[(size_t) s] = 0;
                    ++aborts;
                }
            } else {
                const int s = rnd(S);
                if (len[(size_t) s] == 0) continue;                              // the scheduler never touches an empty context
                last = "prefetch " + std::to_string(s);
                tst.prefetch(s);
                ++prefetches;
                if (abort_ops && len[(size_t) s] > 0 && rnd(6) == 0) {         // cancelled while its pages are on their way back
                    last += " then release";
                    ref.release(s);
                    tst.release(s);
                    len[(size_t) s] = 0;
                    ++aborts;
                }
            }
            tst.kv_check();
            if (sync_every > 0 && op % sync_every == 0) {
                tst.synchronize();
                const cudaError_t e = cudaDeviceSynchronize();
                if (e != cudaSuccess) throw std::runtime_error(std::string("device error after ") + last + ": " + cudaGetErrorString(e));
            }
        }
        tst.synchronize();
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) throw std::runtime_error(std::string("device error at the end: ") + cudaGetErrorString(e));
        const KvTierStats k = tst.kv_tier();
        std::printf("RESULT ops %d steps %ld refused %ld mismatches %ld forks %ld releases %ld evict_calls %ld prefetch_calls %ld aborts %ld | kv evictions %ld (by pressure %ld) restores %ld "
                    "pages_to_host %ld pages_to_gpu %ld pages_hit %ld pages_kept %ld\n", ops, steps, refused, mismatches, forks, releases, evicts, prefetches, aborts, k.evictions,
                    k.auto_evictions, k.restores, k.pages_to_host, k.pages_to_gpu, k.pages_hit, k.pages_kept);
    } catch (const std::exception & e) {
        std::printf("ERROR at op %d (%s): %s\n", op, last.c_str(), e.what());
        return 1;
    }
    std::printf(mismatches ? "FAILED\n" : "PASSED\n");
    return mismatches ? 1 : 0;
}
