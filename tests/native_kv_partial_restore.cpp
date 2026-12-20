// Deterministic reproduction of the fault behind the failed memory-pressure test of 2026-12-20, kept as a
// regression test.
//
// The situation: a prefetch (the scheduler calls it when a waiting context gets a new job) for a sequence whose
// pages do not all fit into the free GPU pages while every resident sequence was part of the last step, so that
// nothing can be evicted for it. Before the fix, restore() marked the sequence resident first and then ran out of
// pages half way: the sequence was "resident" with pages that were not on the GPU, its page table kept entries of
// GPU pages that had been given to others, and the per-page user counts were wrong from then on. The engine
// wrapper swallowed the exception ("no room now"), so the next step read and wrote through those entries.
//
// Expected now: the prefetch changes nothing, the page bookkeeping stays consistent, and every later step gives
// the logits of an engine that never evicts, bitwise.
//
//   native_kv_partial_restore <model.gguf> [--layers N]
// Built with -DHOUSHO_NO_KV_CHECK it also compiles against the engine before the fix (no kv_check()), to show the
// fault there.
#include "housho/native/cuda/model.h"
#include "housho/native/gguf.h"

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
    int layers = -1;
    for (int i = 2; i + 1 < argc; i += 2)
        if (std::string(argv[i]) == "--layers") layers = atoi(argv[i + 1]);
    const int S = 8, L = 380, per = 7;       // 380 positions: six pages, the last one not full
    int fails = 0;
    auto expect = [&](bool ok, const std::string & what) {
        std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
        fails += !ok;
    };
    try {
        Gguf g(argv[1]);
        EngineOptions ro;
        ro.max_tokens = 256;
        ro.n_slots = S;
        ro.max_positions = L + 128;
        ro.kv_pages = S * per + 8;
        ro.max_outputs = 4;
        ro.n_layers = layers;
        EngineOptions to = ro;
        to.kv_pages = 27;                    // four contexts of six pages and three pages to spare
        to.kv_host_pages = S * per + 16;
        QwenGpu ref(g, ro), tst(g, to);
        const int V = ref.config().n_vocab;
        std::mt19937 rng(7);
        long steps = 0, mismatches = 0;
        auto step = [&](const std::vector<int> & slots, int n_each) {
            std::vector<int32_t> t, a1, a2;
            std::vector<int> sl;
            std::vector<char> w;
            std::vector<float> l1, l2;
            for (int s : slots)
                for (int i = 0; i < n_each; ++i) t.push_back((int32_t) (rng() % (unsigned) V)), sl.push_back(s), w.push_back(i == n_each - 1);
            ref.decode(t, sl, w, &a1, &l1);
            tst.decode(t, sl, w, &a2, &l2);
            ++steps;
            if (l1.size() != l2.size() || memcmp(l1.data(), l2.data(), l1.size() * sizeof(float)) != 0 || a1 != a2) {
                ++mismatches;
                double mx = 0;
                for (size_t i = 0; i < std::min(l1.size(), l2.size()); ++i) mx = std::max(mx, (double) std::fabs(l1[i] - l2[i]));
                std::printf("  MISMATCH in step %ld: largest logit difference %.4g\n", steps, mx);
            }
        };
        auto check = [&](const char * when) {
#ifndef HOUSHO_NO_KV_CHECK
            try {
                tst.kv_check();
                expect(true, std::string("page bookkeeping is consistent ") + when);
            } catch (const std::exception & e) {
                expect(false, std::string("page bookkeeping is consistent ") + when + ": " + e.what());
            }
#else
            (void) when;
#endif
        };
        std::printf("1. six contexts of %d positions in a GPU pool of %d pages (each needs six)\n", L, to.kv_pages);
        for (int s = 0; s < 6; ++s) {
            step({s}, 190);
            step({s}, 190);
        }
        expect(mismatches == 0, "filling under allocation pressure matches the reference");
        std::printf("2. four contexts in one step: every resident context is part of the last step\n");
        tst.prefetch(0);
        step({0, 3, 4, 5}, 1);
        expect(mismatches == 0, "the step matches the reference");
        check("after the step");
        std::printf("3. a prefetch that cannot fit: three pages are free, six are needed, nothing may be evicted\n");
        bool threw = false;
        std::string msg;
        try {
            tst.prefetch(1);
        } catch (const std::exception & e) {     // the engine wrapper swallowed this
            threw = true;
            msg = e.what();
        }
        std::printf("  prefetch %s%s\n", threw ? "threw: " : "returned", msg.c_str());
        check("after the prefetch that could not fit");
        std::printf("4. the context is used afterwards: forked, and both evaluated\n");
        ref.fork(1, 6);
        tst.fork(1, 6);
        check("after the fork");
        step({1}, 2);
        step({6}, 2);
        step({1, 2, 6}, 2);
        step({0, 3}, 2);
        tst.synchronize();
        check("at the end");
        expect(mismatches == 0, std::to_string(steps) + " steps, " + std::to_string(mismatches) + " differ from the reference");
    } catch (const std::exception & e) {
        std::printf("  ERROR: %s\n", e.what());
        ++fails;
    }
    std::printf(fails ? "FAILED (%d)\n" : "PASSED\n", fails);
    return fails ? 1 : 0;
}
