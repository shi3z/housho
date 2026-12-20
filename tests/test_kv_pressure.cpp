// Memory pressure on the positional pool, through the scheduler: contexts that together need more pages than the
// GPU pool has. The test is about termination: every job must end, with a result or with an explicit error, within
// a deadline; nothing may wait for ever.
//
//   test_kv_pressure <model.gguf> <tokens file>
// Run it twice: without the host tier (HOUSHO_NATIVE_KV_GIB=0.25) and with it (plus HOUSHO_KV_HOST_GIB=2).
//   1. six contexts of 3,000 tokens each, generating 64 tokens, in a pool of about 9,400 positions
//      - without the host tier some may fail with "KV cache is full"; none may hang
//      - with the host tier all six must finish
//   2. the six contexts take a second turn (they were idle: under pressure their pages were moved out)
//   3. one context that cannot fit even alone (12,000 tokens): an explicit error, not a wait (run last)
// With the host tier, in between:
//   4. four more turns for all six (repeated eviction and restore of several contexts)
//   5. forks under pressure (copy on write): a child must generate what its parent generates from the same prompt
//   6. contexts rebuilt as a compaction does (released, new shorter prompt) while others run
//   7. sessions released while their pages are being moved out
//   8. jobs cancelled while their contexts are being brought back; the contexts must still work
//   9. a context that lived through all of it must generate the same tokens as a replay of its history alone
// HOUSHO_KV_CHECK=1 verifies the page bookkeeping after every engine operation.
#include "housho/engine.h"
#include "housho/scheduler.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <future>
#include <string>
#include <vector>

using namespace housho;

static int failed = 0;
static void check(bool ok, const std::string & what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    failed += !ok;
}

int main(int argc, char ** argv) {
    if (argc < 3) return 2;
    setvbuf(stdout, nullptr, _IOLBF, 0);    // a crash or a hang must not take the lines printed so far with it
    std::vector<Token> toks;
    {
        std::ifstream f(argv[2]);
        int t;
        while (f >> t) toks.push_back(t);
    }
    if (toks.empty()) return 2;
    const bool tier = getenv("HOUSHO_KV_HOST_GIB") && atof(getenv("HOUSHO_KV_HOST_GIB")) > 0;
    EngineConfig ec;
    ec.kv_unified = false;
    ec.quiet = true;
    ec.model_path = argv[1];
    ec.n_seq_max = 8;
    ec.n_ctx = 8 * 16384;
    Engine eng(ec);
    SchedConfig sc;
    sc.max_snapshots = 0;
    Scheduler sch(eng, sc);
    std::printf("host tier %s; pool %ld positions\n", tier ? "on" : "off", (long) eng.kv_free_positions());
    auto slice = [&](size_t off, int n) {
        std::vector<Token> v((size_t) n);
        for (int i = 0; i < n; ++i) v[(size_t) i] = toks[(off + (size_t) i) % toks.size()];
        return v;
    };
    const auto deadline = std::chrono::seconds(240);
    auto run_all = [&](std::vector<CtxId> & ctx, int n_in, const char * what) {
        std::vector<std::shared_future<GenResult>> fut;
        for (size_t a = 0; a < ctx.size(); ++a) {
            GenParams p;
            p.max_tokens = 64;
            p.ignore_eog = true;
            fut.push_back(sch.generate(ctx[a], slice(a * 131, n_in), p));
        }
        int done = 0, errors = 0, hung = 0;
        const auto t_end = std::chrono::steady_clock::now() + deadline;
        for (auto & f : fut) {
            if (f.wait_until(t_end) != std::future_status::ready) { ++hung; continue; }
            const GenResult r = f.get();
            if (r.reason == StopReason::Error) { ++errors; std::printf("  job ended with: %s\n", r.error.c_str()); }
            else ++done;
        }
        std::printf("  %s: %d finished, %d explicit errors, %d still waiting after %ld s\n", what, done, errors, hung, (long) deadline.count());
        check(hung == 0, std::string(what) + ": no job waits for ever");
        if (tier) check(done == (int) ctx.size(), std::string(what) + ": with the host tier every job finishes");
        return hung;
    };
    std::printf("1. six contexts of 3,000 tokens in a pool that holds about three\n");
    std::vector<CtxId> ctx;
    for (int a = 0; a < 6; ++a) ctx.push_back(sch.create());
    if (run_all(ctx, 3000, "first turn") == 0) {
        std::printf("2. a second turn for all six\n");
        run_all(ctx, 200, "second turn");
    }
    // one greedy turn of a context; what it generated
    auto turn = [&](CtxId c, size_t off, int n_in, int n_out) {
        GenParams p;
        p.max_tokens = n_out;
        p.ignore_eog = true;
        return sch.generate(c, slice(off, n_in), p);
    };
    auto settle = [&](std::vector<std::shared_future<GenResult>> & fut, const char * what, int * n_done = nullptr) {
        int done = 0, errors = 0, hung = 0, cancelled = 0;
        const auto t_end = std::chrono::steady_clock::now() + deadline;
        for (auto & f : fut) {
            if (f.wait_until(t_end) != std::future_status::ready) { ++hung; continue; }
            const GenResult r = f.get();
            if (r.reason == StopReason::Error) { ++errors; std::printf("  job ended with: %s\n", r.error.c_str()); }
            else if (r.reason == StopReason::Cancelled) ++cancelled;
            else ++done;
        }
        std::printf("  %s: %d finished, %d cancelled, %d explicit errors, %d still waiting\n", what, done, cancelled, errors, hung);
        check(hung == 0, std::string(what) + ": no job waits for ever");
        if (n_done) *n_done = done;
        return hung == 0 && errors == 0;
    };
    if (tier && failed == 0) {
        std::printf("4. four more turns for all six: contexts leave and come back again and again\n");
        for (int t = 0; t < 4 && failed == 0; ++t) {
            std::vector<std::shared_future<GenResult>> fut;
            for (size_t a = 0; a < ctx.size(); ++a) fut.push_back(turn(ctx[a], 977 * (size_t) (t + 1) + a * 53, 150, 48));
            check(settle(fut, "turn"), "every job of the turn finished");
        }
        std::printf("5. forks under pressure: two children; a child continues its parent with the same prompt (copy on write of the shared last page)\n");
        {
            // The parent's turn and the child's turn start from the same state and get the same tokens: greedy, they
            // must generate the same tokens, whatever was moved out and back in between.
            std::vector<CtxId> kids;
            for (int a = 0; a < 2; ++a) kids.push_back(sch.create(ctx[(size_t) a]));   // eight sequences in all: n_seq_max
            std::vector<std::shared_future<GenResult>> fut;
            for (int a = 0; a < 2; ++a) fut.push_back(turn(ctx[(size_t) a], 4000 + (size_t) a, 120, 48));
            for (int a = 0; a < 2; ++a) fut.push_back(turn(kids[(size_t) a], 4000 + (size_t) a, 120, 48));
            for (int a = 2; a < 6; ++a) fut.push_back(turn(ctx[(size_t) a], 5000 + (size_t) a, 120, 48));   // the others keep the pool full
            if (settle(fut, "parents, children and the rest")) {
                int same = 0;
                for (int a = 0; a < 2; ++a) same += fut[(size_t) a].get().tokens == fut[(size_t) a + 2].get().tokens;
                check(same == 2, std::to_string(same) + "/2 children generated exactly what their parent generated");
            } else check(false, "fork turn finished");
            std::printf("6. compaction under pressure: three contexts are rebuilt (released, a new shorter prompt) while the others run\n");
            std::vector<std::shared_future<GenResult>> f2;
            for (int a = 0; a < 2; ++a) f2.push_back(turn(kids[(size_t) a], 6000 + (size_t) a, 100, 48));
            for (int a = 3; a < 6; ++a) {
                sch.release(ctx[(size_t) a]);
                ctx[(size_t) a] = sch.create();
                f2.push_back(turn(ctx[(size_t) a], 7000 + (size_t) a * 17, 1500, 48));
            }
            check(settle(f2, "rebuilt contexts and running ones"), "every job finished");
            std::printf("7. sessions end while their pages are being moved out\n");
            // a turn for three contexts pushes the idle ones out; those are released at once, without waiting
            std::vector<std::shared_future<GenResult>> f3;
            for (int a = 0; a < 3; ++a) f3.push_back(turn(ctx[(size_t) a], 8000 + (size_t) a, 200, 48));
            for (int a = 3; a < 6; ++a) f3.push_back(turn(ctx[(size_t) a], 8100 + (size_t) a, 200, 48));
            for (CtxId k : kids) sch.release(k);
            check(settle(f3, "turn beside the ending sessions"), "every job finished");
            std::printf("8. jobs cancelled while their contexts are being brought back\n");
            for (int round = 0; round < 3 && failed == 0; ++round) {
                std::vector<std::shared_future<GenResult>> f4;
                for (size_t a = 0; a < ctx.size(); ++a) f4.push_back(turn(ctx[a], 9000 + 311 * (size_t) round + a, 200, 48));
                for (size_t a = 0; a < ctx.size(); a += 2) sch.cancel(ctx[a]);        // their restore has just been started
                settle(f4, "turn with three cancelled");
                std::vector<std::shared_future<GenResult>> f5;                        // the cancelled contexts are still usable
                for (size_t a = 0; a < ctx.size(); ++a) f5.push_back(turn(ctx[a], 9500 + 311 * (size_t) round + a, 60, 32));
                check(settle(f5, "next turn"), "every context works after the cancellation");
            }
            std::printf("9. the same history, under pressure and with the pool to itself\n");
            // A context's history is replayed in a fresh context while nothing else runs; then both get the same
            // prompt. The one that lived through the pressure must generate the same tokens as the replay.
            {
                const std::vector<Token> hist = sch.history(ctx[1]);
                for (size_t a = 2; a < ctx.size(); ++a) sch.release(ctx[a]);
                ctx.resize(2);
                const CtxId fresh = sch.create();
                GenParams p0;
                p0.max_tokens = 0;
                std::vector<std::shared_future<GenResult>> f6{sch.generate(fresh, hist, p0)};
                if (settle(f6, "replay")) {
                    std::vector<std::shared_future<GenResult>> f7{turn(fresh, 12000, 100, 64)};
                    settle(f7, "replayed context");
                    std::vector<std::shared_future<GenResult>> f8{turn(ctx[1], 12000, 100, 64)};
                    settle(f8, "context that lived through the pressure");
                    check(f7[0].get().tokens == f8[0].get().tokens && f7[0].get().tokens.size() == 64,
                          "the survivor (" + std::to_string(hist.size()) + " tokens of history) generates the same 64 tokens as the replay");
                }
                sch.release(fresh);
            }
        }
    }
    for (CtxId c : ctx) sch.release(c);
    std::printf("3. a context that does not fit even alone\n");
    {
        const CtxId c = sch.create();
        GenParams p;
        p.max_tokens = 16;
        p.ignore_eog = true;
        auto f = sch.generate(c, slice(7, 12000), p);
        const bool ready = f.wait_for(deadline) == std::future_status::ready;
        check(ready, "the oversized request ends");
        if (ready) {
            const GenResult r = f.get();
            check(r.reason == StopReason::Error, "it ends with an explicit error (" + (r.error.empty() ? std::string("no error") : r.error) + ")");
            sch.release(c);
        }
    }
    std::printf("%s\n", eng.memory_report().c_str());
    const Stats st = sch.stats();
    std::printf("mem_waits %lu\n", (unsigned long) st.mem_waits);
    std::printf(failed ? "FAILED (%d)\n" : "ALL PASSED (0 failed)\n", failed);
    std::fflush(stdout);
    if (failed) _Exit(1);    // a hung job would block the scheduler's destructor
    return 0;
}
