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
//   3. one context that cannot fit even alone (12,000 tokens): an explicit error, not a wait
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
