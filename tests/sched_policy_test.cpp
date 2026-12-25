// Row selection of the scheduler on the scripted engine (no GPU): HOUSHO_DECODE_BATCH, HOUSHO_STEP_BUDGET_MS,
// HOUSHO_SCHED_AGING, HOUSHO_SCHED_MAX_WAIT_S (see the top of src/scheduler/scheduler.cpp, docs/muse-scheduler.md).
//
//   sched_policy_test <model.gguf> [agents=40] [turns=4]
//
// The load: <agents> threads, each with a context of its own, run <turns> turns (a prompt of 20..420 tokens, a reply of
// 5..80 tokens that the script derives from the text the sequence has evaluated, so it depends on the sequence alone).
// The same load runs under every policy, each with a fresh scheduler. Checked:
//   1. outputs: every turn of every agent generates token for token what it generates with no switch set
//      (the scripted engine has no arithmetic; what this proves is that a policy never changes WHAT a context
//      evaluates or in which order - no row lost, repeated or reordered; per-row batch invariance of the real
//      engine's arithmetic is the engine's own guarantee and is tested on the GPU)
//   2. no starvation: every job ends, and no runnable context is left out of more than ceil(decoding contexts / batch)
//      + 1 passes in a row under the cap (counted in passes, so it does not depend on the machine)
//   3. the waiting bound: with HOUSHO_SCHED_MAX_WAIT_S = w no runnable context goes longer than w + two passes without
//      one, under a cap that alone would make it wait several times w; the bound is used (rows_forced > 0)
//   4. the cap and the budget do what they say: no pass carries more decoding rows than the cap (plus forced ones);
//      with every switch unset the counters stay zero; HOUSHO_MAX_ACTIVE sets the admission width
#include "housho/engine.h"
#include "housho/engine_mock.h"
#include "housho/scheduler.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

using namespace housho;

static int failed = 0;
static void check(bool ok, const std::string & what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    std::fflush(stdout);
    failed += !ok;
}

static uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

struct Outcome {
    std::vector<std::vector<Token>> out;     // [agent * turns + turn]
    std::vector<StopReason> why;
    Stats st;
    int max_decode_rows = 0, max_rows = 0;
    double max_pass_s = 0, wall_s = 0, itl_max_ms = 0, ttft_max_s = 0;
    long passes = 0;
};

struct Env { const char * batch, * budget, * aging, * max_wait, * cost, * active = nullptr; };

static Outcome run(Engine & eng, const Env & e, int agents, int turns, const std::vector<Token> & corpus) {
    auto set = [](const char * k, const char * v) { if (v) setenv(k, v, 1); else unsetenv(k); };
    set("HOUSHO_DECODE_BATCH", e.batch), set("HOUSHO_STEP_BUDGET_MS", e.budget), set("HOUSHO_SCHED_AGING", e.aging);
    set("HOUSHO_SCHED_MAX_WAIT_S", e.max_wait), set("HOUSHO_STEP_COST", e.cost), set("HOUSHO_MAX_ACTIVE", e.active);
    Outcome o;
    o.out.resize((size_t) agents * turns);
    o.why.assign((size_t) agents * turns, StopReason::None);
    std::vector<double> itl((size_t) agents, 0), ttft((size_t) agents, 0);
    SchedConfig sc;
    sc.prefill_chunk = 256;
    sc.max_snapshots = 0;
    sc.trace = true;
    const auto t0 = Clock::now();
    {
        Scheduler sched(eng, sc);
        std::vector<std::thread> th;
        for (int a = 0; a < agents; ++a) {
            th.emplace_back([&, a] {
                const CtxId ctx = sched.create();
                for (int k = 0; k < turns; ++k) {
                    const uint64_t h = mix64((uint64_t) a * 1000003ull + (uint64_t) k);
                    const int n = 20 + (int) (h % 400);
                    std::vector<Token> p;
                    for (int i = 0; i < n; ++i) p.push_back(corpus[(size_t) ((h >> 8) + (uint64_t) i) % corpus.size()]);
                    GenParams gp;
                    gp.max_tokens = 200;
                    gp.temperature = 0;
                    const GenResult r = sched.generate(ctx, std::move(p), gp).get();
                    o.out[(size_t) a * turns + k] = r.tokens;
                    o.why[(size_t) a * turns + k] = r.reason;
                    ttft[(size_t) a] = std::max(ttft[(size_t) a], r.ttft);
                    for (float x : r.itl_ms) itl[(size_t) a] = std::max(itl[(size_t) a], (double) x);
                }
                sched.release(ctx);
            });
        }
        for (auto & t : th) t.join();
        o.st = sched.stats();
        for (const StepRecord & s : sched.drain_trace()) {
            o.max_decode_rows = std::max(o.max_decode_rows, s.n_decode);
            o.max_rows = std::max(o.max_rows, s.n_decode + s.n_prefill);
            o.max_pass_s = std::max(o.max_pass_s, (double) (s.dur_ms + s.post_ms) / 1e3);
            o.passes++;
        }
    }
    o.wall_s = seconds_since(t0);
    for (double x : itl) o.itl_max_ms = std::max(o.itl_max_ms, x);
    for (double x : ttft) o.ttft_max_s = std::max(o.ttft_max_s, x);
    return o;
}

int main(int argc, char ** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <model.gguf> [agents] [turns]\n", argv[0]); return 2; }
    const int agents = argc > 2 ? atoi(argv[2]) : 40, turns = argc > 3 ? atoi(argv[3]) : 4;
    setenv("HOUSHO_MOCK_STEP_MS", "2", 1);                       // a pass takes time, so that waits exist
    EngineConfig ec;
    ec.model_path = argv[1];
    ec.kv_unified = false;
    ec.n_seq_max = agents + 4;
    ec.n_ctx = ec.n_seq_max * 8192;
    ec.n_batch = 1024;
    Engine eng(ec);
    // the reply of a sequence: 5..80 words chosen by a hash of everything it has evaluated
    static const char * const words[] = {"alpha", " beta", " gamma", " delta", " run", " the", " tests", " again", " heap", " page", " row", " pass", ".\n", " 17", " ok"};
    mock::set_script([](const std::string & prompt) {
        uint64_t h = 1469598103934665603ull;
        for (unsigned char ch : prompt) h = (h ^ ch) * 1099511628211ull;
        mock::Reply r;
        const int n = 5 + (int) (h % 76);
        for (int i = 0; i < n; ++i) r.text += words[mix64(h + (uint64_t) i) % (sizeof words / sizeof *words)];
        r.end = "";                                              // ends with the engine's end-of-generation token
        return r;
    });
    const std::vector<Token> corpus = eng.tokenize(
        "The runtime keeps one model on the device and gives every agent a context of its own. $ ls -la /app && wc -l src/*.c\n"
        "static int heap_push(struct heap * h, int key) { if (h->n == h->cap) return -1; h->v[h->n++] = key; return 0; }\n"
        "The test fails on the third case: expected 17, got 23. Fix the bound, rebuild, run the tests again.\n");
    std::printf("sched_policy_test: %d agents x %d turns, scripted engine (%s), 2 ms per pass\n", agents, turns, eng.architecture().c_str());

    struct Case { const char * name; Env env; };
    const std::vector<Case> cases = {
        {"default (no switch)",               {nullptr, nullptr, nullptr, nullptr, nullptr}},
        {"HOUSHO_DECODE_BATCH=4, no bound",   {"4", nullptr, nullptr, "0", nullptr}},
        {"HOUSHO_DECODE_BATCH=16",            {"16", nullptr, nullptr, nullptr, nullptr}},
        {"HOUSHO_DECODE_BATCH=1",             {"1", nullptr, nullptr, "0", nullptr}},
        {"HOUSHO_DECODE_BATCH=2, max wait 0.03 s", {"2", nullptr, nullptr, "0.03", nullptr}},
        {"HOUSHO_STEP_BUDGET_MS=8 (cost 1 + 0.5/row)", {nullptr, "8", nullptr, "0", "1:0.5:0.05"}},
        {"budget 8 ms + HOUSHO_SCHED_AGING=1", {nullptr, "8", "1", "0", "1:0.5:0.05"}},
        {"budget 8 ms + aging + batch 8, max wait 0.05 s", {"8", "8", "1", "0.05", "1:0.5:0.05"}},
        {"budget 0.5 ms (below one row) + aging", {nullptr, "0.5", "1", "0", "1:0.5:0.05"}},
        {"HOUSHO_MAX_ACTIVE=6",               {nullptr, nullptr, nullptr, nullptr, nullptr, "6"}},
        {"HOUSHO_MAX_ACTIVE=12 + batch 4 + budget 8 ms", {"4", "8", nullptr, "0.05", "1:0.5:0.05", "12"}},
    };
    std::vector<Outcome> res;
    for (const Case & c : cases) {
        res.push_back(run(eng, c.env, agents, turns, corpus));
        const Outcome & o = res.back();
        std::printf("%-48s wall %.2f s, passes %ld, most decoding rows %d, most rows %d, sat out %llu, forced %llu, gap max %llu passes / %.1f ms, "
                    "ITL max %.1f ms, TTFT max %.2f s, generated %llu\n", c.name, o.wall_s, o.passes, o.max_decode_rows, o.max_rows,
                    (unsigned long long) o.st.rows_sat_out, (unsigned long long) o.st.rows_forced, (unsigned long long) o.st.service_gap_max_steps,
                    o.st.service_gap_max_s * 1e3, o.itl_max_ms, o.ttft_max_s, (unsigned long long) o.st.decode_tokens);
    }
    const Outcome & base = res[0];
    size_t n_tok = 0;
    bool all_end = true;
    for (size_t i = 0; i < base.out.size(); ++i) n_tok += base.out[i].size(), all_end = all_end && base.why[i] == StopReason::Eog;
    check(all_end && n_tok > (size_t) agents * turns * 5, "default: every turn ended with the end-of-generation token (" + std::to_string(n_tok) + " tokens)");
    check(base.st.rows_sat_out == 0 && base.st.rows_forced == 0 && base.st.service_gap_max_steps == 0 && base.st.service_gap_max_s == 0,
          "default: the row selection counters stay zero");
    for (size_t k = 1; k < cases.size(); ++k) {
        size_t diff = 0;
        bool ended = true;
        for (size_t i = 0; i < base.out.size(); ++i) diff += res[k].out[i] != base.out[i], ended = ended && res[k].why[i] == StopReason::Eog;
        check(diff == 0 && ended, std::string(cases[k].name) + ": every turn of every agent generated the same tokens as the default and ended (no starvation)");
        check(res[k].st.decode_tokens == base.st.decode_tokens && res[k].st.prefill_tokens == base.st.prefill_tokens,
              std::string(cases[k].name) + ": the same rows were evaluated (" + std::to_string(res[k].st.prefill_tokens) + " prompt, " + std::to_string(res[k].st.decode_tokens) + " generated)");
    }
    // the cap
    check(res[1].max_decode_rows <= 4 && res[1].st.rows_sat_out > 0, "batch 4: no pass carried more than 4 decoding rows, and contexts did sit out");
    check(res[1].st.service_gap_max_steps <= (uint64_t) ((agents + 3) / 4 + 1),
          "batch 4, no bound: no runnable context was left out of more than ceil(agents / 4) + 1 = " + std::to_string((agents + 3) / 4 + 1) + " passes in a row (" +
              std::to_string(res[1].st.service_gap_max_steps) + ")");
    check(res[2].max_decode_rows <= 16, "batch 16: no pass carried more than 16 decoding rows");
    check(res[3].max_decode_rows <= 1 && res[3].st.service_gap_max_steps <= (uint64_t) agents + 1, "batch 1: one decoding row per pass, everybody within agents + 1 passes");
    // the bound: a cap of 2 alone lets a context wait agents / 2 passes
    {
        const Outcome & o = res[4];
        const double bound = 0.03 + 2 * o.max_pass_s + 0.010;
        check(o.st.rows_forced > 0, "batch 2 with a 30 ms bound: the bound was used (" + std::to_string(o.st.rows_forced) + " forced rows)");
        check(o.st.service_gap_max_s <= bound, "batch 2 with a 30 ms bound: longest time without a pass " + std::to_string(o.st.service_gap_max_s * 1e3) + " ms <= 30 ms + two passes + 10 ms = " +
                                                   std::to_string(bound * 1e3) + " ms");
        check(res[3].st.service_gap_max_s > 0.03, "without the bound the cap alone makes contexts wait longer than that (batch 1: " + std::to_string(res[3].st.service_gap_max_s * 1e3) + " ms)");
    }
    // the budget: 8 ms at 1 + 0.5 ms per row is 14 rows before the scale follows the machine; the pass is never empty
    check(res[5].st.rows_sat_out > 0 && res[5].max_rows < base.max_rows, "budget: passes were smaller than the default's (" + std::to_string(res[5].max_rows) + " < " + std::to_string(base.max_rows) + " rows)");
    check(res[6].st.rows_sat_out > 0, "budget + aging: contexts sat out and all ended");
    {
        const Outcome & o = res[7];
        const double bound = 0.05 + 2 * o.max_pass_s + 0.010;
        check(o.st.service_gap_max_s <= bound, "budget + aging + batch 8 with a 50 ms bound: longest time without a pass " + std::to_string(o.st.service_gap_max_s * 1e3) + " ms <= " + std::to_string(bound * 1e3) + " ms");
    }
    check(res[9].st.width == 6 && res[9].max_decode_rows <= 6 && res[9].st.rows_sat_out == 0, "max active 6: admission width 6, never more than 6 decoding rows, no row selection");
    check(res[10].max_decode_rows <= 4 + 12 && res[10].st.width == 12, "max active 12 + batch 4 + budget: width 12 in force");
    check(res[8].passes > 0, "a budget below the cost of one row: every pass still carries its first context (all turns ended above)");
    std::printf("%s\n", failed ? "FAILED" : "ALL PASS");
    return failed ? 1 : 0;
}
