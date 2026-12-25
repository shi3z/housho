// Agent tiers (RUNNING / READY / BLOCKED / DORMANT / FINISHED) and HOUSHO_AGENT_TIERS on the scripted engine with its
// memory model (engine_mock.h): a "GPU" that holds a fraction of the contexts and a host tier. CPU only.
//
//   agent_tier_test <model.gguf> [agents=48] [turns=12]
//
// Load: every agent runs <turns> turns (prompt 60..120 tokens, reply <= 30) with a tool wait between them: one of
// three agents waits 2..10 ms, the others 200..500 ms (time is scaled about 1:100: the dormant threshold is 100 ms,
// "soon" 20 ms, minimum residency 30 ms, the waiting bound 500 ms). The GPU holds 40 % of the final contexts: the
// agents that run or are about to run fit, all of them do not. The same load runs with the engine's least-recently-used eviction alone (A) and with HOUSHO_AGENT_TIERS=1
// (B). Checked:
//   1. every job ends without an error; every reply of B equals A (a context's content never depends on where its
//      pages were)
//   2. the state counts add up to the live contexts at every sample; all agents end as FINISHED; every context was
//      seen RUNNING; the slow agents were seen DORMANT
//   3. bounded wait: no job was held back for memory longer than the bound + a margin
//   4. no thrashing: B does not bring back more contexts shortly after sending them away than A does, and the tiers'
//      own choice of victims respected the protections unless the bound forced it
#include "housho/engine.h"
#include "housho/engine_mock.h"
#include "housho/scheduler.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

using namespace housho;
using Clock = std::chrono::steady_clock;
static uint64_t mix64(uint64_t x) { x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ull; x ^= x >> 33; return x; }

struct Out {
    std::vector<std::vector<Token>> toks;
    int errors = 0, bad_sum = 0, samples = 0, other_errors = 0;
    std::vector<int> first_error;            // per agent: its first turn that ended as an error (-1: none)
    Stats st;
    mock::TierCounters tc;
    double wall = 0, ttft_max = 0;
    int max_dormant = 0, max_running = 0, max_ready = 0;
};

static Out run(const char * model, int agents, int turns, bool tiers, int64_t cap, bool host = true) {
    setenv("HOUSHO_MOCK_STEP_MS", "1", 1);
    setenv("HOUSHO_MOCK_KV_POSITIONS", std::to_string(cap).c_str(), 1);
    setenv("HOUSHO_MOCK_KV_HOST", host ? "1" : "0", 1);
    setenv("HOUSHO_MOCK_RESTORE_MS", "3", 1);
    setenv("HOUSHO_MOCK_SOON_MS", "20", 1);
    setenv("HOUSHO_AGENT_TIERS", tiers ? "1" : "0", 1);
    setenv("HOUSHO_TIER_DORMANT_S", "0.1", 1);
    setenv("HOUSHO_TIER_SOON_S", "0.02", 1);
    setenv("HOUSHO_TIER_MIN_RESIDENT_S", "0.03", 1);
    setenv("HOUSHO_TIER_MAX_WAIT_S", "0.5", 1);
    EngineConfig ec;
    ec.model_path = model;
    ec.kv_unified = false;
    ec.n_seq_max = agents + 4;
    ec.n_ctx = ec.n_seq_max * 8192;
    ec.n_batch = 256;
    Engine eng(ec);
    static const char * const words[] = {"alpha", " beta", " gamma", " delta", " run", " the", " tests", " again", " heap", " page", " row", " pass", ".\n", " 17", " ok"};
    mock::set_script([](const std::string & prompt) {
        uint64_t h = 1469598103934665603ull;
        for (unsigned char ch : prompt) h = (h ^ ch) * 1099511628211ull;
        mock::Reply r;
        const int n = 5 + (int) (h % 20);
        for (int i = 0; i < n; ++i) r.text += words[mix64(h + (uint64_t) i) % (sizeof words / sizeof *words)];
        r.end = "";
        return r;
    });
    mock::reset_tier_counters();
    const std::vector<Token> corpus = eng.tokenize(
        "The runtime keeps one model on the device and gives every agent a context of its own. $ ls -la /app && wc -l src/*.c\n"
        "static int heap_push(struct heap * h, int key) { if (h->n == h->cap) return -1; h->v[h->n++] = key; return 0; }\n");
    Out o;
    o.toks.resize((size_t) agents * turns);
    o.first_error.assign((size_t) agents, -1);
    std::atomic<int> other_errors{0};
    SchedConfig sc;
    sc.prefill_chunk = 256;
    sc.max_snapshots = 0;
    const auto t0 = Clock::now();
    {
        Scheduler sched(eng, sc);
        std::atomic<int> errors{0}, live{0};
        std::atomic<bool> done{false};
        std::vector<double> ttft((size_t) agents, 0);
        std::vector<std::thread> th;
        for (int a = 0; a < agents; ++a) {
            th.emplace_back([&, a] {
                const CtxId ctx = sched.create();
                live++;
                for (int k = 0; k < turns; ++k) {
                    const uint64_t h = mix64((uint64_t) a * 1000003ull + (uint64_t) k);
                    const int n = 60 + (int) (h % 61);
                    std::vector<Token> p;
                    for (int i = 0; i < n; ++i) p.push_back(corpus[(size_t) ((h >> 8) + (uint64_t) i) % corpus.size()]);
                    GenParams gp;
                    gp.max_tokens = 30;
                    gp.temperature = 0;
                    const GenResult r = sched.generate(ctx, std::move(p), gp).get();
                    if (r.reason == StopReason::Error) {
                        errors++;
                        if (r.error != "KV cache is full") other_errors++;
                        if (o.first_error[(size_t) a] < 0) o.first_error[(size_t) a] = k;
                        break;                                  // the agent gives up: its context is released
                    }
                    o.toks[(size_t) a * turns + k] = r.tokens;
                    ttft[(size_t) a] = std::max(ttft[(size_t) a], r.ttft);
                    const int wait_ms = a % 3 != 0 ? 200 + (int) (h % 301) : 2 + (int) (h % 9);   // the tool
                    std::this_thread::sleep_for(std::chrono::milliseconds(wait_ms));
                }
                live--;
                sched.release(ctx);
            });
        }
        std::thread sampler([&] {
            while (!done) {
                const Stats s = sched.stats();
                const int sum = s.tier_now[0] + s.tier_now[1] + s.tier_now[2] + s.tier_now[3];
                o.samples++;
                if (sum != s.live_contexts) o.bad_sum++;
                o.max_running = std::max(o.max_running, s.tier_now[0]), o.max_ready = std::max(o.max_ready, s.tier_now[1]), o.max_dormant = std::max(o.max_dormant, s.tier_now[3]);
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        });
        for (auto & t : th) t.join();
        done = true;
        sampler.join();
        o.st = sched.stats();
        o.errors = errors;
        o.other_errors = other_errors;
        for (double x : ttft) o.ttft_max = std::max(o.ttft_max, x);
    }
    o.wall = std::chrono::duration<double>(Clock::now() - t0).count();
    o.tc = mock::tier_counters();
    return o;
}

static int g_fail = 0;
static void check(bool ok, const char * what) {
    std::printf("  %-4s %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) g_fail++;
}

static void show(const char * name, const Out & o) {
    const Stats & s = o.st;
    std::printf("%s: wall %.2f s, errors %d, TTFT max %.3f s, held back for memory at most %.3f s (mem_defers %llu, mem_waits %llu)\n", name, o.wall, o.errors, o.ttft_max, s.tier_mem_wait_max_s,
                (unsigned long long) s.mem_defers, (unsigned long long) s.mem_waits);
    std::printf("  engine: evictions asked %ld, pushed out by a pass %ld, brought back %ld (by the pass that needed them %ld, within 20 ms of leaving %ld), positions moved %ld, passes refused %ld\n",
                o.tc.evictions, o.tc.auto_evictions, o.tc.restores, o.tc.step_restores, o.tc.restores_soon, o.tc.positions_moved, o.tc.kv_full);
    std::printf("  tiers: evicted dormant %llu, blocked %llu (forced %llu), kept: back soon %llu, fresh %llu; asked for again %llu; states seen at most: running %d, ready %d, dormant %d; finished %llu\n",
                (unsigned long long) s.tier_evictions_dormant, (unsigned long long) s.tier_evictions_blocked, (unsigned long long) s.tier_evictions_forced, (unsigned long long) s.tier_kept_soon,
                (unsigned long long) s.tier_kept_fresh, (unsigned long long) s.tier_restores, o.max_running, o.max_ready, o.max_dormant, (unsigned long long) s.tier_finished);
    static const char * const tn[] = {"running", "ready", "blocked", "dormant", "finished"};
    std::printf("  transitions:");
    for (int a = 0; a < 5; ++a) for (int b = 0; b < 5; ++b) if (s.tier_transitions[a][b]) std::printf(" %s>%s %llu", tn[a], tn[b], (unsigned long long) s.tier_transitions[a][b]);
    std::printf("\n");
}

int main(int argc, char ** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <model.gguf> [agents] [turns]\n", argv[0]); return 2; }
    const int agents = argc > 2 ? atoi(argv[2]) : 48, turns = argc > 3 ? atoi(argv[3]) : 12;
    const int64_t cap = (int64_t) agents * turns * 110 * 40 / 100;   // 40 % of what the contexts hold at the end
    std::printf("agent_tier_test: %d agents x %d turns, GPU of %lld positions (the contexts end at about %d each), host tier\n", agents, turns, (long long) cap, turns * 110);
    const Out a = run(argv[1], agents, turns, false, cap);
    show("A (least recently used only)", a);
    const Out b = run(argv[1], agents, turns, true, cap);
    show("B (HOUSHO_AGENT_TIERS=1)", b);
    check(a.errors == 0 && b.errors == 0, "every job ends without an error");
    bool same = true;
    for (size_t i = 0; i < a.toks.size(); ++i) same = same && a.toks[i] == b.toks[i] && !a.toks[i].empty();
    check(same, "every reply of B equals A");
    check(a.bad_sum == 0 && b.bad_sum == 0 && b.samples > 10, "the state counts add up to the live contexts at every sample");
    check(a.st.tier_finished == (uint64_t) agents && b.st.tier_finished == (uint64_t) agents, "every agent ended as FINISHED");
    check(b.max_running > 0 && b.max_dormant > 0, "RUNNING and DORMANT states were seen");
    uint64_t into_fin = 0;
    for (int i = 0; i < 4; ++i) into_fin += b.st.tier_transitions[i][4];
    check(into_fin == (uint64_t) agents, "one transition into FINISHED per agent");
    check(b.st.tier_evictions_dormant + b.st.tier_evictions_blocked > 0, "B: the tiers chose contexts to send away");
    check(b.st.tier_mem_wait_max_s <= 0.5 + 0.3, "B: no job was held back for memory longer than the bound (0.5 s) + 0.3 s");
    check(b.tc.restores_soon <= a.tc.restores_soon + 2, "B: not more contexts brought back within 20 ms of leaving than A (no thrashing)");
    check(b.st.tier_evictions_forced == 0 || b.st.tier_mem_wait_max_s >= 0.5, "B: a protected context left only when the bound forced it");
    check(b.tc.kv_full == 0 || b.errors == 0, "B: a refused pass never became an error");
    // Pressure: the GPU holds 15 % - less than the agents that want to run at once, so jobs are held back for memory.
    const int64_t cap2 = (int64_t) agents * turns * 110 * 15 / 100;
    std::printf("pressure: GPU of %lld positions\n", (long long) cap2);
    const Out c = run(argv[1], agents, turns, false, cap2);
    show("C (least recently used only)", c);
    const Out d = run(argv[1], agents, turns, true, cap2);
    show("D (HOUSHO_AGENT_TIERS=1)", d);
    check(c.errors == 0 && d.errors == 0, "pressure: every job ends without an error");
    same = true;
    for (size_t i = 0; i < a.toks.size(); ++i) same = same && c.toks[i] == a.toks[i] && d.toks[i] == a.toks[i];
    check(same, "pressure: every reply equals A");
    check(d.st.tier_mem_wait_max_s <= 0.5 + 0.3, "pressure: no job was held back for memory longer than the bound (0.5 s) + 0.3 s");
    check(d.tc.restores_soon <= c.tc.restores_soon + c.tc.restores_soon / 10 + 2, "pressure: not more contexts brought back within 20 ms of leaving than with least recently used (+10 %)");
    check(d.st.tier_finished == (uint64_t) agents && d.bad_sum == 0, "pressure: states add up, every agent FINISHED");
    // No host tier, the GPU at 40 %: contexts between turns hold their pages and nothing can leave. Defined behaviour:
    // a job waits while others may still free memory, and ends with the explicit error "KV cache is full" when
    // nothing can; no reply is ever wrong and nothing hangs.
    const Out e = run(argv[1], agents, turns, false, cap, false);
    show("E (no host tier, GPU at 40 %)", e);
    int ended_by_error = 0;
    same = true;
    for (int g = 0; g < agents; ++g) {
        const int stop = e.first_error[(size_t) g] < 0 ? turns : e.first_error[(size_t) g];
        ended_by_error += e.first_error[(size_t) g] >= 0;
        for (int k = 0; k < stop; ++k) same = same && e.toks[(size_t) g * turns + k] == a.toks[(size_t) g * turns + k];
    }
    std::printf("  agents that ended with \"KV cache is full\": %d of %d; other errors %d\n", ended_by_error, agents, e.other_errors);
    check(same, "no host tier: every reply before an agent's error equals A (nothing was corrupted)");
    check(e.other_errors == 0, "no host tier: the only error is the explicit \"KV cache is full\"");
    check(e.st.tier_finished == (uint64_t) agents, "no host tier: every agent ended (nothing hangs)");
    std::printf(g_fail ? "AGENT_TIER_TEST FAILED (%d)\n" : "AGENT_TIER_TEST ALL PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
