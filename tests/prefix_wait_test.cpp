// Single-flight evaluation of a shared prompt prefix (HOUSHO_PREFIX_WAIT, see Scheduler::step()).
//
//   prefix_wait_test <model.gguf> [--n 64] [--prefix 1024] [--suffix 48] [--gen 12] [--chunk 64] [--seqs N]
//                    [--ctx-per-seq N] [--sweep 8,32,128] [--sweep-base-max 256] [--only-sweep]
//
// Built twice: prefix_wait_test_mock on the scripted engine (CPU; a reply is a function of the text a sequence has
// evaluated, so equal replies mean equal context contents) and prefix_wait_test on the native engine (GPU; greedy
// decoding, so equal replies mean the fork from the snapshot continues exactly like a context that evaluated the
// prefix itself).
//
// Every case compares the generated tokens of every context with the same load run with the switch off, and has a
// deadline (a waiter that hangs fails the case). Cases:
//   share      n contexts submitted together: the prefix is evaluated once, n-1 start from its snapshot; reference
//              counts (cells) while they live; after release and eviction of the snapshot nothing is left
//   cancel     the creator is cancelled inside the prefix: a waiter takes over, the others start from ITS snapshot
//   release    the creator's context is released inside the prefix
//   pause      the creator is paused inside the prefix: a waiter takes over; the creator, resumed, ends normally
//   timeout    HOUSHO_PREFIX_WAIT_MAX_S shorter than the prefix takes: the waiters go on alone
//   nopark     no snapshot can be parked (max_snapshots 0): the waiters go on together, not one after another
//   tokens     same length, one token different: two creators, no sharing across the two groups
//   offset     the same tokens after a first turn (not at position 0): not shared, nobody waits
//   nested     one group snapshots the prefix, another only its first half: both keys evaluated, replies equal
//   sweep      (--sweep) per n: prompt tokens evaluated, waits, time to first token, memory
#include "housho/agent.h"
#include "housho/engine.h"
#include "housho/memory.h"
#include "housho/scheduler.h"
#ifdef HOUSHO_PWT_MOCK
#include "housho/engine_mock.h"
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <unistd.h>
#include <future>
#include <string>
#include <thread>
#include <set>
#include <vector>

using namespace housho;
using Clock = std::chrono::steady_clock;

static double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
static uint64_t mix64(uint64_t x) { x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ull; x ^= x >> 33; return x; }

struct Load {
    std::vector<std::vector<Token>> prompt;     // per context
    std::vector<int> cache_prefix;
    std::vector<std::vector<Token>> first;      // per context: a first turn evaluated before (the offset case); may be empty
};

struct Opt {
    bool wait = false;
    const char * max_s = nullptr;
    int max_snapshots = 4;
    int chunk = 64;
    int gen = 12;
    enum Act { None, Cancel, Release, Pause, Stall, CancelWaiters, CancelAll } act = None;
    int act_after = 1;                           // ... once context 0 has evaluated this many tokens
    int stall_passes = 100000;                   // Stall: Scheduler::test_stall(context 0, this many passes)   // applied to context 0 once it has evaluated part of the prefix
    bool keep = false;                           // measure the reference counts before the contexts are released
    double deadline_s = 120;
};

struct Out {
    std::vector<std::vector<Token>> toks;
    std::vector<StopReason> why;
    std::vector<int> cached;
    std::vector<double> ttft;
    Stats st, st_live, st_end;
    std::string mem_live, mem_end;
    int64_t kv_free_start = 0, kv_free_live = 0, kv_free_end = 0;
    double wall = 0;
    bool hung = false;
    int dropped = 0;
};

static Out run(Engine & eng, const Load & L, const Opt & o) {
    setenv("HOUSHO_PREFIX_WAIT", o.wait ? "1" : "0", 1);
    if (o.max_s) setenv("HOUSHO_PREFIX_WAIT_MAX_S", o.max_s, 1); else unsetenv("HOUSHO_PREFIX_WAIT_MAX_S");
    const int n = (int) L.prompt.size();
    Out r;
    r.toks.resize((size_t) n), r.why.assign((size_t) n, StopReason::None), r.cached.assign((size_t) n, 0), r.ttft.assign((size_t) n, 0);
    SchedConfig sc;
    sc.prefill_chunk = o.chunk;
    sc.max_snapshots = o.max_snapshots;
    Scheduler sched(eng, sc);
    r.kv_free_start = eng.kv_free_positions();
    std::vector<CtxId> ctx((size_t) n);
    for (int a = 0; a < n; ++a) ctx[(size_t) a] = sched.create();
    GenParams gp;
    gp.max_tokens = o.gen;
    gp.temperature = 0;
    for (int a = 0; a < n; ++a) {                               // first turns (the offset case), one after another
        if (L.first.empty() || L.first[(size_t) a].empty()) continue;
        sched.generate(ctx[(size_t) a], L.first[(size_t) a], gp).get();
    }
    const auto t0 = Clock::now();
    std::vector<std::shared_future<GenResult>> fut((size_t) n);
    for (int a = 0; a < n; ++a) {
        GenParams g = gp;
        g.cache_prefix = L.cache_prefix[(size_t) a];
        fut[(size_t) a] = sched.generate(ctx[(size_t) a], L.prompt[(size_t) a], g);
    }
    if (o.act != Opt::None) {
        // context 0 was submitted first, so it is the creator; act when it is inside the prefix
        while (since(t0) < o.deadline_s) {
            const CtxInfo i = sched.info(ctx[0]);
            if (i.evaluated >= o.act_after || !i.has_job) break;
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        if (o.act == Opt::Cancel) sched.cancel(ctx[0]);
        if (o.act == Opt::Release) sched.release(ctx[0]);
        if (o.act == Opt::Pause) sched.pause(ctx[0]);
        if (o.act == Opt::Stall) sched.test_stall(ctx[0], o.stall_passes);
        if (o.act == Opt::CancelWaiters || o.act == Opt::CancelAll) for (int a = o.act == Opt::CancelAll ? 0 : 1; a < n; ++a) sched.cancel(ctx[(size_t) a]);
    }
    auto collect = [&](int a) {
        if (fut[(size_t) a].wait_for(std::chrono::duration<double>(std::max(0.0, o.deadline_s - since(t0)))) != std::future_status::ready) { r.hung = true; return; }
        const GenResult g = fut[(size_t) a].get();
        r.toks[(size_t) a] = g.tokens, r.why[(size_t) a] = g.reason, r.cached[(size_t) a] = g.n_prompt_cached, r.ttft[(size_t) a] = g.ttft;
    };
    for (int a = o.act == Opt::Pause ? 1 : 0; a < n; ++a) collect(a);
    if (o.act == Opt::Pause) { sched.resume(ctx[0]); collect(0); }
    r.wall = since(t0);
    if (r.hung) {
        // past the deadline: stop everything and give the memory back, so that the next run starts clean
        for (int a = 0; a < n; ++a) sched.cancel(ctx[(size_t) a]);
        for (int a = 0; a < n; ++a) fut[(size_t) a].wait();
        for (int a = 0; a < n; ++a) sched.release(ctx[(size_t) a]);
        sched.drop_snapshots();
        return r;
    }
    r.st_live = sched.stats();
    r.kv_free_live = eng.kv_free_positions();
    r.mem_live = eng.memory_report();
    for (int a = 0; a < n; ++a) if (!(o.act == Opt::Release && a == 0)) sched.release(ctx[(size_t) a]);
    r.st = sched.stats();                                       // (a call: the releases above have been carried out)
    r.dropped = sched.drop_snapshots();
    // a sequence that was the source of a copy is removed after the next pass: one small job makes that pass
    {
        const CtxId c = sched.create();
        GenParams g = gp;
        g.max_tokens = 1;
        sched.generate(c, std::vector<Token>(L.prompt[0].begin(), L.prompt[0].begin() + 2), g).get();
        sched.release(c);
        const CtxId d = sched.create();
        sched.generate(d, std::vector<Token>(L.prompt[0].begin(), L.prompt[0].begin() + 2), g).get();
        sched.release(d);
    }
    r.st_end = sched.stats();
    r.kv_free_end = eng.kv_free_positions();
    r.mem_end = eng.memory_report();
    return r;
}

static int g_fail = 0;
static void check(bool ok, const char * what) {
    std::printf("    %-4s %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) g_fail++;
}

static bool same(const Out & a, const Out & b, int skip = -1) {
    for (size_t i = 0; i < a.toks.size(); ++i) {
        if ((int) i == skip) continue;
        if (a.toks[i] != b.toks[i] || a.toks[i].empty()) return false;
    }
    return true;
}

static double pct(std::vector<double> v, double p) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, (size_t) (p * (double) (v.size() - 1) + 0.5))];
}

static std::string json_num(const std::string & j, const char * pool, const char * key) {
    size_t at = 0;
    if (pool) { at = j.find(std::string("\"") + pool + "\""); if (at == std::string::npos) return "-"; }
    const std::string k = std::string("\"") + key + "\":";
    at = j.find(k, at);
    if (at == std::string::npos) return "-";
    at += k.size();
    size_t e = at;
    while (e < j.size() && (std::isdigit((unsigned char) j[e]) || j[e] == '.' || j[e] == '-')) ++e;
    return j.substr(at, e - at);
}

int main(int argc, char ** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <model.gguf> [--n N] [--prefix N] [--suffix N] [--gen N] [--chunk N] [--seqs N] [--ctx-per-seq N] [--sweep a,b,c] [--sweep-base-max N] [--only-sweep]\n", argv[0]); return 2; }
    int n = 64, n_prefix = 1024, n_suffix = 48, gen = 12, chunk = 64, seqs = 0, ctx_per_seq = 8192, base_max = 256, base_n = 0;
    double deadline = 120;
    std::vector<int> sweep;
    bool only_sweep = false, harness_prefix = false;
    int pressure = 0, pressure_first = 0;
    bool sweep_off_only = false;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&] { return i + 1 < argc ? argv[++i] : "0"; };
        if (a == "--n") n = atoi(val());
        else if (a == "--prefix") n_prefix = atoi(val());
        else if (a == "--suffix") n_suffix = atoi(val());
        else if (a == "--gen") gen = atoi(val());
        else if (a == "--chunk") chunk = atoi(val());
        else if (a == "--seqs") seqs = atoi(val());
        else if (a == "--ctx-per-seq") ctx_per_seq = atoi(val());
        else if (a == "--sweep-base-max") base_max = atoi(val());
        else if (a == "--only-sweep") only_sweep = true;
        else if (a == "--pressure") pressure = atoi(val());      // memory pressure case: this many other contexts hold a first turn each (--pressure-first tokens)
        else if (a == "--pressure-first") pressure_first = atoi(val());
        else if (a == "--sweep-off-only") sweep_off_only = true; // sweep: only the switch-off run of each size (one arm per process, for timing in either order)
        else if (a == "--base-n") base_n = atoi(val());          // sweep: above --sweep-base-max the switch-off run takes the first N contexts only
        else if (a == "--deadline") deadline = atof(val());      // seconds a run may take before it counts as hung
        else if (a == "--harness-prefix") harness_prefix = true; // the common prefix is the agent runtime's own system prompt (tools of a remote workspace)
        else if (a == "--sweep") { for (char * t = std::strtok(argv[++i], ","); t; t = std::strtok(nullptr, ",")) sweep.push_back(atoi(t)); }
    }
    int n_max = n + pressure;
    for (int s : sweep) n_max = std::max(n_max, s);
#ifdef HOUSHO_PWT_MOCK
    setenv("HOUSHO_MOCK_STEP_MS", "1", 1);
#endif
    EngineConfig ec;
    ec.kv_unified = false, ec.quiet = true, ec.model_path = argv[1];
    ec.n_seq_max = seqs > 0 ? seqs : n_max + 8;
    ec.n_ctx = ec.n_seq_max * ctx_per_seq;
#ifdef HOUSHO_PWT_MOCK
    ec.n_batch = chunk;                                         // a pass of the scripted engine carries this many rows, so the prefix takes passes
#endif
    Engine eng(ec);
#ifdef HOUSHO_PWT_MOCK
    static const char * const words[] = {"alpha", " beta", " gamma", " delta", " run", " the", " tests", " again", " heap", " page", " row", " pass", ".\n", " 17", " ok"};
    mock::set_script([](const std::string & prompt) {
        uint64_t h = 1469598103934665603ull;
        for (unsigned char ch : prompt) h = (h ^ ch) * 1099511628211ull;
        mock::Reply r;
        for (int i = 0; i < 40; ++i) r.text += words[mix64(h + (uint64_t) i) % (sizeof words / sizeof *words)];
        r.end = "";
        return r;
    });
#endif
    const std::vector<Token> corpus = eng.tokenize(
        "The runtime keeps one model on the device and gives every agent a context of its own. $ ls -la /app && wc -l src/*.c\n"
        "static int heap_push(struct heap * h, int key) { if (h->n == h->cap) return -1; h->v[h->n++] = key; return 0; }\n"
        "The test fails on the third case: expected 17, got 23. Fix the bound, rebuild, run the tests again.\n", true);
    // corpus[0] is the begin-of-text token where the vocabulary has one; text positions cycle through the rest
    const int c0 = corpus.size() > 8 ? 1 : 0;
    auto text = [&](uint64_t seed, int count, std::vector<Token> & out) {
        for (int i = 0; i < count; ++i) out.push_back(corpus[(size_t) c0 + (size_t) ((seed + (uint64_t) i * 7 + (uint64_t) (i / 13)) % (corpus.size() - (size_t) c0))]);
    };
    auto prefix = [&](uint64_t seed, int count) {
        std::vector<Token> p;
        if (c0) p.push_back(corpus[0]);
        text(seed, count - (int) p.size(), p);
        return p;
    };
    auto make = [&](int count, const std::vector<Token> & pfx, int cache, uint64_t salt) {
        Load L;
        for (int a = 0; a < count; ++a) {
            std::vector<Token> p = pfx;
            text(mix64(salt * 7919 + (uint64_t) a) % 100000, n_suffix + a % 5, p);
            L.prompt.push_back(std::move(p));
            L.cache_prefix.push_back(cache);
        }
        return L;
    };
    auto append = [](Load & a, const Load & b) {
        a.prompt.insert(a.prompt.end(), b.prompt.begin(), b.prompt.end());
        a.cache_prefix.insert(a.cache_prefix.end(), b.cache_prefix.begin(), b.cache_prefix.end());
    };
    std::vector<Token> P = prefix(3, n_prefix);
    if (harness_prefix) {
        // what every agent of a real run starts with: system turn, tool declarations, the runtime's instructions
        const std::string dir = (std::filesystem::temp_directory_path() / ("pwt_" + std::to_string((long) getpid()))).string();
        std::filesystem::create_directories(dir + "/memory");
        {
            Scheduler sched(eng, SchedConfig{});
            MemoryStore mem(dir + "/memory");
            RuntimeConfig rc;
            rc.workspace = dir;
            rc.remote_exec = [](const std::string &, int) { return std::make_pair(0, std::string()); };
            Runtime rt(sched, mem, rc);
            AgentConfig ac;
            ac.reasoning = "xhigh";
            {   // for the record: the same prompt as a single-agent server session renders it (agents = 1: no worker tools)
                AgentConfig one = ac;
                one.can_spawn = false;
                std::printf("  harness prefix with can_spawn = false (a session with agents = 1): %zu tokens\n", eng.tokenize(rt.system_prompt(one), true).size());
            }
            P = eng.tokenize(rt.system_prompt(ac), true);
        }
        std::filesystem::remove_all(dir);
        n_prefix = (int) P.size();
        std::printf("  harness prefix: the runtime's system prompt, %d tokens\n", n_prefix);
    }
    std::printf("prefix_wait_test: %s, %d contexts, prefix %d tokens, suffix %d..%d, %d generated, %d prompt rows per pass\n",
                eng.architecture().c_str(), n, n_prefix, n_suffix, n_suffix + 4, gen, chunk);
    const char * timeout_s =
#ifdef HOUSHO_PWT_MOCK
        "0.004";
#else
        "0.15";
#endif
    Opt off, on;
    off.chunk = on.chunk = chunk, off.gen = on.gen = gen;
    off.deadline_s = on.deadline_s = deadline;
    on.wait = true;

    if (!only_sweep) {
        const Load L = make(n, P, n_prefix, 1);
        uint64_t sum_prompt = 0;
        for (const auto & p : L.prompt) sum_prompt += p.size();
        const Out ref = run(eng, L, off);
        std::printf("  reference (switch off): prompt tokens evaluated %llu of %llu submitted, wall %.3f s\n", (unsigned long long) ref.st.prefill_tokens, (unsigned long long) sum_prompt, ref.wall);
        check(!ref.hung, "reference ends");

        std::printf("  share\n");
        {
            const Out r = run(eng, L, on);
            const Stats & s = r.st;
            std::printf("    evaluated %llu (once: %llu), waits %llu, from the snapshot %llu, takeovers %llu, wait mean %.4f s max %.4f s, wall %.3f s\n",
                        (unsigned long long) s.prefill_tokens, (unsigned long long) (sum_prompt - (uint64_t) (n - 1) * n_prefix), (unsigned long long) s.prefix_waits,
                        (unsigned long long) s.prefix_wait_hits, (unsigned long long) s.prefix_wait_takeovers, s.prefix_wait_ended ? s.prefix_wait_s / (double) s.prefix_wait_ended : 0.0, s.prefix_wait_max_s, r.wall);
            check(!r.hung, "every context ends");
            check(same(r, ref), "every reply equal to the reference");
            check(s.prefill_tokens == sum_prompt - (uint64_t) (n - 1) * n_prefix, "the prefix was evaluated exactly once");
            check(s.snapshot_hits == (uint64_t) n - 1 && s.prefix_waits >= 1 && s.prefix_wait_hits == s.prefix_waits, "n-1 started from the snapshot; every one that waited is among them");
            bool all_cached = true;
            for (int a = 1; a < n; ++a) all_cached = all_cached && r.cached[(size_t) a] == n_prefix;
            check(all_cached, "n_prompt_cached = prefix for each of them");
            // reference counts: n contexts and the snapshot hold the prefix, one copy exists
            std::printf("    live: cells unique %lld, logical %lld; after release and eviction: unique %lld, logical %lld, snapshots dropped %d\n",
                        (long long) r.st_live.cells_unique, (long long) r.st_live.cells_logical, (long long) r.st_end.cells_unique, (long long) r.st_end.cells_logical, r.dropped);
            check(r.st_live.cells_logical - r.st_live.cells_unique == (int64_t) n * n_prefix, "the prefix is held n+1 times and stored once");
            check(r.st_end.cells_unique == 0 && r.st_end.cells_logical == 0 && r.st_end.parked_snapshots == 0, "nothing is held after the last sharer and the snapshot are gone");
            std::printf("    KV positions free: start %lld, live %lld, end %lld\n", (long long) r.kv_free_start, (long long) r.kv_free_live, (long long) r.kv_free_end);
            check(r.kv_free_end == r.kv_free_start, "the backend's pool is back to where it started");
            if (r.mem_live.size() > 4) std::printf("    backend, live: %s\n    backend, end:  %s\n", r.mem_live.c_str(), r.mem_end.c_str());
        }
        const struct { const char * name; Opt::Act act; } acts[] = {{"cancel", Opt::Cancel}, {"release", Opt::Release}, {"pause", Opt::Pause}};
        for (const auto & ac : acts) {
            std::printf("  %s (the creator, inside the prefix)\n", ac.name);
            Opt o = on;
            o.act = ac.act;
            const Out r = run(eng, L, o);
            const Stats & s = r.st;
            std::printf("    evaluated %llu, waits %llu, from the snapshot %llu, takeovers %llu, wait max %.4f s, creator: %s, %zu tokens\n", (unsigned long long) s.prefill_tokens,
                        (unsigned long long) s.prefix_waits, (unsigned long long) s.prefix_wait_hits, (unsigned long long) s.prefix_wait_takeovers, s.prefix_wait_max_s, to_string(r.why[0]), r.toks[0].size());
            check(!r.hung, "every context ends");
            check(same(r, ref, ac.act == Opt::Pause ? -1 : 0), ac.act == Opt::Pause ? "every reply equal to the reference (the creator's too, after resume)" : "every other reply equal to the reference");
            if (ac.act != Opt::Pause) check(r.why[0] == StopReason::Cancelled, "the creator ended as cancelled");
            check(s.prefix_wait_takeovers >= 1, "a waiter took over");
            check(s.snapshot_hits >= (uint64_t) n - 2, "the others started from the second creator's snapshot");
            check(s.prefill_tokens < sum_prompt - (uint64_t) (n - 3) * n_prefix, "the prefix was evaluated at most twice (once in part)");
            check(r.st_end.cells_unique == 0 && r.kv_free_end == r.kv_free_start, "nothing is held at the end");
        }
        std::printf("  timeout (HOUSHO_PREFIX_WAIT_MAX_S shorter than the prefix takes)\n");
        {
            Opt o = on;
            o.max_s = timeout_s;
            setenv("HOUSHO_PREFIX_WAIT_PROGRESS", "0", 1);        // the fixed bound (the progress-based one is the Muse default)
            const Out r = run(eng, L, o);
            unsetenv("HOUSHO_PREFIX_WAIT_PROGRESS");
            const Stats & s = r.st;
            std::printf("    evaluated %llu, waits %llu, timeouts %llu, from the snapshot %llu, wait max %.4f s\n", (unsigned long long) s.prefill_tokens, (unsigned long long) s.prefix_waits,
                        (unsigned long long) s.prefix_wait_timeouts, (unsigned long long) s.prefix_wait_hits, s.prefix_wait_max_s);
            check(!r.hung, "every context ends");
            check(same(r, ref), "every reply equal to the reference");
            check(s.prefix_wait_timeouts >= 1, "waiters went on alone");
            check(s.prefix_wait_timeouts + s.prefix_wait_hits + s.prefix_wait_takeovers == s.prefix_waits, "every wait ended as a timeout, a hit or a takeover");
            check(r.st_end.cells_unique == 0 && r.kv_free_end == r.kv_free_start, "nothing is held at the end");
        }
        std::printf("  timeout with HOUSHO_PREFIX_WAIT_PROGRESS=1 (the same short bound, but the creator keeps advancing)\n");
        {
            Opt o = on;
            o.max_s = timeout_s;
            setenv("HOUSHO_PREFIX_WAIT_PROGRESS", "1", 1);
            const Out r = run(eng, L, o);
            unsetenv("HOUSHO_PREFIX_WAIT_PROGRESS");
            const Stats & s = r.st;
            std::printf("    evaluated %llu, waits %llu, timeouts %llu, from the snapshot %llu, wait max %.4f s\n", (unsigned long long) s.prefill_tokens, (unsigned long long) s.prefix_waits,
                        (unsigned long long) s.prefix_wait_timeouts, (unsigned long long) s.prefix_wait_hits, s.prefix_wait_max_s);
            check(!r.hung, "every context ends");
            check(same(r, ref), "every reply equal to the reference");
            check(s.prefix_wait_timeouts == 0 && s.prefix_wait_hits == s.prefix_waits && s.prefix_waits >= 1, "nobody gave up: every waiter started from the snapshot");
            check(s.prefill_tokens == sum_prompt - (uint64_t) (n - 1) * n_prefix, "the prefix was evaluated exactly once");
            check(r.st_end.cells_unique == 0 && r.kv_free_end == r.kv_free_start, "nothing is held at the end");
        }
        // Regression of the progress-based bound (the 64K failure of 2026-12-25): with a bound far shorter than the
        // prefix takes, a creator that advances is waited for (above); a creator that is cancelled, released or stands
        // still (paused) must not hold the waiters: one of them takes over, nobody hangs, replies stay equal.
        for (const auto & ac : {std::make_pair("cancelled", Opt::Cancel), std::make_pair("released", Opt::Release), std::make_pair("stalled (paused)", Opt::Pause)}) {
            std::printf("  progress bound, creator %s (HOUSHO_PREFIX_WAIT_PROGRESS=1, the short bound)\n", ac.first);
            Opt o = on;
            o.max_s = timeout_s, o.act = ac.second;
            setenv("HOUSHO_PREFIX_WAIT_PROGRESS", "1", 1);
            const Out r = run(eng, L, o);
            unsetenv("HOUSHO_PREFIX_WAIT_PROGRESS");
            const Stats & s = r.st;
            std::printf("    evaluated %llu, waits %llu, hits %llu, takeovers %llu, timeouts %llu, wait max %.4f s\n", (unsigned long long) s.prefill_tokens, (unsigned long long) s.prefix_waits,
                        (unsigned long long) s.prefix_wait_hits, (unsigned long long) s.prefix_wait_takeovers, (unsigned long long) s.prefix_wait_timeouts, s.prefix_wait_max_s);
            check(!r.hung, "every context ends");
            check(same(r, ref, ac.second == Opt::Pause ? -1 : 0), "every reply that was produced equals the reference");
            check(s.prefix_wait_takeovers >= 1, "a waiter took over from the creator that left or stood still");
            check(s.prefix_wait_timeouts == 0, "nobody gave up behind the new creator (it advances; its progress counts from the takeover)");
            check(s.prefill_tokens <= sum_prompt - (uint64_t) (n - 3) * n_prefix, "the prefix was evaluated at most three times (the creator's part, the takeover, the resumed creator)");
            check(s.prefix_wait_timeouts + s.prefix_wait_hits + s.prefix_wait_takeovers + s.prefix_wait_unshared >= s.prefix_waits, "every wait ended");
            check(r.st_end.cells_unique == 0 && r.kv_free_end == r.kv_free_start, "nothing is held at the end");
        }
        // ---- OWNERSHIP, deterministic: virtual clock (1 scheduler pass = 1 s) and an injected stall -----------------
        // The bound is 5 passes; the prefix takes about n_prefix / chunk passes, so every waiter has waited far longer
        // than the bound when the creator is acted on (after half of the prefix).
        {
            setenv("HOUSHO_PREFIX_WAIT_VCLOCK", "1", 1);
            setenv("HOUSHO_PREFIX_WAIT_PROGRESS", "1", 1);
            const bool old = getenv("HOUSHO_PREFIX_WAIT_TEST_OLD") != nullptr;
            if (old) std::printf("  NOTE: HOUSHO_PREFIX_WAIT_TEST_OLD is set: the behaviour before the fix; the ownership checks below are EXPECTED TO FAIL\n");
            auto show = [&](const Out & r) {
                const Stats & s = r.st;
                std::printf("    evaluated %llu (prefix %d, once = %llu), waits %llu, hits %llu, takeovers %llu, handovers %llu, timeouts %llu, stale reports %llu\n", (unsigned long long) s.prefill_tokens, n_prefix,
                            (unsigned long long) (sum_prompt - (uint64_t) (n - 1) * n_prefix), (unsigned long long) s.prefix_waits, (unsigned long long) s.prefix_wait_hits, (unsigned long long) s.prefix_wait_takeovers,
                            (unsigned long long) s.prefix_wait_handovers, (unsigned long long) s.prefix_wait_timeouts, (unsigned long long) s.prefix_wait_stale_reports);
            };
            Opt base = on;
            base.max_s = "5", base.act_after = n_prefix / 2;
            std::printf("  ownership (virtual clock): creator advances, bound 5 passes\n");
            {
                const Out r = run(eng, L, base);
                show(r);
                check(!r.hung && same(r, ref), "every reply equal to the reference");
                check(r.st.prefix_wait_timeouts == 0 && r.st.prefix_wait_handovers == 0 && r.st.prefix_wait_takeovers == 0, "nobody gives up on a creator that advances, and the right does not move");
                check(r.st.prefill_tokens == sum_prompt - (uint64_t) (n - 1) * n_prefix, "the prefix was evaluated exactly once");
            }
            std::printf("  ownership (virtual clock): creator cancelled after the waiters have waited longer than the bound\n");
            {
                Opt o = base;
                o.act = Opt::Cancel;
                const Out r = run(eng, L, o);
                show(r);
                check(!r.hung && same(r, ref, 0), "every other reply equal to the reference");
                check(r.st.prefix_wait_takeovers == 1, "the creation right moved to exactly one waiter");
                check(r.st.prefix_wait_timeouts == 0, "no waiter gave up behind the new creator (its progress counts from the takeover)");
                check(r.st.prefill_tokens <= sum_prompt - (uint64_t) (n - 2) * n_prefix, "the prefix was evaluated at most twice (the cancelled part and the takeover)");
                check(r.st_end.cells_unique == 0 && r.kv_free_end == r.kv_free_start, "nothing is held at the end");
            }
            std::printf("  ownership (virtual clock): creator STANDS STILL (injected stall, stays admitted)\n");
            {
                Opt o = base;
                o.act = Opt::Stall;
                const Out r = run(eng, L, o);
                show(r);
                check(!r.hung && same(r, ref), "every reply equal to the reference (the stalled creator's too, once it goes on)");
                check(r.st.prefix_wait_handovers == 1, "the creation right was handed over exactly once");
                check(r.st.prefix_wait_timeouts == 0, "no waiter went on alone: all but the new creator kept waiting");
                check(r.st.prefix_wait_hits == (uint64_t) n - 2, "every other waiter started from the new creator's snapshot");
                check(r.st.prefill_tokens <= sum_prompt - (uint64_t) (n - 2) * n_prefix, "the prefix was evaluated at most twice (the stalled creator and the new one)");
                check(r.st_end.cells_unique == 0 && r.kv_free_end == r.kv_free_start, "nothing is held at the end");
            }
            std::printf("  ownership (virtual clock): every waiter cancelled; then creator and every waiter cancelled\n");
            {
                Opt o = base;
                o.act = Opt::CancelWaiters;
                const Out r = run(eng, L, o);
                show(r);
                int cancelled = 0;
                for (int a = 1; a < n; ++a) cancelled += r.why[(size_t) a] == StopReason::Cancelled;
                check(!r.hung && cancelled == n - 1 && r.toks[0] == ref.toks[0], "the waiters end as cancelled, the creator finishes its own job with the reference reply");
                check(r.st.prefill_tokens <= (uint64_t) L.prompt[0].size(), "nothing but the creator's own prompt was evaluated");
                o.act = Opt::CancelAll;
                const Out r2 = run(eng, L, o);
                show(r2);
                cancelled = 0;
                for (int a = 0; a < n; ++a) cancelled += r2.why[(size_t) a] == StopReason::Cancelled;
                check(!r2.hung && cancelled == n, "all cancelled");
                check(r2.st.prefill_tokens < (uint64_t) n_prefix, "the evaluation of the prefix stopped (fewer rows than the prefix has)");
                check(r2.st_end.cells_unique == 0 && r2.kv_free_end == r2.kv_free_start, "nothing is held at the end");
            }
            unsetenv("HOUSHO_PREFIX_WAIT_VCLOCK");
            unsetenv("HOUSHO_PREFIX_WAIT_PROGRESS");
        }
        std::printf("  nopark (no snapshot can be parked)\n");
        {
            Opt o = on, o_off = off;
            o.max_snapshots = o_off.max_snapshots = 0;
            const Out r0 = run(eng, L, o_off);
            const Out r = run(eng, L, o);
            const Stats & s = r.st;
            std::printf("    evaluated %llu, waits %llu, park failed %llu, went on unshared %llu, takeovers %llu, wall %.3f s (switch off %.3f s)\n", (unsigned long long) s.prefill_tokens,
                        (unsigned long long) s.prefix_waits, (unsigned long long) s.prefix_wait_park_failed, (unsigned long long) s.prefix_wait_unshared, (unsigned long long) s.prefix_wait_takeovers, r.wall, r0.wall);
            check(!r.hung, "every context ends");
            check(same(r, ref), "every reply equal to the reference");
            check(s.prefix_wait_park_failed >= 1 && r.wall < 2 * r0.wall + 0.5, "the prefix was not evaluated one context after another (wall as with the switch off)");
            check(s.prefix_wait_unshared + s.prefix_wait_takeovers >= (uint64_t) n - 2, "the waiters went on together");
            check(r.st_end.cells_unique == 0 && r.kv_free_end == r.kv_free_start, "nothing is held at the end");
        }
        std::printf("  tokens (same length, one token different)\n");
        {
            std::vector<Token> P2 = P;
            P2[(size_t) n_prefix / 2] = P2[(size_t) n_prefix / 2] == corpus[(size_t) c0 + 1] ? corpus[(size_t) c0 + 2] : corpus[(size_t) c0 + 1];
            const int h = std::max(2, n / 2);
            Load L2 = make(h, P, n_prefix, 2);
            append(L2, make(h, P2, n_prefix, 3));
            uint64_t sum2 = 0;
            for (const auto & p : L2.prompt) sum2 += p.size();
            const Out r0 = run(eng, L2, off);
            const Out r = run(eng, L2, on);
            std::printf("    evaluated %llu (each prefix once: %llu), from the snapshot %llu\n", (unsigned long long) r.st.prefill_tokens, (unsigned long long) (sum2 - (uint64_t) (2 * h - 2) * n_prefix), (unsigned long long) r.st.prefix_wait_hits);
            check(!r.hung && same(r, r0), "every reply equal to the same load with the switch off");
            check(r.st.prefill_tokens == sum2 - (uint64_t) (2 * h - 2) * n_prefix, "two creators: each prefix evaluated once, none shared across");
            bool ok = true;
            for (int a = 0; a < 2 * h; ++a) ok = ok && (r.cached[(size_t) a] == 0 || r.cached[(size_t) a] == n_prefix);
            check(ok && r.cached[0] == 0 && r.cached[(size_t) h] == 0, "the first context of each group evaluated its own prefix");
        }
        std::printf("  offset (the same tokens, not at position 0)\n");
        {
            const int h = std::min(n, 8);
            Load L3 = make(h, P, n_prefix, 4);
            for (int a = 0; a < h; ++a) { std::vector<Token> f; if (c0) f.push_back(corpus[0]); text(900 + (uint64_t) a, 24, f); L3.first.push_back(f); }
            const Out r0 = run(eng, L3, off);
            const Out r = run(eng, L3, on);
            std::printf("    evaluated %llu (switch off %llu), waits %llu\n", (unsigned long long) r.st.prefill_tokens, (unsigned long long) r0.st.prefill_tokens, (unsigned long long) r.st.prefix_waits);
            check(!r.hung && same(r, r0), "every reply equal to the same load with the switch off");
            check(r.st.prefix_waits == 0 && r.st.prefill_tokens == r0.st.prefill_tokens, "nobody waited, every context evaluated its tokens itself");
        }
        std::printf("  nested (one group snapshots the prefix, the other its first half)\n");
        {
            const int h = std::max(2, n / 2);
            Load L4 = make(h, P, n_prefix, 5);
            append(L4, make(h, P, n_prefix / 2, 6));
            uint64_t sum4 = 0;
            for (const auto & p : L4.prompt) sum4 += p.size();
            const Out r0 = run(eng, L4, off);
            const Out r = run(eng, L4, on);
            std::printf("    evaluated %llu of %llu submitted (switch off %llu), waits %llu, from a snapshot %llu, takeovers %llu\n", (unsigned long long) r.st.prefill_tokens, (unsigned long long) sum4,
                        (unsigned long long) r0.st.prefill_tokens, (unsigned long long) r.st.prefix_waits, (unsigned long long) r.st.snapshot_hits, (unsigned long long) r.st.prefix_wait_takeovers);
            check(!r.hung && same(r, r0), "every reply equal to the same load with the switch off");
            check(r.st.prefill_tokens <= r0.st.prefill_tokens, "not more evaluated than with the switch off");
            check(r.st_end.cells_unique == 0 && r.kv_free_end == r.kv_free_start, "nothing is held at the end");
        }
    }

    if (pressure > 0) {
        // Memory pressure (meant for a pool that cannot hold everything, with a host tier): `pressure` other contexts
        // have each evaluated a first turn and hold its K/V; then they get a short second prompt at the same moment
        // as n fresh contexts with the common prefix. The idle K/V of the others is what the engine sends to the
        // host while the creator evaluates the prefix and the waiters wait; it comes back for their second turns.
        std::printf("  pressure (%d other contexts holding %d tokens each; %d contexts with the common prefix)\n", pressure, pressure_first > 0 ? pressure_first : n_prefix, n);
        Load L;
        const int first_len = pressure_first > 0 ? pressure_first : n_prefix;
        for (int a = 0; a < pressure; ++a) {
            std::vector<Token> f = prefix(1000 + (uint64_t) a * 37, first_len), p;
            text(mix64(77 + (uint64_t) a) % 100000, n_suffix, p);
            L.first.push_back(std::move(f)), L.prompt.push_back(std::move(p)), L.cache_prefix.push_back(0);
        }
        const Load G = make(n, P, n_prefix, 5);
        for (int a = 0; a < n; ++a) L.first.push_back({}), L.prompt.push_back(G.prompt[(size_t) a]), L.cache_prefix.push_back(n_prefix);
#ifdef HOUSHO_PWT_MOCK
        mock::reset_tier_counters();
#endif
        const Out b = run(eng, L, off);
#ifdef HOUSHO_PWT_MOCK
        { const mock::TierCounters t = mock::tier_counters(); std::printf("    scripted engine, switch off: evictions %ld + %ld by passes, restores %ld, refused passes %ld\n", t.evictions, t.auto_evictions, t.restores, t.kv_full); }
        mock::reset_tier_counters();
#endif
        const Out r = run(eng, L, on);
#ifdef HOUSHO_PWT_MOCK
        { const mock::TierCounters t = mock::tier_counters(); std::printf("    scripted engine, switch on:  evictions %ld + %ld by passes, restores %ld, refused passes %ld\n", t.evictions, t.auto_evictions, t.restores, t.kv_full); }
#endif
        const Stats & s = r.st;
        std::printf("    switch off: evaluated %llu, wall %.2f s, mem_waits %llu, engine evictions %s, bytes to host %s, to gpu %s%s\n", (unsigned long long) b.st.prefill_tokens, b.wall,
                    (unsigned long long) b.st.mem_waits, json_num(b.mem_live, nullptr, "evictions").c_str(), json_num(b.mem_live, nullptr, "bytes_to_host").c_str(),
                    json_num(b.mem_live, nullptr, "bytes_to_gpu").c_str(), b.hung ? " HUNG" : "");
        std::printf("    switch on:  evaluated %llu, wall %.2f s, mem_waits %llu, engine evictions %s (counters run on from the first run), waits %llu hits %llu takeovers %llu timeouts %llu unshared %llu, wait max %.2f s\n",
                    (unsigned long long) s.prefill_tokens, r.wall, (unsigned long long) s.mem_waits, json_num(r.mem_live, nullptr, "evictions").c_str(), (unsigned long long) s.prefix_waits,
                    (unsigned long long) s.prefix_wait_hits, (unsigned long long) s.prefix_wait_takeovers, (unsigned long long) s.prefix_wait_timeouts, (unsigned long long) s.prefix_wait_unshared, s.prefix_wait_max_s);
        int errs = 0;
        for (StopReason w : r.why) errs += w == StopReason::Error;
        check(!b.hung && !r.hung, "pressure: every context ends in both runs");
        check(errs == 0, "pressure: no context ends with an error");
        check(!b.hung && !r.hung && same(r, b), "pressure: every reply equal to the switch-off run");
        check(s.prefix_waits > 0, "pressure: contexts waited for the prefix");
        check(s.prefix_wait_ended == s.prefix_waits, "pressure: every wait ended");
        check(r.st.prefill_tokens < b.st.prefill_tokens, "pressure: fewer prompt rows than with the switch off");
        check(r.st_end.cells_unique == 0 && r.kv_free_end == r.kv_free_start, "pressure: nothing is held at the end");
        std::fflush(stdout);
    }
    if (!sweep.empty()) std::printf("  sweep: prefix %d, suffix %d..%d, %d generated; base = switch off (run up to n = %d, above it arithmetic)\n", n_prefix, n_suffix, n_suffix + 4, gen, base_max);
    for (int m : sweep) {
        const Load L = make(m, P, n_prefix, 10 + (uint64_t) m);
        uint64_t sum = 0;
        for (const auto & p : L.prompt) sum += p.size();
        if (sweep_off_only) {
            const Out o = run(eng, L, off);
            std::printf("SWEEP_ARM off n %d prefix %d evaluated %llu ttft_p50 %.3f max %.3f wall %.3f%s\n", m, n_prefix, (unsigned long long) o.st.prefill_tokens, pct(o.ttft, 0.5), pct(o.ttft, 1.0), o.wall,
                        o.hung ? " HUNG" : "");
            std::fflush(stdout);
            continue;
        }
        Out b;
        const bool have_base = m <= base_max;
        if (have_base) b = run(eng, L, off);
        // above the limit: the switch-off run of the first base_n contexts of the same load (a reply depends on the
        // context's own tokens only), to compare those replies; evaluated tokens of the full base stay arithmetic
        const int part = !have_base && base_n > 0 ? std::min(base_n, m) : 0;
        Out bp;
        if (part) {
            Load Lp;
            Lp.prompt.assign(L.prompt.begin(), L.prompt.begin() + part);
            Lp.cache_prefix.assign(L.cache_prefix.begin(), L.cache_prefix.begin() + part);
            bp = run(eng, Lp, off);
        }
        const Out r = run(eng, L, on);
        const Stats & s = r.st;
        const uint64_t ev = s.prefill_tokens, ev_b = have_base ? b.st.prefill_tokens : sum;
        std::printf("SWEEP n %d submitted %llu | wait: evaluated %llu (%.1f %% fewer than %s base %llu) waits %llu hits %llu takeovers %llu timeouts %llu wait_mean_s %.3f wait_max_s %.3f "
                    "ttft_p50 %.3f p95 %.3f max %.3f wall %.3f kv_positions_used_live %lld",
                    m, (unsigned long long) sum, (unsigned long long) ev, 100.0 * (1.0 - (double) ev / (double) ev_b), have_base ? "measured" : "arithmetic", (unsigned long long) ev_b,
                    (unsigned long long) s.prefix_waits, (unsigned long long) s.prefix_wait_hits, (unsigned long long) s.prefix_wait_takeovers, (unsigned long long) s.prefix_wait_timeouts,
                    s.prefix_wait_ended ? s.prefix_wait_s / (double) s.prefix_wait_ended : 0.0, s.prefix_wait_max_s, pct(r.ttft, 0.5), pct(r.ttft, 0.95), pct(r.ttft, 1.0), r.wall,
                    (long long) (r.kv_free_start - r.kv_free_live));
        if (have_base) std::printf(" | base: ttft_p50 %.3f p95 %.3f max %.3f wall %.3f kv_positions_used_live %lld equal_replies %s", pct(b.ttft, 0.5), pct(b.ttft, 0.95), pct(b.ttft, 1.0), b.wall,
                                   (long long) (b.kv_free_start - b.kv_free_live), same(r, b) ? "yes" : "NO");
        bool part_equal = part > 0 && !bp.hung;
        for (int i = 0; i < part && part_equal; ++i) part_equal = !bp.toks[(size_t) i].empty() && bp.toks[(size_t) i] == r.toks[(size_t) i];
        if (part) std::printf(" | base of the first %d: evaluated %llu ttft_p50 %.3f max %.3f wall %.3f equal_replies %s", part, (unsigned long long) bp.st.prefill_tokens, pct(bp.ttft, 0.5),
                              pct(bp.ttft, 1.0), bp.wall, part_equal ? "yes" : "NO");
        std::printf("\n");
        if (!have_base && !part) std::printf("SWEEP_ARM on n %d prefix %d evaluated %llu ttft_p50 %.3f max %.3f wall %.3f\n", m, n_prefix, (unsigned long long) ev, pct(r.ttft, 0.5), pct(r.ttft, 1.0), r.wall);
        std::printf("SWEEP n %d prefix %d: evaluations of the common prefix %.2f (switch off: %d), prompt tokens not evaluated %lld, all started after %.3f s\n", m, n_prefix,
                    ((double) ev - (double) (sum - (uint64_t) m * (uint64_t) n_prefix)) / (double) n_prefix, m, (long long) sum - (long long) ev, pct(r.ttft, 1.0));
        if (part) check(part_equal, "sweep: replies equal to the switch-off run of the first contexts");
        if (r.mem_live.size() > 4) {
            for (const char * pool : {"global", "local"})
                std::printf("SWEEP n %d pool %s: gpu_bytes_in_use %s pages_shared %s references %s bytes_saved_by_sharing %s (base gpu_bytes_in_use %s)\n", m, pool, json_num(r.mem_live, pool, "gpu_bytes_in_use").c_str(),
                            json_num(r.mem_live, pool, "pages_shared").c_str(), json_num(r.mem_live, pool, "references").c_str(), json_num(r.mem_live, pool, "bytes_saved_by_sharing").c_str(),
                            have_base ? json_num(b.mem_live, pool, "gpu_bytes_in_use").c_str() : "-");
        }
        check(!r.hung, "sweep: every context ends");
        if (have_base && b.hung) std::printf("    note the switch-off run passed the deadline: no comparison at this size\n");
        else if (have_base) check(same(r, b), "sweep: every reply equal to the switch-off run");
        check(r.st_end.cells_unique == 0 && r.kv_free_end == r.kv_free_start, "sweep: nothing is held at the end");
        std::fflush(stdout);
    }
    if (!only_sweep) {
        // sharing scope: a parked snapshot and a prefix in flight are shared inside a scope and never across scopes
        std::printf("case scope: two scopes, the same prompts\n");
        for (int wait = 0; wait < 2; ++wait) {
            setenv("HOUSHO_PREFIX_WAIT", wait ? "1" : "0", 1);
            Scheduler sched(eng, SchedConfig{});
            std::vector<Token> prompt = P;
            for (int i = 0; i < n_suffix; ++i) prompt.push_back(P[(size_t) (i * 7 % n_prefix)]);
            GenParams g;
            g.max_tokens = gen, g.temperature = 0, g.cache_prefix = n_prefix;
            const uint64_t scope[6] = {0, 0, 11, 11, 22, 22};
            std::vector<CtxId> ctx;
            std::vector<std::shared_future<GenResult>> fut;
            if (!wait) {                                         // sequential: the second of a scope finds the snapshot of the first
                for (int i = 0; i < 6; ++i) {
                    ctx.push_back(sched.create());
                    sched.set_scope(ctx.back(), scope[i]);
                    fut.push_back(sched.generate(ctx.back(), prompt, g));
                    fut.back().wait();
                }
            } else {                                             // together: one creator per scope, the other waits for it
                for (int i = 0; i < 6; ++i) ctx.push_back(sched.create()), sched.set_scope(ctx.back(), scope[i]);
                for (int i = 0; i < 6; ++i) fut.push_back(sched.generate(ctx[(size_t) i], prompt, g));
            }
            bool eq = true, cached = true;
            for (int i = 0; i < 6; ++i) {
                const GenResult r = fut[(size_t) i].get();
                eq = eq && r.tokens == fut[0].get().tokens && r.reason != StopReason::Error;
                cached = cached && r.n_prompt_cached == (i % 2 ? n_prefix : 0);
            }
            const Stats st = sched.stats();
            check(eq, wait ? "single flight: all replies equal" : "sequential: all replies equal");
            check(cached, "the second context of each scope starts from its scope's snapshot, the first of each scope from nothing");
            check(st.prefill_tokens == (uint64_t) 3 * n_prefix + (uint64_t) 6 * n_suffix, "the prefix is evaluated once per scope (3 times)");
            check(st.snapshot_hits == 3, "three snapshot hits");
            if (!wait) check(st.scope_denied == 2, "the first context of scopes 2 and 3 matched another scope's snapshot and was refused");
            else check(st.prefix_waits == 3 && st.prefix_wait_hits == 3, "one waiter per scope, each served by its own scope's creator");
            for (CtxId c : ctx) sched.release(c);
            sched.drop_snapshots();
        }
        unsetenv("HOUSHO_PREFIX_WAIT");
    }
    if (!only_sweep) {
        // HOUSHO_PREFIX_AUTO_LCP: two groups declare their own prefix (common part + group part); nobody declares where
        // the common part ends. Off: every group evaluates the common part. On: once per scope.
        std::printf("case auto lcp: two groups whose declared prefixes begin with the same tokens, two scopes\n");
        const int G = std::max(64, n_prefix / 2);
        std::vector<Token> px = P, py = P;
        for (int i = 0; i < G; ++i) px.push_back(P[(size_t) ((i * 7 + 1) % n_prefix)]), py.push_back(P[(size_t) ((i * 11 + 5) % n_prefix)]);
        if (px[(size_t) n_prefix] == py[(size_t) n_prefix]) py[(size_t) n_prefix] = P[(size_t) ((n_prefix / 2 + 3) % n_prefix)];
        int lcp = 0;
        while (lcp < (int) px.size() && px[(size_t) lcp] == py[(size_t) lcp]) ++lcp;
        // contexts: 0-2 group X scope 0, 3-5 group Y scope 0, 6-7 group Y scope 11
        const int grp[8] = {0, 0, 0, 1, 1, 1, 1, 1};
        const uint64_t scope[8] = {0, 0, 0, 0, 0, 0, 11, 11};
        std::vector<std::vector<Token>> prompt(8);
        for (int i = 0; i < 8; ++i) {
            prompt[(size_t) i] = grp[i] ? py : px;
            for (int k = 0; k < n_suffix; ++k) prompt[(size_t) i].push_back(P[(size_t) ((k * 13 + i * 17 + 2) % n_prefix)]);
        }
        std::vector<std::vector<Token>> ref_toks;
        for (int mode = 0; mode < 3; ++mode) {                   // 0: no sharing at all (reference), 1: switch off, 2: switch on
            setenv("HOUSHO_PREFIX_WAIT", mode ? "1" : "0", 1);
            setenv("HOUSHO_PREFIX_AUTO_LCP", mode == 2 ? "1" : "0", 1);
            SchedConfig sc;
            sc.prefill_chunk = chunk;
            if (!mode) sc.max_snapshots = 0;
            Scheduler sched(eng, sc);
            GenParams g;
            g.max_tokens = gen, g.temperature = 0, g.cache_prefix = mode ? (int) px.size() : 0;
            std::vector<CtxId> ctx;
            std::vector<std::shared_future<GenResult>> fut;
            for (int i = 0; i < 8; ++i) ctx.push_back(sched.create()), sched.set_scope(ctx.back(), scope[i]);
            sched.test_stall(ctx[0], 1 << 30);                   // the first creator stands still until everything is submitted
            for (int i = 0; i < 8; ++i) fut.push_back(sched.generate(ctx[(size_t) i], prompt[(size_t) i], g));
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            sched.test_stall(ctx[0], 0);
            bool eq = true;
            std::vector<std::vector<Token>> toks;
            for (int i = 0; i < 8; ++i) {
                const GenResult r = fut[(size_t) i].get();
                toks.push_back(r.tokens);
                eq = eq && r.reason != StopReason::Error && (ref_toks.empty() || r.tokens == ref_toks[(size_t) i]);
            }
            if (!mode) ref_toks = toks;
            const Stats st = sched.stats();
            const uint64_t sfx = (uint64_t) 8 * n_suffix, full = (uint64_t) px.size();
            std::printf("    %s: evaluated %llu, auto waits %llu, auto parks %llu, waits %llu, hits %llu, scope denied %llu (common beginning %d of %d)\n",
                        mode == 0 ? "no sharing" : mode == 1 ? "switch off" : "switch on", (unsigned long long) st.prefill_tokens, (unsigned long long) st.prefix_auto_waits,
                        (unsigned long long) st.prefix_auto_parks, (unsigned long long) st.prefix_waits, (unsigned long long) st.prefix_wait_hits, (unsigned long long) st.scope_denied, lcp, (int) px.size());
            if (mode == 0) check(st.prefill_tokens == 8 * full + sfx, "reference: every prompt evaluated in full");
            if (mode == 1) {
                check(eq, "switch off: every reply equal to the reference");
                check(st.prefill_tokens == 3 * full + sfx && st.prefix_auto_waits == 0 && st.prefix_auto_parks == 0, "switch off: each declared prefix once per scope (3 times), nothing automatic");
            }
            if (mode == 2) {
                check(eq, "switch on: every reply equal to the reference");
                check(st.prefill_tokens == 3 * full - (uint64_t) lcp + sfx, "switch on: the common beginning is evaluated once in scope 0 and once in scope 11, the rest as before");
                check(st.prefix_auto_parks == 1 && st.prefix_auto_waits == 3, "one undeclared snapshot; the three contexts of the other group were held for it");
                check(st.prefix_wait_timeouts == 0 && st.prefix_auto_giveups == 0, "nobody gave up");
            }
            for (CtxId c : ctx) sched.release(c);
            sched.drop_snapshots();
            check(sched.stats().cells_unique == 0, "nothing is held at the end");
        }
        unsetenv("HOUSHO_PREFIX_WAIT");
        unsetenv("HOUSHO_PREFIX_AUTO_LCP");
        // HOUSHO_PREFIX_AUTO_FULL: the same prompts with NO boundary declared. The ideal is the size of the token trie
        // of the prompts of a scope: every distinct beginning evaluated once.
        std::printf("case auto full: no boundary declared (same prompts as above)\n");
        auto trie = [&](const std::vector<int> & ids) {
            std::set<std::vector<Token>> seen;
            uint64_t nodes = 0;
            // (distinct prefixes = sum over prompts, in sorted order, of length - common beginning with the previous one)
            std::vector<std::vector<Token>> v;
            for (int i : ids) v.push_back(prompt[(size_t) i]);
            std::sort(v.begin(), v.end());
            for (size_t i = 0; i < v.size(); ++i) {
                size_t k = 0;
                if (i) while (k < v[i].size() && k < v[i - 1].size() && v[i][k] == v[i - 1][k]) ++k;
                nodes += v[i].size() - k;
            }
            return nodes;
        };
        setenv("HOUSHO_PREFIX_WAIT", "1", 1);
        setenv("HOUSHO_PREFIX_AUTO_FULL", "1", 1);
        for (int wave = 0; wave < 2; ++wave) {                  // 0: all together; 1: context 0 alone first, then all others but 5, then 5 (added last)
            SchedConfig sc;
            sc.prefill_chunk = chunk;
            Scheduler sched(eng, sc);
            GenParams g;
            g.max_tokens = gen, g.temperature = 0;
            std::vector<CtxId> ctx;
            std::vector<std::shared_future<GenResult>> fut((size_t) 8);
            for (int i = 0; i < 8; ++i) ctx.push_back(sched.create()), sched.set_scope(ctx.back(), scope[i]);
            uint64_t ideal = 0, rows_last = 0;
            if (!wave) {
                sched.test_stall(ctx[0], 1 << 30);
                for (int i = 0; i < 8; ++i) fut[(size_t) i] = sched.generate(ctx[(size_t) i], prompt[(size_t) i], g);
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                sched.test_stall(ctx[0], 0);
                ideal = trie({0, 1, 2, 3, 4, 5}) + trie({6, 7});
            } else {
                fut[0] = sched.generate(ctx[0], prompt[0], g);
                fut[0].wait();                                   // it is past every common point and parked nothing: nobody had asked
                sched.test_stall(ctx[1], 1 << 30);
                for (int i = 1; i < 8; ++i) if (i != 5) fut[(size_t) i] = sched.generate(ctx[(size_t) i], prompt[(size_t) i], g);
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                sched.test_stall(ctx[1], 0);
                for (int i = 1; i < 8; ++i) if (i != 5) fut[(size_t) i].wait();
                const uint64_t before = sched.stats().prefill_tokens;
                fut[5] = sched.generate(ctx[5], prompt[5], g);   // added after everything else ended: only parked snapshots are left
                fut[5].wait();
                rows_last = sched.stats().prefill_tokens - before;
                ideal = (uint64_t) prompt[0].size() + trie({1, 2, 3, 4}) + trie({6, 7}) + rows_last;
            }
            bool eq = true;
            for (int i = 0; i < 8; ++i) {
                const GenResult r = fut[(size_t) i].get();
                eq = eq && r.reason != StopReason::Error && r.tokens == ref_toks[(size_t) i];
            }
            const Stats st = sched.stats();
            std::printf("    %s: evaluated %llu (trie %llu, in full %llu), undeclared %llu, auto waits %llu, auto parks %llu, snapshot hits %llu, last context %llu rows\n", wave ? "arriving in three waves" : "together",
                        (unsigned long long) st.prefill_tokens, (unsigned long long) ideal, (unsigned long long) (8 * px.size() + 8 * (uint64_t) n_suffix), (unsigned long long) st.prefix_auto_undeclared,
                        (unsigned long long) st.prefix_auto_waits, (unsigned long long) st.prefix_auto_parks, (unsigned long long) st.snapshot_hits, (unsigned long long) rows_last);
            check(eq, "every reply equal to the reference");
            check(st.prefill_tokens == ideal, wave ? "the first context alone in full, the second wave as one trie, the scopes apart" : "every distinct beginning of a scope evaluated once (the token trie), the scopes apart");
            if (wave) check(rows_last < (uint64_t) prompt[5].size() - (uint64_t) lcp, "the context added last started from a snapshot parked for its group in the second wave (beyond the common beginning of the groups)");
            check(st.prefix_wait_timeouts == 0 && st.prefix_auto_giveups == 0, "nobody gave up");
            for (CtxId c : ctx) sched.release(c);
            sched.drop_snapshots();
            check(sched.stats().cells_unique == 0, "nothing is held at the end");
        }
        unsetenv("HOUSHO_PREFIX_AUTO_FULL");
        unsetenv("HOUSHO_PREFIX_WAIT");
        unsetenv("HOUSHO_PREFIX_AUTO_LCP");
    }
    std::printf(g_fail ? "PREFIX_WAIT_TEST FAILED (%d)\n" : "PREFIX_WAIT_TEST ALL PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
