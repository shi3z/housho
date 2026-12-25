// Hierarchical shared prefixes on the EXISTING fork API (benchmarks/coop/PROTOCOL.md, addenda 4 and 5).
// Cooperative workload, not Terminal-Bench. No prefix manager: a level is a context, a deeper level is
// Scheduler::create(parent) + generate(extra tokens, max_tokens = 0), a worker is a fork of its group's context.
//
//   hier_bench <model.gguf> --material material.txt --mode tree
//              --levels 2048,8192,4096 --branch 1,1,2 --workers 32 [--private 0] --arm hier|flat|uncached|auto
//   hier_bench <model.gguf> --material material.txt --mode dynamic      (groups created and ended during execution)
//   hier_bench <model.gguf> --material material.txt --mode mixed --workers 32 --long-every 4 --long 16384 --short 512
//   common: [--max-tokens 256] [--greedy] [--chunk 1024] [--out FILE.json] [--deadline S] [--reasoning R]
//
// tree    level i has prod(branch[0..i]) nodes of levels[i] material tokens each (level 1 also carries the system
//         turn); the workers are spread evenly over the nodes of the last level; every worker appends --private
//         tokens of its own and a question. Arms submit or inherit EXACTLY the same token sequence per worker:
//           hier      every level evaluated once per node, children are forks (fork of a fork of a fork ...)
//           flat      only level 1 is shared; each worker evaluates the deeper levels of its path itself
//           uncached  every worker evaluates its whole path (no declared prefix, nothing shared)
//           auto      as uncached, but the end of the last level is declared (cache_prefix) and single flight is on
// dynamic a fixed scenario (see run_dynamic) with identity of every reply against an uncached context.
// mixed   independent short and long prompts submitted together: admission order and waiting times per class.

#include "housho/chat_format.h"
#include "housho/engine.h"
#include "housho/scheduler.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <future>
#include <sstream>
#include <string>
#include <vector>

using namespace housho;
using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

static double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
static std::string slurp(const std::string & p) { std::ifstream f(p); std::stringstream s; s << f.rdbuf(); return s.str(); }
static double mean(const std::vector<double> & v) { double s = 0; for (double x : v) s += x; return v.empty() ? 0 : s / (double) v.size(); }
static double pct(std::vector<double> v, double p) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, (size_t) (p * (double) (v.size() - 1) + 0.5))];
}
static uint64_t fnv(const std::vector<Token> & t, uint64_t h = 1469598103934665603ull) { for (Token x : t) h = (h ^ (uint64_t) (uint32_t) x) * 1099511628211ull; return h; }
static std::vector<int> ints(const std::string & s) { std::vector<int> v; std::stringstream ss(s); std::string x; while (std::getline(ss, x, ',')) v.push_back(atoi(x.c_str())); return v; }

struct Ctl {
    Engine & eng;
    const ChatFormat & fmt;
    std::vector<Token> mat;                    // the material, tokenized once
    std::vector<Token> sys;                    // system turn + start of the user turn
    size_t next = 0;                           // running offset into the material (wraps)
    int max_tokens = 256, chunk = 1024;
    bool greedy = false;
    std::string reasoning;
    double deadline = 1500;
    std::vector<Token> slice(int n) {
        std::vector<Token> v((size_t) n);
        for (int i = 0; i < n; ++i) v[(size_t) i] = mat[(next + (size_t) i) % mat.size()];
        next = (next + (size_t) n) % mat.size();
        return v;
    }
    std::vector<Token> tail(int k, const std::vector<Token> & priv, const char * what = "Name two functions declared in the material above and say in one sentence each what they do.") {
        std::vector<Token> t = priv;
        const std::vector<Token> q = eng.tokenize(fmt.user_text("\n\n# Assignment " + std::to_string(k) + "\n" + what) + fmt.user_close() + fmt.generation_prompt(reasoning));
        t.insert(t.end(), q.begin(), q.end());
        return t;
    }
    GenParams params(int k, int max_tok = -1) {
        const Engine::Sampling smp = eng.default_sampling();
        GenParams g;
        g.max_tokens = max_tok < 0 ? max_tokens : max_tok;
        g.temperature = greedy ? 0.0f : smp.temperature, g.top_p = smp.top_p, g.top_k = smp.top_k;
        g.seed = (uint64_t) (k + 1) * 7919;
        return g;
    }
};

static json kv_of(Engine & eng) {
    json out = json::object();
    const json mj = json::parse(eng.memory_report(), nullptr, false);
    if (mj.is_discarded() || !mj.contains("kv_pools")) return out;
    for (const char * pool : {"global", "local"}) {
        if (!mj["kv_pools"].contains(pool)) continue;
        const json & p = mj["kv_pools"][pool];
        const double in_use = p.value("gpu_bytes_in_use", 0.0), saved = p.value("bytes_saved_by_sharing", 0.0);
        out[pool] = {{"gpu_bytes_in_use", in_use}, {"bytes_saved_by_sharing", saved}, {"pages_referenced", p.value("pages_referenced", 0)}, {"pages_shared", p.value("pages_shared", 0)},
                     {"references", p.value("references", 0)}, {"copies_on_write", p.value("copies_on_write", 0)}, {"share_ratio", in_use + saved > 0 ? saved / (in_use + saved) : 0.0}};
        for (const char * k : {"pages_total", "pages_free", "page_bytes", "gpu_pages_in_use", "pages_private", "layers", "window", "evictions", "fit_refused_this_pool_only", "fit_refused_both_pools", "pages_free_min_at_fit_checks"})
            if (p.contains(k)) out[pool][k] = p[k];             // capacity of the pool and what is free in it
    }
    if (mj.contains("check_steps")) out["check_steps"] = mj["check_steps"];
    return out;
}

// ---- tree ----------------------------------------------------------------------------------------------------------
static int run_tree(Ctl & c, const std::vector<int> & levels, const std::vector<int> & branch, int N, int P, const std::string & arm, json & out) {
    const int D = (int) levels.size();
    std::vector<int> n_nodes((size_t) D);
    for (int i = 0, n = 1; i < D; ++i) n *= std::max(1, i < (int) branch.size() ? branch[(size_t) i] : 1), n_nodes[(size_t) i] = n;
    // the tokens of every node, the same in every arm (the allocation order does not depend on the arm)
    std::vector<std::vector<std::vector<Token>>> tok((size_t) D);
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < n_nodes[(size_t) i]; ++j) {
            std::vector<Token> t = c.slice(levels[(size_t) i]);
            if (i == 0) t.insert(t.begin(), c.sys.begin(), c.sys.end());
            tok[(size_t) i].push_back(std::move(t));
        }
    std::vector<std::vector<Token>> priv((size_t) N);
    for (int k = 0; k < N; ++k) priv[(size_t) k] = c.slice(P);
    auto node_of = [&](int k, int level) { return (int) ((long) k * n_nodes[(size_t) D - 1] / N) * n_nodes[(size_t) level] / n_nodes[(size_t) D - 1]; };
    auto path = [&](int k, int from) {                 // tokens of levels from..D-1 on worker k's path
        std::vector<Token> p;
        for (int i = from; i < D; ++i) { const auto & t = tok[(size_t) i][(size_t) node_of(k, i)]; p.insert(p.end(), t.begin(), t.end()); }
        return p;
    };
    SchedConfig sc;
    sc.prefill_chunk = c.chunk;
    Scheduler sched(c.eng, sc);
    const Stats st0 = sched.stats();
    const auto t0 = Clock::now();
    std::vector<std::vector<CtxId>> node((size_t) D);
    auto level = [&](CtxId id, const std::vector<Token> & t) { GenParams g; g.max_tokens = 0; return sched.generate(id, t, g); };
    const int shared = arm == "hier" ? D : arm == "flat" ? 1 : 0;
    bool bad = false;
    for (int i = 0; i < shared; ++i) {                 // one level at a time, its nodes together
        std::vector<std::shared_future<GenResult>> f;
        for (int j = 0; j < n_nodes[(size_t) i]; ++j) {
            const CtxId id = i == 0 ? sched.create() : sched.create(node[(size_t) i - 1][(size_t) (j * n_nodes[(size_t) i - 1] / n_nodes[(size_t) i])]);
            node[(size_t) i].push_back(id);
            f.push_back(level(id, tok[(size_t) i][(size_t) j]));
        }
        for (auto & x : f) bad = bad || x.get().reason == StopReason::Error;
    }
    if (bad) { std::printf("HIER tree arm %s: ERROR while evaluating a level\n", arm.c_str()); return 1; }
    const double preload_s = since(t0);
    const auto t_fork = Clock::now();
    std::vector<CtxId> ctx((size_t) N);
    for (int k = 0; k < N; ++k) ctx[(size_t) k] = shared > 0 ? sched.create(node[(size_t) shared - 1][(size_t) node_of(k, shared - 1)]) : sched.create();
    sched.length(ctx[(size_t) N - 1]);                 // a waiting call: all forks have been applied
    const double fork_s = since(t_fork);
    std::vector<std::shared_future<GenResult>> fut((size_t) N);
    long logical = 0, submitted = 0;
    for (int k = 0; k < N; ++k) {
        std::vector<Token> p = path(k, shared);
        GenParams g = c.params(k);
        if (arm == "auto") g.cache_prefix = (int) p.size();
        const std::vector<Token> t = c.tail(k, priv[(size_t) k]);
        p.insert(p.end(), t.begin(), t.end());
        submitted += (long) p.size();
        logical += (long) path(k, 0).size() + (long) t.size();
        fut[(size_t) k] = sched.generate(ctx[(size_t) k], std::move(p), g);
    }
    std::vector<double> ttft, done, own;
    int completed = 0, errors = 0;
    long generated = 0;
    uint64_t hash = 1469598103934665603ull;
    json per = json::array();
    for (int k = 0; k < N; ++k) {
        if (fut[(size_t) k].wait_for(std::chrono::duration<double>(std::max(0.0, c.deadline - since(t0)))) != std::future_status::ready) {
            for (int j = 0; j < N; ++j) sched.cancel(ctx[(size_t) j]);
            std::printf("HIER tree arm %s: HUNG after %.0f s\n", arm.c_str(), since(t0));
            return 1;
        }
        const GenResult r = fut[(size_t) k].get();
        const bool ended = r.reason == StopReason::Eog || r.reason == StopReason::StopToken || r.reason == StopReason::MaxTokens;
        completed += ended, errors += r.reason == StopReason::Error;
        if (r.reason == StopReason::Error && errors == 1) std::printf("HIER tree arm %s: ERROR of worker %d: %s\n", arm.c_str(), k, r.error.c_str());
        generated += (long) r.tokens.size();
        ttft.push_back(r.ttft + (shared > 0 ? preload_s + fork_s : 0)), done.push_back(r.t_total + (shared > 0 ? preload_s + fork_s : 0)), own.push_back(r.t_total - r.t_queue);
        hash = fnv(r.tokens, hash) * 1099511628211ull;
        per.push_back({{"id", k}, {"reason", to_string(r.reason)}, {"tokens", r.tokens.size()}, {"done_s", done.back()}, {"own_s", own.back()}, {"queue_s", r.t_queue}, {"ttft_s", r.ttft}, {"reply_hash", std::to_string(fnv(r.tokens))}});
    }
    const double wall = since(t0);
    const Stats st = sched.stats();
    const json kv = kv_of(c.eng);                      // everything is still held here
    const int64_t used = st0.kv_free - st.kv_free;
    const auto t_rel = Clock::now();
    for (CtxId id : ctx) sched.release(id);
    for (int i = D - 1; i >= 0; --i) for (CtxId id : node[(size_t) i]) sched.release(id);
    sched.drop_snapshots();
    const Stats st_end = sched.stats();
    const double release_s = since(t_rel);
    const uint64_t rows = st.prefill_tokens - st0.prefill_tokens;
    out = {{"mode", "tree"}, {"arm", arm}, {"levels", levels}, {"branch", branch}, {"depth", D}, {"workers", N}, {"private_tokens", P}, {"greedy", c.greedy}, {"max_tokens", c.max_tokens},
           {"nodes", n_nodes}, {"logical_prompt_tokens", logical}, {"prompt_tokens_submitted", submitted}, {"prompt_rows_evaluated", rows},
           {"dedup_ratio", logical > 0 ? 1.0 - (double) rows / (double) logical : 0.0}, {"preload_s", preload_s}, {"fork_s", fork_s}, {"release_s", release_s},
           {"all_started_s", pct(ttft, 1.0)}, {"wall_s", wall}, {"generated", generated}, {"tok_s_wall", (double) generated / wall}, {"completed", completed}, {"errors", errors},
           {"wall_s_per_completed", completed ? wall / completed : 0.0}, {"done_mean_s", mean(done)}, {"done_p50_s", pct(done, 0.5)}, {"done_p95_s", pct(done, 0.95)},
           {"own_mean_s", mean(own)}, {"own_p50_s", pct(own, 0.5)}, {"own_p95_s", pct(own, 0.95)}, {"kv_positions_used", used}, {"kv", kv}, {"replies_hash", std::to_string(hash)},
           {"forks", st.forks - st0.forks}, {"snapshot_hits", st.snapshot_hits}, {"prefix_waits", st.prefix_waits}, {"prefix_wait_hits", st.prefix_wait_hits},
           {"prefix_wait_takeovers", st.prefix_wait_takeovers}, {"prefix_wait_handovers", st.prefix_wait_handovers}, {"prefix_wait_timeouts", st.prefix_wait_timeouts},
           {"prefix_wait_unshared", st.prefix_wait_unshared}, {"prefix_wait_park_failed", st.prefix_wait_park_failed}, {"snapshot_evictions", st.snapshot_evictions},
           {"prefix_auto_waits", st.prefix_auto_waits}, {"prefix_auto_undeclared", st.prefix_auto_undeclared}, {"prefix_auto_parks", st.prefix_auto_parks}, {"prefix_auto_giveups", st.prefix_auto_giveups},
           {"prefix_miss_late_rows", st.prefix_miss_late_rows}, {"prefix_miss_overlap_rows", st.prefix_miss_overlap_rows}, {"prefix_miss_evicted_rows", st.prefix_miss_evicted_rows},
           {"prefix_miss_gaveup_rows", st.prefix_miss_gaveup_rows}, {"prefix_miss_concurrent_rows", st.prefix_miss_concurrent_rows}, {"prefix_miss_short_rows", st.prefix_miss_short_rows}, {"prefix_miss_contexts", st.prefix_miss_contexts},
           {"prefix_wait_s", st.prefix_wait_s}, {"snapshot_copy_s", st.snapshot_copy_s}, {"step_plan_s", st.step_plan_s}, {"scope_denied", st.scope_denied}, {"prefix_wait_max_s", st.prefix_wait_max_s},
           {"cells_unique_live", st.cells_unique}, {"cells_logical_live", st.cells_logical}, {"cells_unique_end", st_end.cells_unique}, {"kv_free_back", st_end.kv_free == st0.kv_free},
           {"workers_detail", per}};
    std::printf("HIER tree arm %s levels %s branch %s workers %d private %d | rows %llu of %ld logical (dedup %.3f) | preload %.2f s, fork %.4f s, release %.4f s, all started %.2f s, wall %.1f s | generated %ld, completed %d of %d, errors %d | "
                "done p50 %.1f p95 %.1f s, own p50 %.1f p95 %.1f s | kv positions %lld | replies hash %016llx%s | released: cells %lld, pool back %s",
                arm.c_str(), json(levels).dump().c_str(), json(branch).dump().c_str(), N, P, (unsigned long long) rows, logical, logical > 0 ? 1.0 - (double) rows / (double) logical : 0.0, preload_s, fork_s, release_s,
                pct(ttft, 1.0), wall, generated, completed, N, errors, pct(done, 0.5), pct(done, 0.95), pct(own, 0.5), pct(own, 0.95), (long long) used, (unsigned long long) hash, c.greedy ? " (greedy)" : "",
                (long long) st_end.cells_unique, st_end.kv_free == st0.kv_free ? "yes" : "NO");
    for (const char * pool : {"global", "local"})
        if (kv.contains(pool)) std::printf(" | %s %.3f GB in use, %.2f GB saved, share %.3f", pool, kv[pool]["gpu_bytes_in_use"].get<double>() / 1e9, kv[pool]["bytes_saved_by_sharing"].get<double>() / 1e9, kv[pool]["share_ratio"].get<double>());
    std::printf("\n");
    return errors || completed != N || st_end.cells_unique != 0 || st_end.kv_free != st0.kv_free;
}

// ---- dynamic -------------------------------------------------------------------------------------------------------
// Groups are created and ended while others run. Every reply is compared with an uncached context that evaluates the
// same token sequence alone (greedy). Steps:
//   1 root R (system + 2,048); group A = fork(R) + 2,048; workers A0..A3 = fork(A), turn 1.
//   2 while A runs: group B = fork(R) + 2,048; workers B0..B3 = fork(B), turn 1.   (a group created during execution)
//   3 A3 is cancelled while it generates.
//   4 A0..A2 end. R is released while every child of it is alive.                    (a child outlives its parent)
//   5 group C = fork(A0) (the state of a worker after its turn) + 1,024; then A, A0..A3 are released (end of group
//     A: its private pages must come back, the pages C needs must stay); C0, C1 = fork(C) generate AFTER that.
//   6 snapshot: S1 submits R + B's material + a question with a declared prefix, S2 the same with another question:
//     S2 must start from the parked snapshot.
//   7 B ends; everything is released; nothing may be held.
struct Job { std::string name; CtxId ctx = -1; std::vector<Token> before, prompt; std::shared_future<GenResult> fut; GenParams g; bool cancelled = false; };

static int run_dynamic(Ctl & c, json & out) {
    c.greedy = true;
    SchedConfig sc;
    sc.prefill_chunk = c.chunk;
    Scheduler sched(c.eng, sc);
    const Stats st0 = sched.stats();
    const auto t0 = Clock::now();
    int fail = 0;
    json checks = json::array();
    auto check = [&](bool ok, const std::string & what) { checks.push_back({{"ok", ok}, {"what", what}}); std::printf("    %s %s\n", ok ? "ok  " : "FAIL", what.c_str()); fail += !ok; };
    auto level = [&](CtxId id, const std::vector<Token> & t) { GenParams g; g.max_tokens = 0; return sched.generate(id, t, g).get().reason != StopReason::Error; };
    auto cells = [&] { return sched.stats().cells_unique; };
    std::vector<Job> jobs;
    jobs.reserve(64);
    auto submit = [&](const std::string & name, CtxId id, const std::vector<Token> & prompt, int k, int cache_prefix = 0) {
        Job j;
        j.name = name, j.ctx = id, j.before = sched.history(id), j.prompt = prompt, j.g = c.params(k);
        j.g.cache_prefix = cache_prefix;
        j.fut = sched.generate(id, prompt, j.g);
        jobs.push_back(std::move(j));
        return jobs.size() - 1;
    };
    std::vector<Token> r_tok = c.slice(2048);
    r_tok.insert(r_tok.begin(), c.sys.begin(), c.sys.end());
    const std::vector<Token> a_tok = c.slice(2048), b_tok = c.slice(2048), c_tok = c.slice(1024);
    std::printf("HIER dynamic\n  step 1: root, group A, 4 workers\n");
    const CtxId R = sched.create();
    check(level(R, r_tok), "root evaluated");
    const CtxId A = sched.create(R);
    check(level(A, a_tok), "group A evaluated on a fork of the root");
    CtxId Aw[4], Bw[4];
    size_t ja[4], jb[4];
    for (int k = 0; k < 4; ++k) Aw[k] = sched.create(A), ja[k] = submit("A" + std::to_string(k), Aw[k], c.tail(k, {}), k);
    std::printf("  step 2: group B created while A generates\n");
    const CtxId B = sched.create(R);
    check(level(B, b_tok), "group B evaluated on a fork of the root while group A runs");
    for (int k = 0; k < 4; ++k) Bw[k] = sched.create(B), jb[k] = submit("B" + std::to_string(k), Bw[k], c.tail(10 + k, {}, "Name one struct or type mentioned in the material above and say what it holds."), 10 + k);
    std::printf("  step 3: A3 cancelled\n");
    sched.cancel(Aw[3]);
    jobs[ja[3]].cancelled = true;
    const GenResult ra3 = jobs[ja[3]].fut.get();
    check(ra3.reason == StopReason::Cancelled || ra3.reason == StopReason::Eog || ra3.reason == StopReason::StopToken || ra3.reason == StopReason::MaxTokens, "the cancelled worker ended (" + std::string(to_string(ra3.reason)) + ")");
    for (int k = 0; k < 3; ++k) jobs[ja[k]].fut.wait();
    std::printf("  step 4: the root is released while its descendants live\n");
    // (group B's workers are generating meanwhile, so the number of cells in use can only be compared as "not fewer")
    const int64_t before_R = cells();
    const int len_A = sched.length(A), len_B = sched.length(B);
    sched.release(R);
    check(cells() >= before_R && sched.length(A) == len_A && sched.length(B) == len_B, "releasing the root frees nothing that a descendant holds (cells in use not fewer, the groups keep their histories)");
    std::printf("  step 5: group C forked from the state of worker A0; then group A ends\n");
    const CtxId C = sched.create(Aw[0]);
    check(level(C, c.eng.tokenize(c.fmt.after_turn(true) + c.fmt.user_open() + c.fmt.user_text("# More material\n"))) && level(C, c_tok), "group C evaluated on a fork of worker A0 after its turn");
    const int64_t before_A = cells();
    const json kv_before_A = kv_of(c.eng);
    sched.release(A);
    for (int k = 0; k < 4; ++k) sched.release(Aw[k]);
    const int64_t after_A = cells();
    const json kv_after_A = kv_of(c.eng);
    const int len_a0 = (int) jobs[ja[0]].before.size() + (int) jobs[ja[0]].prompt.size() + (int) jobs[ja[0]].fut.get().tokens.size();
    std::printf("    cells in use %lld -> %lld after group A ended (C still holds A0's %d positions)\n", (long long) before_A, (long long) after_A, len_a0);
    check(after_A < before_A, "the end of group A frees the positions only its other workers held");
    check(sched.length(C) >= len_a0 + 1024, "group C still has its whole history after its parent chain is gone");
    CtxId Cw[2];
    size_t jc[2];
    for (int k = 0; k < 2; ++k) Cw[k] = sched.create(C), jc[k] = submit("C" + std::to_string(k), Cw[k], c.tail(20 + k, {}, "Add one more function from the newest material and say what it does."), 20 + k);
    std::printf("  step 6: declared prefix, snapshot reuse\n");
    std::vector<Token> s_pre = r_tok;
    s_pre.insert(s_pre.end(), b_tok.begin(), b_tok.end());
    const Stats st_s0 = sched.stats();
    size_t js[2];
    CtxId Sw[2];
    for (int k = 0; k < 2; ++k) {
        Sw[k] = sched.create();
        std::vector<Token> p = s_pre;
        const std::vector<Token> t = c.tail(30 + k, {}, k ? "Name the longest function name in the material above." : "Name the shortest function name in the material above.");
        p.insert(p.end(), t.begin(), t.end());
        js[k] = submit("S" + std::to_string(k), Sw[k], p, 30 + k, (int) s_pre.size());
        if (k == 0) jobs[js[0]].fut.wait();            // the second arrives when the snapshot is parked
    }
    for (auto & j : jobs) if (j.fut.wait_for(std::chrono::duration<double>(std::max(0.0, c.deadline - since(t0)))) != std::future_status::ready) { std::printf("HIER dynamic: HUNG\n"); return 1; }
    const Stats st_s1 = sched.stats();
    check(st_s1.snapshot_hits - st_s0.snapshot_hits >= 1 && jobs[js[1]].fut.get().n_prompt_cached == (int) s_pre.size(), "the second context with the declared prefix started from the parked snapshot");
    const json kv_live = kv_of(c.eng);
    std::printf("  step 7: everything ends\n");
    for (int k = 0; k < 4; ++k) sched.release(Bw[k]);
    sched.release(B), sched.release(C);
    for (int k = 0; k < 2; ++k) sched.release(Cw[k]), sched.release(Sw[k]);
    sched.drop_snapshots();
    const Stats st_end = sched.stats();
    const json kv_end = kv_of(c.eng);
    check(st_end.cells_unique == 0 && st_end.cells_logical == 0, "no cell is held after the last release");
    check(st_end.kv_free == st0.kv_free, "the backend's pool is back to where it started");
    if (kv_end.contains("global")) check(kv_end["global"]["pages_referenced"] == 0 && kv_end["local"]["pages_referenced"] == 0, "no K/V page is referenced in either pool");
    if (kv_before_A.contains("global"))
        check(kv_after_A["global"]["gpu_bytes_in_use"].get<double>() < kv_before_A["global"]["gpu_bytes_in_use"].get<double>(), "GPU bytes in use fell when group A ended");
    const double wall = since(t0);
    // identity: every reply against an uncached context that evaluates the same tokens alone
    std::printf("  identity against uncached evaluation (greedy)\n");
    int same = 0, compared = 0;
    json per = json::array();
    for (auto & j : jobs) {
        const GenResult r = j.fut.get();
        if (j.cancelled) { per.push_back({{"name", j.name}, {"reason", to_string(r.reason)}, {"tokens", r.tokens.size()}, {"compared", false}}); continue; }
        std::vector<Token> all = j.before;
        all.insert(all.end(), j.prompt.begin(), j.prompt.end());
        GenParams g = j.g;
        g.cache_prefix = 0;
        const CtxId u = sched.create();
        const GenResult ref = sched.generate(u, all, g).get();
        sched.release(u);
        const bool eq = ref.tokens == r.tokens && r.reason != StopReason::Error;
        ++compared, same += eq;
        per.push_back({{"name", j.name}, {"reason", to_string(r.reason)}, {"tokens", r.tokens.size()}, {"context_tokens", all.size()}, {"compared", true}, {"equal", eq}});
        if (!eq) std::printf("    %s differs from its uncached evaluation (%zu vs %zu tokens)\n", j.name.c_str(), r.tokens.size(), ref.tokens.size());
    }
    check(same == compared, "replies equal to uncached evaluation: " + std::to_string(same) + " of " + std::to_string(compared));
    const Stats st_fin = sched.stats();
    // (Stats::kv_free is the pool as of the last step, when the last reference context was still alive: the pools
    // themselves are asked here)
    const json kv_fin = kv_of(c.eng);
    check(st_fin.cells_unique == 0 && (!kv_fin.contains("global") || (kv_fin["global"]["pages_referenced"] == 0 && kv_fin["local"]["pages_referenced"] == 0)),
          "nothing is held after the reference runs either (no cell, no referenced K/V page)");
    out = {{"mode", "dynamic"}, {"wall_s", wall}, {"checks", checks}, {"failed", fail}, {"jobs", per}, {"equal", same}, {"compared", compared}, {"forks", st_fin.forks},
           {"cells_before_group_a_end", before_A}, {"cells_after_group_a_end", after_A}, {"kv_before_group_a_end", kv_before_A}, {"kv_after_group_a_end", kv_after_A}, {"kv_live", kv_live}, {"kv_end", kv_end}};
    std::printf("HIER dynamic: %s (%d checks failed), %d of %d replies equal to uncached, cells %lld -> %lld at the end of group A, wall %.1f s%s\n", fail ? "FAILED" : "ALL PASS", fail, same, compared,
                (long long) before_A, (long long) after_A, wall, kv_end.contains("check_steps") ? (", strict page-table check steps " + kv_end["check_steps"].dump()).c_str() : "");
    return fail != 0;
}

// ---- mixed ---------------------------------------------------------------------------------------------------------
static int run_mixed(Ctl & c, int N, int long_every, int long_len, int short_len, json & out) {
    SchedConfig sc;
    sc.prefill_chunk = c.chunk;
    Scheduler sched(c.eng, sc);
    const Stats st0 = sched.stats();
    std::vector<std::vector<Token>> prompt((size_t) N);
    std::vector<char> is_long((size_t) N);
    for (int k = 0; k < N; ++k) {
        is_long[(size_t) k] = long_every > 0 && k % long_every == 0;
        std::vector<Token> p = c.sys;
        const std::vector<Token> m = c.slice(is_long[(size_t) k] ? long_len : short_len), t = c.tail(k, {});
        p.insert(p.end(), m.begin(), m.end()), p.insert(p.end(), t.begin(), t.end());
        prompt[(size_t) k] = std::move(p);
    }
    const auto t0 = Clock::now();
    std::vector<CtxId> ctx((size_t) N);
    std::vector<std::shared_future<GenResult>> fut((size_t) N);
    for (int k = 0; k < N; ++k) ctx[(size_t) k] = sched.create(), fut[(size_t) k] = sched.generate(ctx[(size_t) k], prompt[(size_t) k], c.params(k));
    struct W { int k; bool lg; double queue, ttft, done; };
    std::vector<W> w;
    int errors = 0, completed = 0;
    long generated = 0;
    uint64_t hash = 1469598103934665603ull;
    for (int k = 0; k < N; ++k) {
        if (fut[(size_t) k].wait_for(std::chrono::duration<double>(std::max(0.0, c.deadline - since(t0)))) != std::future_status::ready) {
            for (int j = 0; j < N; ++j) sched.cancel(ctx[(size_t) j]);
            std::printf("HIER mixed: HUNG after %.0f s\n", since(t0));
            return 1;
        }
        const GenResult r = fut[(size_t) k].get();
        errors += r.reason == StopReason::Error, completed += r.reason != StopReason::Error && r.reason != StopReason::Cancelled;
        if (r.reason == StopReason::Error && errors == 1) std::printf("HIER mixed: ERROR of worker %d: %s\n", k, r.error.c_str());
        generated += (long) r.tokens.size();
        hash = fnv(r.tokens, hash) * 1099511628211ull;
        w.push_back({k, (bool) is_long[(size_t) k], r.t_queue, r.ttft, r.t_total});
    }
    const double wall = since(t0);
    const Stats st = sched.stats();
    for (CtxId id : ctx) sched.release(id);
    std::vector<W> order = w;
    std::stable_sort(order.begin(), order.end(), [](const W & a, const W & b) { return a.queue < b.queue; });
    std::string adm;
    double rank_long = 0, rank_short = 0;
    int n_long = 0;
    for (size_t i = 0; i < order.size(); ++i) { adm += order[i].lg ? 'L' : 's'; (order[i].lg ? rank_long : rank_short) += (double) i; n_long += order[i].lg; }
    json cls = json::object();
    for (int lg = 0; lg < 2; ++lg) {
        std::vector<double> q, t, d;
        for (const W & x : w) if (x.lg == (bool) lg) q.push_back(x.queue), t.push_back(x.ttft), d.push_back(x.done);
        cls[lg ? "long" : "short"] = {{"n", q.size()}, {"queue_mean_s", mean(q)}, {"queue_p50_s", pct(q, 0.5)}, {"queue_p95_s", pct(q, 0.95)}, {"queue_max_s", pct(q, 1.0)},
                                      {"ttft_p50_s", pct(t, 0.5)}, {"ttft_p95_s", pct(t, 0.95)}, {"done_mean_s", mean(d)}, {"done_p50_s", pct(d, 0.5)}, {"done_p95_s", pct(d, 0.95)}, {"done_max_s", pct(d, 1.0)}};
    }
    out = {{"mode", "mixed"}, {"workers", N}, {"long_every", long_every}, {"long_tokens", long_len}, {"short_tokens", short_len}, {"wall_s", wall}, {"generated", generated}, {"completed", completed},
           {"errors", errors}, {"prompt_rows_evaluated", st.prefill_tokens - st0.prefill_tokens}, {"mem_defers", st.mem_defers}, {"kv", kv_of(c.eng)}, {"step_plan_s", st.step_plan_s}, {"steps", st.steps}, {"prefix_auto_undeclared", st.prefix_auto_undeclared}, {"prefix_auto_waits", st.prefix_auto_waits},
           {"prefix_auto_parks", st.prefix_auto_parks}, {"prefix_waits", st.prefix_waits}, {"snapshot_hits", st.snapshot_hits}, {"admission_order", adm},
           {"mean_admission_rank_long", n_long ? rank_long / n_long : 0.0}, {"mean_admission_rank_short", N > n_long ? rank_short / (N - n_long) : 0.0}, {"classes", cls},
           {"replies_hash", std::to_string(hash)}, {"greedy", c.greedy}};
    std::printf("HIER mixed workers %d (every %d-th long: %d tokens, others %d) | wall %.1f s, completed %d, errors %d, memory deferrals %llu | admission order %s | mean rank long %.1f short %.1f\n", N, long_every, long_len, short_len,
                wall, completed, errors, (unsigned long long) st.mem_defers, adm.c_str(), n_long ? rank_long / n_long : 0.0, N > n_long ? rank_short / (N - n_long) : 0.0);
    for (const char * k : {"short", "long"})
        std::printf("  %-5s n %d | wait for the first pass mean %.2f p50 %.2f p95 %.2f max %.2f s | first token p50 %.2f p95 %.2f s | complete mean %.2f p50 %.2f p95 %.2f max %.2f s\n", k, cls[k]["n"].get<int>(),
                    cls[k]["queue_mean_s"].get<double>(), cls[k]["queue_p50_s"].get<double>(), cls[k]["queue_p95_s"].get<double>(), cls[k]["queue_max_s"].get<double>(), cls[k]["ttft_p50_s"].get<double>(),
                    cls[k]["ttft_p95_s"].get<double>(), cls[k]["done_mean_s"].get<double>(), cls[k]["done_p50_s"].get<double>(), cls[k]["done_p95_s"].get<double>(), cls[k]["done_max_s"].get<double>());
    std::printf("  replies hash %016llx%s\n", (unsigned long long) hash, c.greedy ? " (greedy)" : "");
    return errors != 0;
}

int main(int argc, char ** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <model.gguf> --material F --mode tree|dynamic|mixed ... (see the head of hier_bench.cpp)\n", argv[0]); return 2; }
    std::string material_path, mode = "tree", arm = "hier", out_path, reasoning;
    std::vector<int> levels = {2048, 8192, 4096}, branch = {1, 1, 2};
    int N = 32, P = 0, max_tokens = 256, chunk = 1024, long_every = 4, long_len = 16384, short_len = 512, seqs = 0;
    bool greedy = false;
    double deadline = 1500;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&] { if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); exit(2); } return argv[++i]; };
        if (a == "--material") material_path = val();
        else if (a == "--mode") mode = val();
        else if (a == "--arm") arm = val();
        else if (a == "--levels") levels = ints(val());
        else if (a == "--branch") branch = ints(val());
        else if (a == "--workers") N = atoi(val());
        else if (a == "--private") P = atoi(val());
        else if (a == "--max-tokens") max_tokens = atoi(val());
        else if (a == "--chunk") chunk = atoi(val());
        else if (a == "--greedy") greedy = true;
        else if (a == "--out") out_path = val();
        else if (a == "--deadline") deadline = atof(val());
        else if (a == "--reasoning") reasoning = val();
        else if (a == "--long-every") long_every = atoi(val());
        else if (a == "--long") long_len = atoi(val());
        else if (a == "--short") short_len = atoi(val());
        else if (a == "--seqs") seqs = atoi(val());
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    const std::string material = slurp(material_path);
    if (material.empty()) { std::fprintf(stderr, "cannot read the material\n"); return 2; }
    if (mode == "tree" && arm != "hier" && arm != "flat" && arm != "uncached" && arm != "auto") { std::fprintf(stderr, "unknown arm %s\n", arm.c_str()); return 2; }
    long path_len = 0, nodes = 0;
    int n = 1;
    for (size_t i = 0; i < levels.size(); ++i) n *= std::max(1, i < branch.size() ? branch[i] : 1), nodes += n, path_len += levels[i];
    EngineConfig ec;
    ec.kv_unified = false, ec.quiet = true, ec.model_path = argv[1];
    if (mode == "tree") {
        ec.n_seq_max = N + (int) nodes + 8;
        const long per_seq = path_len + P + max_tokens + 1024;
        ec.n_ctx = (int) std::min<long>(2000000000L, (long) ec.n_seq_max * per_seq);
    } else if (mode == "dynamic") {
        ec.n_seq_max = 40, ec.n_ctx = ec.n_seq_max * (8192 + 2 * max_tokens);
    } else {
        ec.n_seq_max = N + 8, ec.n_ctx = ec.n_seq_max * (std::max(long_len, short_len) + max_tokens + 1024);
    }
    if (seqs > 0) ec.n_seq_max = seqs;
#ifdef HOUSHO_COOP_MOCK
    setenv("HOUSHO_MOCK_STEP_MS", "1", 1);
    ec.n_batch = chunk;
#endif
    Engine eng(ec);
    const ChatFormat & fmt = eng.chat();
    ChatSystem sys;
    sys.instructions = "You are one of several workers studying the same source material. Answer briefly and precisely.";
    Ctl c{eng, fmt, eng.tokenize(fmt.user_text(material)), eng.tokenize(fmt.system_message(sys) + fmt.user_open() + fmt.user_text("# Common material\n")), 0, max_tokens, chunk, greedy, reasoning, deadline};
    json out;
    int rc = 2;
    if (mode == "tree") rc = run_tree(c, levels, branch, N, P, arm, out);
    else if (mode == "dynamic") rc = run_dynamic(c, out);
    else if (mode == "mixed") rc = run_mixed(c, N, long_every, long_len, short_len, out);
    else std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
    if (!out_path.empty() && !out.is_null()) std::ofstream(out_path) << out.dump(1) << "\n";
    return rc;
}
