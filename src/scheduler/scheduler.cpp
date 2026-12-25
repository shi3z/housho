#include "housho/scheduler.h"
#include "housho/chat_format.h"

#include <algorithm>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <stdexcept>

namespace housho {

const char * to_string(StopReason r) {
    switch (r) {
        case StopReason::None:      return "none";
        case StopReason::Eog:       return "eog";
        case StopReason::MaxTokens: return "max_tokens";
        case StopReason::StopToken: return "stop_token";
        case StopReason::Callback:  return "callback";
        case StopReason::ForcedEnd: return "forced_end";
        case StopReason::Cancelled: return "cancelled";
        case StopReason::Error:     return "error";
    }
    return "?";
}

// A run of tokens owned by one or more contexts. `cells` counts the tokens held by live spans, which is the number
// of KV cells in use when the backend shares cells between forked sequences.
struct Scheduler::Span {
    std::shared_ptr<Span> parent;
    int base = 0;                           // absolute position of toks[0]
    std::vector<Token> toks;
    std::shared_ptr<std::atomic<int64_t>> cells;

    ~Span() { cells->fetch_sub((int64_t) toks.size()); }
};

struct Scheduler::Job {
    GenParams p;
    std::promise<GenResult> promise;
    GenResult r;
    Clock::time_point t_submit, t_last;
    bool admitted = false;
    bool scheduled = false;
    bool prefill_only = false;              // max_tokens == 0 and nothing forced: only put the prompt in memory
    size_t forced_i = 0;
    std::mt19937_64 rng;
};

struct Scheduler::Ctx {
    CtxId id = 0;
    int seq = -1;
    std::mt19937_64 rng_saved;              // generator of the last job, as it stood after its last token
    bool has_rng = false;
    std::shared_ptr<Span> tail;             // history chain; null when empty
    int len = 0;                            // evaluated tokens (the backend's n_past)
    std::vector<Token> pending;             // logical history not yet evaluated
    size_t pend_i = 0;
    bool decoding = false;                  // pending holds exactly the sampled token to feed next
    bool paused = false;
    bool mem_wait = false;                  // set aside: the KV pool had no room for its tokens
    int64_t mem_wait_free = 0;              // free positions when it was set aside
    bool mem_deferred = false;              // its prompt is held back: the pool cannot hold all of it beside the running ones
    // rotation: a context with a job is seated (takes part in steps), parked (waits for a place) or neither yet
    bool seated = false, parked = false;
    int run_tokens = 0;                     // generated since it was seated
    int incoming = 0;                       // parked, a place has been made for it: 1 its pages are awaited, 2 they are coming back
    Clock::time_point run_since, park_since, incoming_since;
    std::shared_ptr<Account> acct;          // who is charged for it (may be null)
    uint64_t inherited = 0;                 // tokens it had when it was forked
    bool forked = false;
    Engine::SeqTier tier0;                  // host tier counters of its sequence at the last tier_flush
    int snapshot_at = -1;                   // absolute position at which to park a snapshot
    std::shared_ptr<const std::vector<Token>> census_toks;   // HOUSHO_DUP_CENSUS: history + prompt of the running job
    bool census_fresh = false;
    // agent tiers
    int tier = 2;                           // state when last looked at (BLOCKED: created, no job yet)
    Clock::time_point idle_since;           // end of its last job (or its creation)
    double wait_ema = -1;                   // its tool waits so far, smoothed (s); -1: none seen
    bool tier_evicted = false;              // sent to the host tier by tier_place() and not asked for since
    Clock::time_point evicted_at, resident_since, mem_since;
    bool ran_since_resident = false;        // in a pass since it was created or came back
    bool mem_held = false;                  // its job is held back for memory right now (mem_since: since when)
    Clock::time_point pfx_progress;         // creator: when it last advanced (pfx_now(): the pass that carried it, or when it became the creator)
    bool pfx_deposed = false;               // it stood still and the creation right moved on: it no longer counts as the creator
    uint64_t pfx_epoch = 0;                 // which creator of its prefix it is (Scheduler::pfx_epoch_)
    std::set<int> auto_snap;                // HOUSHO_PREFIX_AUTO_LCP, creator: positions before snapshot_at at which to park as well
    std::map<const void *, int> lcp;        //   waiter: prefixes (pfx_toks.get()) it was compared with -> common beginning
    bool auto_held = false, auto_off = false;
    bool pfx_virtual = false;               // HOUSHO_PREFIX_AUTO_FULL: its boundary was not declared: nothing is parked there unless asked for
    int stall_left = 0;                     // test_stall()
    uint64_t scope = 0;                     // sharing scope (set_scope); snapshots and single flight stay inside it
    uint64_t pfx_key = 0;                   // HOUSHO_PREFIX_WAIT: hash and length of the prefix this context evaluates for a snapshot
    int pfx_len = 0;
    bool pfx_waited = false;                // it is (or was) held back for a prefix in flight
    bool pfx_alone = false;                 // it waited too long, or the snapshot cannot be parked: not held back again
    Clock::time_point pfx_since;            //   since when
    uint64_t pfx_gen = 0;                   // Scheduler::snap_gen_ when the parked snapshots were last tried for it
    std::shared_ptr<const std::vector<Token>> pfx_toks;   // creator: the prefix itself (waiters compare token for token)
    std::shared_ptr<const std::vector<Token>> pfx_same;   // waiter: the creator's prefix it has been compared with
    int logits_item = -1;                   // index in the current batch
    uint64_t last_served = 0;
    // row selection (RowPol): set by plan_rows() for the pass being built, and what it keeps between passes
    bool sit_out = false;                   // not in this pass
    int grant = -1;                         // prompt rows it may have in this pass (-1: no limit from the plan)
    bool in_pass = false;
    uint64_t sat_out_run = 0;               // passes in a row that left it out while it was runnable
    Clock::time_point touch;                // end of the pass that last carried it, or the admission of its job
    std::unique_ptr<Job> job;

    size_t n_pending() const { return pending.size() - pend_i; }
};

struct Scheduler::Snapshot {
    int seq = -1;
    std::shared_ptr<Span> tail;
    int len = 0;
    uint64_t hash = 0;
    uint64_t scope = 0;
    uint64_t last_use = 0;
    uint64_t hits = 0;
    uint64_t auto_pass = 0;                 // HOUSHO_PREFIX_AUTO_LCP: parked at a common beginning nobody declared, in this pass (0: declared)
};

const double * WaitHist::edges() {
    static const struct E {
        double v[kBuckets - 1];
        E() { for (int i = 0; i < kBuckets - 1; ++i) v[i] = 0.01 * std::pow(30000.0, (double) i / (kBuckets - 2)); }
    } e;
    return e.v;
}

void WaitHist::add(double s) {
    const double * e = edges();
    int b = 0;
    while (b < kBuckets - 1 && s >= e[b]) ++b;
    n[b]++;
    count++;
    sum_s += s;
    if (s > max_s) max_s = s;
}

static inline int rows_bucket(int n) {      // [0, 1, 2-4, 5-8, 9-16, 17-32, 33+]
    return n <= 1 ? n : n <= 4 ? 2 : n <= 8 ? 3 : n <= 16 ? 4 : n <= 32 ? 5 : 6;
}

static inline uint64_t mix(uint64_t h, Token t) {
    h ^= (uint64_t) (uint32_t) t + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    return h;
}

Scheduler::Scheduler(Engine & engine, const SchedConfig & cfg) : eng_(engine), cfg_(cfg) {
    cells_ = std::make_shared<std::atomic<int64_t>>(0);
    for (int s = eng_.config().n_seq_max - 1; s >= 0; --s) {
        free_seqs_.insert(s);
    }
    t0_ = Clock::now();
    st_.kv_free = eng_.kv_free_positions();
    // Single flight of a declared common prefix. Default ON for Muse Glimmer since 2026-12-25 (checks: results/muse-int/
    // singleflight/README.md), together with the progress-based bound; HOUSHO_PREFIX_WAIT=0 / HOUSHO_PREFIX_WAIT_PROGRESS=0
    // switch them off. The old model's default is unchanged (off).
    pfx_wait_ = pfx_wait_progress_ = std::string(eng_.chat().family()) == "muse";
    if (const char * e = std::getenv("HOUSHO_PREFIX_WAIT")) pfx_wait_ = std::atoi(e) != 0;
    // Agent tiers. HOUSHO_AGENT_TIERS=1 (default 0; needs a host tier): when a job is held back for memory, contexts
    // WITHOUT a job leave the GPU for host memory ahead of the pass that needs the room, chosen by what they are
    // expected to do next instead of by the engine's least-recently-used rule:
    //   first DORMANT contexts (no job for HOUSHO_TIER_DORMANT_S = 60 s), longest idle first;
    //   then BLOCKED contexts by the time until they are expected back (their smoothed tool wait minus the time
    //   they have been idle), longest first; one expected back within HOUSHO_TIER_SOON_S (2) stays.
    // Hysteresis (docs/muse-scheduler.md 3.4): a context that has been resident for less than
    // HOUSHO_TIER_MIN_RESIDENT_S (10) or has not been in a pass since it came back is not sent away again; at most
    // one context leaves per waiting job per pass. Bound: when a job has waited HOUSHO_TIER_MAX_WAIT_S (30) for
    // memory, both protections are ignored for contexts without a job. Contexts with a job never leave this way
    // (that is rotation, SchedConfig::rotate_quantum_*). Nothing is dropped: host memory only; the disk tier is not
    // touched by this code.
    if (const char * e = std::getenv("HOUSHO_DUP_CENSUS")) census_ = std::atoi(e) != 0;
    if (const char * e = std::getenv("HOUSHO_AGENT_TIERS")) tiers_ = std::atoi(e) != 0;
    if (const char * e = std::getenv("HOUSHO_TIER_DORMANT_S")) tier_dormant_s_ = std::atof(e);
    if (const char * e = std::getenv("HOUSHO_TIER_SOON_S")) tier_soon_s_ = std::atof(e);
    if (const char * e = std::getenv("HOUSHO_TIER_MIN_RESIDENT_S")) tier_min_resident_s_ = std::atof(e);
    if (const char * e = std::getenv("HOUSHO_TIER_MAX_WAIT_S")) tier_max_wait_s_ = std::atof(e);
    if (const char * e = std::getenv("HOUSHO_PREFIX_WAIT_MAX_S")) pfx_wait_max_s_ = std::atof(e);
    if (const char * e = std::getenv("HOUSHO_PREFIX_WAIT_PROGRESS")) pfx_wait_progress_ = std::atoi(e) != 0;
    if (const char * e = std::getenv("HOUSHO_PREFIX_WAIT_VCLOCK")) pfx_vclock_ = std::atoi(e) != 0;
    if (const char * e = std::getenv("HOUSHO_PREFIX_AUTO_LCP")) pfx_auto_lcp_ = pfx_wait_ && std::atoi(e) != 0;
    if (const char * e = std::getenv("HOUSHO_PREFIX_AUTO_FULL")) pfx_auto_full_ = pfx_wait_ && std::atoi(e) != 0;
    if (pfx_auto_full_) pfx_auto_lcp_ = true;
    if (const char * e = std::getenv("HOUSHO_PREFIX_AUTO_DIAG")) pfx_diag_ = pfx_wait_ && std::atoi(e) != 0;
    if (const char * e = std::getenv("HOUSHO_PREFIX_AUTO_MIN")) pfx_auto_min_ = std::max(1, std::atoi(e));
    if (const char * e = std::getenv("HOUSHO_PREFIX_WAIT_TEST_OLD")) pfx_old_takeover_ = std::atoi(e) != 0;
    // HOUSHO_PREFILL_POLICY (unset or "fixed": the rule of SchedConfig, nothing changes). All of them only decide how
    // many prompt rows a step carries and in which order prompts get them; what a context evaluates does not change.
    //   decode_first:<rows>                       with contexts decoding, at most <rows> prompt rows per step (128)
    //   prefill_first:<min_rows>:<max_run>        while at least <min_rows> prompt rows wait (512), decoding contexts sit
    //                                             out of the step, for at most <max_run> steps in a row (2)
    //   split:<min_rows>:<decode_steps>:<wait_ms> prompt rows never share a step with decoding rows: a prompt-only step
    //                                             runs when <min_rows> rows wait (256) or a prompt has waited <wait_ms>
    //                                             (500), and not before <decode_steps> decode steps since the last (4)
    //   step_target:<ms>:<max_wait_s>             prompt rows that keep the step near <ms> (250) by the fitted cost
    //                                             a + b * decoding rows + c * prompt rows; a prompt that has waited
    //                                             <max_wait_s> (15) lifts the limit for the step
    //   adaptive:<stall_ms>:<max_wait_s>          prompts in order of value density (expected generated tokens per
    //                                             remaining row, raised with waiting time); those that raise
    //                                             (generated + unlocked tokens) per second of the step go in whole, the
    //                                             others fill the step up to <stall_ms> (250) beyond its decode time;
    //                                             <max_wait_s> (15) as above
    if (const char * e = std::getenv("HOUSHO_PREFILL_POLICY")) {
        std::string name = e;
        std::vector<double> arg;
        const size_t colon = name.find(':');
        if (colon != std::string::npos) {
            const char * q = e + colon + 1;
            while (*q) {
                char * end = nullptr;
                arg.push_back(std::strtod(q, &end));
                if (end == q) break;
                q = *end == ':' ? end + 1 : end;
                if (*end && *end != ':') break;
            }
            name.resize(colon);
        }
        auto a = [&](size_t i, double def) { return i < arg.size() && arg[i] > 0 ? arg[i] : def; };
        if (name == "decode_first")       pol_ = {PolDecodeFirst, a(0, 128), 0, 0};
        else if (name == "prefill_first") pol_ = {PolPrefillFirst, a(0, 512), a(1, 2), 0};
        else if (name == "split")         pol_ = {PolSplit, a(0, 256), a(1, 4), a(2, 500)};
        else if (name == "step_target")   pol_ = {PolStepTarget, a(0, 250), a(1, 15), 0};
        else if (name == "adaptive")      pol_ = {PolAdaptive, a(0, 250), a(1, 15), 0};
        else if (name != "fixed" && !name.empty()) std::fprintf(stderr, "HOUSHO_PREFILL_POLICY=%s: unknown, using fixed\n", e);
        if (pol_.kind != PolFixed) std::fprintf(stderr, "scheduler: HOUSHO_PREFILL_POLICY=%s (kind %d, %g %g %g)\n", e, pol_.kind, pol_.p1, pol_.p2, pol_.p3);
    }
    // HOUSHO_STEP_LOG=<file>: one line per evaluated step (see the header line written here).
    if (const char * e = std::getenv("HOUSHO_STEP_LOG")) {
        if (*e && (step_log_ = std::fopen(e, "w")))
            std::fprintf(step_log_, "# t_s dur_ms decode_rows prompt_rows prompt_seqs largest_chunk post_ms mean_pos_decode mean_pos_prompt\n");
    }
    // Row selection (docs/muse-scheduler.md). Unset, no line of step() behaves differently.
    //   HOUSHO_DECODE_BATCH=<n>        at most n decoding rows in a pass; the contexts served longest ago go first, so
    //                                  the decoding contexts take turns (HOUSHO_DECODE_ROWS_MAX is read as the same)
    //   HOUSHO_STEP_BUDGET_MS=<ms>     rows are taken while the predicted time of the pass stays under <ms>: decoding
    //                                  rows first (served longest ago first), prompt rows with what is left, never
    //                                  fewer than prefill_min. A row at a long context costs more of the budget.
    //   HOUSHO_SCHED_AGING=1           with a budget: decoding rows and prompts in ONE order, longest since its last
    //                                  pass first; a prompt takes as many rows as the budget still holds
    //   HOUSHO_SCHED_MAX_WAIT_S=<s>    a runnable context that has not been in a pass for <s> (10) is taken into the
    //                                  next one whatever the cap or the budget says; 0: no such bound
    //   HOUSHO_MAX_ACTIVE=<n>          admission width: at most n jobs run at once, first come first served (not a row
    //                                  selection: SchedConfig::max_active, which exists; the others wait outside)
    //   HOUSHO_STEP_COST=<a>:<b>:<g>   the prediction: ms = a + b * rows + g * (sum over rows of the row's position) /
    //                                  1000 (26 : 0.61 : 0.036, Muse Glimmer on an A100), scaled by measured / predicted
    {
        auto num = [](const char * name, double def) { const char * e = std::getenv(name); return e && *e ? std::atof(e) : def; };
        rp_.decode_batch = std::max(0, (int) num("HOUSHO_DECODE_BATCH", num("HOUSHO_DECODE_ROWS_MAX", 0)));
        rp_.budget_ms = std::max(0.0, num("HOUSHO_STEP_BUDGET_MS", 0));
        rp_.aging = rp_.budget_ms > 0 && num("HOUSHO_SCHED_AGING", 0) != 0;
        rp_.max_wait_s = std::max(0.0, num("HOUSHO_SCHED_MAX_WAIT_S", 10));
        if (const char * e = std::getenv("HOUSHO_STEP_COST")) std::sscanf(e, "%lf:%lf:%lf", &rp_.a_ms, &rp_.b_ms, &rp_.g_ms);
        rp_.on = rp_.decode_batch > 0 || rp_.budget_ms > 0;
        // HOUSHO_MAX_ACTIVE=<n>: SchedConfig::max_active (jobs admitted at once, first come first served, each runs to
        // its end) for programs that have no flag for it; a value the program set itself is kept.
        if (cfg_.max_active <= 0 && num("HOUSHO_MAX_ACTIVE", 0) > 0) {
            cfg_.max_active = (int) num("HOUSHO_MAX_ACTIVE", 0);
            std::fprintf(stderr, "scheduler: HOUSHO_MAX_ACTIVE=%d\n", cfg_.max_active);
        }
        if (rp_.on) {
            std::fprintf(stderr, "scheduler: row selection: decode batch %d, step budget %g ms%s, max wait %g s, cost %g + %g * rows + %g * kpos\n", rp_.decode_batch,
                         rp_.budget_ms, rp_.aging ? " (aging)" : "", rp_.max_wait_s, rp_.a_ms, rp_.b_ms, rp_.g_ms);
            if (pol_.kind != PolFixed) {
                std::fprintf(stderr, "scheduler: HOUSHO_PREFILL_POLICY is ignored while row selection is on\n");
                pol_ = PrefillPol();
            }
        }
    }
    thread_ = std::thread([this] { loop(); });
}

// Row selection: which runnable contexts the pass that step() is about to build carries (Ctx::sit_out) and how many
// prompt rows (RowPol::prompt_rows, Ctx::grant). Fairness: within the decoding rows, and with aging within all of them,
// the order is "longest since its last pass first", so a context left out now is ahead of every context that was not;
// the first in order is always taken, and a context that has waited max_wait_s is taken regardless.
void Scheduler::plan_rows(const std::vector<Ctx *> & by_seq) {
    const auto now = Clock::now();
    rp_.prompt_rows = -1;
    std::vector<Ctx *> dec, pre;
    for (Ctx * c : by_seq) {
        c->sit_out = false, c->grant = -1;
        if (!c->job || c->paused || !c->job->admitted || c->mem_wait || c->parked) continue;
        if (c->decoding) dec.push_back(c);
        else if (c->n_pending() > 0 && !c->mem_deferred) pre.push_back(c);   // held back for memory: step() looks at it again, outside the plan
    }
    auto waited = [&](const Ctx * c) { return std::chrono::duration<double>(now - c->touch).count(); };
    auto late = [&](const Ctx * c) { return rp_.max_wait_s > 0 && waited(c) >= rp_.max_wait_s; };
    auto lru = [](const Ctx * a, const Ctx * b) { return a->last_served != b->last_served ? a->last_served < b->last_served : a->id < b->id; };
    std::sort(dec.begin(), dec.end(), lru);
    const int n_batch = eng_.config().n_batch;
    if (rp_.budget_ms <= 0) {                                    // the cap alone
        for (size_t i = (size_t) rp_.decode_batch; i < dec.size(); ++i) {
            if (late(dec[i])) st_.rows_forced++;
            else dec[i]->sit_out = true;
        }
        return;
    }
    const double T = rp_.budget_ms, k = rp_.scale;
    int rows = 0, n_dec = 0;
    double kpos = 0;                                             // sum over the rows taken of position / 1000
    auto cost = [&](int r, double kp) { return k * (rp_.a_ms + rp_.b_ms * r + rp_.g_ms * kp); };
    auto take_dec = [&](Ctx * c) {                               // false: it sits this pass out
        const bool cap_ok = rp_.decode_batch <= 0 || n_dec < rp_.decode_batch;
        const bool fits = rows < n_batch && cap_ok && cost(rows + 1, kpos + c->len / 1e3) <= T;
        if (!fits && rows > 0 && !late(c)) { c->sit_out = true; return false; }
        if (!fits && rows > 0) st_.rows_forced++;
        rows++, n_dec++, kpos += c->len / 1e3;
        return true;
    };
    // most rows of a prompt at position `at` that keep the pass under the budget (the cost grows with every row)
    auto fit_rows = [&](int at, int want) {
        int lo = 0, hi = std::min(want, n_batch - rows);
        while (lo < hi) {
            const int mid = (lo + hi + 1) / 2;
            if (cost(rows + mid, kpos + mid * (at + mid / 2.0) / 1e3) <= T) lo = mid; else hi = mid - 1;
        }
        return lo;
    };
    if (!rp_.aging) {
        for (Ctx * c : dec) take_dec(c);
        // prompt rows share what is left (step() divides them as always); a prompt past the bound lifts the limit
        int at = 0;
        long want = 0;
        bool any_late = false;
        for (Ctx * c : pre) at = std::max(at, c->len), want += (long) c->n_pending(), any_late = any_late || late(c);
        if (!pre.empty() && !any_late) rp_.prompt_rows = std::max(cfg_.prefill_min, fit_rows(at, (int) std::min<long>(want, n_batch)));
        if (any_late) st_.rows_forced++;
        return;
    }
    std::vector<Ctx *> all = dec;
    all.insert(all.end(), pre.begin(), pre.end());
    std::sort(all.begin(), all.end(), [](const Ctx * a, const Ctx * b) { return a->touch != b->touch ? a->touch < b->touch : a->id < b->id; });
    bool full = false;                                           // strict order: once one did not fit, only late ones pass
    for (Ctx * c : all) {
        if (c->decoding) {
            if (full && !late(c)) c->sit_out = true;
            else if (!take_dec(c)) full = true;
            continue;
        }
        const int want = (int) std::min<size_t>(c->n_pending(), (size_t) std::max(0, n_batch - rows));
        int n = full ? 0 : fit_rows(c->len, want);
        if (n < std::min(want, cfg_.prefill_min)) {
            full = true;
            if (rows == 0 || late(c)) { n = std::min(want, cfg_.prefill_min); st_.rows_forced += rows > 0; }
            else n = 0;
        }
        if (n < want) full = true;
        c->grant = n;
        if (n == 0) { c->sit_out = true; continue; }
        rows += n, kpos += n * (c->len + n / 2.0) / 1e3;
    }
}

// Cost of a step for the policies: a and b from the fit over pure decode steps when it has data, c smoothed from the
// steps that carried prompt rows. Before that: 38 ms + 1.7 ms per decoding row + 1.3 ms per prompt row (A100, measured
// without throttling at 8,192 positions; scripts/turn_timing.py prints the per-job value of c).
void Scheduler::pol_cost(double & a_ms, double & b_ms, double & c_ms) const {
    a_ms = 38, b_ms = 1.7, c_ms = pol_c_ms_;
    const double den = fit_n_ * fit_sxx_ - fit_sx_ * fit_sx_;
    if (fit_n_ > 20 && den > 1e-6) {
        const double b = (fit_n_ * fit_sxy_ - fit_sx_ * fit_sy_) / den;
        const double a = (fit_sy_ - b * fit_sx_) / fit_n_;
        if (a > 5 && a < 400 && b > 0.1 && b < 20) a_ms = a, b_ms = b;
    }
}

Scheduler::~Scheduler() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    thread_.join();
    if (step_log_) std::fclose(step_log_);
    for (auto & kv : ctxs_) {
        if (kv.second->job) finish(*kv.second, StopReason::Cancelled);
    }
}

template <class F> auto Scheduler::call(F && f) -> decltype(f()) {
    using R = decltype(f());
    auto task = std::make_shared<std::packaged_task<R()>>(std::forward<F>(f));
    auto fut = task->get_future();
    {
        std::lock_guard<std::mutex> lk(mu_);
        cmds_.push_back([task] { (*task)(); });
    }
    cv_.notify_all();
    return fut.get();
}

void Scheduler::post(std::function<void()> f) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        cmds_.push_back(std::move(f));
    }
    cv_.notify_all();
}

Scheduler::Ctx & Scheduler::at(CtxId id) {
    auto it = ctxs_.find(id);
    if (it == ctxs_.end()) throw std::runtime_error("housho: unknown context " + std::to_string(id));
    return *it->second;
}

void Scheduler::copy_seq(int src, int dst) {
    eng_.seq_copy(src, dst);
    copies_pending_ = true;
}

void Scheduler::drop_seq(int seq) {
    if (copies_pending_) {
        pending_rm_.push_back(seq);                              // freed by flush_removals() after the next pass
    } else {
        eng_.seq_remove(seq);
        free_seqs_.insert(seq);
    }
}

void Scheduler::flush_removals() {
    for (int s : pending_rm_) {
        eng_.seq_remove(s);
        free_seqs_.insert(s);
    }
    pending_rm_.clear();
    copies_pending_ = false;
}

int Scheduler::alloc_seq() {
    // HOUSHO_SEQ_ALLOC_OLD=1: the code as it was, kept only to reproduce the hang it causes (see below).
    static const bool old_path = std::getenv("HOUSHO_SEQ_ALLOC_OLD") && std::atoi(std::getenv("HOUSHO_SEQ_ALLOC_OLD")) != 0;
    if (old_path) {
        if (free_seqs_.empty() && !pending_rm_.empty()) flush_removals();
        if (free_seqs_.empty() && !evict_snapshot()) {
            throw std::runtime_error("housho: out of sequences (n_seq_max)");
        }
        int s = *free_seqs_.begin();
        free_seqs_.erase(free_seqs_.begin());
        return s;
    }
    if (free_seqs_.empty() && !pending_rm_.empty()) flush_removals();   // rather than fail; only when ids ran out
    if (free_seqs_.empty() && evict_snapshot()) {
        // While a copy is pending, the evicted snapshot's id is not free yet: drop_seq() put it on pending_rm_.
        // The ids there belong to nobody any more, so they are released now. (The old code went on to erase
        // begin() of the empty set, which never returns.)
        if (free_seqs_.empty() && !pending_rm_.empty()) flush_removals();
    }
    if (free_seqs_.empty()) {
        throw std::runtime_error("housho: out of sequences (n_seq_max)");
    }
    const int s = *free_seqs_.begin();
    free_seqs_.erase(free_seqs_.begin());
    return s;
}

bool Scheduler::evict_snapshot() {
    if (snaps_.empty()) return false;
    // Undeclared common beginnings go first, once the contexts held for them had their pass to start from them: they
    // must not push out the declared prefixes that contexts still wait for. Then the least recently used.
    const uint64_t pass = pfx_vtick_;
    auto it = std::min_element(snaps_.begin(), snaps_.end(), [pass](const auto & a, const auto & b) {
        const bool ea = a->auto_pass && a->auto_pass < pass, eb = b->auto_pass && b->auto_pass < pass;
        return ea != eb ? ea : a->last_use < b->last_use;
    });
    if (pfx_diag_) {
        evicted_.push_back({(*it)->hash, (*it)->len, (*it)->scope});
        if (evicted_.size() > 64) evicted_.pop_front();
    }
    drop_seq((*it)->seq);
    snaps_.erase(it);
    st_.snapshot_evictions++;
    return true;
}

std::vector<Token> Scheduler::collect(const Ctx & c) const {
    std::vector<Token> out(c.len);
    for (const Span * s = c.tail.get(); s; s = s->parent.get()) {
        const int n = std::min<int>((int) s->toks.size(), c.len - s->base);
        if (n > 0) std::copy(s->toks.begin(), s->toks.begin() + n, out.begin() + s->base);
    }
    out.insert(out.end(), c.pending.begin() + c.pend_i, c.pending.end());
    return out;
}

// Append one evaluated token to the history of c: in place when the tail span is exclusively ours and ends at our
// length, otherwise on a new span (copy on write).
void Scheduler::append(Ctx & c, Token t) {
    if (!c.tail || c.tail.use_count() > 1 || c.tail->base + (int) c.tail->toks.size() != c.len) {
        auto s = std::make_shared<Span>();
        s->parent = c.tail;
        s->base = c.len;
        s->cells = cells_;
        c.tail = std::move(s);
    }
    c.tail->toks.push_back(t);
    cells_->fetch_add(1);
    c.len++;
}

// The id is handed out at once and the fork itself runs at the next step boundary, in call order with every other
// command. A context that could not be created (no free sequence, unknown parent) is simply absent: jobs sent to
// it fail with "unknown context".
CtxId Scheduler::create(CtxId parent) {
    const CtxId id = next_id_.fetch_add(1);
    post([this, id, parent] {
        auto c = std::make_unique<Ctx>();
        c->id = id;
        try {
            if (parent >= 0) {
                Ctx & p = at(parent);
                c->seq = alloc_seq();
                if (p.len > 0) {
                    copy_seq(p.seq, c->seq);
                }
                c->tail = p.tail;
                c->len = p.len;
                c->scope = p.scope;
                c->pending.assign(p.pending.begin() + p.pend_i, p.pending.end());
                st_.forks++;
                st_.cached_tokens += p.len;
                c->acct = p.acct;
                c->forked = true;
                c->inherited = (uint64_t) p.len;
                if (c->acct) { c->acct->forks++; c->acct->fork_inherited_tokens += c->inherited; }
            } else {
                c->seq = alloc_seq();
            }
            c->tier0 = eng_.seq_tier(c->seq);
        } catch (const std::exception & e) {
            fprintf(stderr, "housho: create failed: %s\n", e.what());
            return;
        }
        c->idle_since = c->resident_since = Clock::now();
        ctxs_[id] = std::move(c);
    });
    return id;
}

void Scheduler::test_stall(CtxId id, int passes) {
    post([this, id, passes] {
        auto it = ctxs_.find(id);
        if (it != ctxs_.end()) it->second->stall_left = passes;
    });
}

void Scheduler::set_scope(CtxId id, uint64_t scope) {
    post([this, id, scope] {
        auto it = ctxs_.find(id);
        if (it != ctxs_.end()) it->second->scope = scope;
    });
}

void Scheduler::set_account(CtxId id, std::shared_ptr<Account> acct, bool fork_moves) {
    post([this, id, acct, fork_moves] {
        auto it = ctxs_.find(id);
        if (it == ctxs_.end()) return;
        Ctx & c = *it->second;
        if (c.acct == acct) return;
        tier_flush(c);
        if (c.forked && fork_moves) {
            if (c.acct) { c.acct->forks--; c.acct->fork_inherited_tokens -= c.inherited; }
            if (acct) { acct->forks++; acct->fork_inherited_tokens += c.inherited; }
        }
        c.acct = acct;
    });
}

void Scheduler::tier_flush(Ctx & c) {
    const Engine::SeqTier t = eng_.seq_tier(c.seq);
    if (c.acct) {
        Account & a = *c.acct;
        a.kv_evictions += (uint64_t) (t.kv_evictions - c.tier0.kv_evictions);
        a.kv_restores += (uint64_t) (t.kv_restores - c.tier0.kv_restores);
        a.kv_pages_to_host += (uint64_t) (t.kv_pages_to_host - c.tier0.kv_pages_to_host);
        a.kv_pages_to_gpu += (uint64_t) (t.kv_pages_to_gpu - c.tier0.kv_pages_to_gpu);
        a.state_evictions += (uint64_t) (t.state_evictions - c.tier0.state_evictions);
        a.state_reloads += (uint64_t) (t.state_reloads - c.tier0.state_reloads);
    }
    c.tier0 = t;
}

void Scheduler::release(CtxId id) {
    post([this, id] {
        auto it = ctxs_.find(id);
        if (it == ctxs_.end()) return;
        Ctx & c = *it->second;
        if (c.job) finish(c, StopReason::Cancelled);
        st_.tier_transitions[c.tier][4]++, st_.tier_finished++;
        tier_flush(c);
        drop_seq(c.seq);
        ctxs_.erase(it);
    });
}

bool Scheduler::park_snapshot(Ctx & c) {
    for (const auto & s : snaps_) {
        if (s->len == c.len && s->tail == c.tail && s->scope == c.scope) return true; // already parked
    }
    if (cfg_.max_snapshots <= 0) return false;                   // none are kept (and the loop below would not end)
    while ((int) snaps_.size() >= cfg_.max_snapshots && evict_snapshot()) {}
    if (pfx_wait_) {
        // the same tokens are parked already (a waiter that went on alone, a second creator after a pause): one is enough
        const std::vector<Token> mine = collect(c);
        uint64_t h = 0;
        for (Token t : mine) h = mix(h, t);
        for (const auto & s : snaps_) {
            if (s->len != c.len || s->hash != h || s->scope != c.scope) continue;
            Ctx tmp;
            tmp.tail = s->tail, tmp.len = s->len;
            if (collect(tmp) == mine) return true;
        }
    }
    if (free_seqs_.empty() && !park_auto_) {
        // no sequence is free: an undeclared common beginning that has served its pass makes room for a declared prefix
        for (const auto & o : snaps_) if (o->auto_pass && o->auto_pass < pfx_vtick_) { evict_snapshot(); break; }
    }
    if (free_seqs_.empty()) return false;                       // no room: skip, the prompt still runs
    auto s = std::make_unique<Snapshot>();
    s->seq = *free_seqs_.rbegin();                              // far from the contexts, which fill ids from 0
    free_seqs_.erase(std::prev(free_seqs_.end()));
    copy_seq(c.seq, s->seq);
    s->tail = c.tail;
    s->len = c.len;
    uint64_t h = 0;
    Ctx tmp;
    tmp.tail = c.tail;
    tmp.len = c.len;
    for (Token t : collect(tmp)) h = mix(h, t);
    s->hash = h;
    s->scope = c.scope;
    s->last_use = ++tick_;
    s->auto_pass = park_auto_ ? pfx_vtick_ : 0;
    snaps_.push_back(std::move(s));
    ++snap_gen_;
    return true;
}

// Longest parked snapshot whose history is a proper prefix of `prompt`: copy it into the (empty) context.
bool Scheduler::try_reuse(Ctx & c, const std::vector<Token> & prompt) {
    if (snaps_.empty()) return false;
    std::vector<uint64_t> h(prompt.size() + 1, 0);
    for (size_t i = 0; i < prompt.size(); ++i) h[i + 1] = mix(h[i], prompt[i]);
    Snapshot * best = nullptr;
    bool denied = false;
    for (auto & s : snaps_) {
        if (s->len < (int) prompt.size() && h[s->len] == s->hash && (!best || s->len > best->len)) {
            Ctx tmp;
            tmp.tail = s->tail;
            tmp.len = s->len;
            const std::vector<Token> toks = collect(tmp);
            if (!std::equal(toks.begin(), toks.end(), prompt.begin())) continue;
            if (s->scope != c.scope) { denied = true; continue; }   // the same tokens, but not this context's to see
            best = s.get();
        }
    }
    if (denied && !best) st_.scope_denied++;
    if (!best) return false;
    copy_seq(best->seq, c.seq);
    c.tail = best->tail;
    c.len = best->len;
    best->last_use = ++tick_;
    best->hits++;
    return true;
}

std::shared_future<GenResult> Scheduler::generate(CtxId id, std::vector<Token> prompt, GenParams params) {
    auto job_sp = std::make_shared<std::unique_ptr<Job>>(std::make_unique<Job>());
    std::shared_future<GenResult> fut = (*job_sp)->promise.get_future().share();
    (*job_sp)->t_submit = Clock::now();
    post([this, id, job_sp, prompt = std::move(prompt), params = std::move(params)]() mutable {
        std::unique_ptr<Job> job = std::move(*job_sp);
        job->rng.seed(params.seed);
        job->r.n_prompt = (int) prompt.size();
        auto it = ctxs_.find(id);
        if (it == ctxs_.end() || it->second->job) {
            job->r.reason = StopReason::Error;
            job->r.error = it == ctxs_.end() ? "unknown context" : "context is busy";
            job->promise.set_value(job->r);
            return;
        }
        Ctx & c = *it->second;
        if (params.resume_sampler && c.has_rng) job->rng = c.rng_saved;
        const bool fresh = c.len == 0 && c.n_pending() == 0;
        int base = c.len + (int) c.n_pending();
        // HOUSHO_PREFIX_AUTO_LCP: a prompt with a declared prefix is not started from a parked snapshot here but in the
        // scheduler pass, which first looks whether a longer part of it is being created (taking a short snapshot now
        // would leave the context non-empty: it could not start from the longer one and nobody could wait for it)
        const bool undeclared = pfx_auto_full_ && fresh && params.cache_prefix <= 0 && (int) prompt.size() > pfx_auto_min_ + 1 && params.max_tokens > 0;
        const bool defer_reuse = undeclared || (pfx_auto_lcp_ && fresh && params.cache_prefix > 0 && (int) prompt.size() > params.cache_prefix);
        if (defer_reuse) {
            st_.snapshot_misses++;
        } else if (fresh && !prompt.empty()) {
            if (try_reuse(c, prompt)) {
                job->r.n_prompt_cached = c.len;
                st_.snapshot_hits++;
                st_.cached_tokens += c.len;
                if (c.acct) c.acct->cached_tokens += (uint64_t) c.len;
                prompt.erase(prompt.begin(), prompt.begin() + c.len);
            } else {
                st_.snapshot_misses++;
            }
        }
        c.pfx_gen = defer_reuse ? snap_gen_ - 1 : snap_gen_;
        {
            // the tool wait that ends now; a context the tiers sent away is asked for again
            const auto now = Clock::now();
            if (c.len > 0) {
                const double w = std::chrono::duration<double>(now - c.idle_since).count();
                c.wait_ema = c.wait_ema < 0 ? w : 0.7 * c.wait_ema + 0.3 * w;
            }
            if (c.tier_evicted) {
                c.tier_evicted = false;
                c.resident_since = now, c.ran_since_resident = false;
                st_.tier_restores++;
                if (std::chrono::duration<double>(now - c.evicted_at).count() < 5.0) st_.tier_restores_soon++;
            }
            c.mem_held = false;
        }
        c.pending.erase(c.pending.begin(), c.pending.begin() + c.pend_i);
        c.pend_i = 0;
        c.pending.insert(c.pending.end(), prompt.begin(), prompt.end());
        c.decoding = false;
        c.snapshot_at = params.cache_prefix > 0 ? base + params.cache_prefix : -1;
        c.pfx_virtual = undeclared;
        if (undeclared) c.snapshot_at = (int) prompt.size() - 1, st_.prefix_auto_undeclared++;
        if (c.snapshot_at >= 0 && c.snapshot_at <= c.len) c.snapshot_at = -1;
        if (census_) {
            // counting only: the token sequence this job will have evaluated when its generation starts
            std::vector<Token> all = collect(c);
            const size_t reused = all.size();
            all.insert(all.end(), c.pending.begin(), c.pending.end());
            st_.census_requests++;
            bool same_ctx = false, same_req = false, same_greedy = false;
            size_t lcp = 0;
            auto common = [&](const std::vector<Token> & o) {
                size_t n = 0;
                const size_t m = std::min(o.size(), all.size());
                while (n < m && o[n] == all[n]) ++n;
                return n;
            };
            for (auto & kv : ctxs_) {
                Ctx & o = *kv.second;
                if (&o == &c) continue;
                if (o.job && o.census_toks) {
                    if (*o.census_toks == all) {
                        same_ctx = true;
                        const GenParams & q = o.job->p;
                        if (q.temperature == 0 && params.temperature == 0) same_greedy = true;
                        if (q.temperature == params.temperature && q.top_p == params.top_p && q.top_k == params.top_k && q.repeat_penalty == params.repeat_penalty &&
                            (params.temperature == 0 || q.seed == params.seed)) same_req = true;
                    }
                    if (fresh) lcp = std::max(lcp, common(*o.census_toks));
                } else if (fresh && o.len > 0) {
                    lcp = std::max(lcp, common(collect(o)));
                }
            }
            if (fresh) {
                for (const auto & sn : snaps_) {
                    Ctx tmp;
                    tmp.tail = sn->tail, tmp.len = sn->len;
                    lcp = std::max(lcp, common(collect(tmp)));
                }
                st_.census_fresh++, st_.census_fresh_tokens += all.size(), st_.census_fresh_lcp += std::max(lcp, reused);
            }
            st_.census_same_context += same_ctx, st_.census_same_request += same_req, st_.census_same_greedy += same_greedy;
            c.census_fresh = fresh;
            c.census_toks = std::make_shared<const std::vector<Token>>(std::move(all));
        }
        job->p = std::move(params);
        job->prefill_only = job->p.max_tokens <= 0 && job->p.forced.empty();
        c.touch = job->t_submit;
        c.sat_out_run = 0;
        c.job = std::move(job);
        // host tier: the context's pages and state start coming back now, beside the running steps (with rotation the
        // context first gets a place; see rotate())
        // (state seats: only into a state buffer that is free, never by pushing a running sequence's state out)
        if (tiers_ && eng_.kv_tiered() && cfg_.rotate_quantum_s <= 0) {
            // the room this job needs (its context if it is away, its prompt, the generation counted for it) is made
            // by the tiers' choice before the engine has to push out whatever was used longest ago
            const Engine::SeqTier t = eng_.seq_tier(c.seq);
            const int64_t want = (t.kv_evictions > t.kv_restores ? c.len : 0) + (int64_t) c.pending.size() + std::max(0, std::min(cfg_.kv_commit_gen >= 0 ? cfg_.kv_commit_gen : INT32_MAX, c.job->p.max_tokens));
            if (want > eng_.kv_free_positions()) tier_place(Clock::now(), want);
        }
        if (c.len > 0 && cfg_.rotate_quantum_s <= 0 && (eng_.state_seats() == 0 || eng_.state_free() > 0)) eng_.prefetch(c.seq);
        if (c.pending.empty() && c.job->prefill_only && c.len > 0) {
            finish(c, StopReason::MaxTokens);    // a prompt that a parked snapshot served completely: nothing left to evaluate
        } else if (c.pending.empty()) {
            finish(c, StopReason::Error, "nothing to evaluate: empty prompt on an empty context");
        } else if (!eng_.config().kv_unified && c.len + (int) c.pending.size() + c.job->p.max_tokens > eng_.n_ctx_seq()) {
            finish(c, StopReason::Error, "prompt and max_tokens exceed the per-sequence context");
        }
    });
    return fut;
}

void Scheduler::cancel(CtxId id) {
    post([this, id] {
        auto it = ctxs_.find(id);
        if (it != ctxs_.end() && it->second->job) finish(*it->second, StopReason::Cancelled);
    });
}

int Scheduler::drop_snapshots() {
    return call([this] { int n = 0; while (evict_snapshot()) ++n; return n; });
}

void Scheduler::pause(CtxId id)  { call([this, id] { auto it = ctxs_.find(id); if (it != ctxs_.end()) it->second->paused = true; }); }
void Scheduler::resume(CtxId id) { post([this, id] { auto it = ctxs_.find(id); if (it != ctxs_.end()) it->second->paused = false; }); }

int Scheduler::length(CtxId id) {
    // 0 for a context that does not exist (its create failed): the caller's next generate reports "unknown context".
    // Throwing here ended the process, because agent threads ask for the length outside any handler.
    return call([this, id] {
        auto it = ctxs_.find(id);
        return it == ctxs_.end() ? 0 : it->second->len + (int) it->second->n_pending();
    });
}

CtxInfo Scheduler::info(CtxId id, bool with_state_bytes) {
    return call([this, id, with_state_bytes] {
        CtxInfo o;
        auto it = ctxs_.find(id);
        if (it == ctxs_.end()) return o;
        const Ctx & c = *it->second;
        o.valid = true;
        o.seq = c.seq;
        o.evaluated = c.len;
        o.length = c.len + (int) c.n_pending();
        // the nearest span to the tail that something else also points at: it and everything before it is shared
        for (const std::shared_ptr<Span> * sp = &c.tail; *sp; sp = &(*sp)->parent) {
            if (sp->use_count() > 1) { o.shared = (*sp)->base + (int) (*sp)->toks.size(); break; }
        }
        o.has_job = c.job != nullptr;
        o.admitted = c.job && c.job->admitted;
        o.decoding = c.decoding;
        o.paused = c.paused;
        if (with_state_bytes && c.seq >= 0) o.state_bytes = eng_.seq_state_bytes(c.seq);
        return o;
    });
}

std::vector<Token> Scheduler::history(CtxId id) {
    return call([this, id] { return collect(at(id)); });
}

Stats Scheduler::stats() {
    return call([this] {
        tier_update(Clock::now());
        Stats s = st_;
        s.width = current_width();
        for (const auto & kv : ctxs_) s.waiting_jobs += kv.second->job && !kv.second->job->admitted;
        if (fit_n_ > 4 && fit_n_ * fit_sxx_ - fit_sx_ * fit_sx_ > 1e-6) {
            s.fit_b_ms = (fit_n_ * fit_sxy_ - fit_sx_ * fit_sy_) / (fit_n_ * fit_sxx_ - fit_sx_ * fit_sx_);
            s.fit_a_ms = (fit_sy_ - s.fit_b_ms * fit_sx_) / fit_n_;
        }
        s.live_contexts = (int) ctxs_.size();
        s.parked_snapshots = (int) snaps_.size();
        s.cells_unique = cells_->load();
        s.cells_logical = 0;
        for (const auto & kv : ctxs_) s.cells_logical += kv.second->len;
        for (const auto & sn : snaps_) s.cells_logical += sn->len;
        return s;
    });
}

std::vector<StepRecord> Scheduler::drain_trace() {
    std::lock_guard<std::mutex> lk(trace_mu_);
    std::vector<StepRecord> out;
    out.swap(trace_);
    return out;
}

int Scheduler::tier_state(const Ctx & c, Clock::time_point now) const {
    if (c.job && !c.paused) return c.job->admitted && !c.parked && !c.mem_wait && !c.mem_deferred ? 0 : 1;
    if (c.job) return 2;                                        // paused by its caller
    return std::chrono::duration<double>(now - c.idle_since).count() >= tier_dormant_s_ ? 3 : 2;
}

void Scheduler::tier_update(Clock::time_point now) {
    int n[4] = {0, 0, 0, 0};
    for (auto & kv : ctxs_) {
        Ctx & c = *kv.second;
        const int s = tier_state(c, now);
        if (s != c.tier) st_.tier_transitions[c.tier][s]++, c.tier = s;
        n[s]++;
        // held back for memory: since when (the longest such wait is a statistic under every policy)
        const bool held = c.job && !c.paused && (c.mem_wait || c.mem_deferred);
        if (held && !c.mem_held) c.mem_held = true, c.mem_since = now;
        if (c.mem_held) st_.tier_mem_wait_max_s = std::max(st_.tier_mem_wait_max_s, std::chrono::duration<double>(now - c.mem_since).count());
        if (!held) c.mem_held = false;
    }
    for (int i = 0; i < 4; ++i) st_.tier_now[i] = n[i];
}

// HOUSHO_AGENT_TIERS: room for the jobs that are held back for memory, taken from contexts without a job (see the
// constructor). Only starts transfers (Engine::evict is asynchronous); the pass that follows is not delayed by it.
void Scheduler::tier_place(Clock::time_point now, int64_t submit_need) {
    auto secs = [&](Clock::time_point t) { return std::chrono::duration<double>(now - t).count(); };
    auto away = [&](const Ctx & c) { const Engine::SeqTier t = eng_.seq_tier(c.seq); return t.kv_evictions > t.kv_restores; };
    int waiters = submit_need > 0 ? 1 : 0;
    int64_t need = std::max<int64_t>(0, submit_need);
    double waited = 0;
    const int gen_cap = cfg_.kv_commit_gen >= 0 ? cfg_.kv_commit_gen : INT32_MAX;
    for (auto & kv : ctxs_) {
        const Ctx & c = *kv.second;
        if (!c.mem_held) continue;
        waiters++;
        need += (int64_t) c.n_pending() + std::max(0, std::min(gen_cap, c.job->p.max_tokens - (int) c.job->r.tokens.size())) + (away(c) ? c.len : 0);
        waited = std::max(waited, secs(c.mem_since));
    }
    if (!waiters) return;                                       // resident by default: nothing moves unless memory is short
    need -= eng_.kv_free_positions();
    if (need <= 0) return;
    const bool force = waited >= tier_max_wait_s_;
    struct Cand { Ctx * c; double score; bool dormant, forced; };
    std::vector<Cand> cand;
    for (auto & kv : ctxs_) {
        Ctx & c = *kv.second;
        if (c.job || c.len == 0 || c.tier_evicted || away(c)) continue;
        const double idle = secs(c.idle_since);
        const bool dormant = idle >= tier_dormant_s_;
        const bool fresh = secs(c.resident_since) < tier_min_resident_s_ || !c.ran_since_resident;
        const double back_in = dormant ? 1e9 + idle : c.wait_ema < 0 ? idle : std::max(0.0, c.wait_ema - idle);
        const bool soon = !dormant && back_in < tier_soon_s_;
        if ((fresh || soon) && !force) {
            (soon ? st_.tier_kept_soon : st_.tier_kept_fresh)++;
            continue;
        }
        cand.push_back({&c, back_in, dormant, fresh || soon});
    }
    std::sort(cand.begin(), cand.end(), [](const Cand & a, const Cand & b) { return a.score != b.score ? a.score > b.score : a.c->id < b.c->id; });
    int out = 0;
    for (const Cand & v : cand) {
        if (need <= 0 || (submit_need <= 0 && out >= waiters)) break;   // in a pass: one context leaves per waiting job (at a submission: what it needs)
        eng_.evict(v.c->seq);
        v.c->tier_evicted = true, v.c->evicted_at = now;
        (v.dormant ? st_.tier_evictions_dormant : st_.tier_evictions_blocked)++;
        if (v.forced) st_.tier_evictions_forced++;
        need -= v.c->len;
        out++;
    }
}

void Scheduler::pfx_wait_end(Ctx & c) {
    const double w = std::chrono::duration<double>(pfx_now() - c.pfx_since).count();
    st_.prefix_wait_s += w;
    st_.prefix_wait_max_s = std::max(st_.prefix_wait_max_s, w);
    st_.prefix_wait_ended++;
}

void Scheduler::finish(Ctx & c, StopReason why, const std::string & err) {
    Job & j = *c.job;
    j.r.reason = why;
    j.r.error = err;
    j.r.t_total = seconds_since(j.t_submit);
    if (pol_.kind == PolAdaptive && !j.prefill_only && why != StopReason::Error && why != StopReason::Cancelled) pol_gen_ = 0.95 * pol_gen_ + 0.05 * (double) j.r.tokens.size();
    c.decoding = false;
    c.snapshot_at = -1;
    c.idle_since = Clock::now();
    c.mem_held = false;
    if (c.census_fresh) st_.census_fresh_reused += (uint64_t) j.r.n_prompt_cached, c.census_fresh = false;
    c.census_toks.reset();
    c.rng_saved = j.rng;                    // a paused generation can go on with the same random sequence
    c.has_rng = true;
    c.seated = c.parked = false;            // its place is free; the next job of the context queues again
    c.incoming = 0;
    // state seats, state_evict_idle: the context now waits for its caller (a tool runs); if others wait for a place, its
    // recurrent state starts leaving at once, beside the next steps, instead of when a step needs the buffer
    if (cfg_.state_evict_idle && eng_.state_seats() > 0 && st_.parked_now > 0 && eng_.state_free() == 0) { eng_.evict_state(c.seq); st_.idle_state_evictions++; }
    j.promise.set_value(std::move(j.r));
    if (c.pfx_waited && !j.admitted) pfx_wait_end(c);          // cancelled (or failed) while it was held back
    c.pfx_len = 0, c.pfx_waited = c.pfx_alone = c.pfx_deposed = c.auto_held = c.auto_off = c.pfx_virtual = false, c.stall_left = 0, c.pfx_toks.reset(), c.pfx_same.reset();
    c.auto_snap.clear(), c.lcp.clear();
    c.job.reset();
}

// Temperature, top-k and top-p over a pool of (token, logit) candidates that holds at least the top_k largest
// logits. Ties are ordered by token id, so the result depends only on the pool's content and the generator.
static Token sample_pool(std::vector<std::pair<float, Token>> & pool, const GenParams & p, std::mt19937_64 & rng) {
    const int k = std::max(1, std::min(p.top_k, (int) pool.size()));
    std::partial_sort(pool.begin(), pool.begin() + k, pool.end(),
                      [](const auto & a, const auto & b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
    std::vector<double> pr(k);
    double sum = 0;
    for (int i = 0; i < k; ++i) {
        pr[i] = std::exp((double) (pool[i].first - pool[0].first) / p.temperature);
        sum += pr[i];
    }
    int keep = k;
    if (p.top_p < 1.0f) {
        double acc = 0;
        for (int i = 0; i < k; ++i) {
            acc += pr[i] / sum;
            if (acc >= p.top_p) { keep = i + 1; break; }
        }
    }
    double tot = 0;
    for (int i = 0; i < keep; ++i) tot += pr[i];
    double u = std::uniform_real_distribution<double>(0.0, tot)(rng);
    for (int i = 0; i < keep; ++i) {
        u -= pr[i];
        if (u <= 0) return pool[i].second;
    }
    return pool[keep - 1].second;
}

static inline float penalized(float v, float pen) { return v > 0 ? v / pen : v * pen; }

// From the whole vocabulary (reference path, and the fallback when the backend has no candidates).
static Token sample(const float * logits, int n_vocab, const GenParams & p, std::mt19937_64 & rng, const std::vector<Token> & recent) {
    if (p.temperature <= 0.0f) {
        return (Token) (std::max_element(logits, logits + n_vocab) - logits);
    }
    std::vector<std::pair<float, Token>> pool(n_vocab);
    for (int i = 0; i < n_vocab; ++i) pool[i] = {logits[i], i};
    if (p.repeat_penalty != 1.0f)
        for (Token t : recent) if (t >= 0 && t < n_vocab) pool[t].first = penalized(logits[t], p.repeat_penalty);
    return sample_pool(pool, p, rng);
}

// From the backend's candidates (computed on the GPU). The pool holds at least `k_pool` of the largest logits; a
// penalty only lowers logits, so the top_k after the penalty are in the pool as long as the pool has top_k
// entries that were not penalized. Returns -1 when that cannot be guaranteed.
static Token sample_candidates(const std::vector<Token> & ids, const std::vector<float> & vals, const GenParams & p, std::mt19937_64 & rng,
                               const std::vector<Token> & recent) {
    std::vector<std::pair<float, Token>> pool(ids.size());
    int untouched = 0;
    for (size_t i = 0; i < ids.size(); ++i) {
        float v = vals[i];
        bool hit = false;
        if (p.repeat_penalty != 1.0f) hit = std::find(recent.begin(), recent.end(), ids[i]) != recent.end();
        if (hit) v = penalized(v, p.repeat_penalty); else untouched++;
        pool[i] = {v, ids[i]};
    }
    if (untouched < std::min(p.top_k, (int) pool.size())) return -1;
    return sample_pool(pool, p, rng);
}

Token sample_logits(const float * logits, int n_vocab, const GenParams & p, std::mt19937_64 & rng) { return sample(logits, n_vocab, p, rng, {}); }
Token sample_candidates(const std::vector<Token> & ids, const std::vector<float> & vals, const GenParams & p, std::mt19937_64 & rng) {
    return sample_candidates(ids, vals, p, rng, {});
}

std::string time_parts_json(const Stats & s) {
    const double post_rest = s.post_step_s - s.post_account_s - s.post_history_s - s.token_choice_s - s.token_deliver_s;
    const double process = s.token_deliver_s - s.deliver_logits_s - s.capture_s - s.deliver_sample_s - s.callback_s - s.finish_s;
    char b[2048];
    std::snprintf(b, sizeof b,
                  "{\"post_account_s\":%.6f,\"post_history_s\":%.6f,\"token_choice_s\":%.6f,\"token_deliver_s\":%.6f,\"post_rest_s\":%.6f,"
                  "\"choice_candidates_s\":%.6f,\"choice_candidates_calls\":%llu,\"choice_argmax_s\":%.6f,\"choice_argmax_calls\":%llu,"
                  "\"choice_logits_s\":%.6f,\"choice_logits_calls\":%llu,\"host_sample_s\":%.6f,\"choice_thread_s\":%.6f,"
                  "\"choice_greedy_rows\":%llu,\"choice_candidate_rows\":%llu,\"choice_full_scan_rows\":%llu,\"choice_forced_rows\":%llu,"
                  "\"deliver_logits_s\":%.6f,\"deliver_logits_calls\":%llu,\"capture_s\":%.6f,\"capture_rows\":%llu,"
                  "\"deliver_sample_s\":%.6f,\"deliver_full_scan_rows\":%llu,\"callback_s\":%.6f,\"callback_calls\":%llu,"
                  "\"finish_s\":%.6f,\"finishes\":%llu,\"token_process_s\":%.6f,\"plan_rest_s\":%.6f}",
                  s.post_account_s, s.post_history_s, s.token_choice_s, s.token_deliver_s, post_rest,
                  s.choice_candidates_s, (unsigned long long) s.choice_candidates_calls, s.choice_argmax_s, (unsigned long long) s.choice_argmax_calls,
                  s.choice_logits_s, (unsigned long long) s.choice_logits_calls, s.host_sample_s, s.choice_thread_s,
                  (unsigned long long) s.choice_greedy_rows, (unsigned long long) s.choice_candidate_rows, (unsigned long long) s.choice_full_scan_rows,
                  (unsigned long long) s.choice_forced_rows,
                  s.deliver_logits_s, (unsigned long long) s.deliver_logits_calls, s.capture_s, (unsigned long long) s.capture_rows,
                  s.deliver_sample_s, (unsigned long long) s.deliver_full_scan_rows, s.callback_s, (unsigned long long) s.callback_calls,
                  s.finish_s, (unsigned long long) s.finishes, process, s.step_plan_s - s.rotate_s - s.defrag_s);
    return b;
}

// A context that asked for logits got them: pick its next token and decide whether the job goes on.
// Called from step() only, after the decode call: the timers here are parts of Stats::token_deliver_s.
void Scheduler::on_logits(Ctx & c, const float * logits, Token presampled) {
    Job & j = *c.job;
    const int n_vocab = eng_.n_vocab();
    const auto now = Clock::now();

    if (j.p.capture_topk != 0) st_.capture_rows++;
    if (j.p.capture_topk < 0) {
        StepCapture cap;
        cap.logits.assign(logits, logits + n_vocab);
        j.r.capture.push_back(std::move(cap));
    } else if (j.p.capture_topk > 0) {
        const int k = std::min(j.p.capture_topk, n_vocab);
        std::vector<int> idx(n_vocab);
        for (int i = 0; i < n_vocab; ++i) idx[i] = i;
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return logits[a] > logits[b]; });
        StepCapture cap;
        for (int i = 0; i < k; ++i) {
            cap.ids.push_back(idx[i]);
            cap.logits.push_back(logits[idx[i]]);
        }
        j.r.capture.push_back(std::move(cap));
    }
    if (j.p.capture_topk != 0) st_.capture_s += seconds_since(now);

    Token t;
    const bool forced = !j.p.forced.empty();
    if (forced) {
        t = j.p.forced[j.forced_i++];
    } else if (presampled >= 0) {
        t = presampled;
    } else {
        const auto t_s = Clock::now();
        t = sample(logits, n_vocab, j.p, j.rng, {});
        st_.deliver_sample_s += seconds_since(t_s);
        st_.deliver_full_scan_rows++;
    }

    if (j.r.tokens.empty()) {
        j.r.ttft = std::chrono::duration<double>(now - j.t_submit).count();
        st_.ttft.add(j.r.ttft);
    } else {
        j.r.itl_ms.push_back(std::chrono::duration<float, std::milli>(now - j.t_last).count());
    }
    j.t_last = now;
    j.r.tokens.push_back(t);
    c.run_tokens++;
    st_.decode_tokens++;
    if (c.acct) c.acct->decode_tokens++;
    generated_.fetch_add(1, std::memory_order_relaxed);

    // the emitted token is part of the logical history whether or not the job continues
    c.pending.clear();
    c.pend_i = 0;
    c.pending.push_back(t);

    StopReason why = StopReason::None;
    if (forced && j.forced_i >= j.p.forced.size()) {
        why = StopReason::ForcedEnd;
    } else if (!forced && !j.p.ignore_eog && eng_.is_eog(t)) {
        why = StopReason::Eog;
    } else if (std::find(j.p.stop_tokens.begin(), j.p.stop_tokens.end(), t) != j.p.stop_tokens.end()) {
        why = StopReason::StopToken;
    } else if ((int) j.r.tokens.size() >= j.p.max_tokens) {
        why = StopReason::MaxTokens;
    }
    if (j.p.on_token) {
        const auto t_cb = Clock::now();
        const bool go_on = j.p.on_token(t);
        st_.callback_s += seconds_since(t_cb);
        st_.callback_calls++;
        if (!go_on && why == StopReason::None) why = StopReason::Callback;
    }
    if (why != StopReason::None) {
        const auto t_fin = Clock::now();
        finish(c, why);
        st_.finish_s += seconds_since(t_fin);
        st_.finishes++;
    } else {
        c.decoding = true;
    }
}

// One batch: the next token of every decoding context, then prefill chunks in priority order.
// With per-sequence KV streams the backend evaluates one run of consecutive sequence ids per forward pass, and a
// pass costs about 18 ms before the first token. An idle context (waiting for a tool or a subagent), a parked
// snapshot or a free id in the middle of the active ones therefore costs a whole extra pass on every step. When
// such a gap has lasted `defrag_after` steps, the highest active sequence is moved into it: a copy on the GPU,
// the same operation as a fork, after which the context continues under the new id.
void Scheduler::defragment() {
    if (eng_.config().kv_unified || cfg_.defrag_after <= 0) return;
    std::vector<Ctx *> act;
    for (auto & kv : ctxs_) {
        Ctx & c = *kv.second;
        if (c.job && c.job->admitted && !c.paused && (c.decoding || c.n_pending() > 0)) act.push_back(&c);
    }
    if (act.size() < 2) { frag_steps_ = 0; return; }
    std::sort(act.begin(), act.end(), [](const Ctx * a, const Ctx * b) { return a->seq < b->seq; });
    int hole = -1;
    for (size_t i = 1; i < act.size() && hole < 0; ++i) {
        if (act[i]->seq != act[i - 1]->seq + 1) hole = act[i - 1]->seq + 1;
    }
    if (hole < 0) { frag_steps_ = 0; return; }
    if (++frag_steps_ < cfg_.defrag_after) return;

    const auto t = Clock::now();
    auto move = [&](int & seq, int64_t len, int to) {
        if (len > 0) copy_seq(seq, to);
        drop_seq(seq);
        seq = to;
    };
    if (!free_seqs_.count(hole)) {
        // somebody idle lives in the gap: send it to the far end first
        if (free_seqs_.empty() || *free_seqs_.rbegin() < hole) { frag_steps_ = 0; return; }
        const int far = *free_seqs_.rbegin();
        free_seqs_.erase(far);
        bool moved = false;
        for (auto & kv : ctxs_) {
            if (kv.second->seq == hole) {
                tier_flush(*kv.second);
                move(kv.second->seq, kv.second->len, far);
                kv.second->tier0 = eng_.seq_tier(kv.second->seq);
                moved = true;
                break;
            }
        }
        for (auto & sn : snaps_) {
            if (!moved && sn->seq == hole) { move(sn->seq, sn->len, far); moved = true; break; }
        }
        if (!moved) { free_seqs_.insert(far); frag_steps_ = 0; return; }
        st_.relocations++;
    }
    Ctx * top = act.back();
    if (top->seq > hole && free_seqs_.count(hole)) {
        free_seqs_.erase(hole);
        tier_flush(*top);
        move(top->seq, top->len, hole);
        top->tier0 = eng_.seq_tier(top->seq);
        st_.relocations++;
    }
    st_.relocation_s += seconds_since(t);
    frag_steps_ = cfg_.defrag_after - 1;                         // if another gap remains, close it on the next step
}

int Scheduler::current_width() const {
    int w = cfg_.max_active > 0 ? cfg_.max_active : 0;
    if (cfg_.target_itl_ms > 0) {
        int fit = 8;                                             // until the fit has data: a cautious start
        const double den = fit_n_ * fit_sxx_ - fit_sx_ * fit_sx_;
        if (fit_n_ > 4 && den > 1e-6) {
            const double b = (fit_n_ * fit_sxy_ - fit_sx_ * fit_sy_) / den;
            const double a = (fit_sy_ - b * fit_sx_) / fit_n_;
            fit = b > 1e-3 ? (int) ((cfg_.target_itl_ms - a) / b) : eng_.config().n_seq_max;
        } else if (fit_n_ > 0) {
            // one width seen so far: probe upwards while the observed step is under the target
            const double mean_y = fit_sy_ / fit_n_, mean_x = fit_sx_ / fit_n_;
            fit = mean_y < cfg_.target_itl_ms ? (int) mean_x + 4 : std::max(1, (int) mean_x - 2);
        }
        fit = std::max(1, std::min(fit, eng_.config().n_seq_max));
        w = w > 0 ? std::min(w, fit) : fit;
    }
    return w;
}

// Rotation. Decides which contexts take part in the next step when not all of them fit on the GPU together; see
// SchedConfig::rotate_quantum_s. It only sets seated / parked and starts transfers: no token is evaluated here, and a
// parked context keeps everything (history, positions, recurrent state on one tier or another, sampler).
void Scheduler::rotate() {
    const auto now = Clock::now();
    auto secs = [](Clock::duration d) { return std::chrono::duration<double>(d).count(); };
    const int gen_cap = cfg_.kv_commit_gen >= 0 ? cfg_.kv_commit_gen : INT32_MAX;
    auto need_of = [&](const Ctx & c) {
        const int gen_left = c.job->prefill_only ? 0 : std::max(0, std::min(gen_cap, c.job->p.max_tokens - (int) c.job->r.tokens.size()));
        return c.decoding ? std::max(1, gen_left) : (int) c.n_pending() + gen_left;
    };
    std::vector<Ctx *> seated, queue, fresh;
    Ctx * incoming = nullptr;
    const int seats = eng_.state_seats();
    int n_seated = 0;
    for (auto & kv : ctxs_) n_seated += kv.second->job && !kv.second->paused && kv.second->seated;
    for (auto & kv : ctxs_) {
        Ctx & c = *kv.second;
        if (!c.job || c.paused || !c.job->admitted) continue;
        if (c.seated && c.mem_wait && n_seated > 1) {            // alone: the step's own handling applies (an error if it cannot fit at all)
            // the running set outgrew the GPU and the step set this one aside: it queues like the others instead of
            // waiting for somebody's turn to end, and its pages make room
            c.mem_wait = false;
            c.seated = false, c.parked = true, c.park_since = now;
            st_.parks++;
            eng_.evict(c.seq);
        }
        if (c.seated) seated.push_back(&c);
        else if (c.parked) { queue.push_back(&c); if (c.incoming) incoming = &c; }
        else fresh.push_back(&c);
    }
    std::sort(seated.begin(), seated.end(), [](const Ctx * a, const Ctx * b) { return a->run_since != b->run_since ? a->run_since < b->run_since : a->id < b->id; });
    std::sort(queue.begin(), queue.end(), [](const Ctx * a, const Ctx * b) { return a->park_since != b->park_since ? a->park_since < b->park_since : a->id < b->id; });
    std::sort(fresh.begin(), fresh.end(), [](const Ctx * a, const Ctx * b) { return a->job->t_submit != b->job->t_submit ? a->job->t_submit < b->job->t_submit : a->id < b->id; });
    queue.insert(queue.end(), fresh.begin(), fresh.end());       // those that waited come before those that just arrived
    auto seat = [&](Ctx * c) {
        if (c->parked) {
            const double w = secs(now - c->park_since);
            st_.park_wait_s += w;
            st_.park_wait_max_s = std::max(st_.park_wait_max_s, w);
            st_.park_wait.add(w);
        }
        c->parked = false, c->incoming = 0, c->seated = true, c->run_since = now, c->run_tokens = 0;
        seated.push_back(c);
    };
    auto park = [&](Ctx * c) {
        if (!c->parked) { c->parked = true; c->park_since = now; st_.parks++; }
        c->seated = false;
    };
    auto fits = [&](const std::vector<Ctx *> & set, Ctx * extra) {
        std::vector<int> seqs, need;
        for (Ctx * c : set) seqs.push_back(c->seq), need.push_back(need_of(*c));
        if (extra) seqs.push_back(extra->seq), need.push_back(need_of(*extra));
        if (seats > 0 && (int) seqs.size() > seats) return false;        // one recurrent state on the GPU per seated context
        return eng_.kv_fits(seqs, need);
    };
    auto pages_fit = [&](const std::vector<Ctx *> & set, Ctx * extra) {  // the positional pages alone
        std::vector<int> seqs, need;
        for (Ctx * c : set) seqs.push_back(c->seq), need.push_back(need_of(*c));
        if (extra) seqs.push_back(extra->seq), need.push_back(need_of(*extra));
        return eng_.kv_fits(seqs, need);
    };
    // A context a place was made for: it joins when its pages have room without a wait (the copies of those that
    // left run beside the steps), one step after its own copies were started; after 2 s it joins regardless.
    if (incoming) {
        if (seated.empty()) {
            seat(incoming);                                      // nobody is running: nothing to overlap with, the step brings it back
        } else if (incoming->incoming == 2) {
            seat(incoming);
        } else if (incoming->len == 0 || eng_.prefetch_if_free(incoming->seq)) {
            incoming->incoming = 2;
        } else if (secs(now - incoming->incoming_since) > 2.0) {
            st_.seats_blocking++;
            seat(incoming);
        }
        if (!incoming->seated) {                                 // nobody else is seated ahead of it meanwhile
            for (Ctx * c : queue) park(c);
            st_.parked_now = (int) queue.size();
            return;
        }
        queue.erase(std::find(queue.begin(), queue.end(), incoming));
    }
    size_t qi = 0;
    for (; qi < queue.size(); ++qi) {                            // in order, while they fit beside the seated ones
        if (!fits(seated, queue[qi])) break;
        seat(queue[qi]);
    }
    if (qi < queue.size() && seated.empty()) seat(queue[qi++]);  // alone and too large: the step reports it, waiting cannot help
    if (qi < queue.size()) {
        Ctx * head = queue[qi];
        const double quantum = cfg_.rotate_quantum_s;
        // state seats without a quantum of either kind: 64 generated tokens (nobody may keep a seat for ever)
        const int quantum_tok = cfg_.rotate_quantum_tokens > 0 || quantum > 0 || seats == 0 ? cfg_.rotate_quantum_tokens : 64;
        // without a time quantum the bound on waiting is 60 s unless one is given (a context evaluating a long prompt generates nothing)
        const double max_wait = cfg_.rotate_max_wait_s > 0 ? cfg_.rotate_max_wait_s : quantum > 0 ? 4 * quantum : 60.0;
        const double waited = head->parked ? secs(now - head->park_since) : 0;
        // those that have had their quantum leave, longest-running first, only as many as the head of the queue needs
        std::vector<Ctx *> stay = seated, out;
        bool ok = false;
        for (Ctx * v : seated) {
            const bool had = (quantum > 0 && secs(now - v->run_since) >= quantum) || (quantum_tok > 0 && v->run_tokens >= quantum_tok);
            if (!had && waited < max_wait) continue;
            out.push_back(v);
            stay.erase(std::find(stay.begin(), stay.end(), v));
            if (fits(stay, head)) { ok = true; break; }
        }
        if (ok) {
            // short of seats only (the pages of everybody fit): the states leave, the pages stay
            const bool state_only = seats > 0 && pages_fit(seated, head);
            for (Ctx * v : out) {
                park(v);
                if (state_only) eng_.evict_state(v->seq), st_.seat_state_evictions++;
                else eng_.evict(v->seq);                         // its pages start leaving now, beside the next steps
            }
            seated = stay;
            st_.rotations++;
            st_.rotated_out += out.size();
            if (seated.empty()) {
                seat(head);                                      // everybody left for it: it runs at once (a step with nobody in it would put the scheduler to sleep)
                ++qi;
            } else {
                park(head);
                head->incoming = 1, head->incoming_since = now;
            }
        }
    }
    for (; qi < queue.size(); ++qi) park(queue[qi]);
    int n = 0;
    for (auto & kv : ctxs_) n += kv.second->job && kv.second->parked;
    st_.parked_now = n;
}

bool Scheduler::step() {
    const auto t_enter = Clock::now();                           // time split only (Stats::step_plan_s)
    ++pfx_vtick_;                                                // the virtual clock of the single-flight bound: one pass, one second
    test_stalled_ = false;
    // contexts set aside for memory come back when the pool has more room than when they left, or when nothing
    // else is running that could free any
    {
        const int64_t free_now = eng_.kv_free_positions();
        st_.kv_free = free_now;
        int waiting = 0, active = 0;
        for (auto & kv : ctxs_) {
            Ctx & c = *kv.second;
            if (!c.job || c.paused) continue;
            if (c.mem_wait && free_now > c.mem_wait_free + 256) c.mem_wait = false;
            (c.mem_wait ? waiting : active)++;
        }
        if (waiting > 0 && active == 0) {
            // nobody is left to free memory: let the smallest one try; if it fails again it is an error (below)
            Ctx * small = nullptr;
            for (auto & kv : ctxs_) {
                Ctx & c = *kv.second;
                if (c.job && !c.paused && c.mem_wait && (!small || c.len + (int) c.n_pending() < small->len + (int) small->n_pending())) small = &c;
            }
            if (small) { small->mem_wait = false; small->mem_wait_free = -1; }
        }
        st_.mem_waiting = waiting;
    }
    // admission: fill the free places in priority order, oldest first
    {
        const int width = current_width();
        int running = 0;
        std::vector<Ctx *> waiting;
        for (auto & kv : ctxs_) {
            Ctx & c = *kv.second;
            if (!c.job) continue;
            if (c.job->admitted) running += c.paused ? 0 : 1;
            else if (!c.paused) waiting.push_back(&c);
        }
        // HOUSHO_PREFIX_WAIT=1 (default 0), single-flight evaluation of a shared prefix: a new context whose prompt starts
        // with a prefix that another context is evaluating right now for a snapshot (GenParams::cache_prefix) is not
        // admitted until that snapshot is parked; it then starts from the snapshot (try_reuse: a fork, pages shared, copy
        // on write) exactly as if it had been submitted later. Without it, contexts submitted together each evaluate
        // the whole prefix.
        //   key       the exact token sequence from position 0 (only empty contexts take part; a hash finds the creator,
        //             the tokens are then compared one by one, and try_reuse compares them again with the snapshot).
        //             One scheduler serves one model, so the model is part of the key by construction.
        //   creator   the first such context of a pass. If it ends before the snapshot exists (cancelled, error, token
        //             limit inside the prefix), is paused or is set aside for memory, it no longer counts as in flight
        //             and the oldest waiter becomes the creator in the next pass (prefix_wait_takeovers).
        //   bounded   a waiter held longer than HOUSHO_PREFIX_WAIT_MAX_S (60) goes on alone (prefix_wait_timeouts); when
        //             a snapshot could not be parked (no free sequence, max_snapshots 0) the waiters of that prefix all go
        //             at once, as without the switch, and the prefix is not waited for again for 5 s
        //             (prefix_wait_unshared) - otherwise they would evaluate it one after another.
        // ownership (2026-12-26). All of this runs on the scheduler thread, inside one pass, so every transition is atomic:
        //   one creator   in_flight has one entry per (scope, tokens, length); a deposed creator is not entered
        //   takeover      creator ended, paused or out of memory: the OLDEST waiter is not held in the next pass and is
        //                 entered as the creator in that same pass; every waiter behind it sees it and stays held
        //   handover      (progress bound) the creator is admitted but did not advance for HOUSHO_PREFIX_WAIT_MAX_S: it
        //                 is deposed and exactly one waiter - the first that notices - becomes the creator; the others
        //                 go on waiting, now measured against the new creator (prefix_wait_handovers)
        //   epoch         pfx_epoch_ counts the creators of a prefix; a park failure reported by a former creator is
        //                 ignored (prefix_wait_stale_reports). A SNAPSHOT parked by a former creator is not a stale
        //                 notification: it is the same tokens in the same scope and is reused like any other.
        //   no waiters    the creator evaluates the prefix for its own job; if it and every waiter are cancelled, no
        //                 job is left and nothing more is evaluated.
        if (pfx_wait_ && !waiting.empty()) {
            const auto now = pfx_now();
            std::map<std::pair<uint64_t, int>, const Ctx *> in_flight;
            for (auto & kv : ctxs_) {
                const Ctx & o = *kv.second;
                if (o.job && o.job->admitted && !o.paused && !o.mem_wait && !o.pfx_deposed && o.snapshot_at > 0 && o.pfx_len == o.snapshot_at && o.pfx_toks) in_flight.insert({{o.pfx_key, o.pfx_len}, &o});
            }
            for (auto it = pfx_failed_.begin(); it != pfx_failed_.end();) it = seconds_since(it->second) > 5.0 ? pfx_failed_.erase(it) : std::next(it);
            std::sort(waiting.begin(), waiting.end(), [](const Ctx * a, const Ctx * b) { return a->job->t_submit < b->job->t_submit; });
            std::vector<Ctx *> go;
            for (Ctx * c : waiting) {
                if (c->pfx_alone || c->len != 0 || c->pend_i != 0 || c->snapshot_at <= 0 || (int) c->pending.size() <= c->snapshot_at) { go.push_back(c); continue; }
                if (c->pfx_len != c->snapshot_at || !c->pfx_toks) {
                    uint64_t h = c->scope ? mix(mix(0x5c09e5c09e5c09e5ull, (Token) (c->scope >> 32)), (Token) c->scope) : 0;   // another scope is another prefix
                    for (int i = 0; i < c->snapshot_at; ++i) h = mix(h, c->pending[(size_t) i]);
                    c->pfx_key = h, c->pfx_len = c->snapshot_at;
                    c->pfx_toks = std::make_shared<const std::vector<Token>>(c->pending.begin(), c->pending.begin() + c->snapshot_at);
                }
                const std::pair<uint64_t, int> key{c->pfx_key, c->pfx_len};
                auto f = in_flight.find(key);
                bool hold = false;
                if (f != in_flight.end()) {
                    const Ctx & l = *f->second;
                    if (c->pfx_same != l.pfx_toks && *c->pfx_toks == *l.pfx_toks) c->pfx_same = l.pfx_toks;
                    hold = c->pfx_same == l.pfx_toks && c->scope == l.scope;           // same hash, other tokens: not the same prefix, it goes on its own
                    if (hold && l.pfx_virtual) const_cast<Ctx &>(l).pfx_virtual = false;   // exactly its prefix is wanted: it parks it after all
                }
                // HOUSHO_PREFIX_AUTO_LCP: nobody is creating THIS prefix, but a creator of another prefix in the same scope
                // has not yet reached the point up to which the two are the same tokens (the longest such point wins).
                // That creator is asked to park there as well, and this context is held until it has: it then starts
                // from that snapshot and is the creator of its own prefix for the rest. No boundary was declared there.
                // The wait is bounded like every other (the other creator's progress); a context is never held for a
                // creator that is already past the common part.
                const Ctx * peer = nullptr;
                int peer_lcp = 0;
                if (pfx_auto_lcp_ && f == in_flight.end() && !c->auto_off) {
                    for (const auto & e : in_flight) {
                        const Ctx & o = *e.second;
                        if (o.scope != c->scope || !o.pfx_toks || o.pfx_toks == c->pfx_toks) continue;
                        auto li = c->lcp.find(o.pfx_toks.get());
                        if (li == c->lcp.end()) {
                            const auto & a = *c->pfx_toks; const auto & b = *o.pfx_toks;
                            size_t k = 0;
                            while (k < a.size() && k < b.size() && a[k] == b[k]) ++k;
                            li = c->lcp.insert({o.pfx_toks.get(), (int) k}).first;
                        }
                        const int l = li->second;
                        if (l >= pfx_auto_min_ && l < c->pfx_len && o.len < l && l > peer_lcp) peer = &o, peer_lcp = l;
                    }
                    if (peer) {
                        if (peer_lcp != peer->snapshot_at) const_cast<Ctx *>(peer)->auto_snap.insert(peer_lcp);
                        else const_cast<Ctx *>(peer)->pfx_virtual = false;
                        hold = true;
                        if (c->pfx_waited && pfx_wait_max_s_ > 0 && std::chrono::duration<double>(now - std::max(c->pfx_since, peer->pfx_progress)).count() > pfx_wait_max_s_) {
                            hold = false, c->auto_off = true;   // the other creator stands still: this one creates its prefix itself
                            st_.prefix_auto_giveups++;
                        } else if (!c->auto_held) c->auto_held = true, st_.prefix_auto_waits++;
                    }
                }
                if (peer) {
                } else if (hold && pfx_failed_.count(key)) {
                    hold = false, c->pfx_alone = true;
                    st_.prefix_wait_unshared++;
                } else if (hold && c->pfx_waited && pfx_wait_max_s_ > 0 && pfx_wait_progress_ && !pfx_old_takeover_ &&
                           std::chrono::duration<double>(now - std::max(c->pfx_since, f->second->pfx_progress)).count() > pfx_wait_max_s_) {
                    // the creator stands still: it loses the creation right, and this waiter - only this one - takes it
                    // (below it is entered in in_flight, so the waiters behind it in this pass are held for IT)
                    const_cast<Ctx *>(f->second)->pfx_deposed = true;
                    in_flight.erase(f);
                    f = in_flight.end();
                    hold = false;
                    st_.prefix_wait_handovers++;
                } else if (hold && c->pfx_waited && pfx_wait_max_s_ > 0 &&
                           std::chrono::duration<double>(now - (pfx_wait_progress_ ? std::max(c->pfx_since, f->second->pfx_progress) : c->pfx_since)).count() > pfx_wait_max_s_) {
                    // (HOUSHO_PREFIX_WAIT_PROGRESS=1: the bound counts from the creator's last evaluated pass, so a long
                    // prefix that is advancing is waited for and only a creator that stands still is given up on)
                    hold = false, c->pfx_alone = true;
                    st_.prefix_wait_timeouts++;
                }
                if (hold) {
                    // (the parked snapshots are not tried while it is held: a shorter one would be taken, the context
                    // would no longer be empty and could not start from the one it waits for)
                    if (!c->pfx_waited) c->pfx_waited = true, c->pfx_since = now, st_.prefix_waits++;
                    continue;                                   // stays unadmitted; looked at again in the next pass
                }
                bool reused = false, partial = false;
                if (c->pfx_gen != snap_gen_) {                  // a snapshot was parked since this one was last looked at
                    c->pfx_gen = snap_gen_;
                    if (try_reuse(*c, c->pending)) {
                        reused = true;
                        c->job->r.n_prompt_cached = c->len;
                        st_.snapshot_hits++, st_.snapshot_misses -= st_.snapshot_misses > 0 ? 1 : 0;
                        if (c->pfx_waited && c->len >= c->snapshot_at) st_.prefix_wait_hits++;
                        st_.cached_tokens += c->len;
                        if (c->acct) c->acct->cached_tokens += (uint64_t) c->len;
                        c->pending.erase(c->pending.begin(), c->pending.begin() + c->len);
                        if (c->snapshot_at <= c->len) c->snapshot_at = -1;
                        // (a shorter snapshot: it evaluates the rest itself and parks it, but is not a creator others wait
                        // for - unless HOUSHO_PREFIX_AUTO_LCP: then it stays the creator of its prefix for the rest)
                        if (pfx_auto_lcp_ && c->snapshot_at > c->len && f == in_flight.end()) reused = false, partial = true;
                        else c->pfx_len = 0, c->pfx_toks.reset();
                    }
                }
                if (pfx_diag_ && c->pfx_toks && c->len < c->pfx_len) {
                    // diagnostics: which rows of the declared prefix does it evaluate that another sequence holds or held
                    const auto & mine = *c->pfx_toks;
                    int best = c->len, cause = -1, short_l = 0, ahead = 0;   // cause: 0 late, 1 overlap, 2 evicted, 3 gave up
                    auto common = [&mine](const std::vector<Token> & b) {
                        size_t k = 0;
                        while (k < mine.size() && k < b.size() && mine[k] == b[k]) ++k;
                        return (int) k;
                    };
                    for (const auto & kv2 : ctxs_) {
                        const Ctx & o = *kv2.second;
                        if (&o == c || o.scope != c->scope || !o.pfx_toks || o.pfx_toks == c->pfx_toks || !o.job || !o.job->admitted) continue;
                        const int full = common(*o.pfx_toks);
                        if (full >= pfx_auto_min_) ahead = std::max(ahead, full);      // ... and what it is going to evaluate of it
                        const int l = std::min(full, o.len);                         // what it has evaluated of the common beginning
                        if (l < pfx_auto_min_) { short_l = std::max(short_l, l); continue; }
                        if (l > best) best = l, cause = c->auto_off ? 3 : 0;
                    }
                    for (const auto & sn : snaps_) {
                        if (sn->scope != c->scope) continue;
                        Ctx tmp;
                        tmp.tail = sn->tail, tmp.len = sn->len;
                        const int l = common(collect(tmp));
                        if (l < pfx_auto_min_) { short_l = std::max(short_l, l); continue; }
                        if (l > best) best = l, cause = 1;
                    }
                    if (!evicted_.empty()) {
                        std::vector<uint64_t> h(mine.size() + 1, 0);
                        for (size_t i = 0; i < mine.size(); ++i) h[i + 1] = mix(h[i], mine[i]);
                        for (const Evicted & e : evicted_) if (e.scope == c->scope && e.len <= (int) mine.size() && h[(size_t) e.len] == e.hash && e.len > best) best = e.len, cause = 2;
                    }
                    const uint64_t rows = (uint64_t) (best - c->len);
                    if (cause == 0) st_.prefix_miss_late_rows += rows;
                    if (cause == 1) st_.prefix_miss_overlap_rows += rows;
                    if (cause == 2) st_.prefix_miss_evicted_rows += rows;
                    if (cause == 3) st_.prefix_miss_gaveup_rows += rows;
                    if (ahead > best) st_.prefix_miss_concurrent_rows += (uint64_t) (ahead - best);
                    if (cause < 0 && short_l > c->len) st_.prefix_miss_short_rows += (uint64_t) (short_l - c->len);
                    if (cause >= 0 || short_l > c->len || ahead > best) st_.prefix_miss_contexts++;
                }
                if (c->pfx_waited) {
                    if (!reused && !partial && !c->auto_held && f == in_flight.end() && !pfx_failed_.count(key)) st_.prefix_wait_takeovers++;
                    pfx_wait_end(*c), c->pfx_waited = false;
                }
                c->auto_held = false;
                if (!reused && f == in_flight.end()) {
                    in_flight.insert({key, c});                 // the creator for the ones behind it in this pass
                    // its progress counts from now: without this the waiters behind a takeover compared their wait with
                    // the new creator's submission time and all gave up at once (found on the GPU, 2026-12-26)
                    c->pfx_progress = pfx_old_takeover_ ? c->job->t_submit : now;
                    c->pfx_deposed = false;
                    c->pfx_epoch = ++pfx_epoch_[key];
                }
                go.push_back(c);
            }
            waiting.swap(go);
        }
        if (width <= 0) {
            for (Ctx * c : waiting) c->job->admitted = true, c->touch = t_enter;   // touch: the waiting bound of the row selection counts from admission
        } else if (running < width && !waiting.empty()) {
            std::sort(waiting.begin(), waiting.end(), [](const Ctx * a, const Ctx * b) {
                if (a->job->p.priority != b->job->p.priority) return a->job->p.priority > b->job->p.priority;
                return a->job->t_submit < b->job->t_submit;
            });
            for (Ctx * c : waiting) {
                if (running >= width) break;
                c->job->admitted = true;
                c->touch = t_enter;
                running++;
            }
        }
    }
    tier_update(t_enter);
    if (tiers_ && eng_.kv_tiered()) tier_place(t_enter, 0);
    const auto t_rot = Clock::now();
    if (((cfg_.rotate_quantum_s > 0 || cfg_.rotate_quantum_tokens > 0) && eng_.kv_tiered()) || eng_.state_seats() > 0) rotate();
    const auto t_defrag = Clock::now();
    defragment();
    {
        const auto t_planned = Clock::now();
        st_.rotate_s += std::chrono::duration<double>(t_defrag - t_rot).count();
        st_.defrag_s += std::chrono::duration<double>(t_planned - t_defrag).count();
    }
    std::vector<Engine::Item> items;
    struct Part { Ctx * c; int first; int n; };
    std::vector<Part> parts;
    const int n_batch = eng_.config().n_batch;

    // Decoders go first, in increasing sequence id: with per-sequence KV streams the backend only packs a run of
    // consecutive sequence ids into one forward pass, so the order of the batch decides how many passes it takes.
    int n_decode = 0;
    std::vector<Ctx *> pre, order;
    for (auto & kv : ctxs_) order.push_back(kv.second.get());
    std::sort(order.begin(), order.end(), [](const Ctx * a, const Ctx * b) { return a->seq < b->seq; });
    Ctx * only = nullptr;                                        // deterministic mode: the one context of this pass
    if (cfg_.deterministic) {
        for (Ctx * cp : order) {
            if (!cp->job || cp->paused || !cp->job->admitted || cp->parked || cp->mem_wait || (!cp->decoding && cp->n_pending() == 0)) continue;
            if (!only || cp->last_served < only->last_served || (cp->last_served == only->last_served && cp->id < only->id)) only = cp;
        }
    }
    // row selection (RowPol); off: sit_out is false everywhere. rp_skip_once_: the plan of the last call left a pass
    // without rows although contexts were runnable (its first choice was then held back for memory): this pass is
    // built without a plan, so that the scheduler never sleeps on work it could do.
    const bool rp_on = rp_.on && !cfg_.deterministic && !rp_skip_once_;
    rp_skip_once_ = false;
    if (rp_on) plan_rows(order);
    for (Ctx * cp : order) {
        Ctx & c = *cp;
        c.logits_item = -1;
        if (!c.job || c.paused || !c.job->admitted || c.mem_wait || c.parked) continue;
        if (cfg_.deterministic && cp != only) continue;
        if (rp_on && c.sit_out) continue;
        if (c.decoding) {
            c.logits_item = (int) items.size();
            parts.push_back({&c, (int) items.size(), 1});
            items.push_back({c.pending[c.pend_i], c.len, c.seq, true});
            n_decode++;
        } else if (c.n_pending() > 0) {
            if (c.stall_left > 0) { --c.stall_left, test_stalled_ = true; continue; }   // test_stall(): stands still, stays admitted
            pre.push_back(&c);
        }
    }

    int n_prefill = 0;
    if (pre.empty()) st_.mem_deferred = 0;
    if (!pre.empty()) {
        if (pol_.kind == PolAdaptive && !cfg_.deterministic) {
            // value density: tokens a prompt unlocks per row still to evaluate, raised with the time it has waited; a
            // prompt past the waiting bound goes first, oldest first
            const auto now = Clock::now();
            const double gen = pol_gen_, bound = pol_.p2;
            auto key = [now, gen, bound](const Ctx * c) {
                const double w = std::chrono::duration<double>(now - c->job->t_submit).count();
                return w >= bound ? 1e12 + w : gen / (double) std::max<size_t>(1, c->n_pending()) * (1.0 + w / bound);
            };
            std::sort(pre.begin(), pre.end(), [&key](const Ctx * a, const Ctx * b) {
                if (a->job->p.priority != b->job->p.priority) return a->job->p.priority > b->job->p.priority;
                const double ka = key(a), kb = key(b);
                if (ka != kb) return ka > kb;
                return a->id < b->id;
            });
        } else if (cfg_.prefill_policy == 1) {
            const auto now = Clock::now();
            const double age = cfg_.prefill_age_s;
            std::sort(pre.begin(), pre.end(), [now, age](const Ctx * a, const Ctx * b) {
                if (a->job->p.priority != b->job->p.priority) return a->job->p.priority > b->job->p.priority;
                const bool oa = std::chrono::duration<double>(now - a->job->t_submit).count() > age;
                const bool ob = std::chrono::duration<double>(now - b->job->t_submit).count() > age;
                if (oa != ob) return oa;                         // nobody waits for ever behind shorter prompts
                if (oa && a->job->t_submit != b->job->t_submit) return a->job->t_submit < b->job->t_submit;
                if (a->n_pending() != b->n_pending()) return a->n_pending() < b->n_pending();
                return a->id < b->id;
            });
        } else {
        std::sort(pre.begin(), pre.end(), [](const Ctx * a, const Ctx * b) {
            if (a->job->p.priority != b->job->p.priority) return a->job->p.priority > b->job->p.priority;
            if (a->last_served != b->last_served) return a->last_served < b->last_served;
            return a->id < b->id;
        });
        }
        // Memory commitment. A prompt takes part only if the pool can hold all that is left of it, and the
        // generation counted for it, together with the contexts already in this step and the prompts ahead of it.
        // Prompts that would only fit in part are held back whole: several half-evaluated prompts that fill the
        // pool between them can never finish (each waits for pages the others hold), which is how six prompts in a
        // pool for three used to wait for ever. Prompts that have started hold pages already and are counted first.
        {
            const int gen_cap = cfg_.kv_commit_gen >= 0 ? cfg_.kv_commit_gen : INT32_MAX;
            auto gen_left = [&](const Ctx & c) {
                if (c.job->prefill_only) return 0;
                return std::max(0, std::min(gen_cap, c.job->p.max_tokens - (int) c.job->r.tokens.size()));
            };
            std::vector<int> seqs, need;
            for (const Part & p : parts) seqs.push_back(p.c->seq), need.push_back(std::max(1, gen_left(*p.c)));
            std::vector<Ctx *> by_commit = pre, fit;
            std::stable_partition(by_commit.begin(), by_commit.end(), [](const Ctx * c) { return c->job->scheduled; });
            int held = 0;
            for (Ctx * c : by_commit) {
                seqs.push_back(c->seq), need.push_back((int) c->n_pending() + gen_left(*c));
                const bool ok = eng_.kv_fits(seqs, need);
                if (!ok) {
                    seqs.pop_back(), need.pop_back();
                    if (!c->mem_deferred) { st_.mem_defers++; if (c->acct) c->acct->mem_defers++; }
                    held++;
                }
                c->mem_deferred = !ok;
            }
            st_.mem_deferred = held;
            if (held == (int) pre.size() && n_decode == 0) {
                // Nothing is running that could end and nothing else can be evaluated: the first prompt does not
                // fit beside the memory that idle contexts hold. Waiting cannot change that; it is an explicit error.
                by_commit.front()->mem_deferred = false;
                finish(*by_commit.front(), StopReason::Error, "KV cache is full");
                st_.step_plan_s += seconds_since(t_enter);
                return true;
            }
            for (Ctx * c : pre) if (!c->mem_deferred) fit.push_back(c);
            pre.swap(fit);
        }
    }
    if (!pre.empty()) {
        int budget = std::min(n_batch - (int) items.size(), n_decode > 0 ? cfg_.prefill_chunk : n_batch);
        if (cfg_.prefill_max > 0) budget = std::min(budget, cfg_.prefill_max);
        // Decode first: while contexts are generating, a step may take target_step_ms; the prompt rows that fit in
        // that time are admitted, never fewer than prefill_min (so that prompts always advance).
        if (cfg_.target_step_ms > 0 && n_decode > 0 && row_ms_ > 0) {
            const int fit = (int) (cfg_.target_step_ms / row_ms_) - n_decode;
            budget = std::min(budget, std::max(cfg_.prefill_min, fit));
        }
        if (cfg_.deterministic) budget = std::min(budget, cfg_.prefill_chunk - pre.front()->len % cfg_.prefill_chunk);
        if (rp_on && rp_.prompt_rows >= 0) budget = std::min(budget, rp_.prompt_rows);
        if (eng_.config().kv_unified) {
            int64_t room = (int64_t) eng_.config().n_ctx - cfg_.kv_reserve - cells_->load() - n_decode;
            while (room < std::min<int64_t>(budget, 32) && evict_snapshot()) {
                room = (int64_t) eng_.config().n_ctx - cfg_.kv_reserve - cells_->load() - n_decode;
            }
            budget = (int) std::max<int64_t>(0, std::min<int64_t>(budget, room));
            if (budget == 0 && n_decode == 0) {
                // nothing can make room: the largest waiting prompt cannot be served
                finish(*pre.front(), StopReason::Error, "KV cache is full");
                st_.step_plan_s += seconds_since(t_enter);
                return true;
            }
        }
        bool pol_in_order = false;
        if (pol_.kind != PolFixed && !cfg_.deterministic && n_decode > 0 && budget > 0) {
            // HOUSHO_PREFILL_POLICY: the budget may only shrink here (or, where decoding contexts sit out, take their rows)
            const auto now = Clock::now();
            long backlog = 0;
            double oldest = 0;
            for (const Ctx * c : pre) {
                backlog += (long) c->n_pending();
                oldest = std::max(oldest, std::chrono::duration<double>(now - c->job->t_submit).count());
            }
            double a_ms, b_ms, c_ms;
            pol_cost(a_ms, b_ms, c_ms);
            auto sit_out = [&] {                                 // this step carries prompt rows only
                for (const Part & p : parts) p.c->logits_item = -1;
                items.clear();
                parts.clear();
                budget = std::min(n_batch, budget + n_decode);
                if (cfg_.prefill_max > 0) budget = std::min(budget, cfg_.prefill_max);
                n_decode = 0;
            };
            if (pol_.kind == PolDecodeFirst) {
                budget = std::min(budget, std::max(1, (int) pol_.p1));
            } else if (pol_.kind == PolPrefillFirst) {
                if (backlog >= (long) pol_.p1 && pol_prefill_only_run_ < (int) pol_.p2) sit_out();
            } else if (pol_.kind == PolSplit) {
                if (pol_since_prefill_ >= (int) pol_.p2 && (backlog >= (long) pol_.p1 || oldest * 1e3 >= pol_.p3)) sit_out();
                else budget = 0;
            } else if (pol_.kind == PolStepTarget) {
                if (oldest < pol_.p2) {
                    const int fit = (int) ((pol_.p1 - a_ms - b_ms * n_decode) / c_ms);
                    budget = std::min(budget, std::max(cfg_.prefill_min, fit));
                }
            } else if (pol_.kind == PolAdaptive) {
                // pre is in order of value density. A prompt goes in whole while its density is above what the step
                // already earns per millisecond times the cost of a row; the rest of the step is filled up to the stall.
                double value = n_decode, t_ms = a_ms + b_ms * n_decode;
                int dense = 0;
                for (const Ctx * c : pre) {
                    const double w = std::chrono::duration<double>(now - c->job->t_submit).count();
                    const int n = (int) std::min<size_t>(c->n_pending(), (size_t) (budget - dense));
                    if (n <= 0) break;
                    const double density = pol_gen_ / (double) std::max<size_t>(1, c->n_pending()) * (1.0 + w / pol_.p2);
                    if (w < pol_.p2 && density < c_ms * value / t_ms) break;
                    dense += n;
                    value += density * n;
                    t_ms += c_ms * n;
                }
                const int filler = (int) (pol_.p1 / c_ms);
                budget = std::min(budget, std::max(cfg_.prefill_min, std::max(dense, filler)));
                pol_in_order = true;
            }
        }
        // equal shares first, then hand the remainder out in order
        int share = cfg_.prefill_policy == 1 || pol_in_order ? budget : std::max(1, budget / (int) pre.size());
        for (int pass = 0; pass < 2 && budget > 0; ++pass) {
            for (Ctx * c : pre) {
                if (budget <= 0) break;
                int already = 0;
                for (const Part & p : parts) if (p.c == c) already += p.n;
                int left = (int) c->n_pending() - already;
                if (rp_on && c->grant >= 0) left = std::min(left, c->grant - already);
                for (int a : c->auto_snap) if (a > c->len + already) { left = std::min(left, a - c->len - already); break; }   // stop at a common beginning asked for
                if (c->pfx_virtual) {}                                       // (no stop at a boundary nobody asked for)
                else if (c->snapshot_at > c->len + already) left = std::min(left, c->snapshot_at - c->len - already);
                else if (c->snapshot_at == c->len + already && already > 0) left = 0;
                if (already > 0 && c->auto_snap.count(c->len + already)) left = 0;   // stop at the snapshot boundary
                int n = std::min({left, budget, pass == 0 ? share : budget});
                if (n <= 0) continue;
                const int first = (int) items.size();
                for (int i = 0; i < n; ++i) {
                    const size_t pi = c->pend_i + already + i;
                    const bool last = pi + 1 == c->pending.size() && !c->job->prefill_only;
                    items.push_back({c->pending[pi], c->len + already + i, c->seq, last});
                    if (last) c->logits_item = (int) items.size() - 1;
                }
                parts.push_back({c, first, n});
                budget -= n;
                n_prefill += n;
                if (!c->job->scheduled) {
                    c->job->scheduled = true;
                    c->job->r.t_queue = seconds_since(c->job->t_submit);
                    st_.queue_wait.add(c->job->r.t_queue);
                    if (c->job->p.on_scheduled) c->job->p.on_scheduled();
                }
            }
        }
    }

    if (items.empty()) {
        st_.step_plan_s += seconds_since(t_enter);
        if (test_stalled_) return true;                          // a context stands still on purpose: the passes go on
        if (rp_on) {
            for (const Ctx * c : order) if (c->sit_out && c->job && !c->paused) { rp_skip_once_ = true; return true; }
        }
        return false;
    }

    if (rp_on) {                                                 // counters: how long runnable contexts go without a pass
        const auto now = Clock::now();
        for (const Part & p : parts) p.c->in_pass = true;
        for (Ctx * cp : order) {
            Ctx & c = *cp;
            const bool runnable = c.job && !c.paused && c.job->admitted && !c.mem_wait && !c.parked && !c.mem_deferred && (c.decoding || c.n_pending() > 0);
            if (runnable && c.in_pass) {
                st_.service_gap_max_s = std::max(st_.service_gap_max_s, std::chrono::duration<double>(now - c.touch).count());
                c.sat_out_run = 0;
            } else if (runnable) {
                st_.rows_sat_out++;
                st_.service_gap_max_steps = std::max(st_.service_gap_max_steps, ++c.sat_out_run);
            }
            c.in_pass = false;
        }
    }
    int n_runs = 0;
    {
        std::vector<int> ids;
        for (const Part & p : parts) ids.push_back(p.c->seq);
        std::sort(ids.begin(), ids.end());
        for (size_t i = 0; i < ids.size(); ++i) n_runs += i == 0 || ids[i] > ids[i - 1] + 1;
    }
    st_.runs += n_runs;

    const auto t_start = Clock::now();
    st_.step_plan_s += std::chrono::duration<double>(t_start - t_enter).count();
    int rc = eng_.decode(items);
    flush_removals();
    while (rc == 1 && evict_snapshot()) {
        rc = eng_.decode(items);
    }
    const double dur = seconds_since(t_start);
    st_.steps++;
    st_.busy_s += dur;
    st_.batch_time_s += dur * n_decode;
    st_.prefill_rows += n_prefill;
    if (n_decode > 0) { st_.decode_steps++; st_.decode_step_s += dur; }
    const auto t_post = Clock::now();                            // parts of post_step_s (Stats): section marks, counters only
    {   // time split: the kind of the step (measured), and its time divided by rows (an attribution rule, see Stats)
        if (n_prefill == 0) { st_.pure_decode_steps++; st_.pure_decode_step_s += dur; }
        else if (n_decode > 0) { st_.mixed_steps++; st_.mixed_step_s += dur; st_.mixed_decode_rows += (uint64_t) n_decode; }
        else { st_.prefill_only_steps++; st_.prefill_only_step_s += dur; }
        const int rb = rows_bucket(n_decode);
        st_.rows_hist_steps[rb]++;
        st_.rows_hist_s[rb] += dur;
        if (n_prefill > 0) {
            int again = 0;                                       // the decoding parts come first, one row each
            for (size_t i = (size_t) n_decode; i < parts.size(); ++i) if (parts[i].c->job && parts[i].c->job->p.prefill_again) again += parts[i].n;
            const double per_row = dur / (double) items.size();
            st_.prefill_again_rows += (uint64_t) again;
            st_.prefill_again_row_share_s += per_row * again;
            st_.prefill_new_row_share_s += per_row * (n_prefill - again);
            st_.decode_row_share_s += per_row * n_decode;
        }
    }
    {   // accounts: the time of this pass for every owner that had rows in it (also when the pass was refused)
        const uint64_t ns = (uint64_t) (dur * 1e9);
        const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
        std::vector<std::pair<Account *, int>> owners;
        for (const Part & p : parts) {
            Account * a = p.c->acct.get();
            if (!a) continue;
            auto it = std::find_if(owners.begin(), owners.end(), [a](const std::pair<Account *, int> & o) { return o.first == a; });
            if (it == owners.end()) owners.push_back({a, p.n}); else it->second += p.n;
        }
        for (const auto & o : owners) {
            o.first->steps++;
            o.first->rows += (uint64_t) o.second;
            o.first->gpu_step_ns += ns;
            o.first->gpu_row_share_ns += (uint64_t) ((double) ns * o.second / (double) items.size());
            if (o.first->first_step_unix_ms.load() == 0) o.first->first_step_unix_ms = now_ms;
            o.first->last_step_unix_ms = now_ms;
        }
        std::vector<Account *> groups;
        for (const auto & o : owners) {
            Account * g = o.first->group.get();
            if (g && std::find(groups.begin(), groups.end(), g) == groups.end()) groups.push_back(g);
        }
        for (Account * g : groups) {
            g->steps++;
            g->gpu_step_ns += ns;
            if (g->first_step_unix_ms.load() == 0) g->first_step_unix_ms = now_ms;
            g->last_step_unix_ms = now_ms;
        }
        if (eng_.kv_tiered()) for (auto & kv : ctxs_) tier_flush(*kv.second);
    }
    if (!items.empty() && rc == 0) {                             // cost of a row, smoothed: what the next step's size is planned with
        const double per = dur * 1e3 / (double) items.size();
        row_ms_ = row_ms_ <= 0 ? per : 0.9 * row_ms_ + 0.1 * per;
    }
    tick_++;
    if (rp_on && rp_.budget_ms > 0 && rc == 0) {                 // the prediction follows the machine (throttling, kernels)
        double kpos = 0;
        for (const Engine::Item & it : items) kpos += it.pos / 1e3;
        const double pred = rp_.a_ms + rp_.b_ms * (double) items.size() + rp_.g_ms * kpos;
        rp_.scale = std::min(5.0, std::max(0.2, 0.9 * rp_.scale + 0.1 * dur * 1e3 / pred));
        st_.step_cost_scale = rp_.scale;
    }

    if (rc == 1) {
        // The KV pool is full. Nothing was evaluated. Set aside the context that asked for the most tokens (ties:
        // the one served last) and go on with the others; it resumes when contexts end or are released. A context
        // that is alone and still does not fit cannot be helped by waiting.
        Part * big = &parts[0];
        for (Part & p : parts) if (p.n > big->n || (p.n == big->n && p.c->last_served > big->c->last_served)) big = &p;
        std::set<Ctx *> in_batch;
        for (Part & p : parts) in_batch.insert(p.c);
        if (in_batch.size() > 1 || big->c->mem_wait_free != -1) {
            const bool alone = in_batch.size() == 1;
            big->c->mem_wait = true;
            // (also when alone: it comes back when the pool has really grown, or as the last one left, see the top of
            // step(); a value that let it back at once made a context that failed alone retry for ever)
            big->c->mem_wait_free = eng_.kv_free_positions();
            st_.mem_waits++;
            if (big->c->acct) big->c->acct->mem_waits++;
            if (!alone) return true;
            // alone: wait only if some other context exists that may still release memory
            for (auto & kv : ctxs_) if (kv.second.get() != big->c && kv.second->len > 0) return true;
            big->c->mem_wait = false;
        }
    }
    if (rc != 0) {
        // fail the context with the most tokens in this batch; the others retry on the next step
        Part * worst = &parts[0];
        for (Part & p : parts) if (p.n > worst->n) worst = &p;
        finish(*worst->c, StopReason::Error, rc == 1 ? "KV cache is full" : "decode failed (" + std::to_string(rc) + ")");
        return true;
    }

    const auto t_hist = Clock::now();
    for (const Part & p : parts) {
        Ctx & c = *p.c;
        for (int i = 0; i < p.n; ++i) {
            append(c, items[p.first + i].token);
        }
        c.pend_i += p.n;
        c.last_served = tick_;
        c.ran_since_resident = true;
        c.touch = t_hist;
        c.pfx_progress = pfx_now();
        if (!c.auto_snap.empty()) {
            while (!c.auto_snap.empty() && *c.auto_snap.begin() < c.len) c.auto_snap.erase(c.auto_snap.begin());
            if (!c.auto_snap.empty() && *c.auto_snap.begin() == c.len) {
                c.auto_snap.erase(c.auto_snap.begin());
                const auto t_snap = Clock::now();
                park_auto_ = true;
                if (park_snapshot(c)) st_.prefix_auto_parks++;
                park_auto_ = false;   // (not parked: the held contexts see that it is past the point and go on)
                st_.snapshot_copy_s += seconds_since(t_snap);
            }
        }
        if (c.pfx_virtual && c.snapshot_at > 0 && c.len >= c.snapshot_at) c.snapshot_at = -1, c.pfx_virtual = false, c.pfx_toks.reset();
        if (c.snapshot_at == c.len) {
            const auto t_snap = Clock::now();
            const bool parked = park_snapshot(c);
            st_.snapshot_copy_s += seconds_since(t_snap);
            if (!parked && pfx_wait_ && c.pfx_len == c.snapshot_at) {
                const auto ep = pfx_epoch_.find({c.pfx_key, c.pfx_len});
                if (c.pfx_deposed || (ep != pfx_epoch_.end() && c.pfx_epoch != 0 && c.pfx_epoch != ep->second)) st_.prefix_wait_stale_reports++;   // a former creator: not its prefix to report on
                else pfx_failed_[{c.pfx_key, c.pfx_len}] = Clock::now(), st_.prefix_wait_park_failed++;
            }
            c.snapshot_at = -1;
            c.pfx_toks.reset();
        }
    }
    st_.prefill_tokens += n_prefill;
    if (census_ && n_decode > 0) {
        // decoding rows of this pass whose history is shared with another decoding row of the pass: the nearest span to
        // the tail that something else also holds, and how many positions lie at or before it
        std::map<const Span *, int> groups;
        std::vector<std::pair<const Span *, int>> of((size_t) n_decode, {nullptr, 0});
        for (int i = 0; i < n_decode; ++i) {
            const Ctx & c = *parts[(size_t) i].c;
            for (const std::shared_ptr<Span> * sp = &c.tail; *sp; sp = &(*sp)->parent) {
                if (sp->use_count() > 1) { of[(size_t) i] = {sp->get(), (*sp)->base + (int) (*sp)->toks.size()}; groups[sp->get()]++; break; }
            }
        }
        for (int i = 0; i < n_decode; ++i) {
            const Ctx & c = *parts[(size_t) i].c;
            st_.census_decode_rows++, st_.census_decode_positions += (uint64_t) c.len;
            if (of[(size_t) i].first && groups[of[(size_t) i].first] > 1)
                st_.census_rows_sharing++, st_.census_shared_positions += (uint64_t) of[(size_t) i].second, st_.census_sharing_positions += (uint64_t) c.len;
        }
    }
    for (size_t i = (size_t) n_decode; i < parts.size(); ++i) if (parts[i].c->acct) parts[i].c->acct->prefill_tokens += (uint64_t) parts[i].n;
    // contexts may be finished inside on_logits, so walk a copy of the pointers
    std::vector<Ctx *> with_logits;
    for (const Part & p : parts) {
        if (p.c->logits_item >= p.first && p.c->logits_item < p.first + p.n) with_logits.push_back(p.c);
    }
    // Sampling scans the whole vocabulary (248k logits for this model) once per agent. Done one after the other
    // that was 8-10% of the step at 32-64 agents, so the scans run on a few threads; each job has its own RNG.
    std::vector<Token> picked(with_logits.size(), -1);
    const auto t_choice = Clock::now();
    {
        const int n = (int) with_logits.size();
        const int n_vocab = eng_.n_vocab();
        // counters of one sampling thread (summed into Stats after the threads have ended; see Stats::token_choice_s)
        struct ChoiceAcc { double argmax_s = 0, logits_s = 0, sample_s = 0, thread_s = 0; uint64_t argmax_calls = 0, logits_calls = 0, greedy = 0, cand = 0, full = 0, forced = 0, sampled_full = 0; };
        // sampled jobs: fetch the GPU's candidates (one small readback for the whole step) before the threads start
        std::vector<std::vector<Token>> cand_ids(n);
        std::vector<std::vector<float>> cand_vals(n);
        std::vector<char> use_cand(n, 0);
        for (int i = 0; i < n; ++i) {
            const Job & j = *with_logits[i]->job;
            if (!j.p.forced.empty() || j.p.temperature <= 0.0f || j.p.capture_topk != 0) continue;
            const auto t_c = Clock::now();
            use_cand[i] = eng_.candidates(with_logits[i]->logits_item, j.p.top_k, &cand_ids[i], &cand_vals[i]);
            st_.choice_candidates_s += seconds_since(t_c);
            st_.choice_candidates_calls++;
        }
        auto work = [&](int a, int b, ChoiceAcc * acc) {
            ChoiceAcc & A = *acc;
            const auto t_w = Clock::now();
            for (int i = a; i < b; ++i) {
                Job & j = *with_logits[i]->job;
                if (!j.p.forced.empty()) { A.forced++; continue; }
                // greedy: a backend that chose the token itself saves reading the logits back
                if (j.p.temperature <= 0.0f) {
                    const auto t_a = Clock::now();
                    picked[i] = eng_.argmax(with_logits[i]->logits_item);
                    A.argmax_s += seconds_since(t_a);
                    A.argmax_calls++;
                }
                if (picked[i] >= 0) { A.greedy++; continue; }
                const auto t_s = Clock::now();
                double read_s = 0;
                std::vector<Token> recent;
                if (j.p.repeat_penalty != 1.0f && j.p.repeat_last_n > 0) {
                    recent = collect(*with_logits[i]);
                    if ((int) recent.size() > j.p.repeat_last_n) recent.erase(recent.begin(), recent.end() - j.p.repeat_last_n);
                }
                if (use_cand[i]) picked[i] = sample_candidates(cand_ids[i], cand_vals[i], j.p, j.rng, recent);
                if (picked[i] >= 0) {
                    A.cand++;
                } else {
                    const auto t_l = Clock::now();
                    const float * lg = eng_.logits(with_logits[i]->logits_item);
                    read_s = seconds_since(t_l);
                    A.logits_calls++;
                    picked[i] = sample(lg, n_vocab, j.p, j.rng, recent);
                    A.full++;
                    if (j.p.temperature > 0.0f) A.sampled_full++;
                }
                A.logits_s += read_s;
                A.sample_s += seconds_since(t_s) - read_s;
            }
            A.thread_s += seconds_since(t_w);
        };
        const int n_thr = std::min(cfg_.sample_threads, n / 2);
        std::vector<ChoiceAcc> accs((size_t) std::max(1, n_thr));
        if (n_thr <= 1) {
            work(0, n, &accs[0]);
        } else {
            std::vector<std::thread> th;
            for (int t = 1; t < n_thr; ++t) th.emplace_back(work, n * t / n_thr, n * (t + 1) / n_thr, &accs[(size_t) t]);
            work(0, n / n_thr, &accs[0]);
            for (auto & x : th) x.join();
        }
        for (const ChoiceAcc & A : accs) {
            st_.choice_argmax_s += A.argmax_s; st_.choice_argmax_calls += A.argmax_calls;
            st_.choice_logits_s += A.logits_s; st_.choice_logits_calls += A.logits_calls;
            st_.host_sample_s += A.sample_s;   st_.choice_thread_s += A.thread_s;
            st_.choice_greedy_rows += A.greedy; st_.choice_candidate_rows += A.cand; st_.choice_full_scan_rows += A.full; st_.choice_forced_rows += A.forced;
            st_.sampled_candidates += A.cand;       // sampled tokens whose candidates were computed on the GPU
            st_.sampled_full_row += A.sampled_full; // ... and those for which the whole row of logits was read back
        }
    }
    const auto t_deliver = Clock::now();
    for (size_t i = 0; i < with_logits.size(); ++i) {
        const Job & j = *with_logits[i]->job;
        // the logits themselves are needed only when they are captured or the token is still to be sampled
        const bool need = j.p.capture_topk != 0 || (j.p.forced.empty() && picked[i] < 0);
        const float * lg = nullptr;
        if (need) {
            const auto t_l = Clock::now();
            lg = eng_.logits(with_logits[i]->logits_item);
            st_.deliver_logits_s += seconds_since(t_l);
            st_.deliver_logits_calls++;
        }
        on_logits(*with_logits[i], lg, picked[i]);
    }
    const auto t_post_end = Clock::now();
    const double dur_post = seconds_since(t_start) - dur;
    st_.post_step_s += dur_post;
    {   // the four sections of post_step_s (see Stats); a pass that returned above adds to none of them, as for post_step_s
        const auto sec = [](Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); };
        st_.post_account_s += sec(t_post, t_hist);
        st_.post_history_s += sec(t_hist, t_choice);
        st_.token_choice_s += sec(t_choice, t_deliver);
        st_.token_deliver_s += sec(t_deliver, t_post_end);
    }
    if (n_prefill == 0 && n_decode > 0 && n_runs == 1) {         // pure decode steps feed the step-time fit
        const double decay = 0.995, x = n_decode, y = (dur + dur_post) * 1e3;
        fit_n_ = fit_n_ * decay + 1;
        fit_sx_ = fit_sx_ * decay + x;
        fit_sy_ = fit_sy_ * decay + y;
        fit_sxx_ = fit_sxx_ * decay + x * x;
        fit_sxy_ = fit_sxy_ * decay + x * y;
    }
    for (const Part & p : parts) {
        if (p.c->job && p.c->job->prefill_only && p.c->n_pending() == 0) finish(*p.c, StopReason::MaxTokens);
    }

    if (cfg_.trace) {
        std::lock_guard<std::mutex> lk(trace_mu_);
        trace_.push_back({seconds_since(t0_), (float) (dur * 1e3), n_decode, n_prefill, (float) (dur_post * 1e3), n_runs});
    }
    if (pol_.kind != PolFixed) {                                 // what the policies keep between steps
        pol_since_prefill_ = n_prefill > 0 ? 0 : std::min(pol_since_prefill_ + 1, 1 << 20);
        pol_prefill_only_run_ = n_decode == 0 && n_prefill > 0 ? pol_prefill_only_run_ + 1 : 0;
        if (n_prefill >= 64) {
            double a_ms, b_ms, c_ms;
            pol_cost(a_ms, b_ms, c_ms);
            const double c_obs = std::min(6.0, std::max(0.2, (dur * 1e3 - a_ms - b_ms * n_decode) / n_prefill));
            pol_c_ms_ = 0.9 * pol_c_ms_ + 0.1 * c_obs;
        }
    }
    if (step_log_) {
        // sequences with prompt rows and the longest run of one sequence (a context may have two parts in a step)
        int n_seq = 0, largest = 0;
        for (size_t i = (size_t) n_decode; i < parts.size(); ++i) {
            int rows = 0;
            bool first = true;
            for (size_t k = (size_t) n_decode; k < parts.size(); ++k) {
                if (parts[k].c != parts[i].c) continue;
                if (k < i) first = false;
                rows += parts[k].n;
            }
            if (first) n_seq++, largest = std::max(largest, rows);
        }
        double pd = 0, pp = 0;                                    // lengths of the contexts after the step: where its rows were
        for (size_t i = 0; i < parts.size(); ++i) (i < (size_t) n_decode ? pd : pp) += (double) parts[i].c->len * parts[i].n;
        std::fprintf(step_log_, "%.4f %.2f %d %d %d %d %.2f %.0f %.0f\n", seconds_since(t0_), dur * 1e3, n_decode, n_prefill, n_seq, largest, dur_post * 1e3,
                     n_decode ? pd / n_decode : 0.0, n_prefill ? pp / n_prefill : 0.0);
        if ((st_.steps & 255) == 0) std::fflush(step_log_);
    }
    return true;
}

void Scheduler::loop() {
    for (;;) {
        std::deque<std::function<void()>> cmds;
        {
            std::unique_lock<std::mutex> lk(mu_);
            if (stop_) return;
            cmds.swap(cmds_);
        }
        if (!cmds.empty()) {
            const auto t_cmd = Clock::now();
            for (auto & f : cmds) f();
            st_.cmd_s += seconds_since(t_cmd);
        }
        if (!step()) {
            // time split: why nothing ran, taken before the wait (counters only)
            bool any = false, seat = false, kv = false;
            for (const auto & kv_ : ctxs_) {
                const Ctx & c = *kv_.second;
                if (!c.job) continue;
                any = true;
                seat = seat || c.parked;
                kv = kv || c.mem_wait || c.mem_deferred;
            }
            const auto t_idle = Clock::now();
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this] { return stop_ || !cmds_.empty(); });
            }
            const double w = seconds_since(t_idle);
            st_.idle_s += w;
            st_.idle_waits++;
            if (!any) st_.idle_no_job_s += w;
            else {
                st_.idle_blocked_s += w;
                (seat ? st_.idle_blocked_seat_s : kv ? st_.idle_blocked_kv_s : st_.idle_blocked_other_s) += w;
            }
        }
    }
}

}  // namespace housho
