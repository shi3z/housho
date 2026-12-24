#include "housho/scheduler.h"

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
    int logits_item = -1;                   // index in the current batch
    uint64_t last_served = 0;
    std::unique_ptr<Job> job;

    size_t n_pending() const { return pending.size() - pend_i; }
};

struct Scheduler::Snapshot {
    int seq = -1;
    std::shared_ptr<Span> tail;
    int len = 0;
    uint64_t hash = 0;
    uint64_t last_use = 0;
    uint64_t hits = 0;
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
            std::fprintf(step_log_, "# t_s dur_ms decode_rows prompt_rows prompt_seqs largest_chunk post_ms\n");
    }
    thread_ = std::thread([this] { loop(); });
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
    auto it = std::min_element(snaps_.begin(), snaps_.end(),
                               [](const auto & a, const auto & b) { return a->last_use < b->last_use; });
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
        ctxs_[id] = std::move(c);
    });
    return id;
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
        tier_flush(c);
        drop_seq(c.seq);
        ctxs_.erase(it);
    });
}

void Scheduler::park_snapshot(Ctx & c) {
    for (const auto & s : snaps_) {
        if (s->len == c.len && s->tail == c.tail) return;      // already parked
    }
    if (cfg_.max_snapshots <= 0) return;                         // none are kept (and the loop below would not end)
    while ((int) snaps_.size() >= cfg_.max_snapshots && evict_snapshot()) {}
    if (free_seqs_.empty()) return;                             // no room: skip, the prompt still runs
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
    s->last_use = ++tick_;
    snaps_.push_back(std::move(s));
}

// Longest parked snapshot whose history is a proper prefix of `prompt`: copy it into the (empty) context.
bool Scheduler::try_reuse(Ctx & c, const std::vector<Token> & prompt) {
    if (snaps_.empty()) return false;
    std::vector<uint64_t> h(prompt.size() + 1, 0);
    for (size_t i = 0; i < prompt.size(); ++i) h[i + 1] = mix(h[i], prompt[i]);
    Snapshot * best = nullptr;
    for (auto & s : snaps_) {
        if (s->len < (int) prompt.size() && h[s->len] == s->hash && (!best || s->len > best->len)) {
            Ctx tmp;
            tmp.tail = s->tail;
            tmp.len = s->len;
            const std::vector<Token> toks = collect(tmp);
            if (std::equal(toks.begin(), toks.end(), prompt.begin())) best = s.get();
        }
    }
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
        if (fresh && !prompt.empty()) {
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
        c.pending.erase(c.pending.begin(), c.pending.begin() + c.pend_i);
        c.pend_i = 0;
        c.pending.insert(c.pending.end(), prompt.begin(), prompt.end());
        c.decoding = false;
        c.snapshot_at = params.cache_prefix > 0 ? base + params.cache_prefix : -1;
        if (c.snapshot_at >= 0 && c.snapshot_at <= c.len) c.snapshot_at = -1;
        job->p = std::move(params);
        job->prefill_only = job->p.max_tokens <= 0 && job->p.forced.empty();
        c.job = std::move(job);
        // host tier: the context's pages and state start coming back now, beside the running steps (with rotation the
        // context first gets a place; see rotate())
        // (state seats: only into a state buffer that is free, never by pushing a running sequence's state out)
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

void Scheduler::finish(Ctx & c, StopReason why, const std::string & err) {
    Job & j = *c.job;
    j.r.reason = why;
    j.r.error = err;
    j.r.t_total = seconds_since(j.t_submit);
    if (pol_.kind == PolAdaptive && !j.prefill_only && why != StopReason::Error && why != StopReason::Cancelled) pol_gen_ = 0.95 * pol_gen_ + 0.05 * (double) j.r.tokens.size();
    c.decoding = false;
    c.snapshot_at = -1;
    c.rng_saved = j.rng;                    // a paused generation can go on with the same random sequence
    c.has_rng = true;
    c.seated = c.parked = false;            // its place is free; the next job of the context queues again
    c.incoming = 0;
    // state seats, state_evict_idle: the context now waits for its caller (a tool runs); if others wait for a place, its
    // recurrent state starts leaving at once, beside the next steps, instead of when a step needs the buffer
    if (cfg_.state_evict_idle && eng_.state_seats() > 0 && st_.parked_now > 0 && eng_.state_free() == 0) { eng_.evict_state(c.seq); st_.idle_state_evictions++; }
    j.promise.set_value(std::move(j.r));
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
        if (width <= 0) {
            for (Ctx * c : waiting) c->job->admitted = true;
        } else if (running < width && !waiting.empty()) {
            std::sort(waiting.begin(), waiting.end(), [](const Ctx * a, const Ctx * b) {
                if (a->job->p.priority != b->job->p.priority) return a->job->p.priority > b->job->p.priority;
                return a->job->t_submit < b->job->t_submit;
            });
            for (Ctx * c : waiting) {
                if (running >= width) break;
                c->job->admitted = true;
                running++;
            }
        }
    }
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
    // HOUSHO_DECODE_ROWS_MAX (default 0: no cap): at most this many decoding rows in a step. The contexts served
    // longest ago decode (ties by id); the others sit this step out and keep their place. Lets the number of logical
    // agents exceed the physical decode batch.
    static const int decode_cap = [] { const char * e = std::getenv("HOUSHO_DECODE_ROWS_MAX"); return e && *e ? std::max(0, std::atoi(e)) : 0; }();
    std::set<const Ctx *> sit_out;
    if (decode_cap > 0 && !cfg_.deterministic) {
        std::vector<Ctx *> dec;
        for (Ctx * cp : order)
            if (cp->job && !cp->paused && cp->job->admitted && !cp->mem_wait && !cp->parked && cp->decoding) dec.push_back(cp);
        if ((int) dec.size() > decode_cap) {
            std::sort(dec.begin(), dec.end(), [](const Ctx * a, const Ctx * b) { return a->last_served != b->last_served ? a->last_served < b->last_served : a->id < b->id; });
            sit_out.insert(dec.begin() + decode_cap, dec.end());
        }
    }
    for (Ctx * cp : order) {
        Ctx & c = *cp;
        c.logits_item = -1;
        if (!c.job || c.paused || !c.job->admitted || c.mem_wait || c.parked) continue;
        if (cfg_.deterministic && cp != only) continue;
        if (sit_out.count(cp)) continue;
        if (c.decoding) {
            c.logits_item = (int) items.size();
            parts.push_back({&c, (int) items.size(), 1});
            items.push_back({c.pending[c.pend_i], c.len, c.seq, true});
            n_decode++;
        } else if (c.n_pending() > 0) {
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
                if (c->snapshot_at > c->len + already) left = std::min(left, c->snapshot_at - c->len - already);
                else if (c->snapshot_at == c->len + already && already > 0) left = 0;   // stop at the snapshot boundary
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
        return false;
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
        if (c.snapshot_at == c.len) {
            const auto t_snap = Clock::now();
            park_snapshot(c);
            st_.snapshot_copy_s += seconds_since(t_snap);
            c.snapshot_at = -1;
        }
    }
    st_.prefill_tokens += n_prefill;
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
        std::fprintf(step_log_, "%.4f %.2f %d %d %d %d %.2f\n", seconds_since(t0_), dur * 1e3, n_decode, n_prefill, n_seq, largest, dur_post * 1e3);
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
