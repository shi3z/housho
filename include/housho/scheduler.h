// Scheduler: continuous batching over one Engine, plus the logical execution contexts that agents run in.
//
// A context (CtxId) is a lightweight logical sequence: its token history, its place in the backend's sequence
// memory and, while it is generating, one job. Contexts never own a model. Every decode call of the process is made
// by the scheduler thread, which packs the next token of every decoding context and chunks of every prefilling
// context into one batch.
//
// Prefix sharing. The token history of a context is a chain of reference-counted spans. fork() makes the child point
// at the parent's chain and asks the backend to copy the sequence: with a unified KV buffer that copy only tags the
// existing attention cells and the recurrent tail state with one more sequence id, so no KV data moves and none is
// duplicated. After the fork, each side appends to spans of its own (copy on write at token granularity). Recurrent
// layers have a state only at the tail of a sequence, so a shared prefix is always a whole history up to a fork
// point, never an arbitrary sub-range; parked snapshots keep such fork points alive for later prompts.
#pragma once

#include "housho/engine.h"
#include "housho/types.h"

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <random>
#include <map>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace housho {

enum class StopReason { None, Eog, MaxTokens, StopToken, Callback, ForcedEnd, Cancelled, Error };
const char * to_string(StopReason r);

struct StepCapture {             // top-k logits of one generated position (tests and memory research)
    std::vector<Token> ids;
    std::vector<float> logits;
};

struct GenParams {
    int      max_tokens  = 256;
    float    temperature = 0.0f;     // 0: greedy
    float    top_p       = 1.0f;
    int      top_k       = 64;       // candidates kept before top_p when temperature > 0
    uint64_t seed        = 0;         // each job has its own generator, seeded with this
    // Continue a generation that was stopped on this context (callback or token limit) as if it had not been:
    // the sampler's generator goes on from where it stood. With an empty prompt nothing is evaluated again; the
    // attention cache and the recurrent state are the context's own and are simply still there.
    bool  resume_sampler = false;
    float    repeat_penalty = 1.0f;  // > 1: logits of tokens among the last repeat_last_n of the context are divided
    int      repeat_last_n  = 64;    //      by it when positive, multiplied when negative (applied before top_k)
    bool     ignore_eog  = false;    // benchmarks: keep generating through end-of-turn tokens
    int      priority    = 0;        // larger is served first when prefill room is short
    std::vector<Token> stop_tokens;
    std::vector<Token> forced;       // teacher forcing: emit these tokens instead of sampling
    int      capture_topk = 0;       // > 0: keep the k largest logits of every position; < 0: keep all logits (ids empty)
    int      cache_prefix = 0;       // park a reusable snapshot after this many tokens of the prompt (0: none)
    // Measurement tag only (nothing is scheduled by it): the prompt rows of this job evaluate again what the context
    // had evaluated before (the agent's compaction rebuild). Their step time is counted in Stats::prefill_again_*.
    bool     prefill_again = false;
    std::function<bool(Token)> on_token;   // scheduler thread; return false to stop
    std::function<void()> on_scheduled;    // scheduler thread; the job entered a batch for the first time
};

struct GenResult {
    std::vector<Token> tokens;
    StopReason reason = StopReason::None;
    std::string error;
    int    n_prompt        = 0;      // prompt tokens of this call
    int    n_prompt_cached = 0;      // of which were served by a parked prefix snapshot
    double t_queue   = 0;            // submit -> first batch that carried this job
    double ttft      = 0;            // submit -> first generated token
    double t_total   = 0;            // submit -> done
    std::vector<float> itl_ms;       // inter-token latencies after the first token
    std::vector<StepCapture> capture;
};

// The host side of sampling, as the scheduler applies it (for tests of the distribution; the scheduler itself calls
// the same code). Order: the top_k largest logits (ties: the lower token id first), softmax with the temperature over
// those, then the smallest prefix whose probability reaches top_p; one draw from the generator. This is the order
// of Muse Glimmer's official sampler (executorch examples/models/muse-glimmer/runtime/engine/sampling.h).
// sample_logits: from a whole row. sample_candidates: from a pool that holds at least the top_k largest logits, in
// any order (Engine::candidates, which refuses a top_k larger than its pool; the scheduler then reads the row).
Token sample_logits(const float * logits, int n_vocab, const GenParams & p, std::mt19937_64 & rng);
Token sample_candidates(const std::vector<Token> & ids, const std::vector<float> & vals, const GenParams & p, std::mt19937_64 & rng);

struct SchedConfig {
    int sample_threads = 8;          // threads that scan logits after a step
    int defrag_after = 6;            // move a sequence to close an id gap once it has lasted this many steps (0: never)
    int  prefill_chunk    = 256;     // prefill tokens admitted per step while any context is decoding
    float target_step_ms  = 0;       // > 0: with contexts decoding, admit only as many prompt rows as keep a step near this
    int  prefill_min      = 32;      // ... but at least this many per step
    int  prefill_max      = 0;       // cap on prefill tokens per step even when nothing decodes (0: n_batch)
    int  max_snapshots    = 16;      // parked prefix snapshots kept before LRU eviction
    int  kv_reserve       = 64;      // cells kept free in the unified buffer
    // Positions of generation counted in a job's memory commitment beside what is left of its prompt (see step()).
    // Negative: all of max_tokens. That makes every admitted job finishable without a host tier, but it holds
    // prompts back on an upper bound that is seldom reached (a turn may ask for 20,000 tokens and use 500), so the
    // default counts a little: a pool that generation then really fills ends in explicit errors, not in a wait.
    int  kv_commit_gen    = 256;
    bool trace            = false;   // keep one record per step (benchmarks)
    // Dynamic admission. A job is admitted when fewer than the current width are running, in priority order, and
    // then runs to its end; the others wait outside the batch. max_active fixes the width (0: no fixed limit).
    // target_itl_ms > 0 makes the width adaptive: the scheduler fits step time = a + b * width from its own steps
    // and admits as many jobs as keep one step (the time between two tokens of an agent) under the target.
    int   max_active     = 0;
    float target_itl_ms  = 0;
    // Deterministic mode (verification, not production). Every forward pass carries one context only: a single
    // token when it decodes, or a prefill chunk cut at fixed absolute positions (multiples of prefill_chunk and the
    // snapshot boundary). The arithmetic of a context then does not depend on what else is running, so its logits
    // must be bit-identical to the same operations run alone; any difference is a state-management bug (KV copy,
    // relocation, snapshot, recurrent state) and not floating-point ordering. Throughput is that of one stream.
    bool  deterministic  = false;
    // How a step's prefill room is divided among the contexts that wait for it.
    //   0 (default): equal shares. Every waiting prompt advances a little each step.
    //   1: shortest remaining first, whole room in that order; a context that has waited longer than
    //      prefill_age_s goes first regardless. Prompts finish one after the other, so their contexts start
    //      generating earlier and the evaluated runs are long. Results per context do not depend on the policy.
    int   prefill_policy = 0;
    float prefill_age_s  = 60;
    // Rotation under memory pressure (engines with a host tier). 0 (default): off; a context that does not fit beside
    // the running ones waits until one of them ends its turn, however long that takes.
    // > 0: the contexts that fit on the GPU together run for this long, then the one that has run longest gives its
    // place to the one that has waited longest (first come, first served; a context that finishes a turn and comes
    // back queues again). Only as many leave as the incoming one needs, so the others go on without a pause; the
    // outgoing pages are copied to the host and the incoming ones back beside the running steps, and the incoming
    // context joins when its pages have room. Nothing is evaluated again: positions, recurrent state and the
    // sampler of a context that waits stay as they are.
    float rotate_quantum_s  = 0;
    // The quantum as generated tokens: a running context has had its turn when it has generated this many tokens
    // since it got its place (0: time only). Either one switches rotation on; with both, whichever comes first.
    int   rotate_quantum_tokens = 0;
    // A waiting context that has waited this long gets a place even if no running context has had its quantum
    // (0: four quanta). With W contexts waiting ahead of it a context waits about W quanta at most.
    float rotate_max_wait_s = 0;
    // State seats (Engine::state_seats() > 0): a context whose job ends while others wait for a seat sends its recurrent
    // state to host memory at once (asynchronously) instead of when a step needs the buffer. false: the latter.
    bool  state_evict_idle = false;
};

// Where a context lives, for the agent control block.
struct CtxInfo {
    bool   valid = false;
    int    seq = -1;                 // backend sequence (KV stream and recurrent state slot)
    int    length = 0;               // tokens of the logical history
    int    evaluated = 0;            // of which are in the KV stream
    int    shared = 0;               // tokens of the history that other contexts or snapshots also reference
    size_t state_bytes = 0;          // serialized size of the sequence state (KV, indexer keys, recurrent state)
    bool   has_job = false, admitted = false, decoding = false, paused = false;
};

struct StepRecord {
    double t;                        // seconds since scheduler start, at step end
    float  dur_ms;
    int    n_decode;
    int    n_prefill;
    float  post_ms = 0;              // sampling and bookkeeping after the forward pass
    int    n_runs = 1;               // runs of consecutive sequence ids in the batch (each is a forward pass)
};

// Fixed log-scale histogram of waits (no per-job storage). Bucket 0: below 10 ms; buckets 1..14: between consecutive
// edges; bucket 15: 300 s and more. edges() returns the kBuckets - 1 edges in seconds (10 ms ... 300 s, constant ratio).
struct WaitHist {
    static constexpr int kBuckets = 16;
    uint64_t n[kBuckets] = {};
    uint64_t count = 0;
    double   sum_s = 0, max_s = 0;
    void add(double s);
    static const double * edges();
};

struct Stats {
    uint64_t steps = 0;
    uint64_t decode_tokens = 0;      // generated tokens
    uint64_t prefill_tokens = 0;     // prompt tokens evaluated
    uint64_t cached_tokens = 0;      // prompt tokens served from prefix snapshots or forks
    uint64_t forks = 0;
    uint64_t snapshot_hits = 0, snapshot_misses = 0, snapshot_evictions = 0;
    uint64_t prefix_waits = 0, prefix_wait_hits = 0;   // HOUSHO_PREFIX_WAIT: jobs held for a prefix in flight; of them started from its snapshot
    // HOUSHO_DUP_CENSUS=1 (default 0; measurement only, nothing is scheduled by it): duplication between contexts.
    uint64_t census_requests = 0;           // jobs submitted
    uint64_t census_same_context = 0;       //   whose whole token sequence (history + prompt) equals that of another job running at that moment
    uint64_t census_same_request = 0;       //   ... and whose sampling settings and seed are equal too (the same computation AND the same output)
    uint64_t census_same_greedy = 0;        //   ... both greedy (temperature 0)
    uint64_t census_fresh = 0;              // jobs that start a context at position 0 (first prompts and rebuilds)
    uint64_t census_fresh_tokens = 0;       //   their prompt tokens
    uint64_t census_fresh_reused = 0;       //   of them served by a parked snapshot (not evaluated)
    uint64_t census_fresh_lcp = 0;          //   longest prefix in common with ANY live context or snapshot (>= reused): what longest-prefix reuse could serve
    uint64_t census_decode_rows = 0;        // decoding rows in passes
    uint64_t census_rows_sharing = 0;       //   of them whose context shares history (pages) with another decoding row of the same pass
    uint64_t census_shared_positions = 0;   //   positions those rows share with it
    uint64_t census_sharing_positions = 0;  //   context length of those rows
    uint64_t census_decode_positions = 0;   // context length of all decoding rows
    // Agent tiers (always counted; HOUSHO_AGENT_TIERS=1 also uses them to choose what leaves the GPU, see step()).
    //   0 RUNNING   a job that takes part in passes
    //   1 READY     a job that waits: for admission, for memory, for a prefix in flight, for a place
    //   2 BLOCKED   no job (its caller runs a tool), idle for less than HOUSHO_TIER_DORMANT_S; or paused
    //   3 DORMANT   no job for HOUSHO_TIER_DORMANT_S (60) or longer
    //   4 FINISHED  released (a count; the context no longer exists)
    int      tier_now[4] = {0, 0, 0, 0};   // contexts in each state at the last pass or stats call
    uint64_t tier_finished = 0;
    uint64_t tier_transitions[5][5] = {};   // [from][to], counted when a pass or a stats call sees the change
    uint64_t tier_evictions_dormant = 0;    // HOUSHO_AGENT_TIERS: contexts sent to the host tier by state at that moment
    uint64_t tier_evictions_blocked = 0;
    uint64_t tier_evictions_forced = 0;     //   of them although protected (a job had waited HOUSHO_TIER_MAX_WAIT_S for memory)
    uint64_t tier_kept_soon = 0;            // candidates passed over: expected back within HOUSHO_TIER_SOON_S
    uint64_t tier_kept_fresh = 0;           // candidates passed over: resident for less than HOUSHO_TIER_MIN_RESIDENT_S, or not yet in a pass
    uint64_t tier_restores = 0;             // jobs submitted to a context that the tiers had sent away
    uint64_t tier_restores_soon = 0;        //   of them within 5 s of its eviction (thrashing if this is not small)
    double   tier_mem_wait_max_s = 0;       // longest time a job was held back for memory (any policy)
    uint64_t prefix_wait_takeovers = 0;     //   of them became the creator because the creator ended, paused or ran out of memory
    uint64_t prefix_wait_timeouts = 0;      //   of them went on alone after HOUSHO_PREFIX_WAIT_MAX_S
    uint64_t prefix_wait_unshared = 0;      //   of them went on alone because the snapshot could not be parked
    uint64_t scope_denied = 0;              // a parked snapshot matched the tokens of a new prompt but belongs to another scope
    // HOUSHO_PREFIX_AUTO_DIAG: rows of a declared prefix evaluated again, by cause (one cause per starting context)
    uint64_t prefix_miss_late_rows = 0;     //   a creator in flight was already past the common point (arrival order)
    uint64_t prefix_miss_overlap_rows = 0;  //   a parked snapshot begins with the same tokens but is not a prefix of the prompt
    uint64_t prefix_miss_evicted_rows = 0;  //   a snapshot that was a prefix of the prompt had been evicted
    uint64_t prefix_miss_gaveup_rows = 0;   //   the context stopped waiting (bound) and went on alone
    uint64_t prefix_miss_concurrent_rows = 0; // another context is evaluating the same rows at this moment and was not waited for
    uint64_t prefix_miss_short_rows = 0;    //   the common beginning is shorter than HOUSHO_PREFIX_AUTO_MIN
    uint64_t prefix_miss_contexts = 0;      //   contexts with any of these
    uint64_t prefix_auto_undeclared = 0;    // HOUSHO_PREFIX_AUTO_FULL: jobs without a declared boundary taken into the search
    uint64_t prefix_auto_waits = 0;         // HOUSHO_PREFIX_AUTO_LCP: contexts held for the common beginning of ANOTHER prefix in flight
    uint64_t prefix_auto_parks = 0;         //   snapshots parked at such a common beginning (no boundary was declared there)
    uint64_t prefix_auto_giveups = 0;       //   held contexts that stopped waiting because the other creator stood still
    uint64_t prefix_wait_handovers = 0;     //   creation right moved from a creator that stood still to exactly one waiter (progress bound)
    uint64_t prefix_wait_stale_reports = 0; //   park failures of a former creator that were ignored (epoch)
    uint64_t prefix_wait_park_failed = 0;   // creators whose snapshot could not be parked
    uint64_t prefix_wait_ended = 0;         // waits that are over (hit, takeover, timeout, unshared, cancelled)
    double   prefix_wait_s = 0, prefix_wait_max_s = 0;   // time spent held back: sum and longest
    // Sampled tokens (temperature > 0) by where the candidates came from: the backend's candidate pool (computed on
    // the GPU, a small readback) or the whole row of logits read back to the host. Greedy tokens are in neither.
    uint64_t sampled_candidates = 0, sampled_full_row = 0;
    int      width = 0;              // admission width in force (0: unlimited)
    int      waiting_jobs = 0;       // jobs held outside the batch by admission control
    double   fit_a_ms = 0, fit_b_ms = 0;   // fitted step time = a + b * decoding agents
    uint64_t runs = 0;               // sum over steps of the runs of consecutive sequence ids (1 per step is ideal)
    uint64_t relocations = 0;        // sequences moved to another id to close a gap
    double   relocation_s = 0;
    double   busy_s = 0;             // time inside decode calls
    uint64_t prefill_rows = 0;       // prompt rows evaluated in steps
    uint64_t decode_steps = 0;       // steps that carried at least one decoding context
    double   decode_step_s = 0;      // their time: mean inter-token latency under load = decode_step_s / decode_steps
    double   batch_time_s = 0;       // sum over steps of decoding agents x step time (average batch = this / busy_s)
    int64_t  kv_free = 0;            // positions the backend's KV pool can still take (after the last step)
    uint64_t mem_waits = 0;          // times a context was set aside because the KV pool was full (it resumes later)
    int      mem_waiting = 0;        // contexts set aside right now
    uint64_t mem_defers = 0;         // times a prompt was held back before its first token because the pool could not hold all of it
    int      mem_deferred = 0;       // prompts held back right now
    // rotation (rotate_quantum_s > 0)
    uint64_t parks = 0;              // times a context was made to wait for a place (on arrival or by rotation)
    uint64_t rotations = 0;          // times running contexts were moved out for a waiting one
    uint64_t rotated_out = 0;        // contexts moved out by rotations
    uint64_t seat_state_evictions = 0, idle_state_evictions = 0;   // state seats: states sent out alone at a rotation / when a job ended
    uint64_t seats_blocking = 0;     // incoming contexts seated without their pages having room yet (the step then waits)
    double   park_wait_s = 0;        // total time contexts waited for a place
    double   park_wait_max_s = 0;    // longest single wait
    int      parked_now = 0;
    // Row selection (HOUSHO_DECODE_BATCH, HOUSHO_STEP_BUDGET_MS, HOUSHO_SCHED_AGING; all zero while they are off).
    // A runnable context: has an admitted job with something to evaluate and is not paused, parked or held for memory.
    uint64_t rows_sat_out = 0;       // times a runnable context was left out of a pass
    uint64_t rows_forced = 0;        // times one was taken beyond the cap or the budget because it had waited HOUSHO_SCHED_MAX_WAIT_S
    uint64_t service_gap_max_steps = 0;   // most passes in a row that left a runnable context out
    double   service_gap_max_s = 0;  // longest time from the pass that last carried a runnable context (or its admission) to the start of the next that did
    double   step_cost_scale = 0;    // HOUSHO_STEP_BUDGET_MS: measured / predicted step time, smoothed
    int      live_contexts = 0;      // excluding parked snapshots
    int      parked_snapshots = 0;
    int64_t  cells_unique = 0;       // KV cells in use (tokens held by at least one context)
    int64_t  cells_logical = 0;      // sum of context lengths (what independent caches would hold)

    // ---- time split (counters only: nothing is scheduled by them; steady clock) ----
    // Step kinds. Every step is exactly one of the three, so the counts sum to `steps` and the times to `busy_s`
    // (the time inside Engine::decode, as busy_s; a refused pass is counted with the rows it carried).
    uint64_t pure_decode_steps = 0;  double pure_decode_step_s = 0;    // decoding rows only
    uint64_t mixed_steps = 0;        double mixed_step_s = 0;          // decoding rows and prompt rows
    uint64_t mixed_decode_rows = 0;                                    // decoding rows carried by the mixed steps
    uint64_t prefill_only_steps = 0; double prefill_only_step_s = 0;   // prompt rows only
    // Prompt rows of jobs tagged GenParams::prefill_again (compaction rebuilds), counted like prefill_rows.
    uint64_t prefill_again_rows = 0;
    // Row share: step time x rows of the kind / all rows of the step. This is an ATTRIBUTION RULE, not a measurement
    // of GPU time per kind: a step has one duration and the rows of a pass are not timed apart. The prompt shares
    // cover mixed and prefill-only steps, decode_row_share_s covers the mixed steps only, so that
    // pure_decode_step_s + decode_row_share_s + prefill_new_row_share_s + prefill_again_row_share_s = busy_s.
    double   prefill_again_row_share_s = 0, prefill_new_row_share_s = 0, decode_row_share_s = 0;
    // Steps and their time by the number of decoding rows: [0, 1, 2-4, 5-8, 9-16, 17-32, 33+].
    static constexpr int kRowBuckets = 7;
    uint64_t rows_hist_steps[kRowBuckets] = {};
    double   rows_hist_s[kRowBuckets] = {};
    // Host time of the scheduler thread, none of it inside busy_s and none of it overlapping another of these:
    double   step_plan_s = 0;        // step(): from its entry to the decode call (admission, rotation, defragmentation, building the batch), also of calls that found nothing to run
    double   rotate_s = 0;           //   of it: rotate()
    double   defrag_s = 0;           //   of it: defragment() (relocation_s is the part that moved a sequence)
    double   post_step_s = 0;        // step(): after the decode call (accounts, history, sampling, logit readback, on_token callbacks, snapshots)
    double   snapshot_copy_s = 0;    //   of it: park_snapshot() (host side; the backend applies the copy lazily in the next pass)
    double   cmd_s = 0;              // loop(): executing queued commands (create, generate with prefix reuse, release, stats, ...)
    // ---- parts of post_step_s (counters only; committed together with post_step_s, so a refused pass adds to none) ----
    // PARTITION of post_step_s: four consecutive sections of the scheduler thread, wall time:
    //   post_step_s = post_account_s + post_history_s + token_choice_s + token_deliver_s + rest
    // (rest: the clock reads between the sections; time_parts_json() gives it as post_rest_s).
    double   post_account_s = 0;     // accounts of the owners, host tier flush, smoothed row cost
    double   post_history_s = 0;     // tokens of the pass appended to the histories, prefix snapshots (snapshot_copy_s is inside)
    double   token_choice_s = 0;     // choosing the next token of every row that asked for one (below)
    double   token_deliver_s = 0;    // on_logits() per row: captures, stop conditions, on_token callbacks, finishing jobs (below)
    // Inside token_choice_s. choice_candidates_s is on the scheduler thread. The others are SUMS OVER THE SAMPLING
    // THREADS (SchedConfig::sample_threads; one thread when fewer than 4 rows ask): they are parts of
    // choice_thread_s, the summed time of the threads' loops, and are below token_choice_s only when one thread ran.
    //   choice_thread_s = choice_argmax_s + choice_logits_s + host_sample_s + loop overhead
    double   choice_candidates_s = 0; uint64_t choice_candidates_calls = 0;  // Engine::candidates (the first call of a step blocks on the one readback of all rows)
    double   choice_argmax_s = 0;     uint64_t choice_argmax_calls = 0;      // Engine::argmax (native engine: a host array read; the readback was inside decode, in busy_s)
    double   choice_logits_s = 0;     uint64_t choice_logits_calls = 0;      // Engine::logits for a whole-vocabulary scan (blocks on one readback per row)
    double   host_sample_s = 0;      // sampling on the host once the data is there: recent tokens, penalty, top-k, top-p, draw (candidates or whole vocabulary)
    double   choice_thread_s = 0;
    // Rows by the path their token came from; the four sum to the rows that asked for logits:
    uint64_t choice_greedy_rows = 0;     // Engine::argmax gave it (no logits on the host)
    uint64_t choice_candidate_rows = 0;  // sampled from the GPU's candidates
    uint64_t choice_full_scan_rows = 0;  // whole vocabulary on the host (capture_topk, top_k above the candidates, penalty fallback, no GPU choice)
    uint64_t choice_forced_rows = 0;     // forced token: nothing chosen
    // Inside token_deliver_s (scheduler thread only, so these PARTITION it with token_process_s as the remainder):
    //   token_deliver_s = deliver_logits_s + capture_s + deliver_sample_s + callback_s + finish_s + token_process_s
    double   deliver_logits_s = 0;   uint64_t deliver_logits_calls = 0;   // Engine::logits for captures (a readback unless the choice already read the row)
    double   capture_s = 0;          uint64_t capture_rows = 0;           // capture_topk: copy or partial sort of the whole vocabulary (tests, probes)
    double   deliver_sample_s = 0;   uint64_t deliver_full_scan_rows = 0; // token still unchosen at delivery: whole-vocabulary scan
    double   callback_s = 0;         uint64_t callback_calls = 0;         // inside GenParams::on_token (agent code: think and answer budgets, runtime budget)
    double   finish_s = 0;           uint64_t finishes = 0;               // finish() of jobs that ended on this token (result handed to the waiting thread)
    // token_process_s (derived in time_parts_json): the scheduler's own per-token work: forced tokens, end-of-generation
    // and stop-token checks, max_tokens, latency records. Detokenisation is not here: callers do it on their own threads.
    // Idle: the scheduler thread asleep on its condition variable because step() had nothing to run.
    // idle_s = idle_no_job_s + idle_blocked_s; idle_blocked_s = the three reasons below. The reason is taken when the
    // wait starts (first that applies, in this order): a job is parked without a seat; a job waits for KV memory
    // (set aside or deferred); otherwise (jobs exist but are paused or not admitted).
    double   idle_s = 0, idle_no_job_s = 0, idle_blocked_s = 0;
    double   idle_blocked_seat_s = 0, idle_blocked_kv_s = 0, idle_blocked_other_s = 0;
    uint64_t idle_waits = 0;
    // Waits per job: submit -> first batch that carried it; one stay without a seat (recorded when the seat is given);
    // submit -> first generated token.
    WaitHist queue_wait, park_wait, ttft;
};

// Measured cost of the contexts of one owner (an agent, a branch, a probe). The scheduler is the only writer; any
// thread may read. Counters only: nothing is scheduled by them. Every token of the process passes through the
// scheduler, so these do not depend on the owner ending in an orderly way.
struct Account {
    std::atomic<uint64_t> decode_tokens{0};          // tokens generated
    std::atomic<uint64_t> prefill_tokens{0};         // prompt tokens evaluated
    std::atomic<uint64_t> cached_tokens{0};          // prompt tokens served by a parked prefix snapshot
    std::atomic<uint64_t> forks{0};                  // contexts received by fork
    std::atomic<uint64_t> fork_inherited_tokens{0};  // their history at the fork (no prefill)
    std::atomic<uint64_t> steps{0};                  // forward passes the owner had rows in
    std::atomic<uint64_t> rows{0};                   // its rows in them (prompt rows and one per generated token)
    // GPU time. gpu_step_ns: duration of the forward passes the owner took part in, each counted once and in full.
    // That is measured, and owners that share a pass each count all of it (the sum over owners exceeds the busy
    // time). gpu_row_share_ns divides each pass among its owners by rows: an attribution rule, not a measurement.
    std::atomic<uint64_t> gpu_step_ns{0}, gpu_row_share_ns{0};
    std::atomic<uint64_t> mem_waits{0}, mem_defers{0};
    std::atomic<uint64_t> kv_evictions{0}, kv_restores{0}, kv_pages_to_host{0}, kv_pages_to_gpu{0};   // host tier, positional pages
    std::atomic<uint64_t> state_evictions{0}, state_reloads{0};                                       // host tier, recurrent state
    std::atomic<int64_t>  first_step_unix_ms{0}, last_step_unix_ms{0};
    // Set before the account is used and not changed afterwards: an account for the whole of something (a session)
    // that this one is a part of. Only its steps and gpu_step_ns are written through here, each pass counted once
    // however many of its parts were in it; everything else of the whole is the sum of its parts.
    std::shared_ptr<Account> group;
};

// The parts of post_step_s above and the step planning parts as flat JSON, with the derived remainders
// (post_rest_s, token_process_s, plan_rest_s = step_plan_s - rotate_s - defrag_s). One place for the key names:
// /v1/stats of housho-serve and the test outputs print this.
std::string time_parts_json(const Stats & s);

class Scheduler {
public:
    Scheduler(Engine & engine, const SchedConfig & cfg = {});
    ~Scheduler();

    // New empty context, or a fork of `parent` (same logical history, shared prefix memory).
    // create, release, generate, cancel and resume never wait for the scheduler: they are queued and applied in call
    // order at the next step boundary, so spawning many agents costs one boundary, not one per agent.
    // Callbacks run on the scheduler thread and may call these, but not the waiting calls (pause, length, history,
    // stats).
    CtxId create(CtxId parent = -1);
    // Sharing scope (permission boundary) of a context: parked snapshots are only reused, and a prefix in flight is only
    // waited for, between contexts of the same scope. 0 (default) is the common scope; a fork inherits its parent's.
    void  set_scope(CtxId id, uint64_t scope);
    // Whose account the context's cost is counted in from now on. A fork starts in its parent's account; what the
    // fork itself was counted for (forks, fork_inherited_tokens) moves with the context.
    // fork_moves: the record of the fork that made the context goes to the new account (a context received by fork).
    // False when a finished branch's context is taken over: the fork stays in the branch's account.
    void  set_account(CtxId id, std::shared_ptr<Account> acct, bool fork_moves = true);
    void  release(CtxId id);

    // Append `prompt` to the context and generate. One job per context at a time.
    std::shared_future<GenResult> generate(CtxId id, std::vector<Token> prompt, GenParams params = {});

    void cancel(CtxId id);
    // TEST HOOK: the context is not given prompt rows for the next `passes` scheduler passes although it stays admitted
    // (a creator that stands still). With HOUSHO_PREFIX_WAIT_VCLOCK=1 this is deterministic on the scripted engine.
    void test_stall(CtxId id, int passes);
    int  drop_snapshots();           // evicts every parked prefix snapshot (tests; memory pressure); returns how many
    void pause(CtxId id);
    void resume(CtxId id);

    int length(CtxId id);                       // tokens of the logical history (evaluated + pending); 0 if there is no such context
    CtxInfo info(CtxId id, bool with_state_bytes = false);
    std::vector<Token> history(CtxId id);       // the logical history itself

    Stats stats();
    std::vector<StepRecord> drain_trace();
    Engine & engine() { return eng_; }
    uint64_t generated() const { return generated_.load(std::memory_order_relaxed); }   // lock-free, for telemetry

private:
    struct Span;
    struct Job;
    struct Ctx;
    struct Snapshot;

    template <class F> auto call(F && f) -> decltype(f());   // run on the scheduler thread and wait
    void post(std::function<void()> f);                      // run on the scheduler thread, do not wait
    void loop();
    bool step();
    void finish(Ctx & c, StopReason why, const std::string & err = "");
    void on_logits(Ctx & c, const float * logits, Token presampled = -1);
    void append(Ctx & c, Token t);
    int  alloc_seq();
    bool evict_snapshot();
    bool park_snapshot(Ctx & c);     // false: not parked (no free sequence, or none are kept)
    void pfx_wait_end(Ctx & c);
    bool try_reuse(Ctx & c, const std::vector<Token> & prompt);
    void rotate();                           // who is on the GPU for the next step (rotate_quantum_s > 0)
    void tier_flush(Ctx & c);                // add what the host tier did to the context's sequence since the last call to its account
    std::vector<Token> collect(const Ctx & c) const;
    Ctx & at(CtxId id);

    Engine & eng_;
    SchedConfig cfg_;
    std::thread thread_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::function<void()>> cmds_;
    bool stop_ = false;

    // scheduler thread only
    std::unordered_map<CtxId, std::unique_ptr<Ctx>> ctxs_;
    std::vector<std::unique_ptr<Snapshot>> snaps_;
    std::set<int> free_seqs_;        // contexts take the lowest id, parked snapshots the highest
    // A sequence that was the source of a copy is only removed after the next forward pass has run: the backend
    // applies copies lazily, and a source removed before that leaves the copy incomplete.
    std::atomic<uint64_t> generated_{0};
    double fit_n_ = 0, fit_sx_ = 0, fit_sy_ = 0, fit_sxx_ = 0, fit_sxy_ = 0;   // decayed sums for the step-time fit
    int current_width() const;
    std::vector<int> pending_rm_;
    bool copies_pending_ = false;
    void copy_seq(int src, int dst);
    void drop_seq(int seq);
    void flush_removals();
    int frag_steps_ = 0;             // consecutive steps whose active sequences were not one run of ids
    void defragment();
    std::atomic<CtxId> next_id_{1};
    double row_ms_ = 0;                     // smoothed time per row of a step
    uint64_t tick_ = 0;
    bool census_ = false;                   // HOUSHO_DUP_CENSUS
    bool tiers_ = false;                    // HOUSHO_AGENT_TIERS
    double tier_dormant_s_ = 60, tier_soon_s_ = 2, tier_min_resident_s_ = 10, tier_max_wait_s_ = 30;
    int  tier_state(const Ctx & c, Clock::time_point now) const;
    void tier_update(Clock::time_point now);
    void tier_place(Clock::time_point now, int64_t submit_need);   // submit_need > 0: positions a job being submitted needs
    bool pfx_wait_ = false;                 // HOUSHO_PREFIX_WAIT (see step())
    double pfx_wait_max_s_ = 60;            // HOUSHO_PREFIX_WAIT_MAX_S
    // Ownership of a prefix in flight (see step()): pfx_epoch_ counts the creators a prefix has had; a context that
    // is no longer the creator (deposed after standing still) cannot report for the prefix any more.
    std::map<std::pair<uint64_t, int>, uint64_t> pfx_epoch_;
    // HOUSHO_PREFIX_AUTO_LCP=1 (default off): prefixes that were declared separately but begin with the same tokens
    // share that beginning too (step()); HOUSHO_PREFIX_AUTO_MIN: the shortest common beginning worth it (512 tokens)
    bool pfx_auto_lcp_ = false;
    int pfx_auto_min_ = 512;
    // HOUSHO_PREFIX_AUTO_DIAG=1 (default off): when a context with a declared prefix starts, the rows of that prefix
    // it must evaluate although another sequence holds or held them are counted under ONE cause (Stats::prefix_miss_*)
    // HOUSHO_PREFIX_AUTO_FULL=1 (default off, implies HOUSHO_PREFIX_AUTO_LCP): a fresh context whose job declares NO
    // boundary is treated as if it had declared its whole prompt but the last token, without parking a snapshot there
    // unless another context asks for exactly that; so common beginnings are found from the token sequences alone
    bool pfx_auto_full_ = false;
    bool pfx_diag_ = false;
    struct Evicted { uint64_t hash; int len; uint64_t scope; };
    std::deque<Evicted> evicted_;           // the last evicted snapshots (diagnostics only)
    bool park_auto_ = false;                // park_snapshot() is called for such a common beginning
    bool pfx_vclock_ = false;               // HOUSHO_PREFIX_WAIT_VCLOCK (tests): the bound counts scheduler passes, 1 pass = 1 s
    bool pfx_old_takeover_ = false;         // HOUSHO_PREFIX_WAIT_TEST_OLD (tests only): the behaviour before 2026-12-26, to show the tests catch it
    uint64_t pfx_vtick_ = 0;
    bool test_stalled_ = false;
    Clock::time_point pfx_now() const { return pfx_vclock_ ? t0_ + std::chrono::seconds((long long) pfx_vtick_) : Clock::now(); }
    bool pfx_wait_progress_ = false;   // HOUSHO_PREFIX_WAIT_PROGRESS: the wait bound counts from the creator's last progress
    uint64_t snap_gen_ = 0;                 // counts parked snapshots
    std::map<std::pair<uint64_t, int>, Clock::time_point> pfx_failed_;   // prefixes whose snapshot could not be parked, and when
    std::shared_ptr<std::atomic<int64_t>> cells_;
    Clock::time_point t0_;
    Stats st_;

    std::mutex trace_mu_;
    std::vector<StepRecord> trace_;

    // Experiments, off unless the environment asks (read once in the constructor; see the top of scheduler.cpp):
    // HOUSHO_PREFILL_POLICY chooses how many prompt rows a step with decoding contexts carries, HOUSHO_STEP_LOG
    // writes one line per step. Unset, no line of step() behaves differently.
    enum PolKind { PolFixed = 0, PolDecodeFirst, PolPrefillFirst, PolSplit, PolStepTarget, PolAdaptive };
    struct PrefillPol { int kind = PolFixed; double p1 = 0, p2 = 0, p3 = 0; };
    PrefillPol pol_;
    double pol_c_ms_ = 1.3;          // smoothed cost of one prompt row (ms), from steps with at least 64 of them
    double pol_gen_ = 300;           // smoothed tokens generated per finished job
    int    pol_since_prefill_ = 1 << 20;   // steps since the last one that carried prompt rows
    int    pol_prefill_only_run_ = 0;      // consecutive steps in which decoding contexts sat out
    void   pol_cost(double & a_ms, double & b_ms, double & c_ms) const;   // step ms = a + b * decoding rows + c * prompt rows
    std::FILE * step_log_ = nullptr;

    // Row selection for models whose sequences are cheap to keep (docs/muse-scheduler.md), off unless the environment
    // asks (read once in the constructor). It decides WHICH runnable contexts a pass carries and how many prompt rows;
    // what a context evaluates, and in which order, does not change. See the top of scheduler.cpp for the switches.
    struct RowPol {
        bool   on = false;
        int    decode_batch = 0;         // HOUSHO_DECODE_BATCH: most decoding rows of a pass (0: all)
        double budget_ms = 0;            // HOUSHO_STEP_BUDGET_MS: predicted time a pass may take (0: no budget)
        bool   aging = false;            // HOUSHO_SCHED_AGING: decoding rows and prompts in one order, longest wait first
        double max_wait_s = 10;          // HOUSHO_SCHED_MAX_WAIT_S: a context that waited this long is taken regardless (0: no bound)
        double a_ms = 26, b_ms = 0.61, g_ms = 0.036;   // HOUSHO_STEP_COST=a:b:g  ms = a + b * rows + g * sum(position of a row) / 1000
        double scale = 1;                // measured / predicted, smoothed (throttling, another kernel)
        int    prompt_rows = -1;         // budget mode: prompt rows of the pass being planned (-1: no limit from the plan)
    };
    RowPol rp_;
    bool rp_skip_once_ = false;
    void plan_rows(const std::vector<Ctx *> & by_seq);
};

}  // namespace housho
