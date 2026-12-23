// VCM3 stability: many turns, tool waits, forks, cancellation, prefix snapshots and session restarts together, on state
// seats (HOUSHO_STATE_SEATS) with positional pages leaving the GPU too. scripts/vcm3_soak.sh runs it twice and compares.
//
//   vcm3_soak <model.gguf> --agents N [--wave W] [--seed 1] [--sessions 3] [--rounds 8] [--gen 40] [--prompt 1000]
//        [--prefix 500] [--groups 8] [--tool 40] [--tool-wait-ms 300] [--zero-wait-pct 25] [--long-wait-pct 5]
//        [--long-wait-ms 4000] [--fork-pct 12] [--fork-turns 3] [--fork-slots 32] [--cancel-pct 15] [--capture 8]
//        [--ctx 4096] [--idle-evict 0] [--quantum 0] [--seq-slack 2] [--stall-s 900] [--timing 0] [--out agents.txt]
//        [--token-base 1000] [--token-span 9000]      (ids of the prompt tokens; for models with a small vocabulary)
//        [--fork-kinds 15] [--cancel-kinds 7]   (to narrow a failure down. Bits: 1 idle, 2 late, 4 mid, 8 queued;
//                                 1 callback, 2 cancel, 4 prefill. A fork or cancellation of a kind that is switched off
//                                 does not happen; nothing else of the schedule changes its place.)
//        [--deterministic 0]     (1: SchedConfig::deterministic, one context per forward pass. For checking this test
//                                 itself on a backend whose results depend on the batch: the old backend, on the CPU)
//
// The logical schedule is a function of the options above except --wave, --fork-slots, --idle-evict, --quantum,
// --seq-slack, --stall-s, --timing, --ctx and --out (those change when things happen, never what is computed). It is
// printed as VCM3SOAK_PLAN, which must be the same line in the runs that are compared.
//
// Every agent has `sessions` sessions of `rounds` turns. A session is a new context whose first prompt is one of
// `groups` shared prefixes of `prefix` tokens followed by the agent's own `prompt` tokens; the prefixes are evaluated
// once before the agents start and parked as snapshots (GenParams::cache_prefix), so every session starts from a copy
// of a snapshot. The following turns append a tool result of about `tool` tokens. Even agents take the largest logit,
// odd ones sample (temperature 0.8, the generator continued from turn to turn).
// Between turns the agent waits: nothing (zero-wait-pct of the turns), tool-wait-ms to 1.5 times that, or long-wait-ms
// / 2 to 1.5 times long-wait-ms (long-wait-pct).
// Cancellation (cancel-pct of the turns), three kinds, each exact in the number of tokens:
//   callback  on_token returns false at the N-th generated token (StopReason::Callback)
//   cancel    on_token calls Scheduler::cancel() at the N-th token; the command is applied before the next step
//             (StopReason::Cancelled, N tokens)
//   prefill   a large tool result (8 x tool tokens) is submitted as an evaluation-only job that is cancelled from
//             on_scheduled, i.e. after the first step that carried it; how much of it was evaluated by then depends on
//             timing (all of it: the cancellation finds no job), but nothing is sampled and the rest stays pending, so
//             the turn that follows (a few more prompt tokens) starts from the same logical history in every run
//   A cancelled context goes on with its next turn like any other.
// Forks (fork-pct of the turns; one fork of an agent lives at a time, at most fork-slots at once), all through
// Scheduler::create(parent); the fork runs up to fork-turns turns of its own beside its parent and is released:
//   idle    right after the parent's turn ended
//   late    after the tool wait that follows the turn, which is made a long one: with seats the parent's state has
//           usually left the GPU by then (counted as far as the parent's account shows it, see VCM3SOAK_COVERAGE)
//   mid     from on_token at the N-th token of the parent's turn: the parent goes on decoding, the fork holds the same
//           state buffer and is outside the steps until the parent's turn has ended
//   queued  from on_token at the last token of the parent's turn, together with the parent's next turn (no tool wait):
//           both commands are applied at the same step boundary, so the fork is taken from a context that has a job
//           waiting for a place and has not evaluated any of it
//   Forks never happen at a point that depends on time: the parent's logical history at the fork is the same in every
//   run. A fork of a session that ends goes on after its parent's context has been released.
// Left out because it cannot be compared: cancelling a generation by time (the number of tokens would differ), and
// forking a context in the middle of a job at a point given by time.
//
// Per unit (agent or fork) and turn the generated tokens and the `capture` largest logits of every position (bit
// patterns) are hashed and written to --out, with the number of tokens and the stop reason, and for a fork the length
// of the history it was taken with. --timing 1 adds, after " | ", the turn's times in seconds since the start of the
// run (start = submitted, first = first generated token, end) and its waits (queue = until its first batch, park = for
// a seat, parks = times it was made to wait); compare such files with that part cut off.
// Also printed: VCM3SOAK_RESULT (throughput, prompt tokens evaluated, transfers, relocations and the state transfers
// they caused, host RAM peak), VCM3SOAK_WAITS (p50 / p95 / p99 / max), VCM3SOAK_COVERAGE (what really happened).
//   --wave W: the reference. W agents at a time (with their forks); run it without HOUSHO_STATE_SEATS and without a
//             host tier: nothing ever leaves the GPU (checked).
// Exit status: 0 ok, 1 an error or a failed check, 2 usage, 3 no turn ended for --stall-s seconds.
#include "housho/engine.h"
#include "housho/scheduler.h"

#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace housho;

static double num(const std::string & j, const std::string & key) {
    const size_t at = j.find("\"" + key + "\":");
    return at == std::string::npos ? 0.0 : atof(j.c_str() + at + key.size() + 3);
}
static uint64_t fnv(uint64_t h, const void * p, size_t n) {
    const unsigned char * b = (const unsigned char *) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}
static uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}
// one number of the schedule: a function of the seed and four coordinates only
static uint64_t pick(uint64_t seed, uint64_t a, uint64_t b, uint64_t c, uint64_t d) { return mix64(mix64(mix64(mix64(mix64(seed) ^ a) ^ b) ^ c) ^ d); }
static int g_token_base = 1000, g_token_span = 9000;             // prompt tokens are ids in [base, base + span)
static std::vector<Token> toks(int n, uint64_t salt) {
    std::vector<Token> v((size_t) n);
    uint64_t x = mix64(salt);
    for (int i = 0; i < n; ++i) x = mix64(x), v[(size_t) i] = g_token_base + (Token) (x % (uint64_t) g_token_span);
    return v;
}
static double vm_hwm_gib() {
    FILE * f = std::fopen("/proc/self/status", "r");
    if (!f) return 0;
    char line[256];
    double kb = 0;
    while (std::fgets(line, sizeof line, f)) if (!std::strncmp(line, "VmHWM:", 6)) kb = atof(line + 6);
    std::fclose(f);
    return kb / 1048576.0;
}
static double pct(std::vector<double> v, double p) {             // by copy: sorted here
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, (size_t) (p * (double) v.size()))];
}
static std::string dist(const char * name, const std::vector<double> & v) {
    char b[256];
    snprintf(b, sizeof b, "\"%s\":{\"n\":%zu,\"p50\":%.3f,\"p95\":%.3f,\"p99\":%.3f,\"max\":%.3f}", name, v.size(), pct(v, 0.50), pct(v, 0.95), pct(v, 0.99), v.empty() ? 0.0 : *std::max_element(v.begin(), v.end()));
    return b;
}

enum CancelKind { C_NONE, C_CALLBACK, C_CANCEL, C_PREFILL, C_KINDS };
enum ForkKind { F_NONE, F_IDLE, F_LATE, F_MID, F_QUEUED, F_KINDS };
static const char * const kCancel[] = {"none", "callback", "cancel", "prefill"};
static const char * const kFork[] = {"none", "idle", "late", "mid", "queued"};

struct Turn {
    std::vector<Token> prompt;
    std::vector<Token> extra;        // C_PREFILL: the prompt of the turn that follows the cancelled evaluation
    int  session = 0, round = 0;
    bool new_session = false;        // agents: release the context and start from a prefix snapshot again
    int  max_tokens = 0;
    CancelKind cancel = C_NONE;
    int  cancel_at = 0;              // generated tokens at which the turn is cancelled
    ForkKind fork = F_NONE;
    int  fork_at = 0;                // F_MID: generated tokens of this turn at which the fork is made
    int  fork_index = -1;
    int  wait_ms = 0;                // after the turn
};
struct Rec {
    int session, round, n;
    uint64_t tok_hash, logit_hash;
    StopReason reason;
    CancelKind cancel;
    bool chained;                    // submitted from on_token together with a fork of this context
    double start, queue, first, end, park;
    int parks;
};
struct Unit {                        // an agent, or one fork of an agent
    int agent = 0, child = -1;       // child: index among the agent's forks, -1 for the agent itself
    ForkKind kind = F_NONE;          // forks: how it was made
    int from_session = 0, from_round = 0;
    float temperature = 0;
    uint64_t seed = 0;
    std::vector<Turn> turns;
    std::vector<std::unique_ptr<Unit>> forks;
    // run
    CtxId ctx = -1;
    std::shared_ptr<Account> acct;
    std::vector<Rec> rec;            // under Runner::rec_mu
    std::string error;
    long submitted = 0;
    int  inherited = -1;             // forks: tokens of the logical history when its first turn was submitted (a function of the schedule)
    int  parent_on_host = -1;        // forks made by the agent's thread: what the parent's account showed (1: state in host memory)
    // Written on the scheduler thread by on_token of the unit's own running turn, read by the unit's thread after that
    // turn's future is ready (the promise is set after the callback returned).
    std::shared_future<GenResult> chained;
    bool   has_chained = false;
    double chained_start = 0;
};

struct Sem {
    std::mutex m;
    std::condition_variable cv;
    int n = 0;
    const std::atomic<bool> * stop = nullptr;
    bool acquire() {
        std::unique_lock<std::mutex> lk(m);
        cv.wait(lk, [&] { return n > 0 || stop->load(); });
        if (n <= 0) return false;
        --n;
        return true;
    }
    void release() { { std::lock_guard<std::mutex> lk(m); ++n; } cv.notify_all(); }
    void wake() { { std::lock_guard<std::mutex> lk(m); } cv.notify_all(); }
};

struct Runner {
    Scheduler & sch;
    int capture = 8;
    Sem slots;
    std::atomic<bool> stop{false};          // an error somewhere: nobody starts another turn
    std::atomic<long> generated{0}, turns_done{0}, errors{0};
    std::atomic<long> prefill_cancelled{0}, prefill_completed{0};
    std::atomic<double> last_turn{0};
    std::mutex rec_mu;
    Clock::time_point t0 = Clock::now();

    explicit Runner(Scheduler & s) : sch(s) { slots.stop = &stop; }
    double since() const { return seconds_since(t0); }

    void fail(Unit & u, const std::string & what) {
        {
            std::lock_guard<std::mutex> lk(rec_mu);
            if (u.error.empty()) u.error = what;
        }
        std::printf("agent %d%s error at %.1f s: %s\n", u.agent, u.child >= 0 ? (" fork " + std::to_string(u.child)).c_str() : "", since(), what.c_str());
        std::fflush(stdout);
        ++errors;
        stop = true;
        slots.wake();
    }

    void make_fork(Unit & parent, Unit & ch) {                   // any thread; the fork itself runs at the next step boundary
        ch.ctx = sch.create(parent.ctx);
        ch.acct = std::make_shared<Account>();
        sch.set_account(ch.ctx, ch.acct);
    }

    // Scheduler::generate for turn t of u. Called by the unit's thread, or (F_QUEUED) from on_token of turn t - 1.
    std::shared_future<GenResult> submit(Unit & u, size_t t, const std::vector<Token> & prompt) {
        const Turn & T = u.turns[t];
        GenParams p;
        p.max_tokens = T.max_tokens;
        p.temperature = u.temperature;
        p.seed = u.seed + (uint64_t) T.session;
        p.resume_sampler = true;                                 // a new context has no generator yet: seeded with p.seed
        p.capture_topk = capture;
        p.ignore_eog = true;
        if (T.cancel == C_CALLBACK || T.cancel == C_CANCEL || T.fork == F_MID || T.fork == F_QUEUED) {
            auto count = std::make_shared<int>(0);
            Unit * up = &u;
            p.on_token = [this, up, t, count](Token) {
                Unit & u = *up;
                const Turn & T = u.turns[t];
                const int n = ++*count;
                if (T.fork == F_MID && n == T.fork_at) make_fork(u, *u.forks[(size_t) T.fork_index]);
                if (T.cancel == C_CALLBACK && n == T.cancel_at) return false;
                if (T.cancel == C_CANCEL && n == T.cancel_at) sch.cancel(u.ctx);
                if (T.fork == F_QUEUED && n == T.max_tokens) {
                    // the last token of the turn: the next turn and the fork, in this order, at the same boundary
                    u.chained_start = since();
                    u.chained = submit(u, t + 1, u.turns[t + 1].prompt);
                    u.has_chained = true;
                    make_fork(u, *u.forks[(size_t) T.fork_index]);
                }
                return true;
            };
        }
        return sch.generate(u.ctx, prompt, p);
    }

    void run(Unit & u) {
        std::thread child;                                       // at most one fork of an agent lives at a time
        if (u.child >= 0) {
            // Where the fork was taken, as the scheduler sees it. Also for a context that could not be made.
            try { u.inherited = sch.length(u.ctx); } catch (const std::exception & e) { fail(u, std::string("fork: ") + e.what()); }
        }
        for (size_t t = 0; t < u.turns.size() && !stop; ++t) {
            const Turn & T = u.turns[t];
            if (T.new_session) {
                if (u.ctx >= 0) sch.release(u.ctx);              // a fork of the old session may still be running
                u.ctx = sch.create();
                u.acct = std::make_shared<Account>();
                sch.set_account(u.ctx, u.acct);
            }
            if (T.fork != F_NONE) {                              // the place of the fork is taken before the turn that may make it
                if (child.joinable()) child.join();
                if (!slots.acquire()) break;
            }
            std::shared_future<GenResult> fut;
            const bool chained = u.has_chained;
            double start = since(), start_gen = start;
            long sub = 0;
            if (chained) {
                fut = u.chained, start = start_gen = u.chained_start, u.has_chained = false;
                sub = (long) T.prompt.size();
            } else if (T.cancel == C_PREFILL) {
                GenParams p;
                p.max_tokens = 0;                                // evaluation only: no logits, the generator is not used
                p.temperature = u.temperature;
                p.seed = u.seed + (uint64_t) T.session;
                p.resume_sampler = true;
                const CtxId c = u.ctx;
                p.on_scheduled = [this, c] { sch.cancel(c); };
                const GenResult g0 = sch.generate(u.ctx, T.prompt, p).get();
                if (g0.reason == StopReason::Error) { fail(u, "session " + std::to_string(T.session) + " turn " + std::to_string(T.round) + " (evaluation to cancel): " + g0.error); break; }
                ++(g0.reason == StopReason::Cancelled ? prefill_cancelled : prefill_completed);
                start_gen = since();
                fut = submit(u, t, T.extra);
                sub = (long) (T.prompt.size() + T.extra.size());
            } else {
                fut = submit(u, t, T.prompt);
                sub = (long) T.prompt.size();
            }
            const GenResult g = fut.get();
            u.submitted += sub;
            const std::string where = "session " + std::to_string(T.session) + " turn " + std::to_string(T.round);
            if (g.reason == StopReason::Error) { fail(u, where + ": " + g.error); break; }
            uint64_t ht = 1469598103934665603ull, hl = ht;
            ht = fnv(ht, g.tokens.data(), g.tokens.size() * sizeof(Token));
            for (const auto & cap : g.capture) {
                hl = fnv(hl, cap.ids.data(), cap.ids.size() * sizeof(cap.ids[0]));
                hl = fnv(hl, cap.logits.data(), cap.logits.size() * sizeof(float));
            }
            {
                std::lock_guard<std::mutex> lk(rec_mu);
                u.rec.push_back({T.session, T.round, (int) g.tokens.size(), ht, hl, g.reason, T.cancel, chained, start, g.t_queue, start_gen + g.ttft, start_gen + g.t_total, g.t_parked, g.n_parks});
            }
            generated += (long) g.tokens.size();
            ++turns_done;
            last_turn = since();
            // what the schedule says the turn must have been; anything else is a defect of the scheduler or of this test
            const StopReason want = T.cancel == C_CALLBACK ? StopReason::Callback : T.cancel == C_CANCEL ? StopReason::Cancelled : StopReason::MaxTokens;
            const int want_n = T.cancel == C_CALLBACK || T.cancel == C_CANCEL ? T.cancel_at : T.max_tokens;
            if (g.reason != want || (int) g.tokens.size() != want_n) {
                fail(u, where + ": expected " + std::to_string(want_n) + " tokens and stop reason " + to_string(want) + ", got " + std::to_string(g.tokens.size()) + " and " + to_string(g.reason));
                break;
            }
            Unit * ch = T.fork != F_NONE ? u.forks[(size_t) T.fork_index].get() : nullptr;
            auto fork_here = [&] {
                ch->parent_on_host = u.acct->state_evictions.load() > u.acct->state_reloads.load() ? 1 : 0;
                make_fork(u, *ch);
            };
            if (ch && T.fork == F_IDLE) fork_here();
            if (ch && T.fork != F_LATE) child = std::thread([this, ch] { run(*ch); });   // F_MID, F_QUEUED: made by on_token during the turn
            if (T.wait_ms > 0 && !stop) std::this_thread::sleep_for(std::chrono::milliseconds(T.wait_ms));
            if (ch && T.fork == F_LATE) {
                fork_here();
                child = std::thread([this, ch] { run(*ch); });
            }
        }
        if (u.ctx >= 0) sch.release(u.ctx);
        if (child.joinable()) child.join();
        if (u.child >= 0) slots.release();
    }
};

int main(int argc, char ** argv) {
    if (argc < 2) return 2;
    int agents = 128, wave = 0, sessions = 3, rounds = 8, gen = 40, prompt = 1000, prefix = 500, groups = 8, tool = 40, tool_wait_ms = 300, zero_wait_pct = 25,
        long_wait_pct = 5, long_wait_ms = 4000, fork_pct = 12, fork_turns = 3, fork_slots = 32, cancel_pct = 15, capture = 8, ctx = 4096, idle_evict = 0, quantum = 0,
        seq_slack = 2, stall_s = 900, timing = 0, deterministic = 0, fork_kinds = 15, cancel_kinds = 7;
    long seed = 1;
    std::string out;
    for (int i = 2; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        const char * v = argv[i + 1];
        if (a == "--agents") agents = atoi(v);
        else if (a == "--wave") wave = atoi(v);
        else if (a == "--seed") seed = atol(v);
        else if (a == "--sessions") sessions = atoi(v);
        else if (a == "--rounds") rounds = atoi(v);
        else if (a == "--gen") gen = atoi(v);
        else if (a == "--prompt") prompt = atoi(v);
        else if (a == "--prefix") prefix = atoi(v);
        else if (a == "--groups") groups = atoi(v);
        else if (a == "--tool") tool = atoi(v);
        else if (a == "--tool-wait-ms") tool_wait_ms = atoi(v);
        else if (a == "--zero-wait-pct") zero_wait_pct = atoi(v);
        else if (a == "--long-wait-pct") long_wait_pct = atoi(v);
        else if (a == "--long-wait-ms") long_wait_ms = atoi(v);
        else if (a == "--fork-pct") fork_pct = atoi(v);
        else if (a == "--fork-turns") fork_turns = atoi(v);
        else if (a == "--fork-slots") fork_slots = atoi(v);
        else if (a == "--cancel-pct") cancel_pct = atoi(v);
        else if (a == "--capture") capture = atoi(v);
        else if (a == "--ctx") ctx = atoi(v);
        else if (a == "--idle-evict") idle_evict = atoi(v);
        else if (a == "--quantum") quantum = atoi(v);
        else if (a == "--seq-slack") seq_slack = atoi(v);
        else if (a == "--stall-s") stall_s = atoi(v);
        else if (a == "--timing") timing = atoi(v);
        else if (a == "--out") out = v;
        else if (a == "--deterministic") deterministic = atoi(v);
        else if (a == "--fork-kinds") fork_kinds = atoi(v);
        else if (a == "--cancel-kinds") cancel_kinds = atoi(v);
        else if (a == "--token-base") g_token_base = atoi(v);
        else if (a == "--token-span") g_token_span = std::max(1, atoi(v));
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    if ((argc - 2) % 2 != 0) { std::fprintf(stderr, "option %s has no value\n", argv[argc - 1]); return 2; }
    if (agents < 1 || sessions < 1 || rounds < 1 || gen < 4 || prompt < 1 || tool < 1 || prefix < 0 || fork_turns < 1 || tool_wait_ms < 0 || long_wait_ms < 0) {
        std::fprintf(stderr, "agents, sessions, rounds, prompt, tool, fork-turns >= 1, gen >= 4\n");
        return 2;
    }
    if (prefix == 0 || groups < 1) prefix = 0, groups = 0;
    const int width = wave > 0 ? std::min(wave, agents) : agents;
    if (fork_pct > 0 && fork_slots < 1) fork_slots = 1;
    if (fork_pct <= 0) fork_pct = 0, fork_slots = 0;
    fork_slots = std::min(fork_slots, width);                    // one fork per agent at a time

    // ---- the schedule ----
    const uint64_t S = (uint64_t) seed;
    std::vector<std::vector<Token>> prefixes;
    for (int g = 0; g < groups; ++g) prefixes.push_back(toks(prefix, pick(S, 1, (uint64_t) g, 0, 0)));
    std::vector<std::unique_ptr<Unit>> units;
    long plan_turns = 0, plan_fork[F_KINDS] = {0}, plan_cancel[C_KINDS] = {0}, plan_long = 0, plan_zero = 0, plan_wait_ms = 0, plan_gen = 0, plan_prompt = 0;
    int max_len = 0;
    uint64_t plan_hash = 1469598103934665603ull;
    auto plan_turn = [&](Unit & u, Turn & T, uint64_t a, uint64_t b, bool may_cancel_prefill) {
        // a, b: coordinates of the turn (agent, turn) or (agent, fork and turn)
        if ((int) (pick(S, 10, a, b, 0) % 100) < cancel_pct) {
            T.cancel = (CancelKind) (1 + pick(S, 11, a, b, 0) % 3);
            if (T.cancel == C_PREFILL && !may_cancel_prefill) T.cancel = C_CALLBACK;
            if (!(cancel_kinds >> (T.cancel - 1) & 1)) T.cancel = C_NONE;
            if (T.cancel == C_PREFILL) {
                // a large tool result (several steps of evaluation while others decode), so that the cancellation
                // usually finds it partly evaluated
                T.prompt = toks(8 * tool + (int) (pick(S, 15, a, b, 0) % 64), pick(S, 16, a, b, 0));
                T.extra = toks(6 + (int) (pick(S, 12, a, b, 0) % 5), pick(S, 13, a, b, 0));
            }
            else if (T.cancel != C_NONE) T.cancel_at = 1 + (int) (pick(S, 14, a, b, 0) % (uint64_t) (T.max_tokens - 1));     // 1 .. max_tokens - 1
        }
        (void) u;
    };
    for (int i = 0; i < agents; ++i) {
        units.emplace_back(new Unit);
        Unit & u = *units.back();
        u.agent = i;
        u.temperature = i % 2 ? 0.8f : 0.0f;
        u.seed = pick(S, 2, (uint64_t) i, 0, 0);
        u.turns.resize((size_t) sessions * rounds);
        std::vector<int> len_after(u.turns.size(), 0);           // upper bound of the context after turn t
        bool prev_chained = false;
        int len = 0;
        for (int t = 0; t < sessions * rounds; ++t) {
            Turn & T = u.turns[(size_t) t];
            T.session = t / rounds, T.round = t % rounds;
            T.new_session = T.round == 0;
            const uint64_t a = (uint64_t) i, b = (uint64_t) t;
            if (T.new_session) {
                len = 0;
                if (groups > 0) T.prompt = prefixes[(size_t) ((i + T.session) % groups)];
                const std::vector<Token> own = toks(prompt + (i % 7) * 13, pick(S, 3, a, b, 0));
                T.prompt.insert(T.prompt.end(), own.begin(), own.end());
            } else {
                T.prompt = toks(tool + (i + 3 * t) % 9, pick(S, 3, a, b, 0));
            }
            T.max_tokens = gen + (i + t) % 5;
            plan_turn(u, T, a, b, !T.new_session && !prev_chained);
            const bool last_of_session = T.round == rounds - 1, last = t == sessions * rounds - 1;
            if ((int) (pick(S, 20, a, b, 0) % 100) < fork_pct && !prev_chained) {
                T.fork = (ForkKind) (1 + pick(S, 21, a, b, 0) % 4);
                const bool cut = T.cancel == C_CALLBACK || T.cancel == C_CANCEL;       // the turn does not reach its last token
                if (T.fork == F_QUEUED && (cut || last_of_session)) T.fork = F_IDLE;
                if (T.fork == F_MID && cut) T.fork = F_IDLE;
                if (T.fork == F_LATE && last) T.fork = F_IDLE;
                if (!(fork_kinds >> (T.fork - 1) & 1)) T.fork = F_NONE;
                if (T.fork == F_MID) T.fork_at = 1 + (int) (pick(S, 22, a, b, 0) % (uint64_t) (T.max_tokens - 1));
            }
            // the wait after the turn
            const int w = (int) (pick(S, 30, a, b, 0) % 100);
            const int jitter = (int) (pick(S, 31, a, b, 0) % 1000);
            bool is_long = w >= zero_wait_pct && w < zero_wait_pct + long_wait_pct;
            if (T.fork == F_LATE) is_long = true;
            if (last || T.fork == F_QUEUED) T.wait_ms = 0;
            else if (is_long) T.wait_ms = long_wait_ms / 2 + (int) ((long) long_wait_ms * jitter / 1000);
            else if (w < zero_wait_pct) T.wait_ms = 0;
            else T.wait_ms = tool_wait_ms + (int) ((long) tool_wait_ms * jitter / 2000);
            if (T.wait_ms == 0) ++plan_zero; else if (is_long) ++plan_long;
            len += (int) (T.prompt.size() + T.extra.size()) + T.max_tokens;
            len_after[(size_t) t] = len;
            prev_chained = T.fork == F_QUEUED;
        }
        for (int t = 0; t < sessions * rounds; ++t) {
            Turn & T = u.turns[(size_t) t];
            if (T.fork != F_NONE) {
                T.fork_index = (int) u.forks.size();
                u.forks.emplace_back(new Unit);
                Unit & c = *u.forks.back();
                const uint64_t a = (uint64_t) i, f = (uint64_t) T.fork_index;
                c.agent = i, c.child = T.fork_index, c.kind = T.fork, c.from_session = T.session, c.from_round = T.round;
                c.temperature = pick(S, 40, a, f, 0) % 2 ? 0.8f : 0.0f;
                c.seed = pick(S, 41, a, f, 0);
                c.turns.resize((size_t) std::max(1, fork_turns - (int) (pick(S, 42, a, f, 0) % 2)));
                // a queued fork also holds the parent's next prompt
                int len = len_after[(size_t) (T.fork == F_QUEUED ? t + 1 : t)];
                for (size_t k = 0; k < c.turns.size(); ++k) {
                    Turn & C = c.turns[k];
                    C.session = T.session, C.round = (int) k;
                    C.prompt = toks(tool + (int) ((i + k) % 9), pick(S, 43, a, f, k));
                    C.max_tokens = std::max(4, gen * 2 / 3 + (int) ((i + k) % 5));
                    plan_turn(c, C, a, 1000000ull + f * 1000ull + k, true);
                    C.wait_ms = k + 1 == c.turns.size() || pick(S, 44, a, f, k) % 2 ? 0 : tool_wait_ms;
                    len += (int) (C.prompt.size() + C.extra.size()) + C.max_tokens;
                }
                max_len = std::max(max_len, len);
            }
            max_len = std::max(max_len, len_after[(size_t) t]);
        }
        auto count = [&](const Unit & x) {
            for (const Turn & T : x.turns) {
                ++plan_turns, ++plan_fork[T.fork], ++plan_cancel[T.cancel];
                plan_wait_ms += T.wait_ms;
                plan_gen += T.cancel == C_CALLBACK || T.cancel == C_CANCEL ? T.cancel_at : T.max_tokens;
                plan_prompt += (long) (T.prompt.size() + T.extra.size());
                plan_hash = fnv(plan_hash, T.prompt.data(), T.prompt.size() * sizeof(Token));
                plan_hash = fnv(plan_hash, T.extra.data(), T.extra.size() * sizeof(Token));
                const int v[] = {T.session, T.round, T.new_session, T.max_tokens, T.cancel, T.cancel_at, T.fork, T.fork_at, T.fork_index, T.wait_ms};
                plan_hash = fnv(plan_hash, v, sizeof v);
            }
            plan_hash = fnv(plan_hash, &x.seed, sizeof x.seed);
            plan_hash = fnv(plan_hash, &x.temperature, sizeof x.temperature);
        };
        count(u);
        for (const auto & c : u.forks) count(*c);
    }
    std::printf("VCM3SOAK_PLAN {\"seed\":%ld,\"agents\":%d,\"sessions\":%d,\"rounds\":%d,\"turns\":%ld,\"tokens_to_generate\":%ld,\"prompt_tokens\":%ld,\"prefix_tokens\":%d,\"prefix_groups\":%d,"
                "\"forks_idle\":%ld,\"forks_late\":%ld,\"forks_mid\":%ld,\"forks_queued\":%ld,\"cancel_callback\":%ld,\"cancel_cancel\":%ld,\"cancel_prefill\":%ld,"
                "\"waits_zero\":%ld,\"waits_long\":%ld,\"wait_s_total\":%.1f,\"context_max\":%d,\"hash\":\"%016lx\"}\n",
                seed, agents, sessions, rounds, plan_turns, plan_gen, plan_prompt + (long) groups * prefix, prefix, groups, plan_fork[F_IDLE], plan_fork[F_LATE], plan_fork[F_MID], plan_fork[F_QUEUED],
                plan_cancel[C_CALLBACK], plan_cancel[C_CANCEL], plan_cancel[C_PREFILL], plan_zero, plan_long, plan_wait_ms / 1e3, max_len, (unsigned long) plan_hash);
    std::fflush(stdout);
    if (max_len + 8 > ctx) { std::fprintf(stderr, "the longest context of the schedule (%d tokens) does not fit --ctx %d\n", max_len, ctx); return 2; }

    // ---- engine and scheduler ----
    // Ids: the agents of one wave, the forks that may live beside them, the snapshots; `seq_slack` more. With fewer
    // spare ids, new contexts take ids whose removal is still deferred (Scheduler::alloc_seq) more often.
    const int n_seq = width + fork_slots + groups + std::max(0, seq_slack);
    EngineConfig ec;
    ec.kv_unified = false;
    ec.quiet = true;
    ec.model_path = argv[1];
    ec.n_seq_max = n_seq;
    ec.n_ctx = n_seq * ctx;
    Engine eng(ec);
    SchedConfig sc;
    sc.max_snapshots = groups;
    sc.trace = true;
    sc.rotate_quantum_tokens = quantum;
    sc.state_evict_idle = idle_evict != 0;
    sc.deterministic = deterministic != 0;
    Scheduler sch(eng, sc);
    size_t page_b = 0, state_b = 0;
    eng.tier_unit_bytes(&page_b, &state_b);
    std::printf("agents %d, %s, state seats %d (0: one state per sequence), state %.1f MiB, page %.2f MiB, sequences %d (forks at once %d, snapshots %d), host tier for pages %s\n", agents,
                wave > 0 ? ("waves of " + std::to_string(width)).c_str() : "all at once", eng.state_seats(), state_b / 1048576.0, page_b / 1048576.0, n_seq, fork_slots, groups,
                eng.kv_tiered() ? "on" : "off");
    double gpu_alloc = 0;
    for (const auto & kv : eng.memory_breakdown()) std::printf("  gpu memory %s %.2f GiB\n", kv.first.c_str(), kv.second / 1073741824.0), gpu_alloc += (double) kv.second;
    std::fflush(stdout);

    Runner R(sch);
    R.capture = capture;
    R.slots.n = fork_slots;
    bool ok = true;
    long warm_submitted = 0;
    // the shared prefixes, one after the other, each parked as a snapshot at its end
    for (int g = 0; g < groups && ok; ++g) {
        const CtxId c = sch.create();
        GenParams p;
        p.max_tokens = 0;
        p.cache_prefix = prefix;
        const GenResult r = sch.generate(c, prefixes[(size_t) g], p).get();
        warm_submitted += prefix;
        sch.release(c);
        if (r.reason == StopReason::Error) { std::printf("prefix %d error: %s\n", g, r.error.c_str()); ok = false; }
    }
    if (ok && groups > 0) {
        const Stats s0 = sch.stats();
        if (s0.parked_snapshots != groups) { std::printf("%d prefix snapshots parked, %d expected\n", s0.parked_snapshots, groups); ok = false; }
    }
    const double t_warm = R.since();

    // progress, and the end of a run in which nothing moves any more
    std::atomic<bool> done{false};
    auto write_out = [&] {
        if (out.empty()) return true;
        FILE * f = std::fopen(out.c_str(), "w");
        if (!f) { std::perror("out"); return false; }
        std::lock_guard<std::mutex> lk(R.rec_mu);
        auto lines = [&](const Unit & u) {
            for (const Rec & r : u.rec) {
                if (u.child < 0) std::fprintf(f, "agent %d session %d turn %d", u.agent, r.session, r.round);
                else std::fprintf(f, "agent %d fork %d %s of session %d turn %d with %d tokens, turn %d", u.agent, u.child, kFork[u.kind], u.from_session, u.from_round, u.inherited, r.round);
                std::fprintf(f, " tokens %d %016lx logits %016lx stop %s cancel %s%s", r.n, (unsigned long) r.tok_hash, (unsigned long) r.logit_hash, to_string(r.reason), kCancel[r.cancel],
                             r.chained ? " chained" : "");
                if (timing) std::fprintf(f, " | start %.3f queue %.3f first %.3f end %.3f park %.3f parks %d", r.start, r.queue, r.first, r.end, r.park, r.parks);
                std::fprintf(f, "\n");
            }
            if (!u.error.empty()) std::fprintf(f, "agent %d%s error\n", u.agent, u.child >= 0 ? (" fork " + std::to_string(u.child)).c_str() : "");
        };
        for (const auto & u : units) {
            lines(*u);
            for (const auto & c : u->forks) lines(*c);
        }
        std::fclose(f);
        return true;
    };
    R.last_turn = R.since();
    std::thread monitor([&] {
        double next = 60;
        while (!done) {
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            const double t = R.since();
            if (t >= next) {
                std::printf("progress %.0f s: %ld of %ld turns, %ld tokens generated, %ld errors\n", t, R.turns_done.load(), plan_turns, R.generated.load(), R.errors.load());
                std::fflush(stdout);
                next += 60;
            }
            if (stall_s > 0 && t - R.last_turn.load() > stall_s && !done) {
                std::printf("STALLED: no turn has ended for %d s (%ld of %ld turns done, %.0f s since the start); what was recorded is written, the process ends\n", stall_s, R.turns_done.load(),
                            plan_turns, t);
                write_out();
                std::printf("RUN FAILED\n");
                std::fflush(stdout);
                _exit(3);
            }
        }
    });
    if (ok) {
        for (int first = 0; first < agents; first += width) {
            std::vector<std::thread> th;
            for (int i = first; i < std::min(agents, first + width); ++i) th.emplace_back([&R, &units, i] { R.run(*units[(size_t) i]); });
            for (auto & t : th) t.join();
        }
    }
    const double wall = R.since();
    done = true;
    monitor.join();

    // ---- what happened ----
    long steps = 0, dec_rows = 0, pre_rows = 0, dec_steps = 0, dec_max = 0, n_runs = 0;
    double step_ms = 0;
    for (const StepRecord & r : sch.drain_trace()) {
        ++steps, dec_rows += r.n_decode, pre_rows += r.n_prefill, step_ms += r.dur_ms, n_runs += r.n_runs;
        dec_steps += r.n_decode > 0;
        dec_max = std::max<long>(dec_max, r.n_decode);
    }
    std::printf("VCM3SOAK_STEPS {\"agents\":%d,\"seats\":%d,\"steps\":%ld,\"busy_s\":%.2f,\"decoding_per_step_mean\":%.2f,\"decoding_per_decode_step_mean\":%.2f,\"decoding_per_step_max\":%ld,"
                "\"prompt_rows_per_step_mean\":%.1f,\"step_ms_mean\":%.2f,\"passes_per_step_mean\":%.2f}\n",
                agents, eng.state_seats(), steps, step_ms / 1e3, steps ? (double) dec_rows / steps : 0.0, dec_steps ? (double) dec_rows / dec_steps : 0.0, dec_max,
                steps ? (double) pre_rows / steps : 0.0, steps ? step_ms / steps : 0.0, steps ? (double) n_runs / steps : 0.0);
    const Stats s = sch.stats();
    const std::string x = eng.transfer_report(), m = eng.memory_report();
    long submitted = warm_submitted, turns = 0, forks_run[F_KINDS] = {0}, cancels[C_KINDS] = {0}, late_on_host = 0, idle_on_host = 0, chained_turns = 0, chained_parked = 0;
    int errors = 0;
    std::vector<double> d_park, d_first, d_turn, d_queue, d_agent_park, d_agent_end;
    auto tally = [&](const Unit & u, double * park_sum) {
        submitted += u.submitted, errors += !u.error.empty();
        for (const Rec & r : u.rec) {
            ++turns, ++cancels[r.cancel];
            d_park.push_back(r.park), d_first.push_back(r.first - r.start), d_turn.push_back(r.end - r.start), d_queue.push_back(r.queue);
            *park_sum += r.park;
            if (r.chained) ++chained_turns, chained_parked += r.parks > 0;
        }
    };
    for (const auto & u : units) {
        double park = 0;
        tally(*u, &park);
        for (const auto & c : u->forks) {
            if (c->ctx < 0) continue;                            // not reached
            ++forks_run[c->kind];
            if (c->kind == F_LATE) late_on_host += c->parent_on_host == 1;
            if (c->kind == F_IDLE) idle_on_host += c->parent_on_host == 1;
            tally(*c, &park);
        }
        d_agent_park.push_back(park);
        if (!u->rec.empty()) d_agent_end.push_back(u->rec.back().end);
    }
    if (!write_out()) return 2;
    const long evals = (long) s.prefill_tokens;
    const long generated = R.generated.load();
    std::printf("VCM3SOAK_RESULT {\"agents\":%d,\"wave\":%d,\"seats\":%d,\"seed\":%ld,\"idle_evict\":%d,\"wall_s\":%.2f,\"warm_s\":%.2f,\"turns\":%ld,\"turns_planned\":%ld,\"generated\":%ld,\"tok_s\":%.2f,"
                "\"prompt_submitted\":%ld,\"prompt_evaluated\":%ld,\"inherited_tokens\":%lu,\"snapshot_hits\":%lu,\"snapshot_misses\":%lu,\"snapshot_evictions\":%lu,\"errors\":%d,"
                "\"state_evictions\":%ld,\"state_reloads\":%ld,\"state_gib_to_host\":%.2f,\"state_gib_to_gpu\":%.2f,\"state_sync_waits\":%ld,"
                "\"kv_evictions\":%ld,\"kv_restores\":%ld,\"kv_pages_to_host\":%ld,\"kv_pages_to_gpu\":%ld,\"kv_gib_to_host\":%.2f,\"kv_gib_to_gpu\":%.2f,\"kv_host_pinned_gib\":%.2f,"
                "\"parks\":%lu,\"rotations\":%lu,\"rotated_out\":%lu,\"seat_state_evictions\":%lu,\"idle_state_evictions\":%lu,\"seats_blocking\":%lu,\"park_wait_s\":%.1f,\"park_wait_max_s\":%.2f,"
                "\"mem_waits\":%lu,\"mem_defers\":%lu,\"relocations\":%lu,\"relocation_s\":%.3f,\"state_evictions_by_relocation\":%lu,\"state_reloads_by_relocation\":%lu,"
                "\"host_ram_peak_gib\":%.2f,\"gpu_allocated_gib\":%.2f}\n",
                agents, wave, eng.state_seats(), seed, idle_evict, wall, t_warm, turns, plan_turns, generated, generated / wall, submitted, evals, (unsigned long) s.cached_tokens,
                (unsigned long) s.snapshot_hits, (unsigned long) s.snapshot_misses, (unsigned long) s.snapshot_evictions, errors,
                (long) num(x, "state_evictions"), (long) num(x, "state_reloads"), num(x, "state_bytes_to_host") / 1073741824.0, num(x, "state_bytes_to_gpu") / 1073741824.0, (long) num(x, "state_sync_waits"),
                (long) num(m, "evictions"), (long) num(m, "restores"), (long) num(m, "pages_to_host"), (long) num(m, "pages_to_gpu"), num(x, "bytes_to_host") / 1073741824.0,
                num(x, "bytes_to_gpu") / 1073741824.0, num(m, "host_pinned_bytes") / 1073741824.0,
                (unsigned long) s.parks, (unsigned long) s.rotations, (unsigned long) s.rotated_out, (unsigned long) s.seat_state_evictions, (unsigned long) s.idle_state_evictions,
                (unsigned long) s.seats_blocking, s.park_wait_s, s.park_wait_max_s, (unsigned long) s.mem_waits, (unsigned long) s.mem_defers, (unsigned long) s.relocations, s.relocation_s,
                (unsigned long) s.relocation_state_evictions, (unsigned long) s.relocation_state_reloads, vm_hwm_gib(), gpu_alloc / 1073741824.0);
    // seconds; per turn of every agent and fork, and per agent (its forks included) the sum of its waits for a seat
    std::printf("VCM3SOAK_WAITS {%s,%s,%s,%s,%s,%s}\n", dist("park_wait_per_turn_s", d_park).c_str(), dist("first_token_wait_s", d_first).c_str(), dist("turn_s", d_turn).c_str(),
                dist("queue_s", d_queue).c_str(), dist("park_wait_per_agent_s", d_agent_park).c_str(), dist("agent_last_turn_end_s", d_agent_end).c_str());
    // What the run really exercised. on_host: the parent's account showed more state evictions than reloads when its
    // thread made the fork (only with a host tier for pages, where accounts are updated every step; a relocation of the
    // evicted parent is not seen). chained_parked: turns submitted together with a queued fork that waited for a seat.
    std::printf("VCM3SOAK_COVERAGE {\"forks_idle\":%ld,\"forks_late\":%ld,\"forks_mid\":%ld,\"forks_queued\":%ld,\"forks_scheduler\":%lu,\"idle_parent_on_host\":%ld,\"late_parent_on_host\":%ld,"
                "\"queued_parent_turns\":%ld,\"queued_parent_parked\":%ld,\"turns_cancel_callback\":%ld,\"turns_cancel_cancel\":%ld,\"turns_cancel_prefill\":%ld,"
                "\"prefill_cancelled_in_time\":%ld,\"prefill_already_complete\":%ld}\n",
                forks_run[F_IDLE], forks_run[F_LATE], forks_run[F_MID], forks_run[F_QUEUED], (unsigned long) s.forks, idle_on_host, late_on_host, chained_turns, chained_parked,
                cancels[C_CALLBACK], cancels[C_CANCEL], cancels[C_PREFILL], R.prefill_cancelled.load(), R.prefill_completed.load());
    std::printf("VCM3SOAK_TRANSFER %s\n", x.c_str());
    std::printf("VCM3SOAK_MEMORY %s\n", m.c_str());
    ok = ok && errors == 0 && R.errors.load() == 0;
    if (turns != plan_turns) { std::printf("%ld of %ld planned turns were run\n", turns, plan_turns); ok = false; }
    // prefix reuse is part of the schedule only while every snapshot stays: an evicted one turns later sessions into
    // full evaluations, at a point that depends on timing
    if (s.snapshot_evictions != 0) { std::printf("%lu prefix snapshots were evicted: prefix reuse was not the same for every session\n", (unsigned long) s.snapshot_evictions); ok = false; }
    if (groups > 0 && (long) s.snapshot_hits != (long) agents * sessions) { std::printf("%lu sessions started from a snapshot, %ld expected\n", (unsigned long) s.snapshot_hits, (long) agents * sessions); ok = false; }
    if (wave > 0 && (num(x, "state_evictions") != 0 || num(m, "evictions") != 0 || eng.state_seats() != 0 || eng.kv_tiered())) {
        std::printf("reference run with state seats or a host tier, or something left the GPU: not a clean reference\n");
        ok = false;
    }
    std::printf(ok ? "RUN OK\n" : "RUN FAILED\n");
    return ok ? 0 : 1;
}
