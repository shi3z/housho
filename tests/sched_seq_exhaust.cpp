// Sequence ids exhausted while a copy is pending and a prefix snapshot is parked.
//
//   sched_seq_exhaust <model.gguf>
//
// The state: every sequence id is held by a context or a parked snapshot, a fork has just been issued (the
// scheduler's copies_pending_ is set and no forward pass has run since) and nothing waits on pending_rm_. One more
// create() then has to evict the snapshot. The evicted id is deferred (pending_rm_) because of the pending copy, so
// the free set is still empty; the old alloc_seq() erased begin() of that empty set and never returned, with the
// scheduler thread spinning inside std::set.
//
// Expected: the create succeeds (the snapshot's id is released) or fails with "out of sequences"; the scheduler
// keeps answering stats(); a further create fails cleanly; and what the existing contexts generate afterwards is
// token for token what a scheduler with plenty of ids generates from the same operations.
//
// HOUSHO_SEQ_ALLOC_OLD=1 restores the old allocation: the test then hangs after the line
// "about to create with ids exhausted" (run it under `timeout`; exit status 124 is the reproduction).
#include "housho/chat_format.h"
#include "housho/engine.h"
#include "housho/scheduler.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace housho;

static int failed = 0;
static void check(bool ok, const std::string & what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    std::fflush(stdout);
    failed += !ok;
}

struct Run {
    bool reached = false;            // the state above was reached before the extra create
    bool extra_ok = false;           // the extra context exists
    bool over_failed = false;        // one more create beyond every id failed cleanly
    Stats before, after, last;
    std::vector<Token> a, b, c, d;   // what the contexts generated afterwards
};

// A user turn and the start of a reply without reasoning, in the loaded model's chat format. For the old model this
// is the text the test always used ("<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n").
static const ChatFormat * g_fmt = nullptr;
static std::string turn(const std::string & user) { return g_fmt->user_message(user) + g_fmt->generation_prompt_direct(); }
// The first turn of a context: Muse Glimmer's template always starts with a system turn (and the begin-of-text token);
// the old model's test had none.
static std::string first(const std::string & user) {
    if (std::string(g_fmt->family()) != "muse") return turn(user);
    ChatSystem sys;
    sys.reasoning = "low";
    return g_fmt->system_message(sys) + turn(user);
}

// The same operations with n_seq ids. With 4 ids and 2 snapshots they end in the state described at the top.
static Run run(const char * model, int n_seq, bool announce) {
    Run r;
    EngineConfig ec;
    ec.model_path = model;
    ec.kv_unified = false;
    ec.quiet = true;
    ec.n_seq_max = n_seq;
    ec.n_ctx = n_seq * 4096;         // the same room per sequence in both runs
    Engine eng(ec);
    g_fmt = &eng.chat();
    SchedConfig sc;
    sc.max_snapshots = 2;
    sc.defrag_after = 0;             // no relocation: the ids stay where this test puts them
    sc.deterministic = true;         // one context per pass: tokens do not depend on what else exists
    Scheduler sch(eng, sc);

    const int G = 16;
    auto gen = [&](CtxId id, const std::string & text, int cache_prefix = 0) {
        GenParams p;
        p.max_tokens = G;
        p.ignore_eog = true;
        p.cache_prefix = cache_prefix;
        return sch.generate(id, eng.tokenize(text), p).get();
    };

    // A: a prompt whose prefix is parked as a snapshot (highest id). Passes follow the park (the rest of the prompt
    // and the generation), so no copy is pending when this returns.
    const std::string doc = "Inventory: node-1 is owned by team red, node-2 by team blue, node-3 by team green. ";
    const std::vector<Token> pa = eng.tokenize(first(doc + "Which team owns node-2?"));
    const CtxId a = sch.create();
    const GenResult ra = gen(a, first(doc + "Which team owns node-2?"), (int) pa.size() / 2);
    // B: an unrelated context
    const CtxId b = sch.create();
    const GenResult rb = gen(b, first("Name three prime numbers."));
    check(ra.reason != StopReason::Error && rb.reason != StopReason::Error, "two contexts generated (" + ra.error + rb.error + ")");
    // C: a fork of A. The copy is issued now and no job is running, so no pass follows it.
    const CtxId c = sch.create(a);
    r.before = sch.stats();
    r.reached = r.before.live_contexts == 3 && r.before.parked_snapshots == 1 && r.before.forks == 1 &&
                r.before.live_contexts + r.before.parked_snapshots == n_seq;

    if (announce) {
        std::printf("state: %d contexts, %d parked snapshot(s), %d ids, fork just issued\n", r.before.live_contexts, r.before.parked_snapshots, n_seq);
        std::printf("about to create with ids exhausted\n");
        std::fflush(stdout);
    }
    const CtxId d = sch.create();
    r.after = sch.stats();           // the old code never answers this
    r.extra_ok = sch.info(d).valid;
    if (announce) {
        std::printf("scheduler answered: %d contexts, %d parked snapshot(s), %llu eviction(s)\n", r.after.live_contexts, r.after.parked_snapshots,
                    (unsigned long long) r.after.snapshot_evictions);
        std::fflush(stdout);
        // beyond every id, with nothing left to evict: a clean failure, the context is simply absent
        const CtxId e = sch.create();
        const GenResult re = gen(e, first("Hello."));
        r.over_failed = !sch.info(e).valid && re.reason == StopReason::Error;
        std::printf("create beyond every id: %s (%s)\n", r.over_failed ? "refused" : "NOT refused", re.error.c_str());
        sch.release(e);              // unknown context: ignored
    }

    // the contexts that existed before, then the new one
    GenResult g = gen(a, g_fmt->after_turn(false) + turn("And node-3?"));
    r.a = g.tokens;
    check(g.reason != StopReason::Error, "context A continues (" + g.error + ")");
    g = gen(c, g_fmt->after_turn(false) + turn("And node-1?"));
    r.c = g.tokens;
    check(g.reason != StopReason::Error, "fork C continues (" + g.error + ")");
    g = gen(b, g_fmt->after_turn(false) + turn("Name three more."));
    r.b = g.tokens;
    check(g.reason != StopReason::Error, "context B continues (" + g.error + ")");
    if (r.extra_ok) {
        // not a continuation of the parked prefix: the snapshot (still parked in the reference run) is not used
        g = gen(d, first("What is the capital of France?"));
        r.d = g.tokens;
        check(g.reason != StopReason::Error, "new context D generates (" + g.error + ")");
    }
    r.last = sch.stats();
    for (CtxId id : {a, b, c, d}) sch.release(id);
    return r;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <model.gguf>\n", argv[0]);
        return 2;
    }
    setvbuf(stdout, nullptr, _IOLBF, 0);    // a hang must not take the lines printed so far with it
    std::printf("reference: 16 ids\n");
    const Run ref = run(argv[1], 16, false);
    check(ref.extra_ok && ref.before.parked_snapshots == 1, "reference run: no shortage, snapshot parked");

    std::printf("exhaustion: 4 ids, 2 snapshots%s\n", std::getenv("HOUSHO_SEQ_ALLOC_OLD") ? " (HOUSHO_SEQ_ALLOC_OLD set)" : "");
    const Run t = run(argv[1], 4, true);
    check(t.reached, "state reached: all ids in use, one snapshot parked, a fork pending");
    if (!t.reached) {
        std::printf("the test did not reach the state it is about: %d contexts, %d snapshots, %llu forks\n", t.before.live_contexts,
                    t.before.parked_snapshots, (unsigned long long) t.before.forks);
        return 3;
    }
    if (t.extra_ok) {
        check(t.after.live_contexts == 4 && t.after.parked_snapshots == 0 && t.after.snapshot_evictions == 1, "create succeeded by evicting the snapshot");
    } else {
        check(t.after.live_contexts == 3, "create failed cleanly (out of sequences)");
    }
    check(t.over_failed, "one more create fails cleanly and the scheduler goes on");
    check(t.last.live_contexts == (t.extra_ok ? 4 : 3), "no context lost");
    check(!t.a.empty() && t.a == ref.a, "context A: same tokens as without the shortage");
    check(!t.c.empty() && t.c == ref.c, "fork C: same tokens as without the shortage");
    check(!t.b.empty() && t.b == ref.b, "context B: same tokens as without the shortage");
    if (t.extra_ok) check(!t.d.empty() && t.d == ref.d, "new context D: same tokens as without the shortage");

    std::printf("%s\n", failed ? "FAILED" : "ALL PASSED");
    return failed ? 1 : 0;
}
