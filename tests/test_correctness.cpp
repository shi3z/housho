// Numerical correctness of the shared runtime against clean, uncached, one-at-a-time execution.
//
//   1. batching      several sequences decoded in one batch, mixed with a prefill, give the logits of solo runs
//   2. fork          a child forked from a parent continues bit-identically to a clean context holding the same
//                    tokens; the parent is unaffected by the child; a grandchild survives its ancestors
//   3. snapshot      a prompt served from a parked prefix snapshot is bit-identical to the uncached prompt
//   3b. together     forks decoded in the same batches stay within the backend's batch-boundary noise and answer
//                    twelve different questions about the shared prefix correctly
//   4. lifecycle     pause, resume, cancel, reuse of a context after cancellation
//
// Every comparison is teacher forced: the reference run fixes the continuation, the tested run is fed the same
// tokens, and the top-k logits of every position are compared.
//
// usage: test_correctness <model.gguf> [unified=1]
#include "housho/scheduler.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

using namespace housho;

static int g_fail = 0;

static void check(bool ok, const std::string & what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) g_fail++;
}

struct Diff {
    int positions = 0, top1_mismatch = 0, missing = 0, n = 0;
    double max_abs = 0, sum_abs = 0;
    double mean() const { return n ? sum_abs / n : 0.0; }
};

// compare the reference top-k logits with the tested run's (same ids must be present)
static Diff compare(const GenResult & ref, const GenResult & got) {
    Diff d;
    d.positions = (int) std::min(ref.capture.size(), got.capture.size());
    if (ref.capture.size() != got.capture.size()) d.top1_mismatch += 1000;
    for (int i = 0; i < d.positions; ++i) {
        const StepCapture & a = ref.capture[i];
        const StepCapture & b = got.capture[i];
        if (a.ids[0] != b.ids[0]) d.top1_mismatch++;
        if (std::getenv("HOUSHO_TEST_VERBOSE")) {
            double mx = 0;
            for (size_t k = 0; k < a.ids.size() / 2; ++k)
                for (size_t m = 0; m < b.ids.size(); ++m)
                    if (b.ids[m] == a.ids[k]) mx = std::max(mx, (double) std::fabs(a.logits[k] - b.logits[m]));
            std::printf("      pos %2d ref top %d (%.2f, margin %.2f) got top %d (%.2f) max|d| %.3f\n", i, a.ids[0], a.logits[0],
                        a.logits[0] - a.logits[1], b.ids[0], b.logits[0], mx);
        }
        for (size_t k = 0; k < a.ids.size() / 2; ++k) {          // the upper half of the list is surely in both
            bool found = false;
            for (size_t m = 0; m < b.ids.size(); ++m) {
                if (b.ids[m] == a.ids[k]) {
                    const double x = std::fabs(a.logits[k] - b.logits[m]);
                    d.max_abs = std::max(d.max_abs, x);
                    d.sum_abs += x;
                    d.n++;
                    found = true;
                    break;
                }
            }
            if (!found) d.missing++;
        }
    }
    return d;
}

static std::string describe(const Diff & d) {
    char buf[160];
    std::snprintf(buf, sizeof(buf), "%d positions, top-1 mismatches %d, |dlogit| mean %.4f max %.4f",
                  d.positions, d.top1_mismatch, d.mean(), d.max_abs);
    return buf;
}

// identical batch boundaries: the backend is deterministic, so the logits must be bit-identical
static bool exact(const Diff & d) { return d.top1_mismatch == 0 && d.missing == 0 && d.max_abs == 0; }
// different batch composition: bounded by the backend's own sensitivity to batch boundaries (tests/probe_noise.cpp
// measures mean 0.14-0.27, max 1.2 for one sequence whose prefill is merely cut at different places)
static bool within_noise(const Diff & d) { return d.top1_mismatch * 10 <= d.positions && d.mean() <= 0.5; }

static std::string chat(const std::string & user) {
    return "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <model.gguf> [unified=1]\n", argv[0]);
        return 2;
    }
    EngineConfig ec;
    ec.model_path = argv[1];
    ec.kv_unified = argc < 3 || std::atoi(argv[2]) != 0;
    ec.n_seq_max = 16;
    ec.n_ctx = ec.kv_unified ? 16384 : 16 * 2048;
    Engine eng(ec);
    SchedConfig sched_cfg;
    if (std::getenv("HOUSHO_DEFRAG_AFTER")) sched_cfg.defrag_after = std::atoi(std::getenv("HOUSHO_DEFRAG_AFTER"));
    Scheduler sch(eng, sched_cfg);
    const int K = 20, G = 40;

    auto forced_params = [&](const std::vector<Token> & forced) {
        GenParams p;
        p.forced = forced;
        p.capture_topk = K;
        p.max_tokens = (int) forced.size();
        return p;
    };
    // solo reference: greedy continuation, then the same continuation teacher forced with capture
    auto reference = [&](const std::vector<Token> & prompt, std::vector<Token> * cont) {
        if (cont->empty()) {
            CtxId c = sch.create();
            GenParams p;
            p.max_tokens = G;
            p.ignore_eog = true;
            *cont = sch.generate(c, prompt, p).get().tokens;
            sch.release(c);
        }
        CtxId c = sch.create();
        GenResult r = sch.generate(c, prompt, forced_params(*cont)).get();
        sch.release(c);
        return r;
    };

    std::string doc;
    for (int i = 0; i < 40; ++i) {
        doc += "Record " + std::to_string(i) + ": service node-" + std::to_string(17 * i % 23) + " listens on port " +
               std::to_string(4000 + 37 * i) + " and is owned by team " + std::string(1, (char) ('A' + i % 7)) + ".\n";
    }
    const std::vector<std::string> users = {
        "Write a C function that reverses a singly linked list in place.",
        "Explain in three sentences how a B-tree keeps itself balanced.",
        "List five edge cases to test in a date parser.",
        "Write a Python generator that yields prime numbers.",
    };

    // ---- 1. batching ----
    std::printf("1. batching (kv_unified=%d)\n", (int) ec.kv_unified);
    std::vector<std::vector<Token>> prompts, conts(users.size());
    std::vector<GenResult> refs;
    for (size_t i = 0; i < users.size(); ++i) {
        prompts.push_back(eng.tokenize(chat(users[i])));
        refs.push_back(reference(prompts[i], &conts[i]));
    }
    {
        // determinism of the solo path itself: the noise floor of the comparison
        GenResult again = reference(prompts[0], &conts[0]);
        Diff d = compare(refs[0], again);
        check(d.max_abs == 0 && d.top1_mismatch == 0, "solo run repeated: " + describe(d));
    }
    {
        std::vector<CtxId> ids;
        std::vector<std::shared_future<GenResult>> futs;
        for (size_t i = 0; i < users.size(); ++i) {
            ids.push_back(sch.create());
            futs.push_back(sch.generate(ids[i], prompts[i], forced_params(conts[i])));
        }
        // a long prefill arriving while the others decode
        CtxId extra = sch.create();
        GenParams pe;
        pe.max_tokens = 8;
        auto fe = sch.generate(extra, eng.tokenize(chat(doc + "How many records are there?")), pe);
        for (size_t i = 0; i < users.size(); ++i) {
            Diff d = compare(refs[i], futs[i].get());
            check(within_noise(d), "batched seq " + std::to_string(i) + ": " + describe(d));
        }
        check(fe.get().reason != StopReason::Error, "concurrent prefill finished");
        for (CtxId c : ids) sch.release(c);
        sch.release(extra);
    }

    // ---- 2. fork: identical batch boundaries, so bit-identical logits are required ----
    std::printf("2. fork (exact)\n");
    const std::string tail = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    const std::vector<Token> P = eng.tokenize("<|im_start|>user\n" + doc);
    const std::vector<Token> S1 = eng.tokenize("Which team owns node-5?" + tail);
    const std::vector<Token> S2 = eng.tokenize("Which port does record 12 use?" + tail);
    const std::vector<Token> S4 = eng.tokenize("<|im_end|>\n<|im_start|>user\nAnd node-7?" + tail);
    auto cat = [](std::vector<Token> a, const std::vector<Token> & b) { a.insert(a.end(), b.begin(), b.end()); return a; };
    // one stage of a clean run: append `prompt`, then follow *cont (found greedily on a throw-away fork if empty)
    auto stage = [&](CtxId c, const std::vector<Token> & prompt, std::vector<Token> * cont) {
        if (!cont) {
            GenParams p;
            p.max_tokens = 0;
            return sch.generate(c, prompt, p).get();
        }
        if (cont->empty()) {
            CtxId probe = sch.create(c);
            GenParams p;
            p.max_tokens = G;
            p.ignore_eog = true;
            *cont = sch.generate(probe, prompt, p).get().tokens;
            sch.release(probe);
        }
        return sch.generate(c, prompt, forced_params(*cont)).get();
    };
    std::vector<Token> c1, c2, c4;
    GenResult ref1, ref2, ref4;
    {   // clean references: one context each, nothing shared, stage boundaries P | S | ...
        CtxId a = sch.create();
        stage(a, P, nullptr);
        ref1 = stage(a, S1, &c1);
        ref4 = stage(a, S4, &c4);
        sch.release(a);
        CtxId b = sch.create();
        stage(b, P, nullptr);
        ref2 = stage(b, S2, &c2);
        sch.release(b);
        check(sch.stats().cells_unique == 0, "references released");
    }
    {
        CtxId parent = sch.create();
        GenResult rp = stage(parent, P, nullptr);
        check(rp.reason == StopReason::MaxTokens && sch.length(parent) == (int) P.size(), "parent prefilled " + std::to_string(P.size()) + " tokens");
        const Stats s0 = sch.stats();
        CtxId child = sch.create(parent);
        const Stats s1 = sch.stats();
        check(s1.prefill_tokens == s0.prefill_tokens, "fork evaluated no tokens");
        if (ec.kv_unified) {
            check(s1.cells_unique == s0.cells_unique && s1.cells_logical == s0.cells_logical + (int64_t) P.size(),
                  "fork allocated no KV cells (unique " + std::to_string(s1.cells_unique) + ", logical " + std::to_string(s1.cells_logical) + ")");
        }
        Diff d1 = compare(ref1, stage(child, S1, &c1));
        check(exact(d1), "child after fork vs clean:           " + describe(d1));
        Diff d2 = compare(ref2, stage(parent, S2, &c2));
        check(exact(d2), "parent after the child diverged:     " + describe(d2));
        if (ec.kv_unified && !exact(d2)) {
            std::printf("      known backend limitation with kv_unified=1, see docs/CORRECTNESS.md\n");
        }
        check(sch.history(child) == cat(cat(P, S1), c1), "child history is prefix + its own tokens");
        CtxId grand = sch.create(child);
        sch.release(parent);                                     // a live child must survive its parent
        sch.release(child);
        Diff d4 = compare(ref4, stage(grand, S4, &c4));
        check(exact(d4), "grandchild after ancestors released: " + describe(d4));
        sch.release(grand);
        check(sch.stats().cells_unique == 0, "all KV cells returned after release");
    }

    // ---- 3. prefix snapshot: identical batch boundaries again ----
    std::printf("3. prefix snapshot (exact)\n");
    {
        CtxId a = sch.create();
        GenParams pa = forced_params(c1);
        pa.cache_prefix = (int) P.size();
        GenResult ra = sch.generate(a, cat(P, S1), pa).get();
        Diff da = compare(ref1, ra);
        check(exact(da) && ra.n_prompt_cached == 0, "populating run (uncached): " + describe(da));
        check(sch.stats().parked_snapshots == 1, "one snapshot parked");
        sch.release(a);
        CtxId b = sch.create();
        const Stats s0 = sch.stats();
        GenResult rb = sch.generate(b, cat(P, S2), forced_params(c2)).get();
        const Stats s1 = sch.stats();
        Diff db = compare(ref2, rb);
        check(rb.n_prompt_cached == (int) P.size(), "second prompt reused " + std::to_string(rb.n_prompt_cached) + " cached tokens");
        check((int) (s1.prefill_tokens - s0.prefill_tokens) == (int) S2.size(), "only the new suffix was prefilled");
        check(exact(db), "snapshot hit vs clean: " + describe(db));
        // a prompt that differs inside the prefix must miss
        std::vector<Token> other = cat(P, S2);
        other[P.size() / 2] = other[P.size() / 2] + 1;
        CtxId c = sch.create();
        GenParams pc;
        pc.max_tokens = 1;
        GenResult rc = sch.generate(c, other, pc).get();
        check(rc.n_prompt_cached == 0, "different prefix is not served from the snapshot");
        sch.release(b);
        sch.release(c);
    }

    // ---- 3b. forks decoding together: batch composition differs, so the bound is the backend's noise floor;
    //          the functional check is that no sequence sees another's tokens ----
    std::printf("3b. concurrent forks\n");
    {
        CtxId parent = sch.create();
        stage(parent, P, nullptr);
        CtxId k1 = sch.create(parent), k2 = sch.create(parent);
        auto f1 = sch.generate(k1, S1, forced_params(c1));
        auto f2 = sch.generate(k2, S2, forced_params(c2));
        Diff d1 = compare(ref1, f1.get()), d2 = compare(ref2, f2.get());
        check(within_noise(d1), "fork A, decoded with fork B: " + describe(d1));
        check(within_noise(d2), "fork B, decoded with fork A: " + describe(d2));
        sch.release(k1);
        sch.release(k2);

        const int NQ = 12;
        std::vector<std::string> solo(NQ), together(NQ);
        std::vector<CtxId> ks(NQ);
        std::vector<std::shared_future<GenResult>> fs(NQ);
        auto ask = [&](int i) {
            const int rec = 3 * i + 1;
            GenParams p;
            p.max_tokens = 12;
            return sch.generate(ks[i], eng.tokenize("Which port does record " + std::to_string(rec) + " use? Answer with the number only." + tail), p);
        };
        for (int i = 0; i < NQ; ++i) {
            ks[i] = sch.create(parent);
            solo[i] = eng.detokenize(ask(i).get().tokens, false);
            sch.release(ks[i]);
        }
        for (int i = 0; i < NQ; ++i) ks[i] = sch.create(parent);
        for (int i = 0; i < NQ; ++i) fs[i] = ask(i);
        const Stats st = sch.stats();
        std::printf("  (while 12 forks run: %lld tokens held once for %lld logical tokens)\n", (long long) st.cells_unique, (long long) st.cells_logical);
        int right_solo = 0, right_tog = 0, same = 0;
        for (int i = 0; i < NQ; ++i) {
            together[i] = eng.detokenize(fs[i].get().tokens, false);
            const std::string truth = std::to_string(4000 + 37 * (3 * i + 1));
            right_solo += solo[i].find(truth) != std::string::npos;
            right_tog += together[i].find(truth) != std::string::npos;
            same += solo[i] == together[i];
            sch.release(ks[i]);
        }
        check(same == NQ && right_tog == right_solo && right_tog >= NQ - 2, "12 forks asked 12 different questions at once: correct together " +
              std::to_string(right_tog) + "/12, solo " + std::to_string(right_solo) + "/12, identical text " + std::to_string(same) + "/12");
        sch.release(parent);
    }

    // ---- 4. lifecycle ----
    std::printf("4. lifecycle\n");
    {
        CtxId a = sch.create();
        std::atomic<int> n{0};
        GenParams p;
        p.max_tokens = 1200;
        p.ignore_eog = true;
        p.on_token = [&](Token) { n++; return true; };
        auto f = sch.generate(a, prompts[0], p);
        while (n < 10) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        sch.pause(a);
        const int n1 = n;
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        check(n == n1, "paused context generates nothing");
        sch.resume(a);
        while (n < n1 + 10) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        sch.cancel(a);
        GenResult r = f.get();
        check(r.reason == StopReason::Cancelled && (int) r.tokens.size() == n.load(), "cancel returns the tokens produced so far");
        GenParams q;
        q.max_tokens = 4;
        GenResult r2 = sch.generate(a, eng.tokenize("<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"), q).get();
        check(r2.reason != StopReason::Error && r2.tokens.size() > 0, "context is reusable after cancel");
        sch.release(a);
    }

    if (!ec.kv_unified) {
        std::printf("5. relocation (closing a gap in the sequence ids)\n");
        // a and c decode, b sits idle between them: two forward passes per step until c is moved next to a
        GenParams ref_p;
        ref_p.max_tokens = 40;
        ref_p.ignore_eog = true;
        ref_p.capture_topk = 64;
        CtxId solo = sch.create();
        GenResult ref = sch.generate(solo, prompts[2], ref_p).get();
        sch.release(solo);

        GenParams pre;
        pre.max_tokens = 0;
        // reference for the idle context, taken before anything is moved
        const std::vector<Token> go = eng.tokenize("\nAnswer:");
        std::vector<Token> cont;
        GenResult early_ref;
        {
            CtxId scout = sch.create();
            sch.generate(scout, prompts[1], pre).get();
            GenParams bp;
            bp.max_tokens = 40;
            bp.ignore_eog = true;
            cont = sch.generate(scout, go, bp).get().tokens;
            sch.release(scout);
            CtxId e = sch.create();
            sch.generate(e, prompts[1], pre).get();
            early_ref = sch.generate(e, go, forced_params(cont)).get();
            sch.release(e);
        }
        CtxId a = sch.create(), b = sch.create(), c = sch.create();
        const GenResult rpb = sch.generate(b, prompts[1], pre).get();   // b holds real state and stays idle
        const Stats s0 = sch.stats();
        GenParams bg;
        bg.max_tokens = 400;
        bg.ignore_eog = true;
        auto fa = sch.generate(a, prompts[0], bg);
        GenParams tf = ref_p;
        tf.forced = ref.tokens;
        GenResult got = sch.generate(c, prompts[2], tf).get();
        sch.cancel(a);
        fa.get();
        const Stats s1 = sch.stats();
        check(s1.relocations > s0.relocations, "a sequence was relocated (" + std::to_string(s1.relocations - s0.relocations) + " moves, " +
                                                   std::to_string(1e3 * (s1.relocation_s - s0.relocation_s)) + " ms in total)");
        Diff d = compare(ref, got);
        check(within_noise(d), "relocated context vs solo run: " + describe(d));
        // the idle context that was moved out of the way must still be intact: compare it with a clean one
        CtxId clean = sch.create();
        const GenResult rpc = sch.generate(clean, prompts[1], pre).get();
        GenResult rb_ref = sch.generate(clean, go, forced_params(cont)).get();
        GenResult rb = sch.generate(b, go, forced_params(cont)).get();
        std::printf("  prefill of the idle context: %d prompt tokens, %d cached; of the clean one: %d, %d cached; lengths %d / %d\n", rpb.n_prompt, rpb.n_prompt_cached,
                    rpc.n_prompt, rpc.n_prompt_cached, sch.length(b), sch.length(clean));
        Diff db = compare(early_ref, rb);
        // Not exact, and not because of the move: a context that was never copied (dc) deviates by the same amount
        // once other sequences have grown on the GPU. tests/probe_copy.cpp replays the relocation on the bare engine
        // and finds every step bit-identical, so this is the backend's placement noise (see docs/CORRECTNESS.md).
        check(within_noise(db), "idle context that was moved aside vs reference taken before: " + describe(db));
        Diff dc = compare(early_ref, rb_ref);
        check(within_noise(dc), "never-copied context created afterwards vs reference taken before: " + describe(dc));
        const Stats s2 = sch.stats();
        std::printf("  forward passes per step while both decoded: %.2f\n", (double) (s1.runs - s0.runs) / (double) std::max<uint64_t>(1, s1.steps - s0.steps));
        sch.release(a);
        sch.release(b);
        sch.release(c);
        sch.release(clean);
        (void) s2;
    }

    std::printf("%s (%d failed)\n", g_fail ? "FAILED" : "ALL PASSED", g_fail);
    return g_fail ? 1 : 0;
}
