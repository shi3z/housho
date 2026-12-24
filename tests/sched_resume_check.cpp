// Cancel / stop and resume through the scheduler, against an uninterrupted generation (greedy). GPU for the native
// engine (run it through a slot script); the same file links against the scripted engine for a CPU check of the logic.
//
//   sched_resume_check <model.gguf> [--prompt N] [--gen N] [--bg N] [--ctx N]
//
// R   reference: one context, prompt of N tokens, G tokens generated without interruption, nothing else running
// With --bg other contexts generating all the time (so the rows of a step differ from the reference run):
// A   stop at the token limit after k tokens, then generate({}, resume_sampler) for the rest
// B   stop by the on_token callback after k tokens, then resume
// C   Scheduler::cancel() from another thread while it decodes, then resume
// D   Scheduler::cancel() while the prompt is being evaluated (first batch entered), then the rest
// E   pause() while decoding, wait, resume()
// Every case: the context's logical history at the end must equal prompt + reference tokens, token by token.
// With --prompt 1900 --gen 400 the generation crosses position 2,048 (the window of Muse's sliding layers, ring trims).
#include "housho/engine.h"
#include "housho/scheduler.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace housho;

int main(int argc, char ** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <model.gguf> [--prompt N] [--gen N] [--bg N] [--ctx N]\n", argv[0]); return 2; }
    int n_prompt = 1900, n_gen = 400, n_bg = 6, ctx = 4096;
    for (int i = 2; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--prompt") n_prompt = std::atoi(argv[i + 1]);
        else if (a == "--gen") n_gen = std::atoi(argv[i + 1]);
        else if (a == "--bg") n_bg = std::atoi(argv[i + 1]);
        else if (a == "--ctx") ctx = std::atoi(argv[i + 1]);
    }
    EngineConfig ec;
    ec.kv_unified = false, ec.quiet = true, ec.model_path = argv[1];
    ec.n_seq_max = n_bg + 12, ec.n_ctx = ec.n_seq_max * ctx;
    SchedConfig sc;
    Engine eng(ec);
    Scheduler sched(eng, sc);
    std::string text;
    for (int i = 0; i < 4000; ++i) text += "The scheduler keeps " + std::to_string(i * 7919 % 1000) + " contexts and step " + std::to_string(i) + " moves rows between them. ";
    const std::vector<Token> corpus = eng.tokenize(text);
    if ((int) corpus.size() < n_prompt + 4096) { std::fprintf(stderr, "corpus too short\n"); return 2; }
    const std::vector<Token> P(corpus.begin(), corpus.begin() + n_prompt);
    GenParams g;
    g.max_tokens = n_gen, g.ignore_eog = true;

    const CtxId r = sched.create();
    const GenResult ref = sched.generate(r, P, g).get();
    if (ref.reason == StopReason::Error || (int) ref.tokens.size() != n_gen) { std::printf("reference failed: %s (%zu tokens)\n", ref.error.c_str(), ref.tokens.size()); return 1; }
    std::vector<Token> want = P;
    want.insert(want.end(), ref.tokens.begin(), ref.tokens.end());
    sched.release(r);
    std::printf("reference: %d prompt + %d generated tokens, alone\n", n_prompt, n_gen);

    // background load: n_bg contexts that generate until told to stop
    std::atomic<bool> stop{false};
    std::vector<std::thread> bg;
    for (int b = 0; b < n_bg; ++b)
        bg.emplace_back([&, b] {
            const CtxId c = sched.create();
            std::vector<Token> p(corpus.begin() + 500 + 211 * b, corpus.begin() + 500 + 211 * b + 300 + 97 * b);
            while (!stop) {
                GenParams q;
                q.max_tokens = 64, q.ignore_eog = true;
                const GenResult x = sched.generate(c, p, q).get();
                if (x.reason == StopReason::Error) break;
                p.assign(corpus.begin() + 3000 + b, corpus.begin() + 3000 + b + 5);
                if (sched.length(c) > ctx - 200) break;
            }
            sched.release(c);
        });

    int fails = 0;
    auto verdict = [&](const char * name, CtxId c, const std::string & note) {
        const std::vector<Token> h = sched.history(c);
        size_t same = 0;
        while (same < h.size() && same < want.size() && h[same] == want[same]) ++same;
        const bool ok = h.size() == want.size() && same == want.size();
        if (!ok) ++fails;
        std::printf("[%s] %s: history %zu tokens, equal to prompt + reference up to %zu of %zu; %s\n", ok ? "PASS" : "FAIL", name, h.size(), same, want.size(), note.c_str());
        sched.release(c);
    };
    auto rest = [&](CtxId c) {      // finish whatever is missing: the rest of the prompt (if any), then the rest of the generation
        const int have = sched.length(c);
        std::vector<Token> p;
        if (have < n_prompt) p.assign(P.begin() + have, P.end());
        GenParams q = g;
        q.max_tokens = n_prompt + n_gen - std::max(have, n_prompt);
        q.resume_sampler = true;
        if (q.max_tokens > 0 || !p.empty()) sched.generate(c, p, q).get();
    };
    const int k = n_gen / 3;
    {   // A
        const CtxId c = sched.create();
        GenParams q = g;
        q.max_tokens = k;
        sched.generate(c, P, q).get();
        const int at = sched.length(c);
        rest(c);
        verdict("A token limit, then resume", c, "stopped at length " + std::to_string(at));
    }
    {   // B
        const CtxId c = sched.create();
        GenParams q = g;
        int n = 0;
        q.on_token = [&n, k](Token) { return ++n < k; };
        const GenResult x = sched.generate(c, P, q).get();
        const int at = sched.length(c);
        rest(c);
        verdict("B callback stop, then resume", c, "stopped after " + std::to_string(x.tokens.size()) + " tokens at length " + std::to_string(at));
    }
    {   // C
        const CtxId c = sched.create();
        GenParams q = g;
        std::atomic<int> n{0};
        q.on_token = [&n](Token) { ++n; return true; };
        auto f = sched.generate(c, P, q);
        while (n < k && f.wait_for(std::chrono::milliseconds(2)) != std::future_status::ready) {}
        sched.cancel(c);
        const GenResult x = f.get();
        const int at = sched.length(c);
        rest(c);
        verdict("C cancel while decoding, then resume", c, "cancelled after " + std::to_string(x.tokens.size()) + " tokens at length " + std::to_string(at) + ", reason " + std::to_string((int) x.reason));
    }
    {   // D
        const CtxId c = sched.create();
        GenParams q = g;
        std::atomic<bool> in{false};
        q.on_scheduled = [&in] { in = true; };
        auto f = sched.generate(c, P, q);
        while (!in && f.wait_for(std::chrono::milliseconds(1)) != std::future_status::ready) {}
        sched.cancel(c);
        const GenResult x = f.get();
        const int at = sched.length(c);
        rest(c);
        verdict("D cancel during the prompt, then the rest", c, "cancelled with " + std::to_string(x.tokens.size()) + " tokens generated, length " + std::to_string(at) + " (prompt " + std::to_string(n_prompt) + ")");
    }
    {   // E
        const CtxId c = sched.create();
        GenParams q = g;
        std::atomic<int> n{0};
        q.on_token = [&n](Token) { ++n; return true; };
        auto f = sched.generate(c, P, q);
        while (n < k && f.wait_for(std::chrono::milliseconds(2)) != std::future_status::ready) {}
        sched.pause(c);
        std::this_thread::sleep_for(std::chrono::milliseconds(1500));
        const int at = n;
        sched.resume(c);
        f.get();
        verdict("E pause while decoding, resume", c, "paused near token " + std::to_string(at));
    }
    stop = true;
    for (auto & t : bg) t.join();
    std::printf("%s\n", fails ? "SCHED_RESUME_CHECK FAILED" : "SCHED_RESUME_CHECK OK");
    return fails ? 1 : 0;
}
