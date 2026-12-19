// Correctness matrix: every way the runtime reuses or moves state, compared with the same operations run alone
// in a context that reuses nothing.
//
// Each scenario is a short script of scheduler operations that ends in a teacher-forced continuation. It runs
// twice: once alone (the reference, which also fixes the continuation) and once through the mechanism under test
// while other contexts keep the GPU busy. The full logit vector of every position is compared:
//
//   max |d|, mean |d|   over the 64 tokens the reference ranks highest (the tail is far below anything sampled)
//   KL                  KL(reference || tested) over the whole vocabulary, mean and worst position
//   top-1               positions where both pick the same token
//   top-10              mean overlap of the two top-10 sets
//
// Run it in both modes. In deterministic mode (--mode deterministic) every forward pass carries one context, so
// nothing but state management can change a result and every row must be exactly zero. In batched mode the same
// rows show what sharing a forward pass costs in floating-point reordering.
//
// usage: correctness_matrix --model <gguf> [--mode batched|deterministic] [--out results/correctness.jsonl] [--load 7]
#include "housho/scheduler.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <string>
#include <unistd.h>

using namespace housho;

struct Metrics {
    int positions = 0, top1_same = 0;
    double max_abs = 0, sum_abs = 0, kl_sum = 0, kl_max = 0, topk_sum = 0, min_flip_margin = 1e9;
    long n = 0;
    bool length_mismatch = false;
};

static Metrics compare(const GenResult & ref, const GenResult & got) {
    Metrics m;
    m.length_mismatch = ref.capture.size() != got.capture.size();
    m.positions = (int) std::min(ref.capture.size(), got.capture.size());
    const int K = 10, H = 64;
    for (int i = 0; i < m.positions; ++i) {
        const std::vector<float> & a = ref.capture[i].logits;
        const std::vector<float> & b = got.capture[i].logits;
        const int V = (int) a.size();
        std::vector<int> ia(V), ib(V);
        for (int v = 0; v < V; ++v) ia[v] = ib[v] = v;
        std::partial_sort(ia.begin(), ia.begin() + H, ia.end(), [&](int x, int y) { return a[x] > a[y] || (a[x] == a[y] && x < y); });
        std::partial_sort(ib.begin(), ib.begin() + K, ib.end(), [&](int x, int y) { return b[x] > b[y] || (b[x] == b[y] && x < y); });
        if (ia[0] == ib[0]) m.top1_same++;
        else m.min_flip_margin = std::min(m.min_flip_margin, (double) a[ia[0]] - a[ia[1]]);
        int common = 0;
        for (int x = 0; x < K; ++x) common += std::find(ib.begin(), ib.begin() + K, ia[x]) != ib.begin() + K;
        m.topk_sum += (double) common / K;
        for (int x = 0; x < H; ++x) {
            const double d = std::fabs((double) a[ia[x]] - b[ia[x]]);
            m.max_abs = std::max(m.max_abs, d);
            m.sum_abs += d;
            m.n++;
        }
        // KL over the whole vocabulary
        double za = 0, zb = 0;
        const double ma = a[ia[0]], mb = b[ib[0]];
        for (int v = 0; v < V; ++v) {
            za += std::exp(a[v] - ma);
            zb += std::exp(b[v] - mb);
        }
        const double la = ma + std::log(za), lb = mb + std::log(zb);
        double kl = 0;
        for (int v = 0; v < V; ++v) {
            const double pa = std::exp(a[v] - la);
            if (pa > 1e-12) kl += pa * ((a[v] - la) - (b[v] - lb));
        }
        kl = std::max(0.0, kl);
        m.kl_sum += kl;
        m.kl_max = std::max(m.kl_max, kl);
    }
    return m;
}

static std::string chat(const std::string & user) { return "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"; }

int main(int argc, char ** argv) {
    std::string model, mode = "batched", out;
    int n_load = 7, G = 32;
    for (int i = 1; i < argc; ++i) {
        auto is = [&](const char * n) { return !strcmp(argv[i], n) && i + 1 < argc; };
        if (is("--model")) model = argv[++i];
        else if (is("--mode")) mode = argv[++i];
        else if (is("--out")) out = argv[++i];
        else if (is("--load")) n_load = atoi(argv[++i]);
        else if (is("--gen")) G = atoi(argv[++i]);
    }
    if (model.empty()) {
        std::fprintf(stderr, "usage: %s --model <gguf> [--mode batched|deterministic] [--out file.jsonl] [--load 7]\n", argv[0]);
        return 2;
    }
    const bool det = mode == "deterministic";
    EngineConfig ec;
    ec.model_path = model;
    ec.kv_unified = false;
    ec.n_seq_max = 24;
    ec.n_ctx = 24 * 4096;
    ec.quiet = true;
    Engine eng(ec);
    SchedConfig sc;
    sc.deterministic = det;
    sc.defrag_after = 3;
    Scheduler sch(eng, sc);

    // a shared document of a few hundred tokens and questions about it
    std::string doc = "Ship's log of the carrier Hosho, extracted records.\n";
    const char * names[] = {"Akagi", "Kaga", "Soryu", "Hiryu", "Shokaku", "Zuikaku", "Ryujo", "Zuiho", "Taiho", "Unryu", "Amagi", "Katsuragi"};
    for (int i = 0; i < 12; ++i) {
        doc += "Record " + std::to_string(i + 1) + ": the tender " + names[i] + " delivered " + std::to_string(140 + i * 37) + " crates of spare parts to pier " +
               std::to_string(3 + i) + " and left with " + std::to_string(11 + i * 3) + " passengers at " + std::to_string(6 + i) + ":15.\n";
    }
    const std::string sys = "<|im_start|>system\nYou answer questions about the document below in one short sentence.\n\n" + doc + "<|im_end|>\n";
    const std::vector<Token> t_sys = eng.tokenize(sys);
    auto question = [&](int i) { return eng.tokenize(chat(std::string("How many crates did the tender ") + names[i % 12] + " deliver, and to which pier?")); };
    auto cat = [](std::vector<Token> a, const std::vector<Token> & b) { a.insert(a.end(), b.begin(), b.end()); return a; };

    // background load: contexts that keep decoding while a scenario is tested
    std::vector<CtxId> load;
    auto start_load = [&] {
        for (int i = 0; i < n_load; ++i) {
            const CtxId c = sch.create();
            GenParams p;
            p.max_tokens = 3000;
            p.ignore_eog = true;
            p.temperature = 0.8f;
            p.seed = 100 + i;
            sch.generate(c, eng.tokenize(chat("Write a long story about ship number " + std::to_string(i * 13 + 5) + " and its crew.")), p);
            load.push_back(c);
        }
        usleep(1500 * 1000);                                     // let them reach the decoding phase
    };
    auto stop_load = [&] {
        for (CtxId c : load) sch.cancel(c);
        for (CtxId c : load) sch.release(c);
        load.clear();
        usleep(300 * 1000);
    };
    auto params = [&](const std::vector<Token> * forced) {
        GenParams p;
        p.capture_topk = -1;
        p.max_tokens = G;
        p.ignore_eog = true;
        if (forced) p.forced = *forced;
        return p;
    };
    auto prefill = [&](CtxId c, const std::vector<Token> & toks, int cache_prefix = 0) {
        GenParams p;
        p.max_tokens = 0;
        p.cache_prefix = cache_prefix;
        return sch.generate(c, toks, p).get();
    };

    // A scenario runs its operations and returns the captured continuation. `test` selects the mechanism under test;
    // `forced` is null in the reference run and the reference's tokens in the tested run.
    struct Scenario {
        std::string name, what;
        std::function<GenResult(bool test, const std::vector<Token> * forced)> run;
        bool with_load = true;
    };
    std::vector<Scenario> sc_list;

    sc_list.push_back({"solo_repeat", "the same prompt again in a new context, nothing else running",
                       [&](bool, const std::vector<Token> * f) {
                           const CtxId c = sch.create();
                           GenResult r = sch.generate(c, cat(t_sys, question(0)), params(f)).get();
                           sch.release(c);
                           return r;
                       }, false});
    sc_list.push_back({"batched", "the same prompt while other contexts decode in the same steps",
                       [&](bool, const std::vector<Token> * f) {
                           const CtxId c = sch.create();
                           GenResult r = sch.generate(c, cat(t_sys, question(1)), params(f)).get();
                           sch.release(c);
                           return r;
                       }});
    sc_list.push_back({"prefix_sharing", "prompt served from a parked prefix snapshot (reference: the run that computed the prefix)",
                       [&](bool, const std::vector<Token> * f) {
                           const CtxId c = sch.create();
                           GenParams p = params(f);
                           p.cache_prefix = (int) t_sys.size();
                           GenResult r = sch.generate(c, cat(t_sys, question(2)), p).get();
                           sch.release(c);
                           return r;
                       }});
    sc_list.push_back({"kv_copy_fork", "child forked from a parent that holds the document (reference: one context, no fork)",
                       [&](bool test, const std::vector<Token> * f) {
                           const CtxId parent = sch.create();
                           prefill(parent, t_sys);
                           CtxId c = parent;
                           if (test) c = sch.create(parent);
                           GenResult r = sch.generate(c, question(3), params(f)).get();
                           if (test) sch.release(c);
                           sch.release(parent);
                           return r;
                       }});
    sc_list.push_back({"fork_parent_after_child", "parent continues after a forked child generated and was released",
                       [&](bool test, const std::vector<Token> * f) {
                           const CtxId parent = sch.create();
                           prefill(parent, t_sys);
                           if (test) {
                               const CtxId child = sch.create(parent);
                               GenParams p;
                               p.max_tokens = 24;
                               sch.generate(child, question(5), p).get();
                               sch.release(child);
                           }
                           GenResult r = sch.generate(parent, question(4), params(f)).get();
                           sch.release(parent);
                           return r;
                       }});
    sc_list.push_back({"join", "parent forks a child, receives the child's answer as its next message and continues",
                       [&](bool test, const std::vector<Token> * f) {
                           static std::vector<Token> answer;      // the child's answer, fixed by the reference run
                           const CtxId parent = sch.create();
                           prefill(parent, t_sys);
                           GenParams p;
                           p.max_tokens = 24;
                           if (!test) {
                               const CtxId solo = sch.create();
                               answer = sch.generate(solo, cat(t_sys, question(6)), p).get().tokens;
                               sch.release(solo);
                           } else {
                               const CtxId child = sch.create(parent);
                               p.forced = answer;
                               sch.generate(child, question(6), p).get();
                               sch.release(child);
                           }
                           const std::vector<Token> msg = cat(eng.tokenize("<|im_start|>user\nA colleague reports: "), cat(answer, eng.tokenize("\nIs that consistent with record 7? Answer yes or no and why.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")));
                           GenResult r = sch.generate(parent, msg, params(f)).get();
                           sch.release(parent);
                           return r;
                       }});
    uint64_t relocs_seen = 0;
    sc_list.push_back({"relocation", "idle context moved to another sequence id by gap closing, then continued",
                       [&](bool test, const std::vector<Token> * f) {
                           // a decoder below and above the target leaves it in a gap between two active sequences
                           CtxId low = -1, high = -1;
                           GenParams bg;
                           bg.max_tokens = 400;
                           bg.ignore_eog = true;
                           if (test) {
                               low = sch.create();
                               sch.generate(low, eng.tokenize(chat("Count upwards from one in words.")), bg);
                           }
                           const CtxId c = sch.create();
                           prefill(c, t_sys);
                           const uint64_t r0 = sch.stats().relocations;
                           if (test) {
                               high = sch.create();
                               sch.generate(high, eng.tokenize(chat("List many kinds of fish.")), bg);
                               for (int k = 0; k < 100 && sch.stats().relocations == r0; ++k) usleep(100 * 1000);
                               usleep(300 * 1000);
                               relocs_seen = sch.stats().relocations - r0;
                           }
                           GenResult r = sch.generate(c, question(7), params(f)).get();
                           for (CtxId x : {low, high}) {
                               if (x >= 0) { sch.cancel(x); sch.release(x); }
                           }
                           sch.release(c);
                           return r;
                       }});
    sc_list.push_back({"pause_resume", "generation paused after some tokens, resumed later",
                       [&](bool test, const std::vector<Token> * f) {
                           const CtxId c = sch.create();
                           std::atomic<int> n{0};
                           GenParams p = params(f);
                           p.on_token = [&n](Token) { n++; return true; };
                           auto fut = sch.generate(c, cat(t_sys, question(8)), p);
                           if (test) {
                               while (n.load() < 10) usleep(2000);
                               sch.pause(c);
                               usleep(1200 * 1000);
                               sch.resume(c);
                           }
                           GenResult r = fut.get();
                           sch.release(c);
                           return r;
                       }});
    sc_list.push_back({"cancel_reuse", "generation cancelled part-way, the context then used for a new request",
                       [&](bool test, const std::vector<Token> * f) {
                           static std::vector<Token> partial;     // what the cancelled turn had produced: the reference replays it
                           const CtxId c = sch.create();
                           const std::vector<Token> next = eng.tokenize("<|im_end|>\n" + chat("And how many passengers left with the tender Kaga?"));
                           if (test) {
                               std::atomic<int> n{0};
                               GenParams p;
                               p.max_tokens = 200;
                               p.ignore_eog = true;
                               p.on_token = [&n](Token) { n++; return true; };
                               auto fut = sch.generate(c, cat(t_sys, question(9)), p);
                               while (n.load() < 12) usleep(2000);
                               sch.cancel(c);
                               fut.get();
                               const std::vector<Token> h = sch.history(c);
                               const size_t base = t_sys.size() + question(9).size();
                               partial.assign(h.begin() + base, h.end());
                               GenResult r = sch.generate(c, next, params(f)).get();
                               sch.release(c);
                               return r;
                           }
                           // reference, run second for this scenario: same history without a cancellation
                           GenParams p;
                           p.forced = partial;
                           p.max_tokens = (int) partial.size();
                           sch.generate(c, cat(t_sys, question(9)), p).get();
                           GenResult r = sch.generate(c, next, params(f)).get();
                           sch.release(c);
                           return r;
                       }});

    std::ofstream jf;
    if (!out.empty()) jf.open(out, std::ios::app);
    std::printf("mode %s, %d background decoders, %d compared positions per scenario\n", mode.c_str(), n_load, G);
    std::printf("%-26s %9s %9s %11s %11s %8s %8s  %s\n", "scenario", "max|d|", "mean|d|", "KL mean", "KL max", "top-1", "top-10", "note");
    int bad = 0;
    for (Scenario & s : sc_list) {
        GenResult ref, got;
        std::string note;
        if (s.name == "cancel_reuse") {
            // the cancelled run decides the history and the continuation; the reference replays both in one
            // context that was never cancelled
            if (s.with_load) start_load();
            got = s.run(true, nullptr);
            if (s.with_load) stop_load();
            ref = s.run(false, &got.tokens);
            note = "reference replays the cancelled history";
        } else {
            ref = s.run(false, nullptr);
            if (s.with_load) start_load();
            got = s.run(true, &ref.tokens);
            if (s.with_load) stop_load();
        }
        if (s.name == "relocation") note = std::to_string(relocs_seen) + " relocations";
        if (s.name == "prefix_sharing") note = "cached " + std::to_string(got.n_prompt_cached) + " of " + std::to_string(got.n_prompt) + " prompt tokens";
        const Metrics m = compare(ref, got);
        const bool exact = m.max_abs == 0 && m.kl_max == 0 && m.top1_same == m.positions && !m.length_mismatch;
        if (m.length_mismatch) note += " LENGTH MISMATCH";
        if (m.top1_same < m.positions) {
            char b[64];
            std::snprintf(b, sizeof(b), "; smallest flipped margin %.3f", m.min_flip_margin);
            note += b;
        }
        if (det && !exact) bad++;
        if (s.name == "relocation" && relocs_seen == 0) { bad++; note += " NOT EXERCISED"; }
        if (s.name == "prefix_sharing" && got.n_prompt_cached == 0) { bad++; note += " NOT EXERCISED"; }
        std::printf("%-26s %9.5f %9.5f %11.3e %11.3e %5d/%-2d %8.3f  %s%s\n", s.name.c_str(), m.max_abs, m.n ? m.sum_abs / m.n : 0.0, m.positions ? m.kl_sum / m.positions : 0.0,
                    m.kl_max, m.top1_same, m.positions, m.positions ? m.topk_sum / m.positions : 0.0, exact ? "exact" : "", note.empty() ? "" : (" " + note).c_str());
        std::fflush(stdout);
        if (jf) {
            char buf[1024];
            std::snprintf(buf, sizeof(buf),
                          "{\"mode\":\"%s\",\"scenario\":\"%s\",\"what\":\"%s\",\"load\":%d,\"positions\":%d,\"max_abs\":%.6f,\"mean_abs\":%.6f,\"kl_mean\":%.4e,\"kl_max\":%.4e,"
                          "\"top1_agree\":%d,\"top10_overlap\":%.4f,\"exact\":%s,\"note\":\"%s\"}",
                          mode.c_str(), s.name.c_str(), s.what.c_str(), s.with_load ? n_load : 0, m.positions, m.max_abs, m.n ? m.sum_abs / m.n : 0.0,
                          m.positions ? m.kl_sum / m.positions : 0.0, m.kl_max, m.top1_same, m.positions ? m.topk_sum / m.positions : 0.0, exact ? "true" : "false", note.c_str());
            jf << buf << std::endl;
        }
    }
    if (det) std::printf("%s\n", bad ? "DETERMINISTIC MODE: DIFFERENCES FOUND" : "DETERMINISTIC MODE: ALL EXACT");
    return bad ? 1 : 0;
}
