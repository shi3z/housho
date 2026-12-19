// Which sequence-copy patterns are exact? Uses the engine directly, no scheduler.
//   probe_copy <model.gguf>
#include "housho/engine.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace housho;

int main(int argc, char ** argv) {
    if (argc < 2) return 2;
    EngineConfig ec;
    ec.model_path = argv[1];
    ec.kv_unified = false;
    ec.n_seq_max = 8;
    ec.n_ctx = 8 * 2048;
    ec.quiet = true;
    Engine eng(ec);
    const int V = eng.n_vocab();
    std::string doc;
    for (int i = 0; i < 12; ++i) doc += "Record " + std::to_string(i) + ": node-" + std::to_string(17 * i % 23) + " listens on port " + std::to_string(4000 + 37 * i) + ".\n";
    const std::vector<Token> P = eng.tokenize("<|im_start|>user\n" + doc + "Which port does node-11 use?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    const std::vector<Token> Q = eng.tokenize("<|im_start|>user\nWrite a haiku about rivers.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    const std::vector<Token> C = eng.tokenize("Node-11 listens on port 4296, according to record 8 of the list above.");

    auto prefill = [&](int seq, const std::vector<Token> & t) {
        std::vector<Engine::Item> it;
        for (size_t i = 0; i < t.size(); ++i) it.push_back({t[i], (int) i, seq, i + 1 == t.size()});
        if (eng.decode(it) != 0) std::printf("decode failed\n");
    };
    // feed C one token at a time on `seq` (which holds P), return all logits
    auto cont = [&](int seq) {
        std::vector<float> out;
        for (size_t i = 0; i < C.size(); ++i) {
            std::vector<Engine::Item> it = {{C[i], (int) (P.size() + i), seq, true}};
            eng.decode(it);
            const float * l = eng.logits(0);
            out.insert(out.end(), l, l + V);
        }
        return out;
    };
    auto other = [&](int seq, int n) {                       // unrelated work on another sequence
        prefill(seq, Q);
        for (int i = 0; i < n; ++i) {
            std::vector<Engine::Item> it = {{Q[i % Q.size()], (int) (Q.size() + i), seq, true}};
            eng.decode(it);
        }
    };
    auto diff = [&](const std::vector<float> & a, const std::vector<float> & b) {
        double mx = 0, sum = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = std::fabs(a[i] - b[i]);
            mx = std::max(mx, d);
            sum += d;
        }
        return std::make_pair(sum / a.size(), mx);
    };
    auto clear = [&] { for (int s = 0; s < 8; ++s) eng.seq_remove(s); };

    prefill(3, P);
    const std::vector<float> ref = cont(3);
    clear();
    prefill(3, P);
    auto d0 = diff(ref, cont(3));
    std::printf("clean repeated                                       mean %.5f max %.5f\n", d0.first, d0.second);

    struct Case { const char * name; bool work_between; bool rm_src; bool src_low; bool reuse_src; };
    const Case cases[] = {
        {"copy 1->5, continue on 5", false, false, true, false},
        {"copy 1->5, remove 1, continue on 5", false, true, true, false},
        {"copy 1->5, other work on 0, continue on 5", true, false, true, false},
        {"copy 1->5, other work on 0, remove 1, continue on 5", true, true, true, false},
        {"copy 5->1, other work on 0, remove 5, continue on 1", true, true, false, false},
        {"copy 1->5, other work on 0, remove 1, other work on 1, continue on 5", true, true, true, true},
    };
    for (const Case & c : cases) {
        clear();
        const int src = c.src_low ? 1 : 5, dst = c.src_low ? 5 : 1;
        prefill(src, P);
        eng.seq_copy(src, dst);
        if (c.work_between) other(0, 6);
        if (c.rm_src) eng.seq_remove(src);
        if (c.reuse_src) other(src, 6);
        auto d = diff(ref, cont(dst));
        std::printf("%-52s mean %.5f max %.5f\n", c.name, d.first, d.second);
    }
    // the plain idle case: nothing copied, other sequences work in between
    clear();
    prefill(1, P);
    other(0, 6);
    auto d1 = diff(ref, cont(1));
    std::printf("%-52s mean %.5f max %.5f\n", "no copy: prefill on 1, other work on 0, continue on 1", d1.first, d1.second);
    // two sequences decoded in ONE forward pass (consecutive ids) while the sequence under test sits idle
    auto joint = [&](int s0, int n) {
        std::vector<Engine::Item> it;
        for (int k = 0; k < 2; ++k)
            for (size_t i = 0; i < Q.size(); ++i) it.push_back({Q[i], (int) i, s0 + k, i + 1 == Q.size()});
        eng.decode(it);
        for (int i = 0; i < n; ++i) {
            std::vector<Engine::Item> st = {{Q[i % Q.size()], (int) (Q.size() + i), s0, true}, {Q[(i + 3) % Q.size()], (int) (Q.size() + i), s0 + 1, true}};
            eng.decode(st);
        }
    };
    struct J { const char * name; int idle; int joint0; bool copy; int dst; };
    const J js[] = {
        {"no copy: prefill on 5, joint work on 0+1, continue on 5", 5, 0, false, 5},
        {"no copy: prefill on 2, joint work on 0+1, continue on 2", 2, 0, false, 2},
        {"no copy: prefill on 0, joint work on 1+2, continue on 0", 0, 1, false, 0},
        {"no copy: prefill on 1, joint work on 2+3, continue on 1", 1, 2, false, 1},
        {"copy 1->7, joint work on 2+3, continue on 7", 1, 2, true, 7},
    };
    for (const J & j : js) {
        clear();
        prefill(j.idle, P);
        if (j.copy) eng.seq_copy(j.idle, j.dst);
        joint(j.joint0, 6);
        auto d = diff(ref, cont(j.dst));
        std::printf("%-58s mean %.5f max %.5f\n", j.name, d.first, d.second);
    }
    // A stream that held another sequence before. Is a new sequence on it exact, and if not, does the deviation
    // depend on WHAT the earlier sequence contained (a leak) or only on how long it was (cell placement)?
    {
        auto filler = [&](const char * word, int n) {
            std::string t = "<|im_start|>user\n";
            for (int k = 0; k < n; ++k) t += std::string(word) + " " + std::to_string(k * 7919 % 1000) + ". ";
            return eng.tokenize(t);
        };
        struct D { const char * name; std::vector<Token> toks; };
        std::vector<D> ds;
        ds.push_back({"earlier sequence: 60 tokens of text A", filler("alpha", 12)});
        ds.push_back({"earlier sequence: ~900 tokens of text A", filler("alpha", 180)});
        ds.push_back({"earlier sequence: ~900 tokens of text B", filler("omega", 180)});
        ds.push_back({"earlier sequence: ~1800 tokens of text A", filler("alpha", 360)});
        for (const D & dd : ds) {
            if (dd.toks.size() > 2000) continue;
            for (int steps : {0, 1, 6}) {
                clear();
                prefill(7, dd.toks);
                for (int i = 0; i < steps; ++i) {                 // the earlier sequence also generated some tokens
                    std::vector<Engine::Item> it = {{Q[i], (int) (dd.toks.size() + i), 7, true}};
                    if (eng.decode(it) != 0) std::printf("decode failed\n");
                }
                eng.seq_remove(7);
                prefill(7, P);
                auto d = diff(ref, cont(7));
                std::printf("%-40s (%4zu tok) + %d decoded  mean %.5f max %.5f\n", dd.name, dd.toks.size(), steps, d.first, d.second);
            }
        }
    }
    // The scheduler's relocation, operation by operation. b = P on seq 1 (idle), a = Q on seq 0, c = Q on seq 2.
    {
        auto run = [&](const char * name, bool copy_c, bool rm_c, bool joint_after) {
            clear();
            prefill(1, P);
            prefill(0, Q);
            prefill(2, Q);
            int pa = (int) Q.size(), pc = (int) Q.size();
            eng.seq_copy(1, 7);                                   // b moves out of the gap
            {
                std::vector<Engine::Item> it = {{Q[0], pa++, 0, true}, {Q[1], pc++, 2, true}};
                eng.decode(it);                                   // a and c decode: two runs of ids
            }
            eng.seq_remove(1);
            int cs = 2;
            if (copy_c) {
                eng.seq_copy(2, 1);                               // c moves into the gap
                cs = 1;
            }
            for (int i = 0; i < (joint_after ? 6 : 0); ++i) {
                std::vector<Engine::Item> it = {{Q[2 + i], pa++, 0, true}, {Q[3 + i], pc++, cs, true}};
                if (eng.decode(it) != 0) std::printf("decode failed\n");
                if (i == 0 && copy_c && rm_c) eng.seq_remove(2);
            }
            auto d = diff(ref, cont(7));
            std::printf("%-66s mean %.5f max %.5f\n", name, d.first, d.second);
        };
        run("b moved, a+c decode once", false, false, false);
        run("b moved, a+c keep decoding on 0 and 2 (two passes)", false, false, true);
        run("b moved, c copied to 1, a+c decode jointly, old c kept", true, false, true);
        run("b moved, c copied to 1, a+c decode jointly, old c removed", true, true, true);
    }
    return 0;
}
