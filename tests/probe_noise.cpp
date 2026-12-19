// Numerical noise floor of the backend: the same prompt and forced continuation, solo, with the prefill cut into
// chunks of different sizes. Any difference here is the backend's sensitivity to batch boundaries, not sharing.
// usage: probe_noise <model.gguf> [unified=1]
#include "housho/scheduler.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

using namespace housho;

int main(int argc, char ** argv) {
    EngineConfig ec;
    ec.model_path = argv[1];
    ec.kv_unified = argc < 3 || std::atoi(argv[2]) != 0;
    ec.n_seq_max = 4;
    ec.n_ctx = ec.kv_unified ? 8192 : 4 * 4096;
    Engine eng(ec);
    std::string doc;
    for (int i = 0; i < 40; ++i) {
        doc += "Record " + std::to_string(i) + ": service node-" + std::to_string(17 * i % 23) + " listens on port " +
               std::to_string(4000 + 37 * i) + " and is owned by team " + std::string(1, (char) ('A' + i % 7)) + ".\n";
    }
    const std::vector<std::string> prompts = {
        "<|im_start|>user\nWrite a C function that reverses a singly linked list in place.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "<|im_start|>user\n" + doc + "Which team owns node-5?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    };
    for (const std::string & text : prompts) {
        const std::vector<Token> prompt = eng.tokenize(text);
        std::vector<Token> cont;
        std::vector<GenResult> runs;
        const int chunks[] = {0, 0, 512, 300, 64, 7, 1};
        for (int ch : chunks) {
            SchedConfig sc;
            sc.prefill_max = ch;
            Scheduler sch(eng, sc);
            CtxId c = sch.create();
            GenParams p;
            p.max_tokens = 40;
            p.capture_topk = 20;
            if (cont.empty()) {
                p.ignore_eog = true;
            } else {
                p.forced = cont;
            }
            GenResult r = sch.generate(c, prompt, p).get();
            if (cont.empty()) cont = r.tokens;
            runs.push_back(r);
            sch.release(c);
        }
        std::printf("prompt of %zu tokens\n", prompt.size());
        for (size_t i = 1; i < runs.size(); ++i) {
            double mx = 0, sum = 0;
            int n = 0, top1 = 0;
            for (size_t s = 0; s < runs[0].capture.size(); ++s) {
                const StepCapture & a = runs[0].capture[s];
                const StepCapture & b = runs[i].capture[s];
                if (a.ids[0] != b.ids[0]) top1++;
                for (size_t k = 0; k < 10; ++k) {
                    for (size_t m = 0; m < b.ids.size(); ++m) {
                        if (b.ids[m] == a.ids[k]) {
                            const double d = std::fabs(a.logits[k] - b.logits[m]);
                            mx = std::max(mx, d);
                            sum += d;
                            n++;
                        }
                    }
                }
            }
            std::printf("  prefill chunk %4d vs one batch: top-1 mismatches %d/40, mean |dlogit| %.4f, max %.4f\n",
                        chunks[i], top1, n ? sum / n : 0.0, mx);
        }
    }
    return 0;
}
