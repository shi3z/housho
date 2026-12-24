// Sampled generation on the native engine, printed as token ids, to compare the GPU candidate path with the
// whole-vocabulary path (HOUSHO_GPU_SAMPLING=0) and to check that a fixed seed reproduces.
//   native_sampling_check --model <gguf> [--jobs 16] [--n 200] [--seed 1] [--temp 0.8] [--top-p 0.95] [--top-k 64] [--penalty 1.0]
#include "housho/chat_format.h"
#include "housho/engine.h"
#include "housho/scheduler.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace housho;

int main(int argc, char ** argv) {
    EngineConfig ec;
    ec.kv_unified = false;
    int jobs = 16, n = 200;
    GenParams p;
    p.temperature = 0.8f;
    p.top_p = 0.95f;
    uint64_t seed = 1;
    for (int i = 1; i + 1 < argc; i += 2) {
        auto is = [&](const char * s) { return !strcmp(argv[i], s); };
        if (is("--model")) ec.model_path = argv[i + 1];
        else if (is("--jobs")) jobs = atoi(argv[i + 1]);
        else if (is("--n")) n = atoi(argv[i + 1]);
        else if (is("--seed")) seed = strtoull(argv[i + 1], nullptr, 10);
        else if (is("--temp")) p.temperature = (float) atof(argv[i + 1]);
        else if (is("--top-p")) p.top_p = (float) atof(argv[i + 1]);
        else if (is("--top-k")) p.top_k = atoi(argv[i + 1]);
        else if (is("--penalty")) p.repeat_penalty = (float) atof(argv[i + 1]);
    }
    ec.n_seq_max = jobs + 2;
    ec.n_ctx = ec.n_seq_max * 2048;
    Engine eng(ec);
    Scheduler sched(eng);
    p.max_tokens = n;
    p.ignore_eog = true;
    const char * prompts[4] = {"Write a short story about a lighthouse keeper.", "Explain how a hash table works.", "List ten unusual uses for a brick.",
                               "Describe the weather on a planet with two suns."};
    // the prompt in the loaded model's chat format; for the old model this is the text the check always used
    // ("<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"), Muse Glimmer gets its system turn first
    const ChatFormat & fmt = eng.chat();
    std::string head;
    if (std::string(fmt.family()) == "muse") {
        ChatSystem sys;
        sys.reasoning = "low";
        head = fmt.system_message(sys);
    }
    std::vector<std::shared_future<GenResult>> f;
    std::vector<CtxId> ctx;
    const auto t0 = std::chrono::steady_clock::now();
    for (int j = 0; j < jobs; ++j) {
        GenParams q = p;
        q.seed = seed * 1000 + j;
        ctx.push_back(sched.create());
        f.push_back(sched.generate(ctx.back(), eng.tokenize(head + fmt.user_message(prompts[j % 4]) + fmt.generation_prompt_direct()), q));
    }
    long total = 0;
    for (int j = 0; j < jobs; ++j) {
        const GenResult r = f[j].get();
        std::printf("job %d:", j);
        for (Token t : r.tokens) std::printf(" %d", t);
        std::printf("\n");
        total += (long) r.tokens.size();
    }
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const Stats st = sched.stats();
    std::fprintf(stderr, "sampled tokens: %llu from the GPU's candidates, %llu from a whole row of logits\n", (unsigned long long) st.sampled_candidates, (unsigned long long) st.sampled_full_row);
    std::fprintf(stderr, "%ld tokens in %.2f s: %.1f tok/s (%d jobs, temperature %.2f, top_p %.2f, top_k %d, penalty %.2f, gpu sampling %s)\n", total, dt, total / dt, jobs,
                 p.temperature, p.top_p, p.top_k, p.repeat_penalty, getenv("HOUSHO_GPU_SAMPLING") && atoi(getenv("HOUSHO_GPU_SAMPLING")) == 0 ? "off" : "on");
    return 0;
}
