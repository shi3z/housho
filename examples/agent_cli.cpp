// Run one agent on a task from the command line.
//   housho-agent [--model <gguf>] --workspace <dir> [--memory <dir>] [--sandbox <docker image>] [--budget N]
//                [--no-memory-tools] [--engramer] "task"
#include "housho/agent.h"
#include "housho/engine.h"
#include "housho/default_model.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace housho;

int main(int argc, char ** argv) {
    EngineConfig ec;
    ec.kv_unified = false;
    ec.n_seq_max = 16;
    ec.n_ctx = 16 * 32768;
    ec.quiet = true;
    RuntimeConfig rc;
    AgentConfig ac;
    std::string memdir, task;
    for (int i = 1; i < argc; ++i) {
        auto is = [&](const char * n) { return !strcmp(argv[i], n) && i + 1 < argc; };
        if (is("--model")) ec.model_path = argv[++i];
        else if (is("--workspace")) rc.workspace = argv[++i];
        else if (is("--memory")) memdir = argv[++i];
        else if (is("--sandbox")) rc.sandbox_image = argv[++i];
        else if (is("--budget")) ac.context_budget = atoi(argv[++i]);
        else if (is("--turns")) ac.max_turns = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--no-memory-tools")) ac.memory_tools = false;
        else if (!strcmp(argv[i], "--engramer")) ac.engramer = true;
        else task = argv[i];
    }
    if (ec.model_path.empty()) ec.model_path = default_model_path();     // $HOUSHO_MODEL, else Muse Glimmer 1.5 30B (housho/default_model.h)
    if (rc.workspace.empty() || task.empty()) {
        std::fprintf(stderr, "usage: %s [--model <gguf>] --workspace <dir> [--memory <dir>] [--sandbox <image>] [--budget N] \"task\"\n"
                             "       default model: %s\n", argv[0], ec.model_path.c_str());
        return 2;
    }
    if (memdir.empty()) memdir = rc.workspace + "/.housho-memory";
    Engine eng(ec);
    Scheduler sched(eng, SchedConfig());
    MemoryStore mem(memdir);
    Runtime rt(sched, mem, rc);
    const AgentResult r = rt.join(rt.spawn(0, task, ac));
    std::printf("%s\n", r.text.c_str());
    std::fprintf(stderr, "[%s: %d turns, %d tool calls (%d memory), %d compactions, %ld tokens generated in %.1f s, memory %llu segments]\n", r.status.c_str(), r.turns,
                 r.tool_calls, r.mem_calls, r.compactions, r.generated_tokens, r.wall_s, (unsigned long long) mem.stats().segments);
    return r.status.rfind("done", 0) == 0 ? 0 : 1;
}
