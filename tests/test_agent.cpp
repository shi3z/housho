// Agent runtime, end to end with the real model: tool calls, persistent memory across context compaction,
// subagents on the shared scheduler, cancellation.
//   test_agent <model.gguf> [sandbox-image]
#include "housho/agent.h"
#include "housho/engine.h"

#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>

using namespace housho;

static int g_fail = 0;
static void check(bool ok, const std::string & what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    std::fflush(stdout);
    if (!ok) g_fail++;
}

static std::string slurp(const std::string & p) {
    std::ifstream f(p);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static void report(const char * name, const AgentResult & r) {
    std::printf("  %s: %s, %d turns, %d tool calls (%d memory), %d compactions, %ld generated, %ld prompt (%ld cached), %.1fs\n", name, r.status.c_str(),
                r.turns, r.tool_calls, r.mem_calls, r.compactions, r.generated_tokens, r.prompt_tokens, r.cached_tokens, r.wall_s);
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <model.gguf> [sandbox-image]\n", argv[0]);
        return 2;
    }
    char tmpl[] = "/tmp/housho_agent_XXXXXX";
    const std::string dir = mkdtemp(tmpl);
    EngineConfig ec;
    ec.model_path = argv[1];
    ec.kv_unified = false;
    ec.n_seq_max = 16;
    ec.n_ctx = 16 * 16384;
    ec.quiet = true;
    Engine eng(ec);
    Scheduler sched(eng, SchedConfig());
    MemoryStore mem(dir + "/memory");
    RuntimeConfig rc;
    rc.workspace = dir + "/work";
    if (argc > 2) rc.sandbox_image = argv[2];
    Runtime rt(sched, mem, rc);

    AgentConfig cfg;
    cfg.max_turns = 24;
    cfg.max_tokens = 1500;

    std::printf("1. file tools\n");
    {
        const AgentId a = rt.spawn(0, "Create the file notes/hello.txt containing exactly the line: HOUSHO-7731\nThen read it back and report its content.", cfg);
        const AgentResult r = rt.join(a);
        report("agent", r);
        check(r.status == "done", "agent finished");
        check(slurp(rc.workspace + "/notes/hello.txt").find("HOUSHO-7731") != std::string::npos, "file written through the tool");
        check(r.text.find("HOUSHO-7731") != std::string::npos, "final report quotes the file");
        check(rt.resolve("../outside.txt").empty() && rt.resolve("/etc/passwd").empty(), "paths outside the workspace are refused");
    }

    std::printf("2. memory written by one agent is found by another\n");
    {
        mem.write(Kind::Decision, 90, 0, 0, "Decision: the staging database for project Kestrel listens on port 54817 and uses schema version 12.");
        for (int i = 0; i < 300; ++i) mem.write(Kind::Note, 91, 0, 0, "status note " + std::to_string(i) + ": service svc-" + std::to_string(i) + " listens on port " + std::to_string(20000 + i * 7));
        const AgentId a = rt.spawn(0, "Which port does the staging database of project Kestrel listen on? It was decided earlier; look it up in memory and answer with the number.", cfg);
        const AgentResult r = rt.join(a);
        report("agent", r);
        check(r.mem_calls >= 1, "agent used the memory tools");
        check(r.text.find("54817") != std::string::npos, "answer has the stored value (54817)");
    }

    std::printf("3. a fact survives context compaction only through memory\n");
    {
        AgentConfig c = cfg;
        c.context_budget = 3500;
        c.keep_recent = 700;
        c.max_turns = 40;
        std::string task = "First, the release code for this job is QX-4409-LIMA; you will need it at the very end.\n"
                           "Now do these steps one at a time, one tool call per step:\n";
        for (int i = 1; i <= 8; ++i) {
            task += std::to_string(i) + ". write_file data/part" + std::to_string(i) + ".txt with 40 lines, each 'part " + std::to_string(i) + " line N' for N = 1..40.\n";
        }
        task += "9. read_file each of the eight files.\n10. Finally reply with the release code and the number of files written.";
        // the release code is in the task, which the compacted context keeps under "Objective", so move it out of
        // reach: tell it in an earlier message of another timeline and only point to memory
        mem.write(Kind::User, 92, 0, 0, "Reminder for the batch job: the release code is QX-4409-LIMA.");
        const size_t cut = task.find('\n');
        task = "The release code for this job was given in an earlier message that is archived in memory; you need it at the very end." + task.substr(cut);
        const AgentId a = rt.spawn(0, task, c);
        const AgentResult r = rt.join(a);
        report("agent", r);
        check(r.compactions >= 1, "context was compacted (" + std::to_string(r.compactions) + "x)");
        int files = 0;
        for (int i = 1; i <= 8; ++i) files += slurp(rc.workspace + "/data/part" + std::to_string(i) + ".txt").find("line 40") != std::string::npos;
        check(files == 8, std::to_string(files) + "/8 files complete");
        check(r.text.find("QX-4409-LIMA") != std::string::npos, "final answer has the release code recovered from memory");
    }

    std::printf("4. subagents share the scheduler\n");
    {
        const Stats s0 = sched.stats();
        std::vector<AgentId> ids;
        for (int i = 0; i < 6; ++i) {
            ids.push_back(rt.spawn(0, "Write the file multi/agent" + std::to_string(i) + ".txt containing the single line: value " + std::to_string(1000 + i * 111) + "\nThen stop.", cfg));
        }
        int ok = 0;
        for (int i = 0; i < 6; ++i) {
            const AgentResult r = rt.join(ids[i]);
            ok += r.status == "done" && slurp(rc.workspace + "/multi/agent" + std::to_string(i) + ".txt").find("value " + std::to_string(1000 + i * 111)) != std::string::npos;
        }
        const Stats s1 = sched.stats();
        check(ok == 6, std::to_string(ok) + "/6 concurrent agents wrote their own file");
        check(s1.snapshot_hits - s0.snapshot_hits >= 5, "system prefix served from the shared snapshot (" + std::to_string(s1.snapshot_hits - s0.snapshot_hits) + " hits)");
        std::printf("  %ld decode tokens in %ld steps: %.2f tokens per step\n", (long) (s1.decode_tokens - s0.decode_tokens), (long) (s1.steps - s0.steps),
                    (double) (s1.decode_tokens - s0.decode_tokens) / (double) std::max<long>(1, (long) (s1.steps - s0.steps)));

        const AgentId a = rt.spawn(0, "Use the delegate tool to have a subagent compute 17 * 23 and write the result to calc/out.txt. After it reports, read calc/out.txt yourself and tell me the number.", cfg);
        const AgentResult r = rt.join(a);
        report("parent", r);
        check(r.subagents == 1, "parent delegated to one subagent");
        check(r.text.find("391") != std::string::npos && slurp(rc.workspace + "/calc/out.txt").find("391") != std::string::npos, "delegated result merged (391)");
    }

    std::printf("5. cancel\n");
    {
        AgentConfig c = cfg;
        c.max_tokens = 4000;
        c.reasoning = "xhigh";
        const AgentId a = rt.spawn(0, "Write a 3000 word essay about the history of aircraft carriers. Do not use tools.", c);
        usleep(1500 * 1000);
        rt.cancel(a);
        const AgentResult r = rt.join(a);
        check(r.status == "cancelled" && r.wall_s < 6.0, "agent cancelled mid-generation (" + r.status + ", " + std::to_string(r.wall_s) + " s)");
    }

    if (!rc.sandbox_image.empty()) {
        std::printf("6. sandboxed run\n");
        auto r = rt.shell("echo hello > t.txt && cat t.txt && id -u && (curl -s -m 3 https://example.com >/dev/null 2>&1; echo net=$?)", 30);
        check(r.first == 0 && r.second.find("hello") != std::string::npos, "command runs in the workspace");
        check(r.second.find("net=0") == std::string::npos, "sandbox has no network");
        auto t = rt.shell("sleep 30", 2);
        check(t.first != 0, "timeout kills a long command");
    }

    const MemoryStats ms = mem.stats();
    std::printf("memory: %llu segments, %.1f KiB on disk, %llu searches (%.1f us avg), %llu reads\n", (unsigned long long) ms.segments, ms.bytes_on_disk / 1024.0,
                (unsigned long long) ms.searches, ms.searches ? 1e6 * ms.search_s / ms.searches : 0.0, (unsigned long long) ms.reads);
    std::printf("%s (%d failed)\n", g_fail ? "FAILED" : "ALL PASSED", g_fail);
    return g_fail ? 1 : 0;
}
