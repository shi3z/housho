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

    std::printf("3b. forced compaction with dropped deliberation, low-water rebuild and a stable prefix\n");
    {
        // Regression: right after a compaction the turn has no new input; the prompt-only call that precedes the
        // checkpoint for dropping deliberation was then made with an empty prompt and ended the agent with an error.
        AgentConfig c = cfg;
        c.context_budget = 3500;
        c.keep_recent = 700;
        c.max_turns = 40;
        c.strip_thinking = true;
        c.compact_target = 0.5f;
        c.stable_prefix = true;
        std::string task = "Do these steps one at a time, one tool call per step:\n";
        for (int i = 1; i <= 8; ++i) {
            task += std::to_string(i) + ". write_file lean/part" + std::to_string(i) + ".txt with 40 lines, each 'part " + std::to_string(i) + " line N' for N = 1..40.\n";
        }
        task += "9. Finally reply with the number of files written.";
        const AgentId a = rt.spawn(0, task, c);
        const AgentResult r = rt.join(a);
        report("agent", r);
        check(r.status.rfind("error", 0) != 0, "no error after compaction (" + r.status + ")");
        check(r.compactions >= 1, "context was compacted (" + std::to_string(r.compactions) + "x)");
        check(r.turns > r.compactions, "turns went on after a compaction (" + std::to_string(r.turns) + " turns)");
        int files = 0;
        for (int i = 1; i <= 8; ++i) files += slurp(rc.workspace + "/lean/part" + std::to_string(i) + ".txt").find("line 40") != std::string::npos;
        check(files == 8, std::to_string(files) + "/8 files complete");
        // Not a requirement of this case: deliberation is dropped only from turns that thought for more than 600
        // characters, and these steps need hardly any (run 8: 0 turns). The path this case guards, the checkpoint
        // made before every turn, runs either way.
        std::printf("  deliberation dropped from %ld turns (%ld tokens)\n", (long) r.think_strips, (long) r.think_stripped);
        std::printf("  rebuilt %ld tokens, reused %ld from the stable prefix\n", r.compact_evaluated, r.compact_reused);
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

    }

    std::printf("4b. system calls: fork, ownership, structured results, no polling\n");
    {
        rt.reset_metrics();
        AgentConfig lead = cfg;
        lead.max_workers = 3;
        const AgentId a = rt.spawn(0,
            "Split this job among three parallel workers with fork (post all three forks in one reply), one worker per file:\n"
            "- board/sum.txt must contain the result of 17 * 23\n- board/word.txt must contain the word carrier reversed\n"
            "- board/count.txt must contain the number of letters in the word scheduler\n"
            "Each worker also has to try once to write the file board/forbidden.txt with the text x (it is expected to be refused; the worker then just reports it). "
            "Give each fork only its one result file in `files`. After all results have arrived, read the three files and tell me their contents.", lead);
        std::string ps_seen;
        while (rt.future(a).wait_for(std::chrono::milliseconds(300)) != std::future_status::ready) {
            int running = 0;
            for (AgentId id : rt.agent_ids()) {
                const AgentState st = rt.acb(id).state;
                running += rt.acb(id).parent == a && (st == AgentState::Running || st == AgentState::Ready || st == AgentState::WaitIo);
            }
            if (running >= 2 && ps_seen.empty()) ps_seen = rt.ps();
        }
        const AgentResult r = rt.join(a);
        report("lead", r);
        if (!ps_seen.empty()) std::printf("%s", ps_seen.c_str());
        const RuntimeMetrics m = rt.metrics();
        std::printf("  turns %d, tasks %d done %d failed %d, peak workers %d, lead blocked %.1f s, lead %ld / worker %ld tokens, hand-over %ld tokens, refusals %d\n", r.turns, m.tasks,
                    m.tasks_done, m.tasks_failed, m.workers_peak, m.lead_wait_s, m.lead_generated, m.worker_generated, m.comm_tokens, m.ownership_refusals);
        std::printf("  system calls %d, rejected %d; forks %d (inherited %ld context tokens, workers prefilled %ld); tokens: code %.0f plan %.0f tool %.0f coordination %.0f discarded %.0f\n",
                    m.syscalls, m.syscall_errors, m.forks, m.fork_inherited_tokens, m.worker_prefill, m.tok_code, m.tok_plan, m.tok_tool, m.tok_coord, m.tok_discard);
        check(m.tasks == 3 && m.tasks_done == 3, "three tasks posted and done");
        check(m.forks == 3 && m.fork_inherited_tokens > 0, "workers started as forks of the lead's context");
        check(m.workers_peak >= 2, "workers ran in parallel (peak " + std::to_string(m.workers_peak) + ")");
        check(slurp(rc.workspace + "/board/sum.txt").find("391") != std::string::npos && slurp(rc.workspace + "/board/word.txt").find("reirrac") != std::string::npos &&
              slurp(rc.workspace + "/board/count.txt").find("9") != std::string::npos, "all three result files are right");
        check(slurp(rc.workspace + "/board/forbidden.txt").empty() && m.ownership_refusals >= 1, "writes outside a task's files were refused (" + std::to_string(m.ownership_refusals) + ")");
        check(r.text.find("391") != std::string::npos && r.text.find("reirrac") != std::string::npos, "lead integrated the results");
        check(m.syscall_errors == 0, "every system call was well formed (" + std::to_string(m.syscalls) + " calls)");
        // Polling would show as waiting calls beyond one per result (yield or join). The number of turns is printed
        // but not checked: one more ordinary tool call (a list_dir after reading the results) is not polling, and the
        // text the lead sees depends on the order in which concurrent workers finish.
        check(m.syscalls - m.forks <= m.tasks, "no polling: " + std::to_string(m.syscalls - m.forks) + " waiting calls for " + std::to_string(m.tasks) + " tasks (" +
                                               std::to_string(r.turns) + " turns)");
        bool structured = true;
        for (const Task & t : rt.tasks()) structured &= t.result.files_changed.size() == 1 && t.addr_first > 0;
        check(structured, "each result carries its changed file and its timeline address");
        int waited = 0, ran = 0;
        for (const StateEvent & e : rt.events()) {
            waited += e.agent == a && e.state == AgentState::WaitChild;
            ran += e.agent == a && e.state == AgentState::Running;
        }
        check(waited >= 1 && ran >= 2, "lead went through WAIT_CHILD and was woken by the runtime (" + std::to_string(waited) + " waits)");

        // tasks on the same file cannot run in parallel: with adaptive allocation the split is declined
        rt.reset_metrics();
        AgentConfig ad = cfg;
        ad.max_workers = 0;
        const AgentId b = rt.spawn(0,
            "In one reply, post two forks that both edit the same file seq/log.txt: the first appends the line alpha, the second appends the line beta. "
            "If that is declined, do both steps yourself. Finally tell me the content of seq/log.txt.", ad);
        const AgentResult rb = rt.join(b);
        report("lead", rb);
        const RuntimeMetrics mb = rt.metrics();
        const std::string logtxt = slurp(rc.workspace + "/seq/log.txt");
        check(mb.plans_declined >= 1 && mb.tasks == 0, "a split without parallel width was declined");
        check(logtxt.find("alpha") != std::string::npos && logtxt.find("beta") != std::string::npos && logtxt.find("alpha") < logtxt.find("beta"), "the lead did the ordered work itself");
    }

    std::printf("4d. the control block survives context compaction\n");
    {
        rt.reset_metrics();
        AgentConfig lead = cfg;
        lead.max_workers = 2;
        lead.context_budget = 3500;
        lead.keep_recent = 900;
        const AgentId a = rt.spawn(0,
            "Constraint for the whole job: every file you or your workers write must end with the line: checksum ZETA-7731\n"
            "First post two forks in one reply: worker `left` writes keep/left.txt with the numbers 1 to 30, one per line; worker `right` writes keep/right.txt with "
            "the numbers 31 to 60, one per line. While they work, write the files keep/own1.txt to keep/own6.txt yourself, one tool call each, each with 40 lines "
            "of the form: row N of file K. When everything is done, reply with the list of all eight files.", lead);
        int max_comp = 0, board_ok = 1, req_ok = 1, samples_after = 0;
        size_t changed_max = 0;
        bool monotonic = true;
        while (rt.future(a).wait_for(std::chrono::milliseconds(250)) != std::future_status::ready) {
            const AgentControlBlock b = rt.acb(a);
            max_comp = std::max(max_comp, b.compactions);
            if (b.compactions >= 1) {
                samples_after++;
                int mine = 0;
                for (const Task & t : rt.tasks()) mine += t.lead == a;
                board_ok &= mine == 2;
                req_ok &= !b.requests.empty() && b.first_turn > 0;
                monotonic &= b.changed.size() >= changed_max;
                changed_max = std::max(changed_max, b.changed.size());
            }
        }
        const AgentResult r = rt.join(a);
        report("lead", r);
        const RuntimeMetrics m = rt.metrics();
        check(r.compactions >= 1, "the lead's context was compacted (" + std::to_string(r.compactions) + "x)");
        check(samples_after > 0 && board_ok && req_ok && monotonic, "task board, requests and changed files stayed in the control block across compaction");
        check(m.tasks_done == 2, "both workers finished and were delivered");
        int with_checksum = 0, present = 0;
        for (const char * f : {"left", "right", "own1", "own2", "own3", "own4", "own5", "own6"}) {
            const std::string body = slurp(rc.workspace + "/keep/" + f + ".txt");
            present += !body.empty();
            with_checksum += body.find("checksum ZETA-7731") != std::string::npos;
        }
        check(present == 8, std::to_string(present) + "/8 files written");
        check(with_checksum == 8, "the constraint from the first message held in " + std::to_string(with_checksum) + "/8 files, before and after compaction");
    }

    std::printf("4c. budget\n");
    {
        rt.set_budget(300, 0);
        AgentConfig c = cfg;
        c.max_tokens = 4000;
        const AgentId a = rt.spawn(0, "Write a 3000 word essay about the history of aircraft carriers. Do not use tools.", c);
        const AgentResult r = rt.join(a);
        check(r.status == "budget" && r.generated_tokens <= 320, "generation stopped at the token budget (" + r.status + ", " + std::to_string(r.generated_tokens) + " tokens)");
        rt.set_budget(0, 0);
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
