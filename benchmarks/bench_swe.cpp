// End-to-end software engineering benchmark: build the "Tracker" service from staged requirements
// (benchmarks/swe/stages.md), scored by hidden tests the agents never see (benchmarks/swe/hidden).
//
// Conditions, all served by ONE engine and ONE scheduler at the same time:
//   A  long context      never compacts, no memory tools
//   B  short context     compacts at --budget tokens, no memory tools (notes only)
//   C  agentic memory    compacts at --budget, persistent memory tools
//   D  C + Engramer      as C, plus address hints learned from access history
//   E  multi-agent       as C, the lead may run subagents in parallel (shared prefix, same batch)
//
//   bench_swe --model <gguf> --out <dir> [--conditions A,B,C,D,E] [--stages 6] [--budget 12000]
//             [--ctx-per-seq 65536] [--seqs 12] [--image dust9b-runner:latest] [--turns 60]
#include "housho/agent.h"
#include "housho/engine.h"
#include "housho/telemetry.h"

#include "common.h"

#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <thread>

using namespace housho;
namespace fs = std::filesystem;

struct Cond {
    char name;
    AgentConfig cfg;
};

int main(int argc, char ** argv) {
    std::string model, out_dir, conds = "A,B,C,D,E", image = "dust9b-runner:latest", swe_dir;
    int stages = 6, budget = 12000, ctx_per_seq = 65536, seqs = 12, turns = 60, workers = 0, max_tokens = 6000, file_pages = 0, budget_max = 0, wm = 0, prefetch = 0, stall = 0, branches = 0, branch_share = 1, vsearch = 0;
    std::string verify;
    long stage_tokens = 0, stage_tools = 0;
    double stage_seconds = 0;
    std::string label, policy = "cp";
    for (int i = 1; i < argc; ++i) {
        auto is = [&](const char * n) { return !strcmp(argv[i], n) && i + 1 < argc; };
        if (is("--model")) model = argv[++i];
        else if (is("--out")) out_dir = argv[++i];
        else if (is("--conditions")) conds = argv[++i];
        else if (is("--stages")) stages = atoi(argv[++i]);
        else if (is("--budget")) budget = atoi(argv[++i]);
        else if (is("--ctx-per-seq")) ctx_per_seq = atoi(argv[++i]);
        else if (is("--seqs")) seqs = atoi(argv[++i]);
        else if (is("--image")) image = argv[++i];
        else if (is("--turns")) turns = atoi(argv[++i]);
        else if (is("--swe")) swe_dir = argv[++i];
        else if (is("--workers")) workers = atoi(argv[++i]);          // condition E: 0 = adaptive, N = fixed N places
        else if (is("--stage-tokens")) stage_tokens = atol(argv[++i]); // budgets per stage, shared by all agents of a condition
        else if (is("--stage-seconds")) stage_seconds = atof(argv[++i]);
        else if (is("--stage-tools")) stage_tools = atol(argv[++i]);
        else if (is("--max-tokens")) max_tokens = atoi(argv[++i]);
        else if (is("--label")) label = argv[++i];
        else if (is("--branches")) branches = atoi(argv[++i]);         // N > 1: thought fork into N branches at the first change of a stage
        else if (is("--verifier-search")) vsearch = atoi(argv[++i]);    // 1: end branches without progress early, restart from the fork point with what failed
        else if (is("--branch-share")) branch_share = atoi(argv[++i]); // 0: branches start without the inherited inference state (control)
        else if (is("--verify")) verify = argv[++i];                   // command that judges a branch (the project's own tests)
        else if (is("--wm")) wm = atoi(argv[++i]);                     // 1: structured working memory kept by the runtime
        else if (is("--prefetch")) prefetch = atoi(argv[++i]);         // 1: file pages chosen by predicted need
        else if (is("--stall")) stall = atoi(argv[++i]);               // N: rebuild after N turns without progress
        else if (is("--file-pages")) file_pages = atoi(argv[++i]);     // 1: keep unchanged files in view across compactions
        else if (is("--budget-max")) budget_max = atoi(argv[++i]);     // >0: budget may grow to this on thrashing; -1: what the sequence allows
        else if (is("--policy")) policy = argv[++i];                  // cp (critical path first) or fifo                    // name of this run in the results (default: the condition letter)
    }
    if (model.empty() || out_dir.empty() || swe_dir.empty()) {
        std::fprintf(stderr, "usage: %s --model <gguf> --swe <benchmarks/swe> --out <dir> [--conditions A,B,C,D,E] [--stages N]\n", argv[0]);
        return 2;
    }
    swe_dir = fs::canonical(swe_dir).string();
    fs::create_directories(out_dir);
    out_dir = fs::canonical(out_dir).string();

    // stage texts
    std::vector<std::string> stage_text;
    {
        std::ifstream f(swe_dir + "/stages.md");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("=== STAGE", 0) == 0) stage_text.emplace_back();
            else if (!stage_text.empty()) stage_text.back() += line + "\n";
        }
    }
    stages = std::min<int>(stages, (int) stage_text.size());

    EngineConfig ec;
    ec.model_path = model;
    ec.kv_unified = false;
    ec.n_seq_max = seqs;
    ec.n_ctx = seqs * ctx_per_seq;
    ec.quiet = true;
    Engine eng(ec);
    SchedConfig sc;
    sc.trace = true;
    Scheduler sched(eng, sc);
    GpuMonitor gpu;
    gpu.start(200);
    gpu.start_log(out_dir + "/telemetry_" + (label.empty() ? conds : label) + ".csv", 200, [&sched] { return sched.generated(); });

    std::vector<Cond> cs;
    for (char c : conds) {
        if (c == ',') continue;
        AgentConfig a;
        a.persistent = true;
        a.max_turns = turns;
        a.max_tokens = max_tokens;
        a.can_spawn = false;
        a.context_budget = budget;
        a.keep_recent = budget / 4;
        a.file_pages = file_pages != 0;
        a.working_memory = wm != 0;
        a.file_prefetch = prefetch != 0;
        a.stall_turns = stall;
        a.thought_branches = branches;
        a.branch_share_state = branch_share != 0;
        a.verifier_search = vsearch != 0;
        a.context_budget_max = budget_max < 0 ? ctx_per_seq - max_tokens - 512 : budget_max;
        switch (c) {
            case 'A': a.context_budget = 0; a.memory_tools = false; break;
            case 'B': a.memory_tools = false; break;
            case 'C': break;
            case 'D': a.engramer = true; break;
            case 'E':
                a.can_spawn = true;
                a.max_workers = workers;
                break;
            default: std::fprintf(stderr, "unknown condition %c\n", c); return 2;
        }
        cs.push_back({c, a});
    }

    std::mutex out_mu;
    std::ofstream jsonl(out_dir + "/swe_results.jsonl", std::ios::app);
    const auto t0 = Clock::now();
    const Stats st0 = sched.stats();
    std::vector<std::thread> threads;
    for (const Cond & cd : cs) {
        threads.emplace_back([&, cd] {
            const std::string base = out_dir + "/" + (label.empty() ? std::string(1, cd.name) : label);
            fs::remove_all(base);
            fs::create_directories(base + "/work");
            MemoryStore mem(base + "/memory");
            RuntimeConfig rc;
            rc.workspace = base + "/work";
            rc.sandbox_image = image;
            rc.verify_command = verify;
            rc.policy = policy == "fifo" ? Policy::Fifo : Policy::CriticalPath;
            Runtime rt(sched, mem, rc);
            AgentId id = 0;
            AgentResult prev;
            for (int s = 1; s <= stages; ++s) {
                const auto ts = Clock::now();
                const Stats sa = sched.stats();
                rt.set_budget(stage_tokens, stage_seconds, stage_tools);
                rt.reset_metrics();
                AgentResult r;
                if (s == 1) {
                    id = rt.spawn(0, stage_text[0], cd.cfg);
                    r = rt.join(id);
                } else {
                    r = rt.ask(id, stage_text[s - 1]);
                }
                const double stage_s = seconds_since(ts);
                const Stats sb = sched.stats();
                const RuntimeMetrics m = rt.metrics();
                const long used_tokens = rt.generated_used(), used_tools = rt.tool_calls_used();
                std::string log;
                const auto scores = evaluate(image, rc.workspace, swe_dir + "/hidden", s, &log);
                std::ofstream(base + "/eval_stage" + std::to_string(s) + ".log") << log;
                std::ofstream(base + "/report_stage" + std::to_string(s) + ".txt") << r.status << "\n" << r.text << "\n";
                int ok = 0, total = 0;
                std::string per;
                for (size_t k = 0; k < scores.size(); ++k) {
                    ok += scores[k].first;
                    total += scores[k].second;
                    per += (k ? "," : "") + ("[" + std::to_string(scores[k].first) + "," + std::to_string(scores[k].second) + "]");
                }
                const MemoryStats ms = mem.stats();
                const std::string name = label.empty() ? std::string(1, cd.name) : label;
                char buf[8192];
                std::snprintf(buf, sizeof(buf),
                              "{\"condition\":\"%s\",\"stage\":%d,\"status\":\"%s\",\"passed\":%d,\"total\":%d,\"stage_passed\":%d,\"stage_total\":%d,\"per_stage\":[%s],"
                              "\"stage_s\":%.1f,\"t_end_s\":%.1f,\"turns\":%d,\"tool_calls\":%d,\"mem_calls\":%d,\"compactions\":%d,\"subagents\":%d,\"cutoffs\":%d,"
                              "\"generated_tokens\":%ld,\"prompt_tokens\":%ld,\"cached_tokens\":%ld,\"llm_s\":%.1f,\"tool_s\":%.1f,\"mem_s\":%.4f,"
                              "\"mem_segments\":%llu,\"mem_bytes\":%llu,\"mem_searches\":%llu,\"mem_reads\":%llu,\"hint_proposed\":%llu,\"hint_used\":%llu,"
                              "\"stage_generated\":%ld,\"stage_tool_calls\":%ld,\"lead_generated\":%ld,\"worker_generated\":%ld,\"comm_tokens\":%ld,"
                              "\"plans\":%d,\"plans_declined\":%d,\"tasks\":%d,\"tasks_done\":%d,\"tasks_failed\":%d,\"workers_peak\":%d,"
                              "\"lead_wait_s\":%.1f,\"worker_s\":%.1f,\"rebuild_s\":%.1f,\"stage_tool_s\":%.1f,\"stage_mem_s\":%.4f,\"repeat_calls\":%d,"
                              "\"ownership_refusals\":%d,\"files_by_several\":%d,\"gpu_busy_s\":%.1f,\"gpu_idle_s\":%.1f,\"stage_prefill\":%llu,"
                              "\"stage_prefill_cached\":%llu,\"budget_tokens\":%ld,\"budget_s\":%.0f,\"budget_tools\":%ld,\"workers_setting\":%d,"
                              "\"gpu_temp_c\":%u,\"vram_peak_mib\":%.0f,"
                              "\"tok_code\":%.0f,\"tok_plan\":%.0f,\"tok_tool\":%.0f,\"tok_coord\":%.0f,\"tok_mem\":%.0f,\"tok_discard\":%.0f,\"tok_rewrite\":%.0f,"
                              "\"failed_task_tokens\":%ld,\"syscalls\":%d,\"syscall_errors\":%d,\"forks\":%d,\"spawns\":%d,\"fork_inherited_tokens\":%ld,"
                              "\"worker_prefill\":%ld,\"lock_waits\":%d,\"avg_batch_while_busy\":%.2f,\"avg_batch_over_wall\":%.2f,"
                              "\"agent_s_ready\":%.1f,\"agent_s_running\":%.1f,\"agent_s_wait_io\":%.1f,\"agent_s_wait_child\":%.1f,\"agent_s_wait_memory\":%.2f,"
                              "\"policy\":\"%s\",\"file_pages\":%d,\"rereads\":%d,\"budget_grows\":%d,\"context_budget\":%d,\"files_kept\":%d,\"wm\":%d,\"prefetch\":%d,\"stall_turns\":%d,\"stalls\":%d,\"pages_used\":%d,\"pages_unused\":%d,\"avoided_read_chars\":%ld,\"page_build_s\":%.3f,\"branches_setting\":%d,\"branch_share\":%d,\"thought_forks\":%d,\"branches\":%d,\"branches_stopped\":%d,\"branch_generated\":%ld,\"branch_inherited\":%ld,\"branch_s\":%.1f,\"branch_adopted\":%d,\"verifier_search\":%d,\"branches_pruned\":%d,\"branches_restarted\":%d}",
                              name.c_str(), s, r.status.substr(0, 60).c_str(), ok, total, scores.back().first, scores.back().second, per.c_str(), stage_s, seconds_since(t0),
                              r.turns - prev.turns, r.tool_calls - prev.tool_calls, r.mem_calls - prev.mem_calls, r.compactions - prev.compactions,
                              r.subagents - prev.subagents, r.cutoffs - prev.cutoffs, r.generated_tokens - prev.generated_tokens, r.prompt_tokens - prev.prompt_tokens,
                              r.cached_tokens - prev.cached_tokens, r.llm_s - prev.llm_s, r.tool_s - prev.tool_s, r.mem_s - prev.mem_s,
                              (unsigned long long) ms.segments, (unsigned long long) ms.bytes_on_disk, (unsigned long long) ms.searches, (unsigned long long) ms.reads,
                              (unsigned long long) rt.predictor().proposals, (unsigned long long) rt.predictor().proposals_used,
                              used_tokens, used_tools, m.lead_generated, m.worker_generated, m.comm_tokens, m.plans, m.plans_declined, m.tasks, m.tasks_done,
                              m.tasks_failed, m.workers_peak, m.lead_wait_s, m.worker_s, m.rebuild_s, m.tool_s, m.mem_s, m.repeat_calls, m.ownership_refusals,
                              m.files_touched_by_several, sb.busy_s - sa.busy_s, stage_s - (sb.busy_s - sa.busy_s),
                              (unsigned long long) (sb.prefill_tokens - sa.prefill_tokens), (unsigned long long) (sb.cached_tokens - sa.cached_tokens),
                              stage_tokens, stage_seconds, stage_tools, cd.cfg.max_workers, gpu.read().temperature_c, gpu.peak_process_used() / 1048576.0,
                              m.tok_code, m.tok_plan, m.tok_tool, m.tok_coord, m.tok_mem, m.tok_discard, m.tok_rewrite, m.failed_task_tokens, m.syscalls, m.syscall_errors,
                              m.forks, m.spawns, m.fork_inherited_tokens, m.worker_prefill, m.lock_waits,
                              (sb.batch_time_s - sa.batch_time_s) / std::max(1e-9, sb.busy_s - sa.busy_s), (sb.batch_time_s - sa.batch_time_s) / std::max(1e-9, stage_s),
                              m.state_s[0] + r.state_s[0] - prev.state_s[0], m.state_s[1] + r.state_s[1] - prev.state_s[1], m.state_s[2] + r.state_s[2] - prev.state_s[2],
                              m.state_s[3] + r.state_s[3] - prev.state_s[3], m.state_s[4] + r.state_s[4] - prev.state_s[4], policy.c_str(), file_pages, r.rereads - prev.rereads, r.budget_grows - prev.budget_grows, r.context_budget, r.files_kept - prev.files_kept, wm, prefetch, stall, r.stalls - prev.stalls, r.pages_used - prev.pages_used, r.pages_unused - prev.pages_unused, r.avoided_read_chars - prev.avoided_read_chars, r.page_build_s - prev.page_build_s, branches, branch_share, r.thought_forks - prev.thought_forks, r.branches - prev.branches, r.branches_stopped - prev.branches_stopped, r.branch_generated - prev.branch_generated, r.branch_inherited - prev.branch_inherited, r.branch_s - prev.branch_s, r.branch_adopted, vsearch, r.branches_pruned - prev.branches_pruned, r.branches_restarted - prev.branches_restarted);
                {
                    std::lock_guard<std::mutex> lk(out_mu);
                    jsonl << buf << std::endl;
                    std::printf("%s\n", buf);
                    std::fflush(stdout);
                }
                prev = r;
                if (r.status.rfind("error", 0) == 0 || r.status == "cancelled") break;
            }
            rt.close(id);
        });
    }
    for (auto & t : threads) t.join();

    // engine-level summary over the whole run
    const Stats st1 = sched.stats();
    const double wall = seconds_since(t0);
    const std::vector<StepRecord> tr = sched.drain_trace();
    std::map<int, std::pair<long, double>> by_width;        // decode width -> (steps, ms)
    for (const StepRecord & r : tr) {
        auto & e = by_width[r.n_decode];
        e.first++;
        e.second += r.dur_ms + r.post_ms;
    }
    std::string widths;
    for (auto & kv : by_width) {
        char b[96];
        std::snprintf(b, sizeof(b), "%s\"%d\":[%ld,%.1f]", widths.empty() ? "" : ",", kv.first, kv.second.first, kv.second.second);
        widths += b;
    }
    char buf[8192];
    std::snprintf(buf, sizeof(buf),
                  "{\"summary\":true,\"conditions\":\"%s\",\"label\":\"%s\",\"wall_s\":%.1f,\"busy_s\":%.1f,\"decode_tokens\":%llu,\"prefill_tokens\":%llu,\"cached_tokens\":%llu,"
                  "\"steps\":%llu,\"aggregate_tok_s_wall\":%.2f,\"tok_per_gpu_s\":%.2f,\"snapshot_hits\":%llu,\"forks\":%llu,\"vram_peak_mib\":%.0f,"
                  "\"passes_per_step\":%.3f,\"relocations\":%llu,\"gpu_temp_max_c\":%u,\"gpu_throttled_fraction\":%.3f,\"decode_width_steps_ms\":{%s}}",
                  conds.c_str(), label.c_str(), wall, st1.busy_s - st0.busy_s, (unsigned long long) (st1.decode_tokens - st0.decode_tokens),
                  (unsigned long long) (st1.prefill_tokens - st0.prefill_tokens), (unsigned long long) (st1.cached_tokens - st0.cached_tokens),
                  (unsigned long long) (st1.steps - st0.steps), (st1.decode_tokens - st0.decode_tokens) / wall,
                  (st1.decode_tokens - st0.decode_tokens) / std::max(1e-9, st1.busy_s - st0.busy_s), (unsigned long long) (st1.snapshot_hits - st0.snapshot_hits),
                  (unsigned long long) (st1.forks - st0.forks), gpu.peak_process_used() / 1048576.0,
                  (double) (st1.runs - st0.runs) / (double) std::max<uint64_t>(1, st1.steps - st0.steps), (unsigned long long) (st1.relocations - st0.relocations), gpu.max_temperature(), gpu.throttled_fraction(), widths.c_str());
    jsonl << buf << std::endl;
    std::printf("%s\n", buf);
    return 0;
}
