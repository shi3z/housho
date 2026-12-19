// Task-order policy on a fixed task graph: critical path first against first-in first-out.
//
// The graph is given (benchmarks/projects/<name>/plan.json), so nothing here depends on what a lead model would
// have planned: the same tasks, the same instructions and the same number of worker places run under each policy,
// and only the order in which ready tasks start, and the priority the scheduler gives their agents, differ.
// --order reversed posts the tasks in reverse file order, which changes what first-in first-out does and must not
// change what critical-path ordering does.
//
//   bench_dag --model <gguf> --project benchmarks/projects/ledger --out <dir> --policy cp|fifo [--workers 2]
//             [--order natural|reversed] [--label L]
#include "housho/agent.h"
#include "housho/engine.h"
#include "housho/telemetry.h"

#include "common.h"

#include <nlohmann/json.hpp>

#include <cstring>
#include <filesystem>
#include <thread>

using namespace housho;
namespace fs = std::filesystem;

int main(int argc, char ** argv) {
    std::string model, out_dir, project, image = "dust9b-runner:latest", label, policy = "cp", order = "natural";
    int workers = 2, budget = 10000, ctx_per_seq = 20480, seqs = 12;
    for (int i = 1; i < argc; ++i) {
        auto is = [&](const char * n) { return !strcmp(argv[i], n) && i + 1 < argc; };
        if (is("--model")) model = argv[++i];
        else if (is("--out")) out_dir = argv[++i];
        else if (is("--project")) project = argv[++i];
        else if (is("--label")) label = argv[++i];
        else if (is("--policy")) policy = argv[++i];
        else if (is("--order")) order = argv[++i];
        else if (is("--workers")) workers = atoi(argv[++i]);
        else if (is("--seqs")) seqs = atoi(argv[++i]);
        else if (is("--ctx-per-seq")) ctx_per_seq = atoi(argv[++i]);
        else if (is("--image")) image = argv[++i];
    }
    if (model.empty() || out_dir.empty() || project.empty()) {
        std::fprintf(stderr, "usage: %s --model <gguf> --project <dir> --out <dir> --policy cp|fifo [--workers 2] [--order natural|reversed]\n", argv[0]);
        return 2;
    }
    project = fs::canonical(project).string();
    if (label.empty()) label = policy + "_" + order + "_w" + std::to_string(workers);
    fs::create_directories(out_dir);
    out_dir = fs::canonical(out_dir).string();
    const std::string base = out_dir + "/" + label;
    fs::remove_all(base);
    fs::create_directories(base + "/work");

    const std::string spec = read_stages(project).at(0);
    nlohmann::json plan;
    {
        std::ifstream f(project + "/plan.json");
        f >> plan;
    }
    // Reversing the file order would put tasks before the ones they wait for, which the board refuses. So the
    // reversed order keeps every task after its dependencies but otherwise prefers the tasks from the end of the file.
    if (order == "reversed") {
        nlohmann::json out = nlohmann::json::array();
        std::vector<bool> used(plan.size(), false);
        std::vector<std::string> have;
        while (out.size() < plan.size()) {
            for (size_t k = plan.size(); k-- > 0;) {
                if (used[k]) continue;
                bool ok = true;
                for (const auto & d : plan[k]["depends_on"]) ok &= std::find(have.begin(), have.end(), d.get<std::string>()) != have.end();
                if (!ok) continue;
                used[k] = true;
                have.push_back(plan[k]["id"].get<std::string>());
                out.push_back(plan[k]);
                break;
            }
        }
        plan = out;
    }
    for (auto & t : plan) {
        std::string ins = t["instructions"].get<std::string>();
        const size_t at = ins.find("{SPEC}");
        if (at != std::string::npos) ins.replace(at, 6, spec);
        t["instructions"] = ins;
    }

    EngineConfig ec;
    ec.model_path = model;
    ec.kv_unified = false;
    ec.n_seq_max = seqs;
    ec.n_ctx = seqs * ctx_per_seq;
    ec.quiet = true;
    Engine eng(ec);
    SchedConfig sc;
    Scheduler sched(eng, sc);
    GpuMonitor gpu;
    gpu.start(200);
    MemoryStore mem(base + "/memory");
    RuntimeConfig rc;
    rc.workspace = base + "/work";
    rc.sandbox_image = image;
    rc.policy = policy == "fifo" ? Policy::Fifo : Policy::CriticalPath;
    Runtime rt(sched, mem, rc);

    AgentConfig a;
    a.persistent = true;
    a.can_spawn = true;
    a.max_workers = workers;
    a.context_budget = budget;
    a.keep_recent = budget / 4;
    a.max_tokens = 6000;
    a.max_turns = 60;
    // the owner of the board: answers once and then sleeps (SUSPENDED); it generates nothing while the graph runs
    const AgentId lead = rt.spawn(0, "Reply with the single word: ready", a);
    rt.join(lead);
    rt.reset_metrics();
    const unsigned temp_start = gpu.read().temperature_c;
    const Stats st0 = sched.stats();
    const auto t0 = Clock::now();
    const double t_board0 = rt.now();
    const std::string started = rt.plan(lead, plan.dump());
    std::fprintf(stderr, "%s\n", started.c_str());
    for (;;) {
        bool act = false;
        for (const Task & t : rt.tasks()) act |= t.state == TaskState::Pending || t.state == TaskState::Running;
        if (!act) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    const double wall = seconds_since(t0);
    const Stats st1 = sched.stats();
    const RuntimeMetrics m = rt.metrics();
    std::string log;
    const auto scores = evaluate(image, rc.workspace, project + "/hidden", 1, &log);
    std::ofstream(base + "/eval.log") << log;
    std::string tl;
    int done = 0;
    for (const Task & t : rt.tasks()) {
        char b[256];
        std::snprintf(b, sizeof(b), "%s{\"id\":\"%s\",\"state\":\"%s\",\"start_s\":%.1f,\"end_s\":%.1f,\"tokens\":%ld,\"est\":%ld,\"cp\":%ld}", tl.empty() ? "" : ",", t.key.c_str(),
                      to_string(t.state), t.t_start - t_board0, t.t_end - t_board0, t.result.generated_tokens, t.est_tokens, t.cp_tokens);
        tl += b;
        done += t.state == TaskState::Done;
    }
    const double busy = st1.busy_s - st0.busy_s;
    char buf[8192];
    std::snprintf(buf, sizeof(buf),
                  "{\"label\":\"%s\",\"policy\":\"%s\",\"order\":\"%s\",\"workers\":%d,\"wall_s\":%.1f,\"tasks\":%d,\"tasks_done\":%d,\"passed\":%d,\"total\":%d,"
                  "\"generated\":%ld,\"aggregate_tok_s\":%.2f,\"gpu_busy_s\":%.1f,\"avg_batch_while_busy\":%.2f,\"lead_generated\":%ld,"
                  "\"gpu_temp_start_c\":%u,\"gpu_temp_max_c\":%u,\"gpu_throttled_fraction\":%.3f,\"timeline\":[%s]}",
                  label.c_str(), policy.c_str(), order.c_str(), workers, wall, m.tasks, done, scores[0].first, scores[0].second, m.worker_generated,
                  (st1.decode_tokens - st0.decode_tokens) / wall, busy, (st1.batch_time_s - st0.batch_time_s) / std::max(1e-9, busy), m.lead_generated, temp_start,
                  gpu.max_temperature(), gpu.throttled_fraction(), tl.c_str());
    std::ofstream(out_dir + "/dag_results.jsonl", std::ios::app) << buf << std::endl;
    std::printf("%s\n", buf);
    rt.close(lead);
    return 0;
}
