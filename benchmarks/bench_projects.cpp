// Several independent software projects at once on one model instance and one scheduler.
//
// Every project is a directory with stages.md and hidden/test_stageN.py (benchmarks/swe, benchmarks/projects/*).
// Each running project gets its own Runtime: its own workspace, its own sandbox, its own persistent memory and its
// own budgets. Nothing but the model, the scheduler and the shared prefix snapshot is common to two projects.
// Every project is also given a private build id that it must write into its workspace; after the run the tool
// looks for every id in the files and the memory of every other project.
//
// What is measured is the work, not the decode loop: hidden tests passed and projects finished per hour, how full
// the decode batch was while real development went on, where the generated tokens went, and how long agents spent
// in each state.
//
//   bench_projects --model <gguf> --projects dirA,dirB,... --count 8 --out <dir> [--label p8] [--mode single|lead]
//                  [--policy cp|fifo] [--workers N] [--stages 1] [--budget 10000] [--seqs 24] [--ctx-per-seq 20480]
//                  [--stage-tokens N] [--stage-seconds S] [--stage-tools N]
#include "housho/agent.h"
#include "housho/engine.h"
#include "housho/telemetry.h"

#include "common.h"

#include <cstring>
#include <filesystem>
#include <map>
#include <mutex>
#include <thread>

using namespace housho;
namespace fs = std::filesystem;

static std::string slurp(const std::string & p) {
    std::ifstream f(p, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

struct Project {
    int index = 0;
    std::string dir, name, base, secret;
    std::vector<std::string> stage_text;
    int passed = 0, total = 0, stages_done = 0;
    bool build_id_ok = false;
    double wall_s = 0;
    AgentResult res;
    RuntimeMetrics met;
    std::string status;
    int leaks = 0;
};

int main(int argc, char ** argv) {
    std::string model, out_dir, dirs, image = "dust9b-runner:latest", label, mode = "single", policy = "cp";
    int count = 1, stages = 1, budget = 10000, ctx_per_seq = 20480, seqs = 24, turns = 60, workers = 0, max_tokens = 6000, max_active = 0;
    long stage_tokens = 0, stage_tools = 0;
    double stage_seconds = 0;
    float target_itl = 0;
    for (int i = 1; i < argc; ++i) {
        auto is = [&](const char * n) { return !strcmp(argv[i], n) && i + 1 < argc; };
        if (is("--model")) model = argv[++i];
        else if (is("--out")) out_dir = argv[++i];
        else if (is("--projects")) dirs = argv[++i];
        else if (is("--count")) count = atoi(argv[++i]);
        else if (is("--label")) label = argv[++i];
        else if (is("--mode")) mode = argv[++i];
        else if (is("--policy")) policy = argv[++i];
        else if (is("--workers")) workers = atoi(argv[++i]);
        else if (is("--stages")) stages = atoi(argv[++i]);
        else if (is("--budget")) budget = atoi(argv[++i]);
        else if (is("--ctx-per-seq")) ctx_per_seq = atoi(argv[++i]);
        else if (is("--seqs")) seqs = atoi(argv[++i]);
        else if (is("--image")) image = argv[++i];
        else if (is("--turns")) turns = atoi(argv[++i]);
        else if (is("--max-tokens")) max_tokens = atoi(argv[++i]);
        else if (is("--stage-tokens")) stage_tokens = atol(argv[++i]);
        else if (is("--stage-seconds")) stage_seconds = atof(argv[++i]);
        else if (is("--stage-tools")) stage_tools = atol(argv[++i]);
        else if (is("--max-active")) max_active = atoi(argv[++i]);
        else if (is("--target-itl")) target_itl = (float) atof(argv[++i]);
    }
    if (model.empty() || out_dir.empty() || dirs.empty()) {
        std::fprintf(stderr, "usage: %s --model <gguf> --projects dirA,dirB --count N --out <dir> [--label L] [--mode single|lead]\n", argv[0]);
        return 2;
    }
    if (label.empty()) label = "p" + std::to_string(count);
    std::vector<std::string> kinds;
    {
        std::stringstream ss(dirs);
        std::string d;
        while (std::getline(ss, d, ',')) if (!d.empty()) kinds.push_back(fs::canonical(d).string());
    }
    fs::create_directories(out_dir);
    out_dir = fs::canonical(out_dir).string();
    const std::string run_dir = out_dir + "/" + label;
    fs::remove_all(run_dir);
    fs::create_directories(run_dir);

    std::vector<Project> ps(count);
    for (int i = 0; i < count; ++i) {
        Project & p = ps[i];
        p.index = i;
        p.dir = kinds[i % kinds.size()];
        p.name = fs::path(p.dir).filename().string();
        p.base = run_dir + "/" + std::to_string(i) + "_" + p.name;
        p.stage_text = read_stages(p.dir);
        char b[64];
        std::snprintf(b, sizeof(b), "HX-%04d-%08X", i, (unsigned) (0x9E3779B9u * (unsigned) (i + 1) ^ (unsigned) std::hash<std::string>()(label)));
        p.secret = b;
    }

    EngineConfig ec;
    ec.model_path = model;
    ec.kv_unified = false;
    ec.n_seq_max = seqs;
    ec.n_ctx = seqs * ctx_per_seq;
    ec.quiet = true;
    Engine eng(ec);
    SchedConfig sc;
    sc.trace = true;
    sc.max_active = max_active;
    sc.target_itl_ms = target_itl;
    Scheduler sched(eng, sc);
    GpuMonitor gpu;
    gpu.start(200);
    gpu.start_log(out_dir + "/telemetry_" + label + ".csv", 200, [&sched] { return sched.generated(); });
    const unsigned temp_start = gpu.read().temperature_c;

    const auto t0 = Clock::now();
    const Stats st0 = sched.stats();
    std::vector<std::thread> threads;
    std::mutex out_mu;
    for (Project & p : ps) {
        threads.emplace_back([&, pp = &p] {
            Project & p = *pp;
            fs::create_directories(p.base + "/work");
            MemoryStore mem(p.base + "/memory");
            RuntimeConfig rc;
            rc.workspace = p.base + "/work";
            rc.sandbox_image = image;
            rc.policy = policy == "fifo" ? Policy::Fifo : Policy::CriticalPath;
            rc.project = p.index;
            Runtime rt(sched, mem, rc);
            AgentConfig a;
            a.persistent = true;
            a.max_turns = turns;
            a.max_tokens = max_tokens;
            a.context_budget = budget;
            a.keep_recent = budget / 4;
            a.can_spawn = mode == "lead";
            a.max_workers = workers;
            const int n_stages = std::min<int>(stages, (int) p.stage_text.size());
            AgentId id = 0;
            const auto ts = Clock::now();
            for (int s = 1; s <= n_stages; ++s) {
                rt.set_budget(stage_tokens, stage_seconds, stage_tools);
                std::string text = p.stage_text[s - 1];
                if (s == 1) text += "\nPrivate to this project (never mention it anywhere else): also create the file BUILD_ID in the workspace root containing the single line: build-id: " + p.secret + "\n";
                if (s == 1) {
                    id = rt.spawn(0, text, a);
                    p.res = rt.join(id);
                } else {
                    p.res = rt.ask(id, text);
                }
                if (p.res.status.rfind("error", 0) == 0 || p.res.status == "cancelled") break;
            }
            p.wall_s = seconds_since(ts);
            p.status = p.res.status;
            p.met = rt.metrics();
            std::string log;
            const auto scores = evaluate(image, rc.workspace, p.dir + "/hidden", n_stages, &log);
            std::ofstream(p.base + "/eval.log") << log;
            std::ofstream(p.base + "/report.txt") << p.res.status << "\n" << p.res.text << "\n";
            for (const auto & sc2 : scores) {
                p.passed += sc2.first;
                p.total += sc2.second;
                p.stages_done += sc2.second > 0 && sc2.first == sc2.second;
            }
            p.build_id_ok = slurp(rc.workspace + "/BUILD_ID").find(p.secret) != std::string::npos;
            {
                std::ofstream ev(p.base + "/states.csv");
                ev << "t_s,agent,state\n";
                for (const StateEvent & e : rt.events()) ev << e.t << "," << e.agent << "," << to_string(e.state) << "\n";
            }
            rt.close(id);
            std::lock_guard<std::mutex> lk(out_mu);
            std::fprintf(stderr, "project %d (%s): %s, %d/%d hidden tests, %.0f s\n", p.index, p.name.c_str(), p.status.c_str(), p.passed, p.total, p.wall_s);
        });
    }
    for (auto & t : threads) t.join();
    const double wall = seconds_since(t0);
    const Stats st1 = sched.stats();

    // isolation: no project's private id may appear in another project's files or memory
    int leaks = 0;
    for (Project & p : ps) {
        for (const Project & q : ps) {
            if (q.index == p.index) continue;
            std::error_code ec2;
            for (auto it = fs::recursive_directory_iterator(q.base, fs::directory_options::skip_permission_denied, ec2); !ec2 && it != fs::recursive_directory_iterator(); it.increment(ec2)) {
                if (!it->is_regular_file(ec2) || it->file_size(ec2) > (64u << 20)) continue;
                if (slurp(it->path().string()).find(p.secret) != std::string::npos) p.leaks++;
            }
        }
        leaks += p.leaks;
    }

    std::ofstream jsonl(out_dir + "/projects_results.jsonl", std::ios::app);
    int passed = 0, total = 0, done = 0, stages_done = 0, ids_ok = 0;
    double tok[7] = {}, state_s[8] = {};
    long gen = 0, comm = 0, failed_tok = 0;
    int syscalls = 0, syscall_errors = 0, tasks = 0, tasks_done = 0, repeat = 0;
    for (const Project & p : ps) {
        passed += p.passed;
        total += p.total;
        done += p.total > 0 && p.passed == p.total;
        stages_done += p.stages_done;
        ids_ok += p.build_id_ok;
        const RuntimeMetrics & m = p.met;
        const double t[7] = {m.tok_code, m.tok_plan, m.tok_tool, m.tok_coord, m.tok_mem, m.tok_discard, m.tok_rewrite};
        for (int k = 0; k < 7; ++k) tok[k] += t[k];
        for (int k = 0; k < 8; ++k) state_s[k] += m.state_s[k] + p.res.state_s[k];
        gen += m.lead_generated + m.worker_generated;
        comm += m.comm_tokens;
        failed_tok += m.failed_task_tokens;
        syscalls += m.syscalls;
        syscall_errors += m.syscall_errors;
        tasks += m.tasks;
        tasks_done += m.tasks_done;
        repeat += m.repeat_calls;
        char buf[2048];
        std::snprintf(buf, sizeof(buf),
                      "{\"label\":\"%s\",\"project\":%d,\"kind\":\"%s\",\"status\":\"%s\",\"passed\":%d,\"total\":%d,\"wall_s\":%.1f,\"turns\":%d,\"compactions\":%d,"
                      "\"generated\":%ld,\"tok_code\":%.0f,\"tok_plan\":%.0f,\"tok_tool\":%.0f,\"tok_coord\":%.0f,\"tok_mem\":%.0f,\"tok_discard\":%.0f,\"tok_rewrite\":%.0f,"
                      "\"tasks\":%d,\"tasks_done\":%d,\"workers_peak\":%d,\"build_id_ok\":%s,\"leaks\":%d}",
                      label.c_str(), p.index, p.name.c_str(), p.status.substr(0, 60).c_str(), p.passed, p.total, p.wall_s, p.res.turns, p.res.compactions,
                      m.lead_generated + m.worker_generated, m.tok_code, m.tok_plan, m.tok_tool, m.tok_coord, m.tok_mem, m.tok_discard, m.tok_rewrite, m.tasks, m.tasks_done,
                      m.workers_peak, p.build_id_ok ? "true" : "false", p.leaks);
        jsonl << buf << std::endl;
        std::printf("%s\n", buf);
    }
    const std::vector<StepRecord> tr = sched.drain_trace();
    std::map<int, double> by_width;                                 // decoding agents in a step -> seconds
    for (const StepRecord & r : tr) by_width[r.n_decode] += (r.dur_ms + r.post_ms) / 1e3;
    std::string widths;
    for (auto & kv : by_width) {
        char b[64];
        std::snprintf(b, sizeof(b), "%s\"%d\":%.1f", widths.empty() ? "" : ",", kv.first, kv.second);
        widths += b;
    }
    const double busy = st1.busy_s - st0.busy_s, batch_time = st1.batch_time_s - st0.batch_time_s;
    const uint64_t dec = st1.decode_tokens - st0.decode_tokens;
    char buf[8192];
    std::snprintf(buf, sizeof(buf),
                  "{\"summary\":true,\"label\":\"%s\",\"projects\":%d,\"mode\":\"%s\",\"policy\":\"%s\",\"wall_s\":%.1f,\"passed\":%d,\"total\":%d,\"projects_done\":%d,\"stages_done\":%d,"
                  "\"tests_per_hour\":%.1f,\"stages_per_hour\":%.2f,\"projects_per_hour\":%.2f,"
                  "\"generated\":%ld,\"aggregate_tok_s\":%.2f,\"tok_per_gpu_busy_s\":%.2f,\"code_tok_s\":%.2f,\"plan_tok_s\":%.2f,"
                  "\"tok_code\":%.0f,\"tok_plan\":%.0f,\"tok_tool\":%.0f,\"tok_coord\":%.0f,\"tok_mem\":%.0f,\"tok_discard\":%.0f,\"tok_rewrite\":%.0f,\"failed_task_tokens\":%ld,"
                  "\"handover_prompt_tokens\":%ld,\"repeat_calls\":%d,\"syscalls\":%d,\"syscall_errors\":%d,\"tasks\":%d,\"tasks_done\":%d,"
                  "\"gpu_busy_s\":%.1f,\"gpu_idle_s\":%.1f,\"avg_batch_while_busy\":%.2f,\"avg_batch_over_wall\":%.2f,"
                  "\"agent_s_ready\":%.1f,\"agent_s_running\":%.1f,\"agent_s_wait_io\":%.1f,\"agent_s_wait_child\":%.1f,\"agent_s_wait_memory\":%.2f,\"agent_s_suspended\":%.1f,"
                  "\"prefill_tokens\":%llu,\"cached_tokens\":%llu,\"snapshot_hits\":%llu,\"forks\":%llu,\"relocations\":%llu,"
                  "\"build_ids_ok\":%d,\"leaks\":%d,\"vram_peak_mib\":%.0f,\"gpu_temp_start_c\":%u,\"gpu_temp_max_c\":%u,\"gpu_throttled_fraction\":%.3f,"
                  "\"seqs\":%d,\"ctx_per_seq\":%d,\"width_seconds\":{%s}}",
                  label.c_str(), count, mode.c_str(), policy.c_str(), wall, passed, total, done, stages_done, passed / wall * 3600, stages_done / wall * 3600, done / wall * 3600,
                  gen, dec / wall, dec / std::max(1e-9, busy), tok[0] / wall, tok[1] / wall, tok[0], tok[1], tok[2], tok[3], tok[4], tok[5], tok[6], failed_tok, comm, repeat,
                  syscalls, syscall_errors, tasks, tasks_done, busy, wall - busy, batch_time / std::max(1e-9, busy), batch_time / wall,
                  state_s[0], state_s[1], state_s[2], state_s[3], state_s[4], state_s[5],
                  (unsigned long long) (st1.prefill_tokens - st0.prefill_tokens), (unsigned long long) (st1.cached_tokens - st0.cached_tokens),
                  (unsigned long long) (st1.snapshot_hits - st0.snapshot_hits), (unsigned long long) (st1.forks - st0.forks), (unsigned long long) (st1.relocations - st0.relocations),
                  ids_ok, leaks, gpu.peak_process_used() / 1048576.0, temp_start, gpu.max_temperature(), gpu.throttled_fraction(), seqs, ctx_per_seq, widths.c_str());
    jsonl << buf << std::endl;
    std::printf("%s\n", buf);
    return leaks ? 1 : 0;
}
