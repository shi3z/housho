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

static std::string run_capture(const std::string & cmd) {
    std::string out;
    FILE * f = popen((cmd + " 2>&1").c_str(), "r");
    if (!f) return out;
    char buf[4096];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) out.append(buf, n);
    pclose(f);
    return out;
}

// Runs the hidden tests of stages 1..upto against a read-only view of the workspace. Returns passed/total per stage.
static std::vector<std::pair<int, int>> evaluate(const std::string & image, const std::string & workspace, const std::string & hidden, int upto,
                                                 std::string * log) {
    std::vector<std::pair<int, int>> out;
    for (int s = 1; s <= upto; ++s) {
        const std::string cmd = "docker run --rm --network none --cap-drop ALL --memory 2g --pids-limit 256 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/work "
                                "--tmpfs /tmp:exec -v " + workspace + ":/work:ro -v " + hidden + ":/hidden:ro -w /hidden " + image +
                                " timeout -s KILL 180 python3 -m unittest -v test_stage" + std::to_string(s);
        const std::string r = run_capture(cmd);
        int ok = 0, total = 0;
        std::istringstream is(r);
        std::string line;
        while (std::getline(is, line)) {
            const bool is_test = line.rfind("test_", 0) == 0 && line.find(" ... ") != std::string::npos;
            if (!is_test) continue;
            total++;
            if (line.size() >= 2 && line.compare(line.size() - 2, 2, "ok") == 0) ok++;
        }
        // count the tests in the file, so that a suite that cannot even be imported scores 0 of N and not 0 of 0
        int defined = 0;
        std::ifstream f(hidden + "/test_stage" + std::to_string(s) + ".py");
        while (std::getline(f, line)) defined += line.find("    def test_") == 0;
        out.push_back({ok, std::max(total, defined)});
        if (log) *log += "---- stage " + std::to_string(s) + " tests ----\n" + r + "\n";
    }
    return out;
}

struct Cond {
    char name;
    AgentConfig cfg;
};

int main(int argc, char ** argv) {
    std::string model, out_dir, conds = "A,B,C,D,E", image = "dust9b-runner:latest", swe_dir;
    int stages = 6, budget = 12000, ctx_per_seq = 65536, seqs = 12, turns = 60;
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

    std::vector<Cond> cs;
    for (char c : conds) {
        if (c == ',') continue;
        AgentConfig a;
        a.persistent = true;
        a.max_turns = turns;
        a.max_tokens = 6000;
        a.can_spawn = false;
        a.context_budget = budget;
        a.keep_recent = budget / 4;
        switch (c) {
            case 'A': a.context_budget = 0; a.memory_tools = false; break;
            case 'B': a.memory_tools = false; break;
            case 'C': break;
            case 'D': a.engramer = true; break;
            case 'E':
                a.can_spawn = true;
                a.role = "You lead a small team. When a stage has independent parts (for example the implementation and its tests, or separate modules), "
                         "start subagents for them with spawn_agent, keep working yourself, then collect them with join_agent and integrate. "
                         "Give each subagent complete, self-contained instructions including file names and the agreed conventions.";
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
            const std::string base = out_dir + "/" + std::string(1, cd.name);
            fs::remove_all(base);
            fs::create_directories(base + "/work");
            MemoryStore mem(base + "/memory");
            RuntimeConfig rc;
            rc.workspace = base + "/work";
            rc.sandbox_image = image;
            Runtime rt(sched, mem, rc);
            AgentId id = 0;
            AgentResult prev;
            for (int s = 1; s <= stages; ++s) {
                const auto ts = Clock::now();
                AgentResult r;
                if (s == 1) {
                    id = rt.spawn(0, stage_text[0], cd.cfg);
                    r = rt.join(id);
                } else {
                    r = rt.ask(id, stage_text[s - 1]);
                }
                const double stage_s = seconds_since(ts);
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
                char buf[2048];
                std::snprintf(buf, sizeof(buf),
                              "{\"condition\":\"%c\",\"stage\":%d,\"status\":\"%s\",\"passed\":%d,\"total\":%d,\"stage_passed\":%d,\"stage_total\":%d,\"per_stage\":[%s],"
                              "\"stage_s\":%.1f,\"t_end_s\":%.1f,\"turns\":%d,\"tool_calls\":%d,\"mem_calls\":%d,\"compactions\":%d,\"subagents\":%d,"
                              "\"generated_tokens\":%ld,\"prompt_tokens\":%ld,\"cached_tokens\":%ld,\"llm_s\":%.1f,\"tool_s\":%.1f,\"mem_s\":%.4f,"
                              "\"mem_segments\":%llu,\"mem_bytes\":%llu,\"mem_searches\":%llu,\"mem_reads\":%llu,\"hint_proposed\":%llu,\"hint_used\":%llu}",
                              cd.name, s, r.status.substr(0, 60).c_str(), ok, total, scores.back().first, scores.back().second, per.c_str(), stage_s, seconds_since(t0),
                              r.turns - prev.turns, r.tool_calls - prev.tool_calls, r.mem_calls - prev.mem_calls, r.compactions - prev.compactions,
                              r.subagents - prev.subagents, r.generated_tokens - prev.generated_tokens, r.prompt_tokens - prev.prompt_tokens,
                              r.cached_tokens - prev.cached_tokens, r.llm_s - prev.llm_s, r.tool_s - prev.tool_s, r.mem_s - prev.mem_s,
                              (unsigned long long) ms.segments, (unsigned long long) ms.bytes_on_disk, (unsigned long long) ms.searches, (unsigned long long) ms.reads,
                              (unsigned long long) rt.predictor().proposals, (unsigned long long) rt.predictor().proposals_used);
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
                  "{\"summary\":true,\"conditions\":\"%s\",\"wall_s\":%.1f,\"busy_s\":%.1f,\"decode_tokens\":%llu,\"prefill_tokens\":%llu,\"cached_tokens\":%llu,"
                  "\"steps\":%llu,\"aggregate_tok_s_wall\":%.2f,\"tok_per_gpu_s\":%.2f,\"snapshot_hits\":%llu,\"forks\":%llu,\"vram_peak_mib\":%.0f,"
                  "\"passes_per_step\":%.3f,\"relocations\":%llu,\"gpu_temp_max_c\":%u,\"gpu_throttled_fraction\":%.3f,\"decode_width_steps_ms\":{%s}}",
                  conds.c_str(), wall, st1.busy_s - st0.busy_s, (unsigned long long) (st1.decode_tokens - st0.decode_tokens),
                  (unsigned long long) (st1.prefill_tokens - st0.prefill_tokens), (unsigned long long) (st1.cached_tokens - st0.cached_tokens),
                  (unsigned long long) (st1.steps - st0.steps), (st1.decode_tokens - st0.decode_tokens) / wall,
                  (st1.decode_tokens - st0.decode_tokens) / std::max(1e-9, st1.busy_s - st0.busy_s), (unsigned long long) (st1.snapshot_hits - st0.snapshot_hits),
                  (unsigned long long) (st1.forks - st0.forks), gpu.peak_process_used() / 1048576.0,
                  (double) (st1.runs - st0.runs) / (double) std::max<uint64_t>(1, st1.steps - st0.steps), (unsigned long long) (st1.relocations - st0.relocations), gpu.max_temperature(), gpu.throttled_fraction(), widths.c_str());
    jsonl << buf << std::endl;
    std::printf("%s\n", buf);
    return 0;
}
