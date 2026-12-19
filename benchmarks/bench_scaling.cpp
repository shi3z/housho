// Multi-agent scaling benchmark: N logical contexts on one model instance, continuous batching.
//
// Every agent gets the same long shared prefix (system prompt and tool descriptions) followed by its own task, and
// generates up to --gen tokens. --share picks how the prefix reaches each agent:
//   none      every agent prefills the whole prompt itself
//   snapshot  the prefix is prefilled once; every agent's prompt hits the parked snapshot (prefix cache lookup)
//   fork      the prefix is prefilled once in a parent context; agents are forks of it
//
// Output: one JSON object per agent count on stdout (and appended to --out).
//
// Aggregate decode throughput counts generated tokens only: prompt tokens, cached or not, are never counted.
#include "housho/scheduler.h"
#include "housho/telemetry.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

using namespace housho;

static const char * TASKS[] = {
    "Implement an LRU cache class in C++17 with get and put in O(1), then write unit tests for it.",
    "Write a Python module that parses RFC 3339 timestamps without external libraries, with tests.",
    "Design the SQL schema for an issue tracker with projects, issues, comments and permissions, then explain each table.",
    "Write a Go HTTP middleware that enforces per-user rate limits with a token bucket, and explain the design.",
    "Implement a thread-safe bounded queue in Rust with blocking push and pop, and document the invariants.",
    "Write a TypeScript function that diffs two JSON documents and returns a JSON Patch, with examples.",
    "Explain step by step how to debug a memory leak in a long-running Node.js service, with example commands.",
    "Write a Bash script that rotates log files by size and age, and explain every option it uses.",
};

static std::string shared_prefix(int approx_tokens) {
    std::string s = "<|im_start|>system\nYou are a coding agent working in a shared repository. Follow the project conventions below.\n";
    const char * rules[] = {
        "Use four spaces for indentation and keep lines under 120 characters.",
        "Every public function needs a short comment that states its contract.",
        "Never commit generated files; add them to the ignore list instead.",
        "Write a failing test before fixing a bug, and keep the test in the same change.",
        "Database migrations are append-only: never edit a migration that has shipped.",
        "All timestamps are stored in UTC and formatted as RFC 3339 at the API boundary.",
        "Errors are returned, not thrown, in library code; binaries may abort on startup errors.",
        "Tool calls: read_file(path), write_file(path, text), run(cmd), search(pattern), mem_search(query).",
    };
    int i = 0;
    while ((int) s.size() < approx_tokens * 4) {                 // about four characters per token
        s += "Rule " + std::to_string(i + 1) + ": " + rules[i % 8] + "\n";
        i++;
    }
    return s + "<|im_end|>\n";
}

static std::vector<int> parse_list(const char * s) {
    std::vector<int> v;
    std::stringstream ss(s);
    std::string x;
    while (std::getline(ss, x, ',')) v.push_back(std::atoi(x.c_str()));
    return v;
}

int main(int argc, char ** argv) {
    std::string model, out_path, share = "none";
    std::vector<int> agents = {1, 2, 4, 8, 16, 32};
    int gen = 256, prefix_tokens = 1024, unified = 1, n_ctx = 0, prefill_chunk = 256, repeats = 1, same_task = 0, cool_c = 0;
    for (int i = 1; i < argc; ++i) {
        auto arg = [&](const char * name) { return !std::strcmp(argv[i], name) && i + 1 < argc; };
        if (arg("--model")) model = argv[++i];
        else if (arg("--agents")) agents = parse_list(argv[++i]);
        else if (arg("--gen")) gen = std::atoi(argv[++i]);
        else if (arg("--prefix")) prefix_tokens = std::atoi(argv[++i]);
        else if (arg("--unified")) unified = std::atoi(argv[++i]);
        else if (arg("--share")) share = argv[++i];
        else if (arg("--ctx")) n_ctx = std::atoi(argv[++i]);
        else if (arg("--chunk")) prefill_chunk = std::atoi(argv[++i]);
        else if (arg("--repeats")) repeats = std::atoi(argv[++i]);
        else if (arg("--cool")) cool_c = std::atoi(argv[++i]);
        else if (arg("--same-task")) same_task = std::atoi(argv[++i]);   // diagnostic: identical sequences
        else if (arg("--out")) out_path = argv[++i];
        else { std::fprintf(stderr, "unknown argument %s\n", argv[i]); return 2; }
    }
    if (model.empty()) {
        std::fprintf(stderr, "usage: %s --model m.gguf [--agents 1,2,4] [--gen 256] [--prefix 1024] [--unified 1] "
                             "[--share none|snapshot|fork] [--ctx N] [--chunk 256] [--repeats 1] [--out file.jsonl]\n", argv[0]);
        return 2;
    }
    int max_agents = 1;
    for (int a : agents) max_agents = std::max(max_agents, a);

    GpuMonitor gpu;
    const GpuMemory idle = gpu.read();

    EngineConfig ec;
    ec.model_path = model;
    ec.kv_unified = unified != 0;
    ec.n_seq_max = max_agents + 2;
    const int per_seq = prefix_tokens + 256 + gen + 64;
    ec.n_ctx = n_ctx > 0 ? n_ctx : per_seq * (max_agents + 2);
    const auto t_load = Clock::now();
    Engine eng(ec);
    const double load_s = seconds_since(t_load);
    const GpuMemory loaded = gpu.read();
    gpu.start(20);

    SchedConfig sc;
    sc.trace = true;
    sc.prefill_chunk = prefill_chunk;
    Scheduler sch(eng, sc);

    const std::vector<Token> prefix = eng.tokenize(shared_prefix(prefix_tokens));
    std::fprintf(stderr, "model loaded in %.1f s; prefix %zu tokens; n_ctx %d; unified %d; share %s\n",
                 load_s, prefix.size(), ec.n_ctx, unified, share.c_str());
    std::string mb = "{";
    for (const auto & kv : eng.memory_breakdown()) {
        if (kv.second) mb += (mb.size() > 1 ? "," : "") + ("\"" + kv.first + "\":" + std::to_string(kv.second));
    }
    mb += "}";

    {   // warm-up: first decode builds graphs and allocates compute buffers
        CtxId w = sch.create();
        GenParams p;
        p.max_tokens = 8;
        sch.generate(w, eng.tokenize("<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n"), p).get();
        sch.release(w);
    }

    for (int rep = 0; rep < repeats; ++rep)
    for (int n : agents) {
        if (cool_c > 0) {                                        // wait until the GPU is at or below --cool degrees
            while (gpu.read().temperature_c > (unsigned) cool_c) std::this_thread::sleep_for(std::chrono::seconds(2));
        }
        sch.drain_trace();
        gpu.reset_peak();
        const Stats s0 = sch.stats();

        // optional one-time prefix work, timed separately
        CtxId parent = -1;
        double t_prefix = 0;
        if (share != "none") {
            const auto t = Clock::now();
            parent = sch.create();
            GenParams p;
            p.max_tokens = 0;
            if (share == "snapshot") p.cache_prefix = (int) prefix.size();
            sch.generate(parent, prefix, p).get();
            t_prefix = seconds_since(t);
        }

        const auto t_spawn = Clock::now();
        std::vector<CtxId> ids(n);
        std::vector<std::shared_future<GenResult>> futs(n);
        for (int i = 0; i < n; ++i) {
            const std::string task = std::string("<|im_start|>user\nTask ") + std::to_string(same_task ? 1 : i + 1) + ": " + TASKS[same_task ? 0 : i % 8] +
                                     "<|im_end|>\n<|im_start|>assistant\n";
            std::vector<Token> t = eng.tokenize(task);
            GenParams p;
            p.max_tokens = gen;
            if (share == "fork") {
                ids[i] = sch.create(parent);
                futs[i] = sch.generate(ids[i], t, p);
            } else {
                ids[i] = sch.create();
                std::vector<Token> full = prefix;
                full.insert(full.end(), t.begin(), t.end());
                futs[i] = sch.generate(ids[i], full, p);
            }
        }
        const double spawn_s = seconds_since(t_spawn);
        std::vector<GenResult> rs;
        for (auto & f : futs) rs.push_back(f.get());
        const double wall = seconds_since(t_spawn);
        const Stats s1 = sch.stats();
        const GpuMemory after = gpu.read();
        const std::vector<StepRecord> tr = sch.drain_trace();

        // steady state: steps in which all n agents decode and nothing prefills
        double steady_t = 0, t_first = -1, t_last = 0, prefill_ms = 0, mixed_ms = 0;
        int steady_steps = 0, mixed_steps = 0;
        long steady_tok = 0, pre_tok = 0;
        std::vector<float> step_ms_full, post_ms_full;
        for (size_t i = 0; i < tr.size(); ++i) {
            const StepRecord & r = tr[i];
            if (r.n_prefill > 0) {
                pre_tok += r.n_prefill;
                prefill_ms += r.dur_ms;
                if (r.n_decode > 0) { mixed_steps++; mixed_ms += r.dur_ms; }
            }
            if (r.n_decode == n && r.n_prefill == 0) {
                if (t_first < 0) t_first = r.t - r.dur_ms / 1e3;
                t_last = r.t;
                steady_steps++;
                steady_tok += r.n_decode;
                step_ms_full.push_back(r.dur_ms);
                post_ms_full.push_back(r.post_ms);
            }
        }
        steady_t = t_first >= 0 ? t_last - t_first : 0;

        long out_tok = 0, cached = 0, prompt = 0;
        int errors = 0;
        std::vector<float> itl, ttft, per_agent;
        for (const GenResult & r : rs) {
            out_tok += (long) r.tokens.size();
            cached += r.n_prompt_cached;
            prompt += r.n_prompt;
            if (r.reason == StopReason::Error) errors++;
            itl.insert(itl.end(), r.itl_ms.begin(), r.itl_ms.end());
            ttft.push_back((float) r.ttft * 1e3f);
            double decode_time = 0;
            for (float x : r.itl_ms) decode_time += x;
            if (decode_time > 0) per_agent.push_back((float) (r.itl_ms.size() / (decode_time / 1e3)));
        }

        char buf[4096];
        std::snprintf(buf, sizeof(buf),
            "{\"agents\":%d,\"share\":\"%s\",\"unified\":%d,\"gen\":%d,\"prefix_tokens\":%zu,\"rep\":%d,\"errors\":%d,"
            "\"generated_tokens\":%ld,\"wall_s\":%.3f,\"e2e_tok_s\":%.2f,"
            "\"steady_tok_s\":%.2f,\"steady_s\":%.3f,\"steady_steps\":%d,\"step_ms_p50\":%.2f,\"step_ms_p95\":%.2f,"
            "\"per_agent_tok_s_p50\":%.2f,\"per_agent_tok_s_min\":%.2f,\"itl_ms_p50\":%.2f,\"itl_ms_p95\":%.2f,\"itl_ms_max\":%.2f,"
            "\"ttft_ms_p50\":%.1f,\"ttft_ms_max\":%.1f,"
            "\"prompt_tokens\":%ld,\"prefilled_tokens\":%llu,\"cached_tokens\":%llu,\"cache_hit_rate\":%.4f,"
            "\"prefill_tok_s\":%.1f,\"mixed_steps\":%d,\"mixed_step_ms_mean\":%.2f,\"prefix_once_s\":%.3f,\"spawn_s\":%.4f,"
            "\"cells_unique\":%lld,\"cells_logical\":%lld,"
            "\"vram_idle_mib\":%.0f,\"vram_loaded_mib\":%.0f,\"vram_peak_mib\":%.0f,\"vram_after_mib\":%.0f,\"gpu_util_mean\":%.1f,"
            "\"post_ms_p50\":%.2f,\"gpu_temp_max_c\":%u,\"gpu_sm_clock_min_mhz\":%u,\"gpu_throttled_fraction\":%.3f,\"mmq_id_j\":%d,"
            "\"tok_per_gpu_s\":%.2f,\"n_ctx\":%d,\"memory_breakdown\":%s}",
            n, share.c_str(), unified, gen, prefix.size(), rep, errors,
            out_tok, wall, out_tok / wall,
            steady_t > 0 ? steady_tok / steady_t : 0.0, steady_t, steady_steps, percentile(step_ms_full, 0.5), percentile(step_ms_full, 0.95),
            percentile(per_agent, 0.5), per_agent.empty() ? 0.0 : percentile(per_agent, 0.0), percentile(itl, 0.5), percentile(itl, 0.95), percentile(itl, 1.0),
            percentile(ttft, 0.5), percentile(ttft, 1.0),
            prompt, (unsigned long long) (s1.prefill_tokens - s0.prefill_tokens), (unsigned long long) (s1.cached_tokens - s0.cached_tokens),
            prompt > 0 ? (double) (s1.cached_tokens - s0.cached_tokens) / (double) (s1.cached_tokens - s0.cached_tokens + s1.prefill_tokens - s0.prefill_tokens) : 0.0,
            prefill_ms > 0 ? pre_tok / (prefill_ms / 1e3) : 0.0, mixed_steps, mixed_steps ? mixed_ms / mixed_steps : 0.0, t_prefix, spawn_s,
            (long long) s1.cells_unique, (long long) s1.cells_logical,
            idle.used / 1048576.0, loaded.process_used / 1048576.0, gpu.peak_process_used() / 1048576.0, after.process_used / 1048576.0, gpu.mean_util(),
            percentile(post_ms_full, 50), gpu.max_temperature(), gpu.min_sm_clock(), gpu.throttled_fraction(), std::getenv("HOUSHO_MMQ_ID_J") ? std::atoi(std::getenv("HOUSHO_MMQ_ID_J")) : 0,
            out_tok / (s1.busy_s - s0.busy_s), ec.n_ctx, mb.c_str());
        std::puts(buf);
        std::fflush(stdout);
        if (!out_path.empty()) {
            std::ofstream f(out_path, std::ios::app);
            f << buf << "\n";
        }
        for (CtxId c : ids) sch.release(c);
        if (parent >= 0) sch.release(parent);
    }
    return 0;
}
