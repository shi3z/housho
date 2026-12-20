// Mixed prompt evaluation and generation on the scheduler, shaped like the agent load measured on the shared
// server (docs/useful-throughput.md): N agents, each in a loop of
//   evaluate a tool output of ~tool tokens, generate ~gen tokens,
// and, when its context reaches the budget, a rebuild: the context is dropped and `rebuild` tokens are evaluated
// again (compaction). No tools run and nothing waits: this is the model-bound part of the load only.
// Token values come from a file; what is generated does not matter here, how long steps take does.
//
//   bench_sched_mix <model.gguf> <tokens file> [--agents 17] [--seconds 120] [--budget 12000] [--rebuild 8000]
//       [--tool 400] [--gen 300] [--target-step-ms 0] [--prefill-policy 0] [--prefill-chunk 256] [--csv steps.csv]
#include "housho/engine.h"
#include "housho/scheduler.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace housho;

int main(int argc, char ** argv) {
    if (argc < 3) return 2;
    int agents = 17, budget = 12000, rebuild = 8000, tool = 400, gen = 300;
    double seconds = 120;
    std::string csv;
    SchedConfig sc;
    sc.trace = true;
    sc.max_snapshots = 0;
    for (int i = 3; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        const char * v = argv[i + 1];
        if (a == "--agents") agents = atoi(v);
        else if (a == "--seconds") seconds = atof(v);
        else if (a == "--budget") budget = atoi(v);
        else if (a == "--rebuild") rebuild = atoi(v);
        else if (a == "--tool") tool = atoi(v);
        else if (a == "--gen") gen = atoi(v);
        else if (a == "--target-step-ms") sc.target_step_ms = (float) atof(v);
        else if (a == "--prefill-policy") sc.prefill_policy = atoi(v);
        else if (a == "--prefill-chunk") sc.prefill_chunk = atoi(v);
        else if (a == "--prefill-min") sc.prefill_min = atoi(v);
        else if (a == "--csv") csv = v;
        else { std::fprintf(stderr, "unknown argument %s\n", argv[i]); return 2; }
    }
    std::vector<Token> toks;
    {
        std::ifstream f(argv[2]);
        int t;
        while (f >> t) toks.push_back(t);
    }
    if (toks.empty()) return 2;
    EngineConfig ec;
    ec.kv_unified = false;
    ec.quiet = true;
    ec.model_path = argv[1];
    ec.n_seq_max = agents + 2;
    ec.n_ctx = (agents + 2) * (budget + 1024);
    Engine eng(ec);
    Scheduler sch(eng, sc);
    std::atomic<bool> stop{false};
    std::atomic<long> generated{0}, evaluated{0}, rebuilt{0}, rebuilds{0}, turns{0};
    auto take = [&](size_t & at, int n) {
        std::vector<Token> v((size_t) n);
        for (int i = 0; i < n; ++i) v[(size_t) i] = toks[(at + (size_t) i) % toks.size()];
        at += (size_t) n;
        return v;
    };
    std::vector<std::thread> th;
    for (int a = 0; a < agents; ++a) th.emplace_back([&, a] {
        std::mt19937 rng(1234 + a);
        auto around = [&](int mean) { return std::max(8, (int) (mean * std::uniform_real_distribution<double>(0.3, 1.7)(rng))); };
        size_t at = (size_t) a * 97;
        CtxId ctx = sch.create();
        // agents start at different fill levels, as sessions do that began at different times
        std::vector<Token> in = take(at, rebuild * (a + 1) / agents + 64);
        int len = 0;
        while (!stop.load()) {
            GenParams p;
            p.max_tokens = around(gen);
            p.ignore_eog = true;
            const int n_in = (int) in.size();
            const GenResult r = sch.generate(ctx, std::move(in), p).get();
            if (r.reason == StopReason::Error) { std::fprintf(stderr, "agent %d: %s\n", a, r.error.c_str()); break; }
            generated += (long) r.tokens.size();
            evaluated += n_in;
            turns++;
            len += n_in + (int) r.tokens.size();
            if (len + tool * 2 + gen * 2 > budget) {
                sch.release(ctx);
                ctx = sch.create();
                in = take(at, rebuild);
                rebuilt += rebuild;
                rebuilds++;
                len = 0;
            } else {
                in = take(at, around(tool));
            }
        }
        sch.release(ctx);
    });
    // measure after a warm-up, so that the first prompts are not the whole story
    const double warm = std::min(20.0, seconds / 4);
    std::this_thread::sleep_for(std::chrono::duration<double>(warm));
    sch.drain_trace();
    const Stats s0 = sch.stats();
    const long g0 = generated.load();
    const auto t0 = std::chrono::steady_clock::now();
    std::this_thread::sleep_for(std::chrono::duration<double>(seconds));
    const Stats s1 = sch.stats();
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::vector<StepRecord> tr = sch.drain_trace();
    stop = true;
    for (int a = 0; a < agents; ++a) th[(size_t) a].join();
    std::vector<float> dec;
    double rows = 0, dsum = 0, pre_only = 0, pre_only_rows = 0, runs = 0;
    for (const StepRecord & r : tr) {
        if (r.n_decode > 0) dec.push_back(r.dur_ms), dsum += r.n_decode;
        else pre_only += r.dur_ms, pre_only_rows += r.n_prefill;
        rows += r.n_decode + r.n_prefill;
        runs += r.n_runs;
    }
    std::sort(dec.begin(), dec.end());
    auto q = [&](double f) { return dec.empty() ? 0.0f : dec[(size_t) std::min<double>(dec.size() - 1, f * dec.size())]; };
    const double gen_s = (double) (s1.decode_tokens - s0.decode_tokens) / dt, pre_s = (double) (s1.prefill_tokens - s0.prefill_tokens) / dt;
    std::printf("RESULT agents %d target_step_ms %.0f prefill_policy %d prefill_chunk %d rebuild %d seconds %.0f generated_tok_s %.1f prefill_tok_s %.1f rows_s %.1f "
                "prefill_per_generated %.2f steps %zu decoders_per_decode_step %.1f decode_step_ms mean %.1f p50 %.1f p95 %.1f max %.1f prefill_only_steps_ms_per_row %.2f "
                "runs_per_step %.1f busy_share %.3f turns_done_per_agent %.1f generated_check %ld\n",
                agents, sc.target_step_ms, sc.prefill_policy, sc.prefill_chunk, rebuild, dt, gen_s, pre_s, gen_s + pre_s, pre_s / std::max(1e-9, gen_s), tr.size(),
                dec.empty() ? 0.0 : dsum / dec.size(), dec.empty() ? 0.0 : (s1.decode_step_s - s0.decode_step_s) * 1e3 / std::max<uint64_t>(1, s1.decode_steps - s0.decode_steps),
                q(0.5), q(0.95), dec.empty() ? 0.0f : dec.back(), pre_only_rows > 0 ? pre_only / pre_only_rows : 0.0, tr.empty() ? 0.0 : runs / tr.size(),
                (s1.busy_s - s0.busy_s) / dt, (double) turns.load() / agents, generated.load() - g0);
    if (!csv.empty()) {
        std::ofstream f(csv);
        f << "t_s,dur_ms,n_decode,n_prefill,n_runs\n";
        for (const StepRecord & r : tr) f << r.t << ',' << r.dur_ms << ',' << r.n_decode << ',' << r.n_prefill << ',' << r.n_runs << '\n';
    }
    return 0;
}
