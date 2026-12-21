// Many agents with long contexts on one GPU: what the memory tiers and the scheduler do to useful generation.
// One run is one cell of the matrix (contexts x context length x mode); scripts/vcm_matrix.sh runs the cells.
//
//   bench_vcm_matrix <model.gguf> <tokens file> --agents N --ctx L [--fill F] [--mode steady|rebuild] [--seconds S]
//       [--tool 400] [--gen 300] [--tool-wait 0] [--chunk 1024] [--policy 0] [--rotate 0] [--csv steps.csv] [--label x]
//
// Phase A, initial prompts (reported by itself, never mixed into the steady numbers): ONE context of F tokens is
// evaluated and timed; every agent then gets a fork of it whose positional pages are made private by a GPU copy
// (Engine::privatize), so that N independent contexts of F tokens exist without N evaluations. The copies are only
// enqueued when setup returns (copy_setup_s is not their duration); they and the evictions they cause run in the
// 20 s of warm-up that precede the measured window. The initial prompt
// cost of N agents is N times the measured one; that product is printed as derived, not as measured.
// Phase B, steady state, S seconds: every agent loops "evaluate ~tool new tokens, generate ~gen tokens".
//   steady:  nothing else. A context that reaches L stops (counted); F leaves room so that this is rare.
//            Every prompt token is new information: what the tiers and the scheduler cost shows undiluted.
//   rebuild: at L the context is dropped and F tokens are evaluated again (a compaction at the context limit).
// Every prompt row of the window is in exactly one class (the scheduler counts them per class account):
// tool output, rebuild after compaction; there is no other source of prompt rows in this load.
#include "housho/engine.h"
#include "housho/scheduler.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace housho;
using SteadyClock = std::chrono::steady_clock;

static double json_num(const std::string & j, const std::string & key) {
    const size_t at = j.find("\"" + key + "\":");
    return at == std::string::npos ? 0.0 : atof(j.c_str() + at + key.size() + 3);
}

int main(int argc, char ** argv) {
    if (argc < 3) return 2;
    int agents = 8, ctx_len = 32768, fill = -1, tool = 400, gen = 300;
    double seconds = 300, tool_wait = 0;
    std::string mode = "steady", csv, label;
    SchedConfig sc;
    sc.trace = true;
    sc.max_snapshots = 0;
    sc.prefill_chunk = 1024;
    for (int i = 3; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        const char * v = argv[i + 1];
        if (a == "--agents") agents = atoi(v);
        else if (a == "--ctx") ctx_len = atoi(v);
        else if (a == "--fill") fill = atoi(v);
        else if (a == "--mode") mode = v;
        else if (a == "--seconds") seconds = atof(v);
        else if (a == "--tool") tool = atoi(v);
        else if (a == "--gen") gen = atoi(v);
        else if (a == "--tool-wait") tool_wait = atof(v);
        else if (a == "--chunk") sc.prefill_chunk = atoi(v);
        else if (a == "--policy") sc.prefill_policy = atoi(v);
        else if (a == "--rotate") sc.rotate_quantum_s = (float) atof(v);
        else if (a == "--rotate-tokens") sc.rotate_quantum_tokens = atoi(v);
        else if (a == "--csv") csv = v;
        else if (a == "--label") label = v;
        else { std::fprintf(stderr, "unknown argument %s\n", argv[i]); return 2; }
    }
    if (fill < 0) fill = ctx_len - std::min(ctx_len / 2, 8000);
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
    ec.n_seq_max = agents + 3;
    ec.n_ctx = (agents + 3) * (ctx_len + 1024);
    Engine eng(ec);
    Scheduler sch(eng, sc);
    auto take = [&](size_t & at, int n) {
        std::vector<Token> v((size_t) n);
        for (int i = 0; i < n; ++i) v[(size_t) i] = toks[(at + (size_t) i) % toks.size()];
        at += (size_t) n;
        return v;
    };
    auto gpu_sample = [](double * temp, double * clock, double * power, double * vram, int * throttled) {
        if (FILE * f = popen("nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw,memory.used,clocks_throttle_reasons.active --format=csv,noheader,nounits", "r")) {
            char thr[64] = "";
            if (fscanf(f, "%lf, %lf, %lf, %lf, %63s", temp, clock, power, vram, thr) >= 4) *throttled = strtoull(thr, nullptr, 16) != 0;
            pclose(f);
        }
    };
    auto host_avail_gib = [] {
        std::ifstream f("/proc/meminfo");
        std::string k;
        long v;
        std::string unit;
        while (f >> k >> v >> unit) if (k == "MemAvailable:") return v / 1048576.0;
        return 0.0;
    };

    // ---- phase A: one initial prompt, evaluated and timed; N private copies of it ----
    size_t at0 = 0;
    GenParams p0;
    p0.max_tokens = 0;                                           // prompt only
    const auto ta = SteadyClock::now();
    const CtxId base = sch.create();
    const GenResult rb = sch.generate(base, take(at0, fill), p0).get();
    if (rb.reason == StopReason::Error) { std::fprintf(stderr, "initial prompt: %s\n", rb.error.c_str()); return 1; }
    const double init_s = std::chrono::duration<double>(SteadyClock::now() - ta).count();
    double t_init = 0, c_init = 0, pw = 0, vr = 0;
    int thr_init = 0;
    gpu_sample(&t_init, &c_init, &pw, &vr, &thr_init);
    const auto tc = SteadyClock::now();
    std::vector<CtxId> ctxs((size_t) agents);
    for (int a = 0; a < agents; ++a) ctxs[(size_t) a] = sch.create(base);
    try {
        for (int a = 0; a < agents; ++a) {
            const CtxInfo inf = sch.info(ctxs[(size_t) a]);      // waits until the fork is applied; the scheduler is idle afterwards
            eng.privatize(inf.seq);
        }
    } catch (const std::exception & e) {
        std::printf("VCM {\"label\":\"%s\",\"agents\":%d,\"ctx\":%d,\"fill\":%d,\"mode\":\"%s\",\"error\":\"setup: %s\"}\n", label.c_str(), agents, ctx_len, fill, mode.c_str(), e.what());
        return 1;
    }
    sch.release(base);
    const double copy_s = std::chrono::duration<double>(SteadyClock::now() - tc).count();

    // ---- phase B ----
    auto acct_tool = std::make_shared<Account>(), acct_rebuild = std::make_shared<Account>();
    std::atomic<bool> stop{false};
    std::atomic<long> turns{0}, exhausted{0}, errors{0};
    std::vector<std::atomic<long>> per_agent((size_t) agents);
    for (auto & x : per_agent) x = 0;
    std::mutex mu;
    double max_queue_s = 0, max_itl_ms = 0, max_turn_s = 0;
    std::string first_error;
    std::vector<std::thread> th;
    for (int a = 0; a < agents; ++a) th.emplace_back([&, a] {
        std::mt19937 rng(1234 + a);
        auto around = [&](int mean) { return std::max(8, (int) (mean * std::uniform_real_distribution<double>(0.3, 1.7)(rng))); };
        size_t at = (size_t) a * 97 + 1000;
        CtxId ctx = ctxs[(size_t) a];
        int len = fill;
        bool rebuilding = false;
        std::vector<Token> in = take(at, around(tool));
        while (!stop.load()) {
            GenParams p;
            p.max_tokens = around(gen);
            p.ignore_eog = true;
            p.on_token = [&per_agent, a](Token) { per_agent[(size_t) a]++; return true; };   // counted as generated, not at the end of the turn
            sch.set_account(ctx, rebuilding ? acct_rebuild : acct_tool);
            const int n_in = (int) in.size();
            const GenResult r = sch.generate(ctx, std::move(in), p).get();
            if (r.reason == StopReason::Error) {
                errors++;
                std::lock_guard<std::mutex> lk(mu);
                if (first_error.empty()) first_error = r.error;
                break;
            }
            turns++;
            {
                std::lock_guard<std::mutex> lk(mu);
                max_queue_s = std::max(max_queue_s, r.t_queue);
                max_turn_s = std::max(max_turn_s, r.t_total);
                for (float x : r.itl_ms) max_itl_ms = std::max(max_itl_ms, (double) x);
            }
            if (tool_wait > 0) std::this_thread::sleep_for(std::chrono::duration<double>(tool_wait * std::uniform_real_distribution<double>(0.3, 1.7)(rng)));
            len += n_in + (int) r.tokens.size();
            rebuilding = false;
            if (len + tool * 2 + gen * 2 > ctx_len) {
                if (mode != "rebuild") { exhausted++; break; }
                sch.release(ctx);
                ctx = sch.create();
                in = take(at, fill);
                rebuilding = true;
                len = 0;
            } else {
                in = take(at, around(tool));
            }
        }
        sch.release(ctx);
    });
    std::this_thread::sleep_for(std::chrono::seconds(20));       // warm-up: setup copies done, every agent in its first turn
    sch.drain_trace();
    const Stats s0 = sch.stats();
    const std::string m0 = eng.memory_report(), x0 = eng.transfer_report();
    std::vector<long> pa0;
    for (auto & x : per_agent) pa0.push_back(x.load());
    const long turns0 = turns.load();
    const uint64_t tool0 = acct_tool->prefill_tokens.load(), reb0 = acct_rebuild->prefill_tokens.load();
    const uint64_t gtool0 = acct_tool->decode_tokens.load(), greb0 = acct_rebuild->decode_tokens.load();
    const auto t0 = SteadyClock::now();
    double temp = 0, clock_mhz = 0, power = 0, vram = 0, temp_max = 0, host_min = 1e9;
    int n_gpu = 0, throttled = 0;
    while (std::chrono::duration<double>(SteadyClock::now() - t0).count() < seconds && errors.load() + exhausted.load() < agents) {
        std::this_thread::sleep_for(std::chrono::seconds(5));
        double a1 = 0, a2 = 0, a3 = 0, a4 = 0;
        int th1 = 0;
        gpu_sample(&a1, &a2, &a3, &a4, &th1);
        temp += a1, clock_mhz += a2, power += a3, vram = std::max(vram, a4), temp_max = std::max(temp_max, a1), n_gpu++, throttled += th1;
        host_min = std::min(host_min, host_avail_gib());
    }
    const Stats s1 = sch.stats();
    const double dt = std::chrono::duration<double>(SteadyClock::now() - t0).count();
    const std::string m1 = eng.memory_report(), x1 = eng.transfer_report();
    std::vector<StepRecord> tr = sch.drain_trace();
    std::vector<long> pa1;
    for (auto & x : per_agent) pa1.push_back(x.load());
    const long turns1 = turns.load();
    const uint64_t tool1 = acct_tool->prefill_tokens.load(), reb1 = acct_rebuild->prefill_tokens.load();
    const uint64_t gtool1 = acct_tool->decode_tokens.load(), greb1 = acct_rebuild->decode_tokens.load();
    stop = true;
    for (auto & t : th) t.join();

    auto d = [&](const std::string & a, const std::string & b, const char * k) { return json_num(b, k) - json_num(a, k); };
    const double gen_n = (double) (s1.decode_tokens - s0.decode_tokens), pre_n = (double) (s1.prefill_tokens - s0.prefill_tokens);
    const double busy = s1.busy_s - s0.busy_s;
    double mixed_s = 0, dec_only_s = 0;
    std::vector<float> dec;
    long steps_mixed = 0, steps_dec = 0;
    for (const StepRecord & r : tr) {
        if (r.n_prefill > 0) mixed_s += r.dur_ms / 1e3, steps_mixed++;
        else dec_only_s += r.dur_ms / 1e3, steps_dec++;
        if (r.n_decode > 0) dec.push_back(r.dur_ms);
    }
    std::sort(dec.begin(), dec.end());
    auto q = [&](double f) { return dec.empty() ? 0.0f : dec[(size_t) std::min<double>(dec.size() - 1, f * dec.size())]; };
    double pa_min = 1e30, pa_max = 0;
    int starved = 0;
    for (int a = 0; a < agents; ++a) {
        const double v = (double) (pa1[(size_t) a] - pa0[(size_t) a]) / dt;
        pa_min = std::min(pa_min, v), pa_max = std::max(pa_max, v);
        starved += pa1[(size_t) a] == pa0[(size_t) a];
    }
    const double ev = d(m0, m1, "evictions"), rs = d(m0, m1, "restores");
    const double to_host = d(m0, m1, "bytes_to_host"), to_gpu = d(m0, m1, "bytes_to_gpu");
    const double xfer_s = d(x0, x1, "xfer_s"), stall_s = d(x0, x1, "compute_stall_s"), hwait_s = d(x0, x1, "host_wait_s");
    const double disk_w = d(x0, x1, "bytes_to_disk"), disk_r = d(x0, x1, "bytes_from_disk"), disk_ws = d(x0, x1, "disk_write_s"), disk_rs = d(x0, x1, "disk_read_s");
    const double steps = (double) (s1.steps - s0.steps);
    const double tool_rows = (double) (tool1 - tool0), reb_rows = (double) (reb1 - reb0);
    std::printf("VCM {\"label\":\"%s\",\"agents\":%d,\"ctx\":%d,\"fill\":%d,\"mode\":\"%s\",\"policy\":%d,\"chunk\":%d,\"rotate_s\":%.1f,\"rotate_tokens\":%d,\"tool_wait_s\":%.1f,\"seconds\":%.1f,"
                "\"init_prompt_tokens\":%d,\"init_prompt_s\":%.2f,\"init_prompt_tok_s\":%.1f,\"init_temp_c\":%.0f,\"init_throttled\":%d,\"init_all_agents_s_derived\":%.0f,\"copy_setup_s\":%.2f,"
                "\"generated\":%.0f,\"generated_tok_s\":%.2f,\"per_agent_tok_s_mean\":%.3f,\"per_agent_tok_s_min\":%.3f,\"per_agent_tok_s_max\":%.3f,\"agents_without_a_token\":%d,"
                "\"prefill\":%.0f,\"prefill_tok_s\":%.1f,\"prefill_per_generated\":%.2f,\"prefill_tool_output\":%.0f,\"prefill_rebuild_compaction\":%.0f,\"prefill_rebuild_kv_eviction\":0,"
                "\"prefill_other\":%.0f,\"re_prefill_share\":%.3f,\"generated_in_tool_turns\":%.0f,\"generated_in_rebuild_turns\":%.0f,"
                "\"turns\":%ld,\"exhausted\":%ld,\"errors\":%ld,\"steps\":%.0f,\"gpu_busy_share\":%.4f,\"gpu_idle_share\":%.4f,\"share_of_time_in_steps_with_prompt_rows\":%.3f,"
                "\"decode_step_ms_p50\":%.1f,\"decode_step_ms_p95\":%.1f,\"decode_step_ms_max\":%.1f,\"max_itl_ms\":%.0f,\"max_queue_s\":%.2f,\"max_turn_s\":%.1f,"
                "\"kv_evictions\":%.0f,\"kv_restores\":%.0f,\"gib_to_host\":%.2f,\"gib_to_gpu\":%.2f,\"xfer_s\":%.3f,\"pcie_gib_s\":%.2f,\"compute_stall_s\":%.3f,\"host_wait_s\":%.3f,"
                "\"xfer_overlap_share\":%.3f,\"transfer_wait_share_of_time\":%.4f,\"evict_restore_per_100_steps\":%.2f,\"gib_moved_per_1000_generated\":%.2f,"
                "\"gib_to_disk\":%.2f,\"gib_from_disk\":%.2f,\"disk_write_gib_s\":%.2f,\"disk_read_gib_s\":%.2f,\"disk_pages_in_use\":%.0f,\"host_pages_in_use\":%.0f,"
                "\"mem_waits\":%lu,\"mem_defers\":%lu,\"parks\":%lu,\"rotations\":%lu,\"rotated_out\":%lu,\"seats_blocking\":%lu,\"park_wait_max_s\":%.2f,\"park_wait_total_s\":%.1f,"
                "\"vram_mib_max\":%.0f,\"host_avail_gib_min\":%.1f,\"temp_c_mean\":%.1f,\"temp_c_max\":%.0f,\"clock_mhz_mean\":%.0f,\"power_w_mean\":%.0f,\"throttled_samples\":%d,\"gpu_samples\":%d,"
                "\"first_error\":\"%s\"}\n",
                label.c_str(), agents, ctx_len, fill, mode.c_str(), sc.prefill_policy, sc.prefill_chunk, (double) sc.rotate_quantum_s, sc.rotate_quantum_tokens, tool_wait, dt,
                fill, init_s, fill / std::max(1e-9, init_s), t_init, thr_init, init_s * agents, copy_s,
                gen_n, gen_n / dt, gen_n / dt / agents, pa_min, pa_max, starved,
                pre_n, pre_n / dt, pre_n / std::max(1.0, gen_n), tool_rows, reb_rows, pre_n - tool_rows - reb_rows, reb_rows / std::max(1.0, pre_n),
                (double) (gtool1 - gtool0), (double) (greb1 - greb0),
                turns1 - turns0, exhausted.load(), errors.load(), steps, busy / dt, 1.0 - busy / dt, mixed_s / std::max(1e-9, mixed_s + dec_only_s),
                q(0.5), q(0.95), dec.empty() ? 0.0f : dec.back(), max_itl_ms, max_queue_s, max_turn_s,
                ev, rs, to_host / 1073741824.0, to_gpu / 1073741824.0, xfer_s, xfer_s > 0 ? (to_host + to_gpu) / 1073741824.0 / xfer_s : 0.0, stall_s, hwait_s,
                xfer_s > 0 ? std::max(0.0, 1.0 - (stall_s + hwait_s) / xfer_s) : 0.0, (stall_s + hwait_s) / dt, steps > 0 ? 100.0 * (ev + rs) / steps : 0.0,
                gen_n > 0 ? (to_host + to_gpu) / 1073741824.0 / gen_n * 1000.0 : 0.0,
                disk_w / 1073741824.0, disk_r / 1073741824.0, disk_ws > 0 ? disk_w / 1073741824.0 / disk_ws : 0.0, disk_rs > 0 ? disk_r / 1073741824.0 / disk_rs : 0.0,
                json_num(x1, "disk_pages_in_use"), json_num(x1, "host_pages_in_use"),
                (unsigned long) (s1.mem_waits - s0.mem_waits), (unsigned long) (s1.mem_defers - s0.mem_defers), (unsigned long) (s1.parks - s0.parks),
                (unsigned long) (s1.rotations - s0.rotations), (unsigned long) (s1.rotated_out - s0.rotated_out), (unsigned long) (s1.seats_blocking - s0.seats_blocking),
                s1.park_wait_max_s, s1.park_wait_s - s0.park_wait_s,
                vram, host_min, n_gpu ? temp / n_gpu : 0.0, temp_max, n_gpu ? clock_mhz / n_gpu : 0.0, n_gpu ? power / n_gpu : 0.0, throttled, n_gpu, first_error.c_str());
    if (!csv.empty()) {
        std::ofstream f(csv);
        f << "t_s,dur_ms,n_decode,n_prefill,n_runs\n";
        for (const StepRecord & r : tr) f << r.t << ',' << r.dur_ms << ',' << r.n_decode << ',' << r.n_prefill << ',' << r.n_runs << '\n';
    }
    return errors.load() > 0 ? 1 : 0;
}
