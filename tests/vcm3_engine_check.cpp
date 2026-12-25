// VCM3 in the engine: more logical sequences than recurrent states on the GPU (HOUSHO_STATE_SEATS).
//
//   vcm3_engine_check <model.gguf> --agents N [--wave W] [--rounds 4] [--gen 48] [--prompt 200] [--tool 40]
//        [--tool-wait-ms 0] [--idle-evict 0] [--capture 8] [--ctx 4096] [--quantum 0] [--out agents.txt]
//
// N agents, each its own context: a prompt, then `rounds` turns of "generate, wait for a tool, evaluate the tool's
// output". Even agents take the largest logit, odd ones sample (temperature 0.8, own seed, the generator continued
// from turn to turn), so tokens depend on the positional memory, the recurrent state and the sampler state.
// Per agent and turn the generated tokens and the `capture` largest logits of every position (bit patterns) are
// hashed and written to --out.
//   --wave W: the reference. W agents at a time, the next W when they have ended and released their sequences;
//             run it without HOUSHO_STATE_SEATS: no state ever leaves the GPU (checked: 0 state evictions).
//   without:  all N at once; with HOUSHO_STATE_SEATS=S the scheduler seats S of them at a time.
// scripts/vcm3_engine.sh compares the two files. Also printed: prompt tokens evaluated against the tokens the agents
// submitted (any difference would be re-evaluation), state transfers, waits. Exit status 1 on any error.
#include "housho/engine.h"
#include "housho/scheduler.h"
#include "housho/native/cuda/stream.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace housho;

static double num(const std::string & j, const std::string & key) {
    const size_t at = j.find("\"" + key + "\":");
    return at == std::string::npos ? 0.0 : atof(j.c_str() + at + key.size() + 3);
}
static uint64_t fnv(uint64_t h, const void * p, size_t n) {
    const unsigned char * b = (const unsigned char *) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}
static std::vector<Token> toks(int n, long salt) {
    std::vector<Token> v((size_t) n);
    for (int i = 0; i < n; ++i) v[(size_t) i] = 1000 + (int) (((long) i * 7919 + salt * 104729L) % 9000);
    return v;
}

int main(int argc, char ** argv) {
    if (argc < 2) return 2;
    int agents = 64, wave = 0, rounds = 4, gen = 48, prompt = 200, tool = 40, tool_wait_ms = 0, idle_evict = 0, capture = 8, ctx = 4096, quantum = 0;
    std::string out;
    for (int i = 2; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        const char * v = argv[i + 1];
        if (a == "--agents") agents = atoi(v);
        else if (a == "--wave") wave = atoi(v);
        else if (a == "--rounds") rounds = atoi(v);
        else if (a == "--gen") gen = atoi(v);
        else if (a == "--prompt") prompt = atoi(v);
        else if (a == "--tool") tool = atoi(v);
        else if (a == "--tool-wait-ms") tool_wait_ms = atoi(v);
        else if (a == "--idle-evict") idle_evict = atoi(v);
        else if (a == "--capture") capture = atoi(v);
        else if (a == "--ctx") ctx = atoi(v);
        else if (a == "--quantum") quantum = atoi(v);
        else if (a == "--out") out = v;
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    const int width = wave > 0 ? wave : agents;
    EngineConfig ec;
    ec.kv_unified = false;
    ec.quiet = true;
    ec.model_path = argv[1];
    ec.n_seq_max = width;
    ec.n_ctx = width * ctx;
    Engine eng(ec);
    SchedConfig sc;
    sc.max_snapshots = 0;
    sc.trace = true;                                             // per step: rows that decode, rows of prompts
    sc.rotate_quantum_tokens = quantum;
    sc.state_evict_idle = idle_evict != 0;
    Scheduler sch(eng, sc);
    size_t page_b = 0, state_b = 0;
    eng.tier_unit_bytes(&page_b, &state_b);
    std::printf("agents %d, %s, state seats %d (0: one state per sequence), state %.1f MiB, sequences %d\n", agents, wave > 0 ? ("waves of " + std::to_string(wave)).c_str() : "all at once",
                eng.state_seats(), state_b / 1048576.0, width);
    for (const auto & kv : eng.memory_breakdown()) std::printf("  gpu memory %s %.2f GiB\n", kv.first.c_str(), kv.second / 1073741824.0);

    struct Rec { std::vector<uint64_t> tok_hash, logit_hash; std::vector<int> n; std::string error; long submitted = 0; double wait_max = 0, t_end = 0; };
    std::vector<Rec> rec((size_t) agents);
    std::atomic<long> generated{0};
    const auto t0 = std::chrono::steady_clock::now();
    auto since = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    auto run_agent = [&](int i) {
        Rec & r = rec[(size_t) i];
        const CtxId c = sch.create();
        std::vector<Token> next = toks(prompt + (i % 7) * 13, i + 1);
        for (int t = 0; t < rounds; ++t) {
            GenParams p;
            p.max_tokens = gen + (i + t) % 5;
            p.temperature = i % 2 ? 0.8f : 0.0f;
            p.seed = 1000 + i;
            p.resume_sampler = t > 0;
            p.capture_topk = capture;
            p.ignore_eog = true;
            r.submitted += (long) next.size();
            const double ts = since();
            const GenResult g = sch.generate(c, next, p).get();
            if (g.reason == StopReason::Error) { r.error = "turn " + std::to_string(t) + ": " + g.error; break; }
            r.wait_max = std::max(r.wait_max, g.ttft);
            (void) ts;
            uint64_t ht = 1469598103934665603ull, hl = ht;
            ht = fnv(ht, g.tokens.data(), g.tokens.size() * sizeof(Token));
            for (const auto & cap : g.capture) {
                hl = fnv(hl, cap.ids.data(), cap.ids.size() * sizeof(cap.ids[0]));
                hl = fnv(hl, cap.logits.data(), cap.logits.size() * sizeof(float));
            }
            r.tok_hash.push_back(ht), r.logit_hash.push_back(hl), r.n.push_back((int) g.tokens.size());
            generated += (long) g.tokens.size();
            if (tool_wait_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(tool_wait_ms + (i * 37 + t * 11) % (tool_wait_ms / 2 + 1)));
            next = toks(tool + (i + 3 * t) % 9, 100000L + i * 100L + t);
        }
        r.t_end = since();
        sch.release(c);
    };
    for (int first = 0; first < agents; first += width) {
        std::vector<std::thread> th;
        for (int i = first; i < std::min(agents, first + width); ++i) th.emplace_back(run_agent, i);
        for (auto & t : th) t.join();
    }
    const double wall = since();
    // logical agents against the sequences that actually take part in a step
    long steps = 0, dec_rows = 0, pre_rows = 0, dec_steps = 0, dec_max = 0;
    double step_ms = 0;
    for (const StepRecord & r : sch.drain_trace()) {
        ++steps, dec_rows += r.n_decode, pre_rows += r.n_prefill, step_ms += r.dur_ms;
        dec_steps += r.n_decode > 0;
        dec_max = std::max<long>(dec_max, r.n_decode);
    }
    std::printf("VCM3ENGINE_STEPS {\"agents\":%d,\"seats\":%d,\"steps\":%ld,\"busy_s\":%.2f,\"decoding_per_step_mean\":%.2f,\"decoding_per_decode_step_mean\":%.2f,\"decoding_per_step_max\":%ld,"
                "\"prompt_rows_per_step_mean\":%.1f,\"step_ms_mean\":%.2f}\n",
                agents, eng.state_seats(), steps, step_ms / 1e3, steps ? (double) dec_rows / steps : 0.0, dec_steps ? (double) dec_rows / dec_steps : 0.0, dec_max,
                steps ? (double) pre_rows / steps : 0.0, steps ? step_ms / steps : 0.0);
    const Stats s = sch.stats();
    const std::string x = eng.transfer_report();
    long submitted = 0;
    int errors = 0;
    double wait_max = 0;
    for (const Rec & r : rec) submitted += r.submitted, errors += !r.error.empty(), wait_max = std::max(wait_max, r.wait_max);
    for (int i = 0; i < agents; ++i) if (!rec[(size_t) i].error.empty()) std::printf("agent %d error: %s\n", i, rec[(size_t) i].error.c_str());
    if (!out.empty()) {
        FILE * f = std::fopen(out.c_str(), "w");
        if (!f) { std::perror("out"); return 2; }
        for (int i = 0; i < agents; ++i) {
            const Rec & r = rec[(size_t) i];
            for (size_t t = 0; t < r.n.size(); ++t) std::fprintf(f, "agent %d turn %zu tokens %d %016lx logits %016lx\n", i, t, r.n[t], (unsigned long) r.tok_hash[t], (unsigned long) r.logit_hash[t]);
            if (!r.error.empty()) std::fprintf(f, "agent %d error\n", i);
        }
        std::fclose(f);
    }
    const long evals = (long) s.prefill_tokens;
    std::printf("VCM3ENGINE_RESULT {\"agents\":%d,\"wave\":%d,\"seats\":%d,\"idle_evict\":%d,\"tool_wait_ms\":%d,\"wall_s\":%.2f,\"generated\":%ld,\"tok_s\":%.2f,"
                "\"prompt_submitted\":%ld,\"prompt_evaluated\":%ld,\"re_evaluated\":%ld,\"errors\":%d,\"first_token_wait_max_s\":%.2f,"
                "\"state_evictions\":%ld,\"state_reloads\":%ld,\"state_gib_to_host\":%.2f,\"state_gib_to_gpu\":%.2f,\"state_sync_waits\":%ld,\"state_sync_wait_s\":%.3f,"
                "\"kv_gib_to_host\":%.2f,\"kv_gib_to_gpu\":%.2f,\"parks\":%lu,\"rotations\":%lu,\"rotated_out\":%lu,\"seat_state_evictions\":%lu,\"idle_state_evictions\":%lu,"
                "\"seats_blocking\":%lu,\"park_wait_s\":%.1f,\"park_wait_max_s\":%.2f}\n",
                agents, wave, eng.state_seats(), idle_evict, tool_wait_ms, wall, generated.load(), generated.load() / wall, submitted, evals, evals - submitted, errors, wait_max,
                (long) num(x, "state_evictions"), (long) num(x, "state_reloads"), num(x, "state_bytes_to_host") / 1073741824.0, num(x, "state_bytes_to_gpu") / 1073741824.0,
                (long) num(x, "state_sync_waits"), num(x, "state_sync_wait_s"), num(x, "bytes_to_host") / 1073741824.0, num(x, "bytes_to_gpu") / 1073741824.0,
                (unsigned long) s.parks, (unsigned long) s.rotations, (unsigned long) s.rotated_out, (unsigned long) s.seat_state_evictions, (unsigned long) s.idle_state_evictions,
                (unsigned long) s.seats_blocking, s.park_wait_s, s.park_wait_max_s);
    std::printf("VCM3ENGINE_TRANSFER %s\n", x.c_str());
    // time split of the scheduler (Stats, scheduler.h): step kinds and host times are measured, *_row_share_s is an attribution by rows
    std::printf("VCM3ENGINE_TIME {\"busy_s\":%.3f,\"steps\":%lu,\"pure_decode_steps\":%lu,\"pure_decode_step_s\":%.3f,\"mixed_steps\":%lu,\"mixed_step_s\":%.3f,\"mixed_decode_rows\":%lu,"
                "\"prefill_only_steps\":%lu,\"prefill_only_step_s\":%.3f,\"prefill_rows\":%lu,\"prefill_again_rows\":%lu,\"prefill_again_row_share_s\":%.3f,\"prefill_new_row_share_s\":%.3f,"
                "\"decode_row_share_s\":%.3f,\"step_plan_s\":%.3f,\"rotate_s\":%.3f,\"defrag_s\":%.3f,\"post_step_s\":%.3f,\"snapshot_copy_s\":%.3f,\"cmd_s\":%.3f,"
                "\"idle_s\":%.3f,\"idle_no_job_s\":%.3f,\"idle_blocked_s\":%.3f,\"idle_blocked_seat_s\":%.3f,\"idle_blocked_kv_s\":%.3f,\"idle_blocked_other_s\":%.3f,"
                "\"kv_xfer_wait_s\":%.4f,\"state_xfer_wait_s\":%.4f,\"queue_wait_max_s\":%.3f,\"park_wait_hist_max_s\":%.3f,\"ttft_max_s\":%.3f,"
                "\"decode_rows_hist_steps\":[%lu,%lu,%lu,%lu,%lu,%lu,%lu],\"decode_rows_hist_s\":[%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f]}\n",
                s.busy_s, (unsigned long) s.steps, (unsigned long) s.pure_decode_steps, s.pure_decode_step_s, (unsigned long) s.mixed_steps, s.mixed_step_s, (unsigned long) s.mixed_decode_rows,
                (unsigned long) s.prefill_only_steps, s.prefill_only_step_s, (unsigned long) s.prefill_rows, (unsigned long) s.prefill_again_rows, s.prefill_again_row_share_s, s.prefill_new_row_share_s,
                s.decode_row_share_s, s.step_plan_s, s.rotate_s, s.defrag_s, s.post_step_s, s.snapshot_copy_s, s.cmd_s,
                s.idle_s, s.idle_no_job_s, s.idle_blocked_s, s.idle_blocked_seat_s, s.idle_blocked_kv_s, s.idle_blocked_other_s,
                num(x, "host_wait_s") + num(x, "compute_stall_s"), num(x, "state_sync_wait_s"), s.queue_wait.max_s, s.park_wait.max_s, s.ttft.max_s,
                (unsigned long) s.rows_hist_steps[0], (unsigned long) s.rows_hist_steps[1], (unsigned long) s.rows_hist_steps[2], (unsigned long) s.rows_hist_steps[3],
                (unsigned long) s.rows_hist_steps[4], (unsigned long) s.rows_hist_steps[5], (unsigned long) s.rows_hist_steps[6],
                s.rows_hist_s[0], s.rows_hist_s[1], s.rows_hist_s[2], s.rows_hist_s[3], s.rows_hist_s[4], s.rows_hist_s[5], s.rows_hist_s[6]);
    // parts of post_step_s and step_plan_s (Stats, scheduler.h) and the engine's host/GPU boundary counters (engine.h); keys as in /v1/stats
    std::printf("VCM3ENGINE_TIME_PARTS %s\n", time_parts_json(s).c_str());
    std::printf("VCM3ENGINE_IO %s\n", eng.io_report().c_str());
    std::printf("VCM3ENGINE_SCHED {\"relocations\":%lu}\n", (unsigned long) s.relocations);   // sequences moved to another id: a copy that shares the state buffer for one pass
    { const native::cuda::GraphStats & g = native::cuda::graph_stats();
      std::printf("VCM3ENGINE_GRAPH {\"captures\":%ld,\"reuses\":%ld,\"launches\":%ld,\"evictions\":%ld,\"cached_max\":%ld,\"capture_s\":%.3f,\"vram_mib\":%.1f}\n",
                  g.captures, g.reuses, g.launches, g.evictions, g.cached_max, g.capture_s, g.vram_bytes / 1048576.0); }
    bool ok = errors == 0;      // prompt_evaluated is compared with the reference run by the script (same agents, same prompts)
    if (wave > 0 && num(x, "state_evictions") != 0) { std::printf("reference run moved a state: not a clean reference\n"); ok = false; }
    std::printf(ok ? "RUN OK\n" : "RUN FAILED\n");
    return ok ? 0 : 1;
}
