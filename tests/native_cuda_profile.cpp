// Steady decode steps of the whole model at a given batch size and context length, bracketed with
// cudaProfilerStart/Stop so that Nsight Systems (--capture-range=cudaProfilerApi) records only them.
//   native_cuda_profile <model.gguf> <tokens.txt> --batch B --context L [--steps S]
// One sequence is prefilled to L positions and forked B-1 times (pages are shared, every sequence then appends
// to pages of its own), so a long context costs one prefill and not B. Exit status 3: out of memory.
//   --prefill 1                      profile the prompt evaluation (steps of 1,024 tokens) instead of the decode steps
//   --prefill 1 --prefill-window W   evaluate all but the last W steps of the prompt outside the capture, then capture and
//                                    time only the last W steps (prompt evaluation at context L, not averaged from 0 to L)
//   --attn-stats 1                   count what the attention layers read in the measured steps (AttnStats; the engine then
//                                    waits in every attention layer, so the times of such a run are not to be used)
#include "housho/native/cuda/model.h"
#include "housho/native/cuda/moe.h"
#include "housho/native/cuda/stream.h"
#include "housho/native/gguf.h"

#include <cuda_profiler_api.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

using namespace housho::native;
using namespace housho::native::cuda;

int main(int argc, char ** argv) {
    if (argc < 3) return 2;
    auto moe_line = [](const char * what, int B, int L) {
        const MoeStats m = moe_stats_take();
        if (!m.calls) return;
        std::printf("MOE %s batch %d context %d tokens_per_step %.1f pairs_per_step %.1f experts_used_per_step %.1f groups_per_step %.1f max_expert_share %.3f "
                    "MiB_read_per_token grouped %.2f once %.2f ungrouped %.2f\n", what, B, L, (double) m.tokens / m.calls, (double) m.pairs / m.calls,
                    (double) m.distinct / m.calls, (double) m.groups / m.calls, m.max_share / m.calls, m.bytes_grouped / m.tokens / 1048576.0,
                    m.bytes_once / m.tokens / 1048576.0, m.bytes_per_pair / m.tokens / 1048576.0);
    };
    const bool moe = getenv("HOUSHO_MOE_STATS") != nullptr;
    int win = 0, astats = 0;   // --prefill-window, --attn-stats
    int vary = 0;   // --vary n: each measured step decodes B - (7 i mod (n + 1)) of the B sequences, rotating (batch composition changes)
    int B = 16, L = 512, S = 40, pre = 0, graph = 0;   // graph: capture one step and launch it S times (timing of dispatch only)
    // pre: profile the prompt evaluation instead of the decode steps
    for (int i = 3; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--batch") B = atoi(argv[i + 1]);
        else if (a == "--context") L = atoi(argv[i + 1]);
        else if (a == "--steps") S = atoi(argv[i + 1]);
        else if (a == "--prefill") pre = atoi(argv[i + 1]);
        else if (a == "--graph") graph = atoi(argv[i + 1]);
        else if (a == "--vary") vary = atoi(argv[i + 1]);
        else if (a == "--prefill-window") win = atoi(argv[i + 1]);
        else if (a == "--attn-stats") astats = atoi(argv[i + 1]);
    }
    std::vector<int32_t> toks;
    {
        std::ifstream f(argv[2]);
        int t;
        while (f >> t) toks.push_back(t);
    }
    if (toks.empty()) return 2;
    auto ck_sync = [] { if (cudaStreamSynchronize(hs()) != cudaSuccess) throw std::runtime_error("synchronize"); };
    auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    auto unix_now = [] { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); };
    try {
        Gguf g(argv[1]);
        EngineOptions eo;
        const int chunk = 1024;
        eo.max_tokens = std::max(B, chunk);
        eo.n_slots = B;
        eo.max_positions = L + S + 80;
        eo.kv_pages = (L + 63) / 64 + B * ((S + 16) / 64 + 3) + 16;
        eo.max_outputs = B;
        QwenGpu gpu(g, eo);
        std::printf("batch %d, context %d, %d measured steps; %d KV pages\nVRAM allocated by the engine:\n%s", B, L, S, eo.kv_pages, gpu.vram().table().c_str());
        std::vector<int32_t> am;
        if (pre) {                                               // warm-up outside the capture, on another slot
            std::vector<int32_t> t(64, toks[0]);
            std::vector<int> sl(64, B > 1 ? 1 : 0);
            std::vector<char> w(64, 0);
            w[63] = 1;
            if (B > 1) { gpu.decode(t, sl, w, &am); gpu.release(1); }
            gpu.synchronize();
            if (win <= 0) cudaProfilerStart();
        }
        // what the measured attention layers read, as bytes (K and V rows of 2 x head_dim x key heads float16, indexer keys
        // of idx_dim float16, pooled keys of idx_dim float32); "unique" counts a row once per layer and step
        auto attn_line = [&](const char * what, int steps) {
            const AttnStats a = attn_stats_take();
            if (!a.calls || steps <= 0) return;
            const QwenConfig & c = gpu.config();
            int ratio = 0;
            for (int r : c.compress_ratio) if (r > 0) ratio = r;
            const double kv_row = 2.0 * c.head_dim * c.n_head_kv, st = steps;
            std::printf("ATTN %s batch %d context %d steps %d layer_calls_per_step %.1f rows_per_step %.1f attended_per_row %.2f distinct_rows_per_layer_step %.1f "
                        "distinct_pages_per_layer_step %.1f overlap_with_previous_row %.4f K_bytes_per_step %.0f V_bytes_per_step %.0f K_unique_bytes_per_step %.0f "
                        "idx_blocks_per_row %.1f idx_key_bytes_per_step %.0f idx_pooled_read_bytes_per_step %.0f score_buffer_bytes_per_step %.0f "
                        "calls_dense %ld calls_pooled_per_run %ld calls_per_token %ld\n",
                        what, B, L, steps, a.calls / st, (double) a.rows / a.calls, (double) a.attended / a.rows, (double) a.distinct / a.calls,
                        (double) a.distinct_pages / a.calls, a.pair_attended ? (double) a.pair_common / a.pair_attended : 0.0, a.attended * kv_row / st, a.attended * kv_row / st,
                        a.distinct * kv_row / st, a.idx_rows ? (double) a.idx_blocks / a.idx_rows : 0.0, a.idx_pooled * (double) ratio * c.idx_dim * 2 / st,
                        a.idx_blocks * (double) c.idx_dim * 4 / st, a.attended * (double) c.n_head * 4 / st, a.calls_dense, a.calls_pooled_per_run, a.calls_per_token);
        };
        moe_stats_enable(moe);
        double t0 = now();
        const int n_steps = (L + chunk - 1) / chunk;
        const int win_from = pre && win > 0 ? std::max(0, n_steps - win) * chunk : -1;   // first position of the captured steps
        double tw = 0, uw = 0;
        for (int at = 0; at < L;) {
            if (at == win_from) {
                gpu.synchronize();
                moe_stats_take();
                attn_stats_enable(astats != 0);
                uw = unix_now();
                cudaProfilerStart();
                tw = now();
            }
            const int n = std::min(chunk, L - at);
            std::vector<int32_t> t(n);
            std::vector<int> s(n, 0);
            std::vector<char> w(n, 0);
            for (int i = 0; i < n; ++i) t[i] = toks[(at + i) % toks.size()];
            w[n - 1] = 1;
            gpu.decode(t, s, w, &am);
            at += n;
        }
        gpu.synchronize();
        std::printf("prefill of %d tokens: %.1f s (%.0f tok/s)\n", L, now() - t0, L / (now() - t0));
        if (win_from >= 0) {                                     // gpu.synchronize() above has ended the last step
            const double dw = now() - tw;
            const int ws = n_steps - win_from / chunk, wt = L - win_from;
            std::printf("WINDOW unix_start %.3f unix_end %.3f\n", uw, unix_now());
            std::printf("RESULT prefill_window context %d first_position %d steps %d tokens %d seconds %.4f ms_per_step %.3f ms_per_token %.4f tok_s %.1f attn_stats %d\n", L,
                        win_from, ws, wt, dw, dw / ws * 1e3, dw / wt * 1e3, wt / dw, astats);
            attn_line("prefill_window", ws);
            attn_stats_enable(false);
        }
        moe_line("prefill", 1, L);
        if (pre) {
            cudaProfilerStop();
            std::printf("RESULT prefill context %d seconds %.3f tok_s %.1f\n", L, now() - t0, L / (now() - t0));
            return 0;
        }
        for (int b = 1; b < B; ++b) gpu.fork(0, b);
        std::vector<int32_t> cur(B, am.empty() ? toks[0] : am[0]);
        std::vector<int> slots(B);
        for (int b = 0; b < B; ++b) slots[b] = b, cur[b] = toks[(L + b) % toks.size()];   // different continuations
        for (int i = 0; i < 4; ++i) {                            // private state copies, page copies, warm-up
            gpu.step(cur, slots, &am);
            cur = am;
        }
        gpu.synchronize();
        moe_stats_take();
        attn_stats_enable(astats != 0 && !graph);                // (a readback cannot be captured into a graph)
        const size_t h2d0 = gpu.h2d_input_bytes;
        // FNV-1a over the logits of row 0 after the first measured step: equal between a normal run and a graph run
        // when the launched graph computes what the dispatched step computes
        auto hash0 = [&] {
            // (all rows since 2026-12-23; row 0 only before, so hashes of batches above 1 differ from earlier result files)
            std::vector<float> lg(gpu.config().n_vocab);
            uint64_t h = 1469598103934665603ull;
            for (int row = 0; row < (int) slots.size(); ++row) {
                gpu.read_logits(row, lg.data());
                const unsigned char * p = (const unsigned char *) lg.data();
                for (size_t i = 0; i < lg.size() * 4; ++i) h = (h ^ p[i]) * 1099511628211ull;
            }
            return h;
        };
        uint64_t h0 = 0;
        size_t nodes = 0;
        double enq = 0, rb = 0, dt = 0;
        if (graph) {
            const double tc = now();
            graph_begin();
            gpu.step(cur, slots, &am);
            nodes = graph_end();
            std::printf("GRAPH capture_and_instantiate_ms %.3f nodes %zu\n", (now() - tc) * 1e3, nodes);
            gpu.synchronize();
            graph_launch();
            ck_sync();
            h0 = hash0();
            cudaProfilerStart();
            t0 = now();
            for (int i = 0; i < S; ++i) {
                const double a = now();
                graph_launch();
                const double b = now();
                ck_sync();
                enq += b - a, rb += now() - b;
            }
            dt = now() - t0;
            cudaProfilerStop();
        } else {
            gpu.step(cur, slots, &am);
            cur = am;
            h0 = hash0();
            const double e0 = gpu.enqueue_seconds, r0 = gpu.readback_seconds;
            cudaProfilerStart();
            t0 = now();
            // every token of every measured step goes into a hash: a run with HOUSHO_GRAPH=1 must give the same value
            uint64_t th = 1469598103934665603ull;
            long decoded = 0;
            for (int i = 0; i < S; ++i) {
                if (vary > 0) {
                    const int n = std::max(1, B - (7 * i) % (vary + 1));
                    std::vector<int> sl(n);
                    std::vector<int32_t> in(n);
                    for (int j = 0; j < n; ++j) sl[j] = (i + j) % B, in[j] = cur[sl[j]];
                    gpu.step(in, sl, &am);
                    for (int j = 0; j < n; ++j) cur[sl[j]] = am[j];
                } else {
                    gpu.step(cur, slots, &am);
                    cur = am;
                }
                decoded += (long) am.size();
                for (int32_t t : am) th = (th ^ (uint64_t) (uint32_t) t) * 1099511628211ull;
            }
            gpu.synchronize();
            dt = now() - t0;
            cudaProfilerStop();
            enq = gpu.enqueue_seconds - e0, rb = gpu.readback_seconds - r0;
            const GraphStats & gs = graph_stats();
            std::printf("TOKENS steps %d decoded %ld tok_s %.1f tokens_hash %016llx vary %d\n", S, decoded, decoded / dt, (unsigned long long) th, vary);
            std::printf("GRAPHSTATS {\"captures\":%ld,\"reuses\":%ld,\"launches\":%ld,\"evictions\":%ld,\"cached\":%ld,\"cached_max\":%ld,\"capture_ms_mean\":%.3f,"
                        "\"capture_s\":%.4f,\"launch_ms_mean\":%.3f,\"vram_mib\":%.1f,\"nodes\":%zu,\"reuse_rate\":%.4f}\n",
                        gs.captures, gs.reuses, gs.launches, gs.evictions, gs.cached, gs.cached_max, gs.captures ? gs.capture_s / gs.captures * 1e3 : 0.0, gs.capture_s,
                        gs.launches ? gs.launch_s / gs.launches * 1e3 : 0.0, gs.vram_bytes / 1048576.0, gs.nodes, gs.launches ? (double) gs.reuses / gs.launches : 0.0);
        }
        std::printf("SPLIT mode %s stream %d batch %d context %d steps %d ms_per_step %.3f host_enqueue_ms %.3f wait_ms %.3f graph_nodes %zu logits_hash %016llx\n",
                    graph ? "graph" : "dispatch", hs() ? 1 : 0, B, L, S, dt / S * 1e3, enq / S * 1e3, rb / S * 1e3, nodes, (unsigned long long) h0);
        moe_line("decode", B, L);
        attn_line("decode", S + 1);                              // the step before the measured ones is counted too
        attn_stats_enable(false);
        std::printf("RESULT batch %d context %d steps %d ms_per_step %.3f tok_s %.1f h2d_bytes_per_step %.0f kv_pages_free %d\n", B, L, S, dt / S * 1e3, B * S / dt,
                    (double) (gpu.h2d_input_bytes - h2d0) / S, gpu.kv_pages_free());
    } catch (const std::exception & e) {
        const std::string m = e.what();
        std::printf("RESULT batch %d context %d FAILED %s\n", B, L, m.c_str());
        return m.find("memory") != std::string::npos || m.find("alloc") != std::string::npos ? 3 : 1;
    }
    return 0;
}
