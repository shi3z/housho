// Steady decode steps of the whole model at a given batch size and context length, bracketed with
// cudaProfilerStart/Stop so that Nsight Systems (--capture-range=cudaProfilerApi) records only them.
//   native_cuda_profile <model.gguf> <tokens.txt> --batch B --context L [--steps S]
// One sequence is prefilled to L positions and forked B-1 times (pages are shared, every sequence then appends
// to pages of its own), so a long context costs one prefill and not B. Exit status 3: out of memory.
#include "housho/native/cuda/model.h"
#include "housho/native/cuda/moe.h"
#include "housho/native/cuda/stream.h"
#include "housho/native/gguf.h"

#include <cuda_profiler_api.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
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
    try {
        Gguf g(argv[1]);
        EngineOptions eo;
        const int chunk = 1024;
        eo.max_tokens = std::max(B, chunk);
        eo.n_slots = B;
        eo.max_positions = L + S + 80;
        eo.kv_pages = (L + 63) / 64 + B * ((S + 16) / 64 + 3) + 16;
        eo.max_outputs = B;
        // through the selection by architecture (gpu_model.h), as the runtime constructs it
        std::unique_ptr<GpuModel> model = make_gpu_model(g, eo);
        QwenGpu & gpu = dynamic_cast<QwenGpu &>(*model);
        std::printf("batch %d, context %d, %d measured steps; %d KV pages\nVRAM allocated by the engine:\n%s", B, L, S, eo.kv_pages, gpu.vram().table().c_str());
        std::vector<int32_t> am;
        if (pre) {                                               // warm-up outside the capture, on another slot
            std::vector<int32_t> t(64, toks[0]);
            std::vector<int> sl(64, B > 1 ? 1 : 0);
            std::vector<char> w(64, 0);
            w[63] = 1;
            if (B > 1) { gpu.decode(t, sl, w, &am); gpu.release(1); }
            gpu.synchronize();
            cudaProfilerStart();
        }
        moe_stats_enable(moe);
        double t0 = now();
        for (int at = 0; at < L;) {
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
        std::printf("RESULT batch %d context %d steps %d ms_per_step %.3f tok_s %.1f h2d_bytes_per_step %.0f kv_pages_free %d\n", B, L, S, dt / S * 1e3, B * S / dt,
                    (double) (gpu.h2d_input_bytes - h2d0) / S, gpu.kv_pages_free());
    } catch (const std::exception & e) {
        const std::string m = e.what();
        std::printf("RESULT batch %d context %d FAILED %s\n", B, L, m.c_str());
        return m.find("memory") != std::string::npos || m.find("alloc") != std::string::npos ? 3 : 1;
    }
    return 0;
}
