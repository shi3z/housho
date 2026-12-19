// VRAM accounting: what every part of the runtime costs on the device, measured, per concurrency level.
//
// The model is loaded once. For every (sequences, cells per sequence) point a context is created, one batch with a
// token for every sequence is decoded (which allocates the compute buffers and builds the graph), and three sources
// are read: the backend's own accounting of its buffers (model / context / compute), NVML's per-process figure,
// and the serialized size of one sequence's state. The difference between NVML and the backend's buffers is what
// the CUDA runtime, its kernels and its pools hold on top.
//
// The context buffer is then split by a least-squares fit over all points:
//     context bytes = recurrent_per_sequence * sequences + kv_per_cell * cells + constant
//
// usage: bench_vram --model <gguf> [--agents 1,2,4,...] [--cells 2048] [--out results/vram.jsonl] [--gpu-layers 999]
#include "housho/telemetry.h"

#include "llama.h"
#include "ggml-backend.h"
#include "llama-ext.h"

#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace housho;

static void quiet(enum ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
}

struct Point {
    int seqs, cells_per_seq;
    double model = 0, context = 0, compute = 0, host = 0, nvml = 0, nvml_before_decode = 0, seq_state = 0;
    bool ok = false;
};

int main(int argc, char ** argv) {
    std::string model_path, out;
    std::vector<int> agents = {1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128}, cells = {2048};
    int gpu_layers = 999;
    auto list = [](const char * s) {
        std::vector<int> v;
        std::stringstream ss(s);
        std::string x;
        while (std::getline(ss, x, ',')) v.push_back(std::atoi(x.c_str()));
        return v;
    };
    for (int i = 1; i < argc; ++i) {
        auto is = [&](const char * n) { return !strcmp(argv[i], n) && i + 1 < argc; };
        if (is("--model")) model_path = argv[++i];
        else if (is("--agents")) agents = list(argv[++i]);
        else if (is("--cells")) cells = list(argv[++i]);
        else if (is("--out")) out = argv[++i];
        else if (is("--gpu-layers")) gpu_layers = atoi(argv[++i]);
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "usage: %s --model <gguf> [--agents 1,2,4] [--cells 2048,8192] [--out file.jsonl]\n", argv[0]);
        return 2;
    }
    std::setlocale(LC_NUMERIC, "C");
    llama_log_set(quiet, nullptr);
    llama_backend_init();
    GpuMonitor gpu;
    const GpuMemory before = gpu.read();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = gpu_layers;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) return 1;
    const GpuMemory loaded = gpu.read();
    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::ofstream jf;
    if (!out.empty()) jf.open(out, std::ios::app);
    std::vector<Point> pts;
    const double MiB = 1048576.0;
    std::printf("device total %.0f MiB, in use before load %.0f MiB, process after model load %.0f MiB\n", before.total / MiB, before.used / MiB, loaded.process_used / MiB);
    std::printf("%5s %8s %10s %10s %10s %10s %10s %10s %10s\n", "seqs", "cells/sq", "model", "context", "compute", "buffers", "nvml", "overhead", "seq state");
    for (int c : cells) {
        for (int n : agents) {
            Point p;
            p.seqs = n;
            p.cells_per_seq = c;
            llama_context_params cp = llama_context_default_params();
            cp.n_seq_max = n;
            cp.n_ctx = n * c;
            cp.n_batch = 2048;
            cp.n_ubatch = 512;
            cp.kv_unified = false;
            cp.n_threads = cp.n_threads_batch = 8;
            cp.no_perf = true;
            llama_context * ctx = llama_init_from_model(model, cp);
            if (ctx) {
                p.nvml_before_decode = (double) gpu.read().process_used;
                // sixteen tokens in every sequence: compute buffers at this width, and a state to serialize
                std::vector<llama_token> toks(16);
                const std::string text = "The quick brown fox jumps over the lazy dog near the old carrier pier today.";
                const int nt = llama_tokenize(vocab, text.c_str(), (int) text.size(), toks.data(), 16, false, true);
                llama_batch b = llama_batch_init(2048, 0, 1);
                int rc = 0;
                for (int t = 0; t < std::max(1, std::min(nt, 16)) && rc == 0; ++t) {
                    b.n_tokens = 0;
                    for (int s = 0; s < n; ++s) {
                        b.token[b.n_tokens] = toks[t];
                        b.pos[b.n_tokens] = t;
                        b.n_seq_id[b.n_tokens] = 1;
                        b.seq_id[b.n_tokens][0] = s;
                        b.logits[b.n_tokens] = 1;
                        b.n_tokens++;
                    }
                    rc = llama_decode(ctx, b);
                }
                llama_batch_free(b);
                if (rc == 0) {
                    for (const auto & kv : llama_get_memory_breakdown(ctx)) {
                        const std::string name = ggml_backend_buft_name(kv.first);
                        if (name.rfind("CUDA", 0) == 0 && name.find("Host") == std::string::npos) {
                            p.model += kv.second.model;
                            p.context += kv.second.context;
                            p.compute += kv.second.compute;
                        } else {
                            p.host += kv.second.model + kv.second.context + kv.second.compute;
                        }
                    }
                    p.nvml = (double) gpu.read().process_used;
                    p.seq_state = (double) llama_state_seq_get_size(ctx, 0);
                    p.ok = true;
                }
                llama_free(ctx);
            }
            if (!p.ok) {
                std::printf("%5d %8d   does not fit\n", n, c);
            } else {
                const double buffers = p.model + p.context + p.compute;
                std::printf("%5d %8d %10.0f %10.0f %10.0f %10.0f %10.0f %10.0f %10.2f\n", n, c, p.model / MiB, p.context / MiB, p.compute / MiB, buffers / MiB, p.nvml / MiB,
                            (p.nvml - buffers) / MiB, p.seq_state / MiB);
                pts.push_back(p);
            }
            std::fflush(stdout);
            if (jf) {
                char buf[1024];
                std::snprintf(buf, sizeof(buf),
                              "{\"seqs\":%d,\"cells_per_seq\":%d,\"fits\":%s,\"model_mib\":%.1f,\"context_mib\":%.1f,\"compute_mib\":%.1f,\"host_mib\":%.1f,"
                              "\"nvml_process_mib\":%.1f,\"nvml_before_decode_mib\":%.1f,\"runtime_overhead_mib\":%.1f,\"seq_state_16tok_mib\":%.3f,"
                              "\"device_total_mib\":%.0f,\"process_after_load_mib\":%.1f,\"gpu_layers\":%d}",
                              n, c, p.ok ? "true" : "false", p.model / MiB, p.context / MiB, p.compute / MiB, p.host / MiB, p.nvml / MiB, p.nvml_before_decode / MiB,
                              (p.nvml - p.model - p.context - p.compute) / MiB, p.seq_state / MiB, before.total / MiB, loaded.process_used / MiB, gpu_layers);
                jf << buf << std::endl;
            }
        }
    }
    // least squares: context = a * seqs + b * cells + c
    if (pts.size() >= 3) {
        double S[3][4] = {};
        for (const Point & p : pts) {
            const double x[3] = {(double) p.seqs, (double) p.seqs * p.cells_per_seq, 1.0};
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) S[i][j] += x[i] * x[j];
                S[i][3] += x[i] * p.context;
            }
        }
        for (int i = 0; i < 3; ++i) {
            int piv = i;
            for (int r = i + 1; r < 3; ++r) if (std::fabs(S[r][i]) > std::fabs(S[piv][i])) piv = r;
            for (int k = 0; k < 4; ++k) std::swap(S[i][k], S[piv][k]);
            if (std::fabs(S[i][i]) < 1e-9) continue;
            for (int r = 0; r < 3; ++r) {
                if (r == i) continue;
                const double f = S[r][i] / S[i][i];
                for (int k = i; k < 4; ++k) S[r][k] -= f * S[i][k];
            }
        }
        const double a = S[0][3] / S[0][0], bb = S[1][3] / S[1][1], c0 = S[2][3] / S[2][2];
        double worst = 0;
        for (const Point & p : pts) worst = std::max(worst, std::fabs(a * p.seqs + bb * p.seqs * p.cells_per_seq + c0 - p.context));
        std::printf("fit: context = %.2f MiB per sequence (recurrent state and per-sequence tables) + %.2f KiB per KV cell + %.1f MiB; worst residual %.1f MiB\n",
                    a / MiB, bb / 1024.0, c0 / MiB, worst / MiB);
        if (jf) {
            char buf[512];
            std::snprintf(buf, sizeof(buf), "{\"fit\":true,\"per_sequence_mib\":%.3f,\"per_cell_kib\":%.4f,\"constant_mib\":%.2f,\"worst_residual_mib\":%.2f,\"points\":%zu}",
                          a / MiB, bb / 1024.0, c0 / MiB, worst / MiB, pts.size());
            jf << buf << std::endl;
        }
    }
    llama_model_free(model);
    return 0;
}
