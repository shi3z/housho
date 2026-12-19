// Steady decode steps of the whole model at a given batch size and context length, bracketed with
// cudaProfilerStart/Stop so that Nsight Systems (--capture-range=cudaProfilerApi) records only them.
//   native_cuda_profile <model.gguf> <tokens.txt> --batch B --context L [--steps S]
// One sequence is prefilled to L positions and forked B-1 times (pages are shared, every sequence then appends
// to pages of its own), so a long context costs one prefill and not B. Exit status 3: out of memory.
#include "housho/native/cuda/model.h"
#include "housho/native/gguf.h"

#include <cuda_profiler_api.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

using namespace housho::native;
using namespace housho::native::cuda;

int main(int argc, char ** argv) {
    if (argc < 3) return 2;
    int B = 16, L = 512, S = 40;
    for (int i = 3; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--batch") B = atoi(argv[i + 1]);
        else if (a == "--context") L = atoi(argv[i + 1]);
        else if (a == "--steps") S = atoi(argv[i + 1]);
    }
    std::vector<int32_t> toks;
    {
        std::ifstream f(argv[2]);
        int t;
        while (f >> t) toks.push_back(t);
    }
    if (toks.empty()) return 2;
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
        QwenGpu gpu(g, eo);
        std::printf("batch %d, context %d, %d measured steps; %d KV pages\nVRAM allocated by the engine:\n%s", B, L, S, eo.kv_pages, gpu.vram().table().c_str());
        std::vector<int32_t> am;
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
        for (int b = 1; b < B; ++b) gpu.fork(0, b);
        std::vector<int32_t> cur(B, am.empty() ? toks[0] : am[0]);
        std::vector<int> slots(B);
        for (int b = 0; b < B; ++b) slots[b] = b, cur[b] = toks[(L + b) % toks.size()];   // different continuations
        for (int i = 0; i < 4; ++i) {                            // private state copies, page copies, warm-up
            gpu.step(cur, slots, &am);
            cur = am;
        }
        gpu.synchronize();
        const size_t h2d0 = gpu.h2d_input_bytes;
        cudaProfilerStart();
        t0 = now();
        for (int i = 0; i < S; ++i) {
            gpu.step(cur, slots, &am);
            cur = am;
        }
        gpu.synchronize();
        const double dt = now() - t0;
        cudaProfilerStop();
        std::printf("RESULT batch %d context %d steps %d ms_per_step %.3f tok_s %.1f h2d_bytes_per_step %.0f kv_pages_free %d\n", B, L, S, dt / S * 1e3, B * S / dt,
                    (double) (gpu.h2d_input_bytes - h2d0) / S, gpu.kv_pages_free());
    } catch (const std::exception & e) {
        const std::string m = e.what();
        std::printf("RESULT batch %d context %d FAILED %s\n", B, L, m.c_str());
        return m.find("memory") != std::string::npos || m.find("alloc") != std::string::npos ? 3 : 1;
    }
    return 0;
}
