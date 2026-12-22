// Decode speed of the Glimmer engine: B sequences prefilled to `ctx` positions, then `steps` decode steps of B tokens.
//   CUDA_VISIBLE_DEVICES=4 glimmer_decode_bench <checkpoint dir> <batch> <ctx> [--int4] [--steps N]
#include "housho/native/cuda/glimmer_gpu.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

using namespace housho::native;
using namespace housho::native::cuda;

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <checkpoint dir> <batch> <ctx> [--int4] [--steps N]\n", argv[0]);
        return 2;
    }
    try {
        const int B = atoi(argv[2]), ctx = atoi(argv[3]);
        int steps = 30;
        GlimmerGpu::Options opt;
        for (int i = 4; i < argc; ++i) {
            if (!strcmp(argv[i], "--int4")) opt.int4 = true;
            else if (!strcmp(argv[i], "--steps") && i + 1 < argc) steps = atoi(argv[++i]);
        }
        opt.n_seq = B;
        opt.ctx_max = ctx + steps + 8;
        opt.max_tokens = 512;
        SafeTensors st(argv[1]);
        GlimmerGpu gpu(st, opt);
        // fill every sequence with `ctx` tokens (a repeating pattern: only the shape matters here)
        for (int s = 0; s < B; ++s)
            for (int from = 0; from < ctx; from += opt.max_tokens) {
                std::vector<GlimmerItem> it;
                for (int p = from; p < std::min(ctx, from + opt.max_tokens); ++p) it.push_back({1000 + (p * 37 + s) % 5000, p, s, false});
                gpu.step(it);
            }
        double sum = 0;
        for (int k = 0; k < steps; ++k) {
            std::vector<GlimmerItem> it;
            for (int s = 0; s < B; ++s) it.push_back({1000 + (k * 11 + s) % 5000, ctx + k, s, true});
            gpu.step(it);
            if (k >= 3) sum += gpu.last_step_ms();     // the first steps build the graphs
        }
        const double ms = sum / (steps - 3);
        printf("%s batch %d ctx %d: %.2f ms/step, %.1f tok/s (GPU %.1f GB)\n", opt.int4 ? "INT4" : "BF16", B, ctx, ms, B * 1000.0 / ms, gpu.device_bytes() / 1e9);
        return 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
