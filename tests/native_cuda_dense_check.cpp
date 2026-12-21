// Q8_0 dense Tensor Core product against float64 on the CPU, batch invariance, and time.
//   native_cuda_dense_check model.gguf tensor [tensor ...]
#include "housho/native/cuda/dense.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace housho::native;
using namespace housho::native::cuda;

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
#define CK(x)                                                        \
    do {                                                             \
        cudaError_t e_ = (x);                                        \
        if (e_ != cudaSuccess) {                                     \
            fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); \
            exit(1);                                                 \
        }                                                            \
    } while (0)

int main(int argc, char ** argv) {
    if (argc < 3) return 2;
    Gguf g(argv[1]);
    const int Tmax = 128;
    int fail = 0;
    for (int a = 2; a < argc; ++a) {
        const GTensor & t = g.get(argv[a]);
        const Q8Mat m = q8_upload(t);
        const int rows = m.rows, cols = m.cols;
        printf("\n%s: %d x %d Q8_0, %.1f MiB on the GPU (%.1f MiB in the file)\n", argv[a], rows, cols, m.bytes / 1048576.0, t.nbytes / 1048576.0);
        std::mt19937 rng(5);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> x((size_t) Tmax * cols);
        for (auto & v : x) v = nd(rng);
        std::vector<__half> xh(x.size());
        for (size_t i = 0; i < x.size(); ++i) xh[i] = __float2half(x[i]);
        __half * d_xh;
        float * d_y;
        CK(cudaMalloc(&d_xh, xh.size() * 2));
        CK(cudaMalloc(&d_y, (size_t) Tmax * rows * 4));
        auto run = [&](const std::vector<int> & idx) {
            std::vector<__half> b(idx.size() * (size_t) cols);
            for (size_t i = 0; i < idx.size(); ++i) memcpy(&b[i * cols], &xh[(size_t) idx[i] * cols], (size_t) cols * 2);
            CK(cudaMemcpy(d_xh, b.data(), b.size() * 2, cudaMemcpyHostToDevice));
            q8_forward(m, d_xh, (int) idx.size(), d_y);
            std::vector<float> y(idx.size() * (size_t) rows);
            CK(cudaMemcpy(y.data(), d_y, y.size() * 4, cudaMemcpyDeviceToHost));
            return y;
        };
        // correctness on 4 tokens, all rows; reference uses the float16-rounded activations
        // (isolates the kernel's own error) and the float32 ones (total error)
        std::vector<float> w((size_t) rows * cols);
        dequantize(t, 0, w.size(), w.data());
        std::vector<std::vector<float>> solo(Tmax);
        double e_kernel = 0, e_total = 0;
        for (int tk = 0; tk < Tmax; ++tk) solo[tk] = run({tk});
        for (int tk : {0, 37, 90, 127}) {
            double ymax = 0, ek = 0, et = 0;
#pragma omp parallel for reduction(max : ymax, ek, et)
            for (int r = 0; r < rows; ++r) {
                double s32 = 0, s16 = 0;
                for (int i = 0; i < cols; ++i) {
                    s32 += (double) w[(size_t) r * cols + i] * x[(size_t) tk * cols + i];
                    s16 += (double) w[(size_t) r * cols + i] * (double) __half2float(xh[(size_t) tk * cols + i]);
                }
                ymax = std::max(ymax, std::fabs(s32));
                ek = std::max(ek, std::fabs(s16 - solo[tk][r]));
                et = std::max(et, std::fabs(s32 - solo[tk][r]));
            }
            e_kernel = std::max(e_kernel, ek / ymax);
            e_total = std::max(e_total, et / ymax);
        }
        printf("  max relative error vs float64: %.2e with the same float16 activations, %.2e vs float32 activations\n", e_kernel, e_total);
        long cmp = 0, bad = 0;
        for (int trial = 0; trial < 20; ++trial) {
            const int T = 1 + (int) (rng() % Tmax);
            std::vector<int> idx(T);
            for (auto & v : idx) v = (int) (rng() % Tmax);
            const auto y = run(idx);
            for (int i = 0; i < T; ++i) {
                ++cmp;
                bad += memcmp(&y[(size_t) i * rows], solo[idx[i]].data(), (size_t) rows * 4) != 0;
            }
        }
        printf("  batch invariance: %ld token results in 20 random batches vs the token alone, bitwise: %ld differ\n", cmp, bad);
        fail += bad != 0;
        {   // a hash of stored results for batches of 1 .. 40 tokens: compared between HOUSHO_Q8_NB settings (must be equal)
            uint64_t h = 1469598103934665603ull;
            for (int T : {1, 3, 4, 8, 9, 16, 17, 24, 25, 32, 40}) {
                std::vector<int> idx(T);
                for (int i = 0; i < T; ++i) idx[i] = (i * 7 + T) % Tmax;
                const auto y = run(idx);
                const unsigned char * b = (const unsigned char *) y.data();
                for (size_t i = 0; i < y.size() * 4; ++i) h = (h ^ b[i]) * 1099511628211ull;
            }
            printf("  HASH %s q8_nb %s results_hash %016llx\n", argv[a], getenv("HOUSHO_Q8_NB") ? getenv("HOUSHO_Q8_NB") : "default", (unsigned long long) h);
        }
        printf("  %7s %10s %12s %14s\n", "tokens", "ms/launch", "us/token", "GB/s weights");
        for (int T : {1, 4, 8, 16, 24, 32, 64, 128}) {
            for (int i = 0; i < 10; ++i) q8_forward(m, d_xh, T, d_y);
            CK(cudaDeviceSynchronize());
            const int iters = 200;
            const double ts = now();
            for (int i = 0; i < iters; ++i) q8_forward(m, d_xh, T, d_y);
            CK(cudaDeviceSynchronize());
            const double ms = (now() - ts) / iters * 1e3;
            printf("  TIME %s q8_nb %s %7d %10.4f %12.2f %14.1f\n", argv[a], getenv("HOUSHO_Q8_NB") ? getenv("HOUSHO_Q8_NB") : "default", T, ms, ms * 1e3 / T, (double) m.bytes * ((T + 31) / 32) / (ms * 1e-3) / 1e9);
        }
        cudaFree(d_xh), cudaFree(d_y), cudaFree(m.tiles);
    }
    return fail;
}
