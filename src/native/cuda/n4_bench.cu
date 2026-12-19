// First native CUDA building block, measured before anything is built on it:
// Y[B x rows] = W[rows x cols] * X[B x cols] with W in the N4 layout (4-bit codes, one
// float32 scale per 32 values, 16-entry table), i.e. one expert matrix applied to the B
// tokens that were routed to it.
//
// Kernels compared, same weights and inputs:
//   fused_v0     N4 decoded inside the kernel, float32 products, one block per output row
//   cublas_f32   weights decoded once to float32, cublasSgemm
//   cublas_f16   weights decoded once to float16, cublasGemmEx on Tensor Cores, float32 result
// Correctness: every result against the CPU decode with float64 accumulation.
//
//   native_cuda_n4_bench model.gguf [tensor] [expert]
#include "housho/native/layout.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

using namespace housho::native;

#define CK(x)                                                                                     \
    do {                                                                                          \
        cudaError_t e_ = (x);                                                                     \
        if (e_ != cudaSuccess) {                                                                  \
            fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
            exit(1);                                                                              \
        }                                                                                         \
    } while (0)

// One block per output row. The row is decoded once into shared memory, then thread b
// accumulates the product with input b. cols <= 4096, B <= blockDim.x.
__global__ void n4_gemm_v0(const uint8_t * codes, const float * scales, const float * table, const float * x, float * y, int rows, int cols, int B) {
    extern __shared__ float w[];
    const int r = blockIdx.x;
    const uint8_t * rc = codes + (size_t) r * (cols / 2);
    const float * rs = scales + (size_t) r * (cols / 32);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        const unsigned c = (rc[i >> 1] >> (4 * (i & 1))) & 0xf;
        w[i] = rs[i >> 5] * table[c];
    }
    __syncthreads();
    for (int b = threadIdx.x; b < B; b += blockDim.x) {
        const float * xb = x + (size_t) b * cols;
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (int i = 0; i < cols; i += 4) {
            a0 += w[i] * xb[i];
            a1 += w[i + 1] * xb[i + 1];
            a2 += w[i + 2] * xb[i + 2];
            a3 += w[i + 3] * xb[i + 3];
        }
        y[(size_t) b * rows + r] = (a0 + a1) + (a2 + a3);
    }
}

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char ** argv) {
    if (argc < 2) return 2;
    const std::string tname = argc > 2 ? argv[2] : "blk.0.ffn_up_exps.weight";
    const int expert = argc > 3 ? atoi(argv[3]) : 7;
    Gguf g(argv[1]);
    const GTensor & t = g.get(tname);
    const int cols = (int) t.dim(0), rows = (int) t.dim(1);
    const uint64_t first = (uint64_t) expert * rows * cols, n = (uint64_t) rows * cols;
    const N4Tensor n4 = to_n4(t, first, n);
    std::vector<float> wf(n);
    dequantize(t, first, n, wf.data());
    printf("%s expert %d: %d x %d, %s; N4 %.2f MiB, float16 %.2f MiB, float32 %.2f MiB\n", tname.c_str(), expert, rows, cols, gtype_name(t.type),
           n4.bytes() / 1048576.0, n * 2 / 1048576.0, n * 4 / 1048576.0);

    const int Bmax = 128;
    std::mt19937 rng(1);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) Bmax * cols);
    for (auto & v : x) v = nd(rng);
    // CPU result, float64 accumulation
    std::vector<double> yref((size_t) Bmax * rows);
    #pragma omp parallel for
    for (int b = 0; b < Bmax; ++b)
        for (int r = 0; r < rows; ++r) {
            double a = 0;
            for (int i = 0; i < cols; ++i) a += (double) wf[(size_t) r * cols + i] * x[(size_t) b * cols + i];
            yref[(size_t) b * rows + r] = a;
        }
    double ymax = 0;
    for (double v : yref) ymax = std::max(ymax, std::fabs(v));

    uint8_t * d_codes;
    float *d_scales, *d_table, *d_x, *d_y, *d_wf;
    __half * d_wh, *d_xh;
    float tab[16];
    for (int i = 0; i < 16; ++i) tab[i] = n4.table[i];
    std::vector<__half> wh(n), xh(x.size());
    for (size_t i = 0; i < n; ++i) wh[i] = __float2half(wf[i]);
    for (size_t i = 0; i < x.size(); ++i) xh[i] = __float2half(x[i]);
    CK(cudaMalloc(&d_codes, n4.codes.size()));
    CK(cudaMalloc(&d_scales, n4.scales.size() * 4));
    CK(cudaMalloc(&d_table, 64));
    CK(cudaMalloc(&d_x, x.size() * 4));
    CK(cudaMalloc(&d_y, (size_t) Bmax * rows * 4));
    CK(cudaMalloc(&d_wf, n * 4));
    CK(cudaMalloc(&d_wh, n * 2));
    CK(cudaMalloc(&d_xh, x.size() * 2));
    CK(cudaMemcpy(d_codes, n4.codes.data(), n4.codes.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_scales, n4.scales.data(), n4.scales.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_table, tab, 64, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wf, wf.data(), n * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wh, wh.data(), n * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_xh, xh.data(), x.size() * 2, cudaMemcpyHostToDevice));
    cublasHandle_t h;
    cublasCreate(&h);

    std::vector<float> y((size_t) Bmax * rows);
    auto err = [&](int B) {
        CK(cudaMemcpy(y.data(), d_y, (size_t) B * rows * 4, cudaMemcpyDeviceToHost));
        double e = 0;
        for (size_t i = 0; i < (size_t) B * rows; ++i) e = std::max(e, std::fabs(y[i] - yref[i]));
        return e / ymax;
    };
    printf("\n%5s | %-28s | %-28s | %-28s\n", "B", "fused_v0  us   rel.err", "cublas_f32  us   rel.err", "cublas_f16(TC)  us   rel.err");
    const float one = 1.0f, zero = 0.0f;
    for (int B : {1, 2, 4, 8, 16, 32, 64, 128}) {
        double us[3], er[3];
        for (int k = 0; k < 3; ++k) {
            auto run = [&] {
                if (k == 0) {
                    n4_gemm_v0<<<rows, 128, cols * sizeof(float)>>>(d_codes, d_scales, d_table, d_x, d_y, rows, cols, B);
                } else if (k == 1) {
                    // W is row-major rows x cols = column-major cols x rows; Y(rows x B) = W^T X
                    cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, rows, B, cols, &one, d_wf, cols, d_x, cols, &zero, d_y, rows);
                } else {
                    cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, rows, B, cols, &one, d_wh, CUDA_R_16F, cols, d_xh, CUDA_R_16F, cols, &zero, d_y, CUDA_R_32F, rows,
                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                }
            };
            for (int i = 0; i < 20; ++i) run();
            CK(cudaDeviceSynchronize());
            const int iters = 300;
            const double t0 = now();
            for (int i = 0; i < iters; ++i) run();
            CK(cudaDeviceSynchronize());
            us[k] = (now() - t0) / iters * 1e6;
            er[k] = err(B);
        }
        printf("%5d | %12.1f  %10.2e   | %12.1f  %10.2e   | %12.1f  %10.2e\n", B, us[0], er[0], us[1], er[1], us[2], er[2]);
    }
    return 0;
}
