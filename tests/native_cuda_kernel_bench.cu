// Micro-benchmarks that need no hardware counters. Synthetic data; nothing of the model is loaded.
//   native_cuda_kernel_bench membw
//       memory throughput of the device for plain read, write and copy kernels (the reference a kernel's
//       bytes per second are compared with)
//   native_cuda_kernel_bench gdn [--hv 48] [--hk 16] [--sd 128] [--layers 36] [--half 1] [--iters 20]
//       the recurrent state update alone at 1..32 sequences, every variant of gdn_update_bench: time per launch,
//       state bytes read and written per second, and whether state and output are bit-equal to variant 0
#include "housho/native/cuda/layer.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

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

// ---- memory throughput
template <class T> __global__ void k_read(const T * src, size_t n, uint32_t * out) {
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    uint32_t s = 0;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) s += *(const uint32_t *) &src[i];
    if (s == 0x12345678u) out[blockIdx.x] = s;     // keeps the loads; practically never written
}
template <class T> __global__ void k_write(T * dst, size_t n, T v) {
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) dst[i] = v;
}
template <class T> __global__ void k_copy(T * dst, const T * src, size_t n) {
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) dst[i] = src[i];
}

template <class T> static void membw_type(const char * name, char * a, char * b, size_t bytes, uint32_t * out, int blocks) {
    const size_t n = bytes / sizeof(T);
    T v;
    memset(&v, 1, sizeof(T));
    auto time = [&](auto && launch) {
        launch();
        CK(cudaDeviceSynchronize());
        const int iters = bytes >= ((size_t) 1 << 30) ? 5 : 20;
        double best = 1e30;
        for (int i = 0; i < iters; ++i) {
            const double t0 = now();
            launch();
            CK(cudaDeviceSynchronize());
            best = std::min(best, now() - t0);
        }
        return best;
    };
    const double gib = bytes / 1073741824.0;
    const double tr = time([&] { k_read<T><<<blocks, 256>>>((const T *) a, n, out); });
    const double tw = time([&] { k_write<T><<<blocks, 256>>>((T *) b, n, v); });
    const double tc = time([&] { k_copy<T><<<blocks, 256>>>((T *) b, (const T *) a, n); });
    printf("MEMBW size_mib %.0f element %s blocks %d read_gib_s %.1f write_gib_s %.1f copy_gib_s %.1f (copy counts the bytes once; it reads and writes them)\n", bytes / 1048576.0, name,
           blocks, gib / tr, gib / tw, gib / tc);
}

static int membw() {
    const size_t big = (size_t) 4 << 30;
    char * a, * b;
    uint32_t * out;
    CK(cudaMalloc(&a, big));
    CK(cudaMalloc(&b, big));
    CK(cudaMalloc(&out, 1 << 20));
    CK(cudaMemset(a, 1, big));
    CK(cudaMemset(b, 2, big));
    for (size_t bytes : {(size_t) 2 << 20, (size_t) 16 << 20, (size_t) 64 << 20, (size_t) 512 << 20, big})
        for (int blocks : {216, 864, 3456}) {     // 2, 8 and 32 blocks of 256 threads per SM of an A100 (108 SMs)
            membw_type<uint32_t>("4B", a, b, bytes, out, blocks);
            membw_type<uint4>("16B", a, b, bytes, out, blocks);
        }
    for (size_t bytes : {(size_t) 64 << 20, big}) {
        CK(cudaMemcpy(b, a, bytes, cudaMemcpyDeviceToDevice));
        CK(cudaDeviceSynchronize());
        const double t0 = now();
        for (int i = 0; i < 5; ++i) CK(cudaMemcpy(b, a, bytes, cudaMemcpyDeviceToDevice));
        CK(cudaDeviceSynchronize());
        printf("MEMBW size_mib %.0f cudaMemcpy_device_to_device copy_gib_s %.1f\n", bytes / 1048576.0, bytes / 1073741824.0 * 5 / (now() - t0));
    }
    return 0;
}

// ---- recurrent state update
static int gdn(int argc, char ** argv) {
    int Hv = 48, Hk = 16, Sd = 128, layers = 36, half = 1, iters = 20;
    for (int i = 2; i + 1 < argc; i += 2) {
        const std::string k = argv[i];
        const int v = atoi(argv[i + 1]);
        if (k == "--hv") Hv = v;
        else if (k == "--hk") Hk = v;
        else if (k == "--sd") Sd = v;
        else if (k == "--layers") layers = v;
        else if (k == "--half") half = v;
        else if (k == "--iters") iters = v;
        else { fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
    }
    const int Nmax = 32;
    const int kd = Sd * Hk, cd = 2 * kd + Sd * Hv;
    const size_t layer_bytes = (size_t) Hv * Sd * Sd * (half ? 2 : 4), stride = layer_bytes * layers;      // one buffer: its layers contiguous, as in the engine
    printf("GDN heads %d key groups %d state %d^2 %s, %d layers, %.2f MiB per sequence and layer, %.1f MiB per sequence\n", Hv, Hk, Sd, half ? "float16" : "float32", layers,
           layer_bytes / 1048576.0, stride / 1048576.0);
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    // inputs of one step for Nmax sequences: unit keys and queries, values of unit scale
    std::vector<float> co((size_t) Nmax * cd), alpha((size_t) Nmax * Hv), beta((size_t) Nmax * Hv), dt(Hv), av(Hv);
    for (auto & v : co) v = nd(rng);
    for (int t = 0; t < Nmax; ++t)
        for (int g = 0; g < 2 * Hk; ++g) {
            float * p = &co[(size_t) t * cd + (size_t) g * Sd];
            double s = 0;
            for (int i = 0; i < Sd; ++i) s += (double) p[i] * p[i];
            for (int i = 0; i < Sd; ++i) p[i] = (float) (p[i] / std::sqrt(s));
        }
    for (auto & v : alpha) v = nd(rng);
    for (auto & v : beta) v = nd(rng);
    for (auto & v : dt) v = 0.1f * nd(rng);
    for (auto & v : av) v = -0.05f - 0.05f * std::fabs(nd(rng));
    std::vector<char> s0((size_t) Nmax * stride);
    if (half) {
        __half * p = (__half *) s0.data();
        for (size_t i = 0; i < s0.size() / 2; ++i) p[i] = __float2half(0.1f * nd(rng));
    } else {
        float * p = (float *) s0.data();
        for (size_t i = 0; i < s0.size() / 4; ++i) p[i] = 0.1f * nd(rng);
    }
    std::vector<int> rs(Nmax), rl(Nmax, 1), rb(Nmax);
    for (int i = 0; i < Nmax; ++i) rs[i] = i, rb[i] = i;
    float * d_co, * d_alpha, * d_beta, * d_dt, * d_a, * d_o;
    char * d_state;
    int * d_rs, * d_rl, * d_rb;
    CK(cudaMalloc(&d_co, co.size() * 4));
    CK(cudaMalloc(&d_alpha, alpha.size() * 4));
    CK(cudaMalloc(&d_beta, beta.size() * 4));
    CK(cudaMalloc(&d_dt, Hv * 4));
    CK(cudaMalloc(&d_a, Hv * 4));
    CK(cudaMalloc(&d_o, (size_t) Nmax * Sd * Hv * 4));
    CK(cudaMalloc(&d_state, s0.size()));
    CK(cudaMalloc(&d_rs, Nmax * 4));
    CK(cudaMalloc(&d_rl, Nmax * 4));
    CK(cudaMalloc(&d_rb, Nmax * 4));
    CK(cudaMemcpy(d_co, co.data(), co.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_alpha, alpha.data(), alpha.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_beta, beta.data(), beta.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dt, dt.data(), Hv * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_a, av.data(), Hv * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_rs, rs.data(), Nmax * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_rl, rl.data(), Nmax * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_rb, rb.data(), Nmax * 4, cudaMemcpyHostToDevice));
    auto step = [&](int variant, int n) {      // one decode step's worth: every layer once, each on its own part of the buffers
        for (int l = 0; l < layers; ++l) {
            GdnBenchArgs a{d_co, d_alpha, d_beta, d_dt, d_a, d_state + (size_t) l * layer_bytes, stride, half, d_rs, d_rl, d_rb, n, Sd, Hk, Hv, d_o};
            gdn_update_bench(variant, a);
        }
    };
    int fail = 0;
    // 1. results: three steps from the same state; state and last output against variant 0, bitwise
    std::vector<char> ref_state, st(s0.size());
    std::vector<float> ref_o, o((size_t) Nmax * Sd * Hv);
    for (int v = 0; gdn_update_bench_name(v); ++v) {
        CK(cudaMemcpy(d_state, s0.data(), s0.size(), cudaMemcpyHostToDevice));
        for (int k = 0; k < 3; ++k) step(v, Nmax);
        CK(cudaMemcpy(st.data(), d_state, st.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(o.data(), d_o, o.size() * 4, cudaMemcpyDeviceToHost));
        if (v == 0) { ref_state = st; ref_o = o; }
        size_t ds = 0, dout = 0;
        const size_t es = half ? 2 : 4;
        for (size_t i = 0; i < st.size(); i += es) ds += memcmp(&st[i], &ref_state[i], es) != 0;
        double mo = 0;
        for (size_t i = 0; i < o.size(); ++i) {
            dout += memcmp(&o[i], &ref_o[i], 4) != 0;
            mo = std::max(mo, (double) std::fabs(o[i] - ref_o[i]));
        }
        const bool changed = memcmp(st.data(), s0.data(), st.size()) != 0;
        printf("GDNCHECK variant %d \"%s\" state_values %zu differ_from_variant0 %zu output_values %zu differ %zu max_abs_output_diff %.3g state_changed_by_steps %d\n", v,
               gdn_update_bench_name(v), st.size() / es, ds, o.size(), dout, mo, (int) changed);
        if (!changed) fail++;
    }
    // 2. time
    CK(cudaMemcpy(d_state, s0.data(), s0.size(), cudaMemcpyHostToDevice));
    for (int n : {1, 2, 4, 8, 16, 32})
        for (int v = 0; gdn_update_bench_name(v); ++v) {
            for (int k = 0; k < 3; ++k) step(v, n);
            CK(cudaDeviceSynchronize());
            std::vector<double> ts;
            for (int k = 0; k < iters; ++k) {
                const double t0 = now();
                step(v, n);
                CK(cudaDeviceSynchronize());
                ts.push_back(now() - t0);
            }
            std::sort(ts.begin(), ts.end());
            const double med = ts[ts.size() / 2], us = med / layers * 1e6;
            const double rw = 2.0 * n * layer_bytes * (v == 1 ? 1.5 : 1.0);     // variant 1 reads the state twice
            printf("GDN variant %d sequences %2d us_per_launch %8.1f ms_per_step_%d_layers %7.3f min_ms %7.3f max_ms %7.3f state_bytes_moved_mib_per_launch %6.1f gib_s %6.1f us_per_sequence %6.1f\n",
                   v, n, us, layers, med * 1e3, ts.front() * 1e3, ts.back() * 1e3, rw / 1048576.0, rw / 1073741824.0 / (med / layers), us / n);
        }
    return fail;
}

int main(int argc, char ** argv) {
    if (argc >= 2 && !strcmp(argv[1], "membw")) return membw();
    if (argc >= 2 && !strcmp(argv[1], "gdn")) return gdn(argc, argv);
    fprintf(stderr, "usage: native_cuda_kernel_bench membw | gdn [options]\n");
    return 2;
}
