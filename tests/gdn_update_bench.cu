// Micro-benchmark of the recurrent ("gated delta net") state update alone, to find what bounds it. Standalone: the
// engine is not changed; the two engine kernels are called through gdn_update_bench() (layer.h), every other variant
// lives in this file.
//
//   gdn_update_bench [--batch 8,16,32] [--layers 36] [--reps 30] [--warm 3] [--check-steps 2] [--hv 48] [--hk 16]
//                    [--sd 128] [--k 4] [--bufs <n>] [--scatter 0|1] [--extra-kib 0] [--only <id,id,...>]
//
// The update of one value head h of one sequence (state S[i][j], Sd x Sd float16, element (i, j) at [h][i][j]; key k,
// query q, value v of the step; g = exp(softplus(alpha + dt_h) * a_h), b = sigmoid(beta)), per column j, i ascending:
//   sk_j  = sum_i fma(S[i][j] * g, k[i], sk_j)                         sequential over i, float32
//   d_j   = (v[j] - sk_j) * b
//   n     = fma(S[i][j], g, k[i] * d_j)                                float32
//   S[i][j] <- float16(n)                                              the only rounding to float16
//   o[j]  = sum_i fma(n * q[i], 1/sqrt(Sd), o[j])                      sequential over i, with n before rounding
// The contractions (which product is fused) are the ones in the SASS of the engine's kernels; they are written out
// here with fmaf / __fmul_rn so that the variants do not depend on the compiler choosing them again.
//
// State layout as in the engine (model.cu): one arena of <bufs> buffers of `stride` bytes; a buffer holds, layer after
// layer, the convolution window ((K-1) * conv_dim float32, rounded up to 256 bytes) and the matrices (Hv * Sd * Sd
// float16, rounded up to 256). A layer's kernel gets the arena pointer plus that layer's offset, the stride and the
// buffer index of every sequence, so the 1.5 MiB it touches per sequence are `stride` (58 MiB) apart.
//
// Variants (id: what it is). "ms" is one decode step's worth: all layers, B sequences. Traffic counts every state
// byte once read and once written. MATCH = state of all buffers and outputs of all layers bit-equal to v0 after
// --check-steps steps from the same state.
//   v0    engine default: k_gdn_update_run, column copied to a 512-byte thread-local array (LDL/STL per element)
//   v0d   engine HOUSHO_GDN_DIRECT: k_gdn_update, state read twice from global memory, no local copy
//   v1a   memory only, access pattern of v0d (2 reads + 1 write per element, 16-bit, one column per thread)
//   v1b   memory only, 1 read + 1 write per element, 16-bit, one column per thread
//   v1c   memory only, 2 reads + 1 write, 64-bit loads (4 columns per thread)
//   v1d   memory only, in place, 16 bytes per thread, linear (streaming floor of read + write in place)
//   v1e   copy kernel state -> scratch, 16 bytes per thread (memcpy-style floor)
//   v1f   cudaMemcpyAsync device to device, one call per (layer, sequence): includes the cost of the calls
//   v2    2 columns per thread (32-bit loads): a warp reads and writes exactly one aligned 128-byte line per instruction
//         (v0/v0d: 64 bytes per warp instruction, two warps share every line)
//   v3a   4 columns per thread (64-bit loads), one warp per (sequence, head)
//   v3b   8 columns per thread (128-bit loads), 16 threads per (sequence, head)
//   v4*   work assignment: the same kernels with P (sequence, head) units per block, flattened grid
//   v6a/b second pass from shared memory instead of global (state staged as float16 bits, 32 KiB per block), 1 and 4
//         columns per thread: one global read per element as in v0, no thread-local memory
//   v5    (no variant) see the note printed at the end: the per-column chains cannot be shortened bit-identically
#include "housho/native/cuda/layer.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

using namespace housho::native::cuda;

#define CK(x)                                                                                                          \
    do {                                                                                                               \
        cudaError_t e_ = (x);                                                                                          \
        if (e_ != cudaSuccess) {                                                                                       \
            fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);                   \
            exit(1);                                                                                                   \
        }                                                                                                              \
    } while (0)

namespace {

// copies of layer.cu
__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

__device__ __forceinline__ float h2f(unsigned short bits) {
    __half_raw r;
    r.x = bits;
    return __half2float(__half(r));
}
__device__ __forceinline__ unsigned short f2h(float v) { return static_cast<__half_raw>(__float2half(v)).x; }

// W float16 values (2 W bytes, aligned to 2 W) in one load / store
template <int W> __device__ __forceinline__ void ld(const char * p, unsigned short * x) {
    if constexpr (W == 1) {
        x[0] = *(const unsigned short *) p;
    } else if constexpr (W == 2) {
        const unsigned int v = *(const unsigned int *) p;
        x[0] = (unsigned short) v, x[1] = (unsigned short) (v >> 16);
    } else if constexpr (W == 4) {
        const unsigned long long v = *(const unsigned long long *) p;
        for (int k = 0; k < 4; ++k) x[k] = (unsigned short) (v >> (16 * k));
    } else {
        const uint4 v = *(const uint4 *) p;
        x[0] = (unsigned short) v.x, x[1] = (unsigned short) (v.x >> 16), x[2] = (unsigned short) v.y, x[3] = (unsigned short) (v.y >> 16);
        x[4] = (unsigned short) v.z, x[5] = (unsigned short) (v.z >> 16), x[6] = (unsigned short) v.w, x[7] = (unsigned short) (v.w >> 16);
    }
}
template <int W> __device__ __forceinline__ void st(char * p, const unsigned short * x) {
    if constexpr (W == 1) {
        *(unsigned short *) p = x[0];
    } else if constexpr (W == 2) {
        *(unsigned int *) p = (unsigned int) x[0] | ((unsigned int) x[1] << 16);
    } else if constexpr (W == 4) {
        unsigned long long v = 0;
        for (int k = 0; k < 4; ++k) v |= (unsigned long long) x[k] << (16 * k);
        *(unsigned long long *) p = v;
    } else {
        uint4 v;
        v.x = (unsigned int) x[0] | ((unsigned int) x[1] << 16), v.y = (unsigned int) x[2] | ((unsigned int) x[3] << 16);
        v.z = (unsigned int) x[4] | ((unsigned int) x[5] << 16), v.w = (unsigned int) x[6] | ((unsigned int) x[7] << 16);
        *(uint4 *) p = v;
    }
}

enum { M_MATH = 0, M_STAGE = 1, M_MEM2 = 2, M_MEM1 = 3 };

// The update with W adjacent columns per thread and P (sequence, head) units per block: Sd / W threads per unit,
// P * Sd / W threads per block, grid ceil(n * Hv / P). Per column the operations and their order are those of the
// engine's kernels. W = 1, P = 1, M_MATH is k_gdn_update itself.
// M_STAGE (P = 1): the first pass copies the float16 bits to shared memory, the second pass reads them from there.
// M_MEM2 / M_MEM1: the loads and stores only (2 reads + 1 write, or 1 read + 1 write, per element), no arithmetic;
// mx (0 at run time) keeps the compiler from dropping the store. Shared memory is sized at launch (8 P Sd bytes for
// the keys and queries, as little per unit as the engine's kernels reserve), so it does not limit the blocks per SM.
template <int W, int MODE>
__global__ void k_var(const float * co, const float * alpha, const float * beta, const float * dt, const float * a, char * state, size_t stride, const int * slots, int Sd,
                      int Hk, int Hv, int P, int n, int mx, float * o) {
    extern __shared__ __align__(16) float sh[];   // keys [P][Sd], queries [P][Sd], then (M_STAGE) Sd * Sd float16 bits
    float * kh = sh, * qh = sh + P * Sd;
    char * stage = (char *) (sh + 2 * P * Sd);
    const int tpu = Sd / W, lu = threadIdx.x / tpu, u = blockIdx.x * P + lu, j0 = (threadIdx.x - lu * tpu) * W;
    const bool live = u < n * Hv;
    const int h = live ? u % Hv : 0, t = live ? u / Hv : 0;
    const int kd = Sd * Hk, cd = 2 * kd + Sd * Hv;
    const float * c = co + (size_t) t * cd;
    char * S = state + (size_t) slots[t] * stride + ((size_t) h * Sd * Sd + j0) * 2;
    const size_t rs = (size_t) Sd * 2;        // bytes from row i to row i + 1
    unsigned short x[W];
    if constexpr (MODE == M_MEM2 || MODE == M_MEM1) {
        if (!live) return;
        unsigned int xr = 0;
        if constexpr (MODE == M_MEM2) {
            for (int i = 0; i < Sd; ++i) {
                ld<W>(S + i * rs, x);
                for (int k = 0; k < W; ++k) xr ^= x[k];
            }
        }
        for (int i = 0; i < Sd; ++i) {
            ld<W>(S + i * rs, x);
            for (int k = 0; k < W; ++k) x[k] ^= (unsigned short) mx;
            st<W>(S + i * rs, x);
        }
        if constexpr (MODE == M_MEM2) o[(size_t) t * Sd * Hv + h * Sd + j0] = (float) xr;
        return;
    } else {
        float * khu = kh + lu * Sd, * qhu = qh + lu * Sd;
        if (live)
            for (int k = 0; k < W; ++k) {
                qhu[j0 + k] = c[(h % Hk) * Sd + j0 + k];
                khu[j0 + k] = c[kd + (h % Hk) * Sd + j0 + k];
            }
        __syncthreads();
        if (!live) return;
        float vj[W], sk[W], acc[W], dj[W];
        for (int k = 0; k < W; ++k) vj[k] = c[2 * kd + h * Sd + j0 + k], sk[k] = 0, acc[k] = 0;
        const float g = expf(softplusf(alpha[t * Hv + h] + dt[h]) * a[h]);
        const float b = sigmoidf(beta[t * Hv + h]);
        const float qscale = 1.0f / sqrtf((float) Sd);
        for (int i = 0; i < Sd; ++i) {
            ld<W>(S + i * rs, x);
            if constexpr (MODE == M_STAGE) st<W>(stage + ((size_t) i * Sd + j0) * 2, x);
            const float kk = khu[i];
            for (int k = 0; k < W; ++k) sk[k] = fmaf(__fmul_rn(h2f(x[k]), g), kk, sk[k]);
        }
        for (int k = 0; k < W; ++k) dj[k] = __fmul_rn(__fsub_rn(vj[k], sk[k]), b);
        for (int i = 0; i < Sd; ++i) {
            if constexpr (MODE == M_STAGE) ld<W>(stage + ((size_t) i * Sd + j0) * 2, x);
            else ld<W>(S + i * rs, x);
            const float kk = khu[i], qq = qhu[i];
            for (int k = 0; k < W; ++k) {
                const float v = fmaf(h2f(x[k]), g, __fmul_rn(kk, dj[k]));
                x[k] = f2h(v);
                acc[k] = fmaf(__fmul_rn(v, qq), qscale, acc[k]);
            }
            st<W>(S + i * rs, x);
        }
        for (int k = 0; k < W; ++k) o[(size_t) t * Sd * Hv + h * Sd + j0 + k] = acc[k];
    }
}

// in place, linear, 16 bytes per thread; grid (ceil(bytes / 16 / block), n)
__global__ void k_stream(char * state, size_t stride, const int * slots, size_t bytes, int mx) {
    const size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (e * 16 >= bytes) return;
    uint4 * p = (uint4 *) (state + (size_t) slots[blockIdx.y] * stride) + e;
    uint4 v = *p;
    v.x ^= (unsigned int) mx;
    *p = v;
}
// state -> scratch, 16 bytes per thread
__global__ void k_copy(const char * state, size_t stride, const int * slots, size_t bytes, char * dst) {
    const size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (e * 16 >= bytes) return;
    ((uint4 *) (dst + (size_t) blockIdx.y * bytes))[e] = ((const uint4 *) (state + (size_t) slots[blockIdx.y] * stride))[e];
}

__device__ __forceinline__ unsigned int mix32(unsigned long long z) {
    z += 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return (unsigned int) ((z ^ (z >> 31)) >> 32);
}
// every 16-bit value of the arena: float16 of a uniform value in [-0.25, 0.25)
__global__ void k_fill(unsigned short * p, size_t n) {
    for (size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x; e < n; e += (size_t) gridDim.x * blockDim.x)
        p[e] = f2h(((float) (mix32(e) >> 8) * (1.0f / 16777216.0f) - 0.5f) * 0.5f);
}
// number of 16-bit values that differ
__global__ void k_diff16(const unsigned short * x, const unsigned short * y, size_t n, unsigned long long * count) {
    unsigned long long c = 0;
    for (size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x; e < n; e += (size_t) gridDim.x * blockDim.x) c += x[e] != y[e];
    if (c) atomicAdd(count, c);
}

struct Rng {
    uint64_t s;
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    float uni() { return (float) ((next() >> 40) * (1.0 / 16777216.0) * 2.0 - 1.0); } // [-1, 1)
};

template <class T> T * dmalloc(size_t n) {
    T * p;
    CK(cudaMalloc(&p, n * sizeof(T)));
    return p;
}
template <class T> T * dupload(const std::vector<T> & v) {
    T * p = dmalloc<T>(v.size());
    CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
size_t up256(size_t n) { return (n + 255) / 256 * 256; }

struct Variant {
    std::string id, name;
    bool checked;                          // a candidate (same math): compared with v0
    std::function<void(int layer)> launch; // one layer, all sequences
};

struct Cfg {
    int Hv = 48, Hk = 16, Sd = 128, K = 4, layers = 36, reps = 30, warm = 3, check_steps = 2, bufs = 0, scatter = 0;
    size_t extra = 0;
    std::vector<std::string> only;
};

unsigned long long diff16(const void * x, const void * y, size_t bytes, unsigned long long * d_count) {
    CK(cudaMemset(d_count, 0, 8));
    k_diff16<<<4096, 256>>>((const unsigned short *) x, (const unsigned short *) y, bytes / 2, d_count);
    unsigned long long c = 0;
    CK(cudaMemcpy(&c, d_count, 8, cudaMemcpyDeviceToHost));
    return c;
}

int run_batch(const Cfg & cf, int n) {
    const int Hv = cf.Hv, Hk = cf.Hk, Sd = cf.Sd, layers = cf.layers;
    const int kd = Sd * Hk, cd = 2 * kd + Sd * Hv;
    const int nb = std::max(cf.bufs, n);
    const size_t conv_bytes = up256((size_t) (cf.K - 1) * cd * 4), layer_bytes = (size_t) Hv * Sd * Sd * 2, lb = up256(layer_bytes);
    std::vector<size_t> off_s(layers);
    size_t stride = 0;
    for (int l = 0; l < layers; ++l) stride += conv_bytes, off_s[l] = stride, stride += lb;
    stride += up256(cf.extra);
    const size_t arena = (size_t) nb * stride;
    printf("GDNB_SETUP sequences %d buffers %d heads %d key_groups %d state %dx%d float16 layers %d stride_mib %.2f state_mib_per_seq_layer %.3f arena_mib %.0f (x3: work, start, reference)\n",
           n, nb, Hv, Hk, Sd, Sd, layers, stride / 1048576.0, layer_bytes / 1048576.0, arena / 1048576.0);

    // buffer of each sequence: the engine hands out buffers 0, 1, ... to new sequences; --scatter 1 spreads them over the arena
    std::vector<int> slots(n), rs(n), rl(n, 1);
    {
        std::vector<int> order(nb);
        for (int i = 0; i < nb; ++i) order[i] = i;
        if (cf.scatter) {
            Rng r{77};
            for (int i = nb - 1; i > 0; --i) std::swap(order[i], order[r.next() % (uint64_t) (i + 1)]);
        }
        for (int t = 0; t < n; ++t) slots[t] = order[t], rs[t] = t;
    }
    // inputs of one step, per layer: unit queries and keys (as after k_l2), values in [-1, 1)
    const size_t co_n = (size_t) n * cd, ab_n = (size_t) n * Hv, o_n = (size_t) n * Hv * Sd;
    std::vector<float> co(layers * co_n), alpha(layers * ab_n), beta(layers * ab_n), dt((size_t) layers * Hv), av((size_t) layers * Hv);
    Rng rng{2026};
    for (auto & v : co) v = rng.uni();
    for (size_t r = 0; r < (size_t) layers * n; ++r)
        for (int g = 0; g < 2 * Hk; ++g) {
            float * p = &co[r * cd + (size_t) g * Sd];
            double s = 0;
            for (int i = 0; i < Sd; ++i) s += (double) p[i] * p[i];
            for (int i = 0; i < Sd; ++i) p[i] = (float) (p[i] / std::sqrt(s));
        }
    for (auto & v : alpha) v = 2.0f * rng.uni();
    for (auto & v : beta) v = 2.0f * rng.uni();
    for (auto & v : dt) v = 0.1f * rng.uni();
    for (auto & v : av) v = -0.05f - 0.05f * std::fabs(rng.uni());
    float * d_co = dupload(co), * d_alpha = dupload(alpha), * d_beta = dupload(beta), * d_dt = dupload(dt), * d_a = dupload(av);
    int * d_slots = dupload(slots), * d_rs = dupload(rs), * d_rl = dupload(rl);
    float * d_o = dmalloc<float>(layers * o_n), * d_oref = dmalloc<float>(layers * o_n);
    char * d_work = dmalloc<char>(arena), * d_start = dmalloc<char>(arena), * d_ref = dmalloc<char>(arena), * d_scratch = dmalloc<char>((size_t) n * layer_bytes);
    unsigned long long * d_count = dmalloc<unsigned long long>(1);
    k_fill<<<4096, 256>>>((unsigned short *) d_start, arena / 2);
    CK(cudaMemset(d_scratch, 0, (size_t) n * layer_bytes));
    CK(cudaDeviceSynchronize());

    std::vector<Variant> vs;
    auto engine = [&](int which) {
        return [=](int l) {
            GdnBenchArgs a{d_co + l * co_n, d_alpha + l * ab_n, d_beta + l * ab_n, d_dt + (size_t) l * Hv, d_a + (size_t) l * Hv, d_work + off_s[l], stride, 1,
                           d_rs,            d_rl,               d_slots,           n,                      Sd,                    Hk,                Hv,     d_o + l * o_n};
            gdn_update_bench(which, a);
        };
    };
#define VAR(W, MODE, P, SMEM)                                                                                                                                             \
    [=](int l) {                                                                                                                                                         \
        k_var<W, MODE><<<(n * Hv + (P) - 1) / (P), (P) * Sd / W, (size_t) 8 * (P) * Sd + (SMEM)>>>(d_co + l * co_n, d_alpha + l * ab_n, d_beta + l * ab_n, d_dt + (size_t) l * Hv,                    \
                                                                        d_a + (size_t) l * Hv, d_work + off_s[l], stride, d_slots, Sd, Hk, Hv, P, n, 0, d_o + l * o_n); \
    }
    const size_t stage_bytes = (size_t) Sd * Sd * 2;
    vs.push_back({"v0", "engine default k_gdn_update_run (thread-local column), 128 thr/block", true, engine(0)});
    vs.push_back({"v0d", "engine HOUSHO_GDN_DIRECT k_gdn_update (2 global reads), 128 thr/block", true, engine(1)});
    vs.push_back({"v1a", "memory only: 2 reads + 1 write, 16-bit, pattern of v0d", false, VAR(1, M_MEM2, 1, 0)});
    vs.push_back({"v1b", "memory only: 1 read + 1 write, 16-bit, column per thread", false, VAR(1, M_MEM1, 1, 0)});
    vs.push_back({"v1c", "memory only: 2 reads + 1 write, 64-bit (4 columns per thread)", false, VAR(4, M_MEM2, 1, 0)});
    vs.push_back({"v1d", "memory only: in place, linear, 16 bytes per thread", false, [=](int l) {
                      k_stream<<<dim3((unsigned) ((layer_bytes / 16 + 255) / 256), n), 256>>>(d_work + off_s[l], stride, d_slots, layer_bytes, 0);
                  }});
    vs.push_back({"v1e", "copy kernel state -> scratch, 16 bytes per thread", false, [=](int l) {
                      k_copy<<<dim3((unsigned) ((layer_bytes / 16 + 255) / 256), n), 256>>>(d_work + off_s[l], stride, d_slots, layer_bytes, d_scratch);
                  }});
    vs.push_back({"v1f", "cudaMemcpyAsync state -> scratch per (layer, sequence), incl. call cost", false, [=](int l) {
                      for (int t = 0; t < n; ++t)
                          CK(cudaMemcpyAsync(d_scratch + (size_t) t * layer_bytes, d_work + (size_t) slots[t] * stride + off_s[l], layer_bytes, cudaMemcpyDeviceToDevice, 0));
                  }});
    vs.push_back({"v0r", "this file's kernel, 1 column/thread, 1 unit/block (= v0d rewritten)", true, VAR(1, M_MATH, 1, 0)});
    vs.push_back({"v2", "2 columns/thread (32-bit, one aligned 128-B line per warp), 64 thr/block", true, VAR(2, M_MATH, 1, 0)});
    vs.push_back({"v3a", "4 columns/thread (64-bit), 1 unit/block, 32 thr/block", true, VAR(4, M_MATH, 1, 0)});
    vs.push_back({"v3b", "8 columns/thread (128-bit), 1 unit/block, 16 thr/block", true, VAR(8, M_MATH, 1, 0)});
    vs.push_back({"v4a", "1 column/thread, 2 units/block, 256 thr/block", true, VAR(1, M_MATH, 2, 0)});
    vs.push_back({"v4b", "1 column/thread, 4 units/block, 512 thr/block", true, VAR(1, M_MATH, 4, 0)});
    vs.push_back({"v4c", "2 columns/thread, 4 units/block, 256 thr/block", true, VAR(2, M_MATH, 4, 0)});
    vs.push_back({"v4d", "4 columns/thread, 4 units/block, 128 thr/block", true, VAR(4, M_MATH, 4, 0)});
    vs.push_back({"v4e", "4 columns/thread, 8 units/block, 256 thr/block", true, VAR(4, M_MATH, 8, 0)});
    vs.push_back({"v4f", "4 columns/thread, 16 units/block, 512 thr/block", true, VAR(4, M_MATH, 16, 0)});
    vs.push_back({"v4g", "8 columns/thread, 8 units/block, 128 thr/block", true, VAR(8, M_MATH, 8, 0)});
    vs.push_back({"v4h", "8 columns/thread, 16 units/block, 256 thr/block", true, VAR(8, M_MATH, 16, 0)});
    vs.push_back({"v6a", "second pass from shared memory, 1 column/thread, 128 thr/block", true, VAR(1, M_STAGE, 1, stage_bytes)});
    vs.push_back({"v6b", "second pass from shared memory, 4 columns/thread, 32 thr/block", true, VAR(4, M_STAGE, 1, stage_bytes)});
#undef VAR
    if (!cf.only.empty()) {
        std::vector<Variant> keep;
        for (auto & v : vs)
            if (v.id == "v0" || std::find(cf.only.begin(), cf.only.end(), v.id) != cf.only.end()) keep.push_back(v);
        vs = keep;
    }
    auto step = [&](const Variant & v) {
        for (int l = 0; l < layers; ++l) v.launch(l);
    };

    // 1. results against v0, bitwise: the whole arena (all buffers, also the bytes no kernel may touch) and all outputs
    int fail = 0;
    std::vector<std::string> verdict(vs.size(), "not compared (no arithmetic)");
    for (size_t i = 0; i < vs.size(); ++i) {
        if (!vs[i].checked) continue;
        CK(cudaMemcpy(d_work, d_start, arena, cudaMemcpyDeviceToDevice));
        CK(cudaMemset(d_o, 0xff, layers * o_n * 4));
        for (int k = 0; k < cf.check_steps; ++k) step(vs[i]);
        CK(cudaDeviceSynchronize());
        CK(cudaGetLastError());
        if (i == 0) {
            CK(cudaMemcpy(d_ref, d_work, arena, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(d_oref, d_o, layers * o_n * 4, cudaMemcpyDeviceToDevice));
            const unsigned long long moved = diff16(d_work, d_start, arena, d_count);
            printf("GDNB_CHECK sequences %d v0 state_values_changed_by_%d_steps %llu of %zu\n", n, cf.check_steps, moved, (size_t) n * layers * layer_bytes / 2);
            if (moved == 0) fail++, verdict[i] = "REFERENCE DID NOTHING";
            else verdict[i] = "reference";
            continue;
        }
        const unsigned long long ds = diff16(d_work, d_ref, arena, d_count), dout = diff16(d_o, d_oref, layers * o_n * 4, d_count);
        verdict[i] = ds == 0 && dout == 0 ? "MATCH" : "DIFFER";
        printf("GDNB_CHECK sequences %d %s state_16bit_values_differ %llu output_16bit_halves_differ %llu %s\n", n, vs[i].id.c_str(), ds, dout, verdict[i].c_str());
        if (ds || dout) fail++;
    }

    // 2. time: rounds over all variants in turn (the same temperature and clock for all), one event pair per step
    CK(cudaMemcpy(d_work, d_start, arena, cudaMemcpyDeviceToDevice));
    const int rounds = cf.warm + cf.reps;
    std::vector<cudaEvent_t> e0(vs.size()), e1(vs.size());
    for (size_t i = 0; i < vs.size(); ++i) {
        CK(cudaEventCreate(&e0[i]));
        CK(cudaEventCreate(&e1[i]));
    }
    std::vector<std::vector<double>> ms(vs.size());
    for (int r = 0; r < rounds; ++r) {
        for (size_t i = 0; i < vs.size(); ++i) {
            CK(cudaEventRecord(e0[i], 0));
            step(vs[i]);
            CK(cudaEventRecord(e1[i], 0));
        }
        CK(cudaDeviceSynchronize());
        for (size_t i = 0; i < vs.size(); ++i) {
            float t = 0;
            CK(cudaEventElapsedTime(&t, e0[i], e1[i]));
            if (r >= cf.warm) ms[i].push_back(t);
        }
    }
    CK(cudaGetLastError());
    const double traffic = 2.0 * n * layers * (double) layer_bytes; // every state byte read once and written once
    double v0_med = 0, v0d_med = 0;
    for (size_t i = 0; i < vs.size(); ++i) {
        std::sort(ms[i].begin(), ms[i].end());
        const double mn = ms[i].front(), med = ms[i][ms[i].size() / 2];
        if (vs[i].id == "v0") v0_med = med;
        if (vs[i].id == "v0d") v0d_med = med;
        printf("GDNB sequences %2d %-4s ms_step_min %8.3f ms_step_median %8.3f ms_per_sequence %6.3f state_traffic_gb_s %7.1f ratio_to_v0 %6.3f ratio_to_v0d %6.3f check %-28s | %s\n", n,
               vs[i].id.c_str(), mn, med, med / n, traffic / 1e9 / (med * 1e-3), v0_med > 0 ? med / v0_med : 0.0, v0d_med > 0 ? med / v0d_med : 0.0, verdict[i].c_str(),
               vs[i].name.c_str());
    }
    for (size_t i = 0; i < vs.size(); ++i) {
        CK(cudaEventDestroy(e0[i]));
        CK(cudaEventDestroy(e1[i]));
    }
    for (void * p : {(void *) d_co, (void *) d_alpha, (void *) d_beta, (void *) d_dt, (void *) d_a, (void *) d_slots, (void *) d_rs, (void *) d_rl, (void *) d_o, (void *) d_oref,
                     (void *) d_work, (void *) d_start, (void *) d_ref, (void *) d_scratch, (void *) d_count})
        CK(cudaFree(p));
    return fail;
}

std::vector<std::string> split(const std::string & s) {
    std::vector<std::string> out;
    size_t at = 0;
    while (at <= s.size()) {
        const size_t c = s.find(',', at);
        out.push_back(s.substr(at, c == std::string::npos ? std::string::npos : c - at));
        if (c == std::string::npos) break;
        at = c + 1;
    }
    return out;
}

} // namespace

int main(int argc, char ** argv) {
    Cfg cf;
    std::vector<int> batches = {8, 16, 32};
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i], val = argv[i + 1];
        const int v = atoi(argv[i + 1]);
        if (k == "--batch") {
            batches.clear();
            for (auto & s : split(val)) batches.push_back(atoi(s.c_str()));
        } else if (k == "--layers") cf.layers = v;
        else if (k == "--reps") cf.reps = v;
        else if (k == "--warm") cf.warm = v;
        else if (k == "--check-steps") cf.check_steps = v;
        else if (k == "--hv") cf.Hv = v;
        else if (k == "--hk") cf.Hk = v;
        else if (k == "--sd") cf.Sd = v;
        else if (k == "--k") cf.K = v;
        else if (k == "--bufs") cf.bufs = v;
        else if (k == "--scatter") cf.scatter = v;
        else if (k == "--extra-kib") cf.extra = (size_t) v * 1024;
        else if (k == "--only") cf.only = split(val);
        else {
            fprintf(stderr, "unknown option %s\n", argv[i]);
            return 2;
        }
    }
    if (cf.Sd > 128 || cf.Sd < 8 || (cf.Sd & (cf.Sd - 1)) || cf.reps < 1 || cf.layers < 1 || cf.check_steps < 1 || cf.Hv < 1 || cf.Hk < 1) {
        fprintf(stderr, "state size must be a power of two in 8..128; reps, layers, check-steps, heads at least 1\n");
        return 2;
    }
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    printf("GDNB_DEVICE %s, %d SMs, %.0f MiB\n", prop.name, prop.multiProcessorCount, prop.totalGlobalMem / 1048576.0);
    int fail = 0;
    for (int n : batches) {
        if (n < 1) continue;
        fail += run_batch(cf, n);
    }
    printf("GDNB_NOTE v5 (dependency chain): per column the chain is already one FMA per element in each pass (sk, then the output sum); the products feeding it\n"
           "GDNB_NOTE   are independent. Splitting either sum (pairwise, several accumulators, across threads) changes the order of float32 additions and so the\n"
           "GDNB_NOTE   rounding of d_j, of the stored state and of the output: not bit-identical, no such variant. The second pass cannot start before the first\n"
           "GDNB_NOTE   ends (it needs d_j). What is bit-identical is running several columns' chains side by side in one thread: that is v2 / v3 / v4.\n");
    printf("GDNB_RESULT %s\n", fail ? "FAILED: a candidate differs from v0 (see GDNB_CHECK)" : "all candidates bit-equal to v0");
    return fail ? 1 : 0;
}
