// Micro-benchmark of the attention score kernel alone (prompt evaluation and decode), to find what bounds it.
// Standalone: the engine is not changed; its kernels are launched through attn_score_bench() (layer.h) exactly as
// attn_forward launches them, every other variant lives in this file.
//
//   attn_score_bench [--rows 32,1024] [--ctx 8192] [--seqs 0] [--overlap 0.9] [--layers 12] [--reps 20] [--warm 3]
//                    [--top-k 2048] [--ratio 4] [--pool-slack 1.25] [--scatter 1] [--only <id,id,...>]
//
// What the engine computes (src/native/cuda/layer.cu, k_attn_scores_rt<4>), per row t, query head h = kvh * 12 + hh and
// attended position j (the j-th entry p of the row's ascending list vis[t][0..nvis[t])):
//   dot = 0;  for i = 0 .. hd-1 ascending:  dot = fma(float32(K16[row(p)][kvh][i]), q[t][h][i], dot)     (one FFMA per i)
//   sc[t][h][j] = dot * (1 / sqrt(hd))                                                                    (one FMUL)
// The contraction is the one in the SASS of the engine's kernel (4 LDG.E.U16, 4 HADD2.F32, 12 LDS, 48 FFMA per i, the
// loop over i not unrolled, then 48 FMUL); it is written out here with fmaf / __fmul_rn so that the variants do not
// depend on the compiler choosing it again. float16 -> float32 is exact. row(p) = ((table[slot][p / 64] * n_attn +
// attn_index) * 64 + p % 64); a K row is kv_width = n_head_kv * hd float16 (1,024 bytes), key head kvh its bytes
// [kvh * 512, kvh * 512 + 512).
//
// Shapes: T rows (32 = decode at 32 sequences, one row per sequence; 1024 = one prefill step of one sequence), 24 query
// heads on 2 key heads of 256 dims, up to top_k + ratio = 2,052 attended positions (top_k / ratio blocks of `ratio`
// consecutive positions plus the incomplete last block), K pages of 64 positions holding the rows of all `--layers`
// attention layers, pages taken at random from a pool (--scatter 1). The attended blocks of the first row of a
// sequence are drawn at random; each following row keeps a block of the row before with probability --overlap and
// replaces the others (--overlap -1: every row draws independently). NOTE: the default 0.9 is an assumption, no
// measured value exists yet (native_cuda_profile prints overlap_with_previous_row when the attention read counter is on).
//
// Variants. "ms" is one layer call (the mean over the --layers calls of a round, each with its own attn_index). K
// traffic counts 512 bytes per (row, key head, attended position), the bytes the engine's kernel loads, whatever the
// variant really loads. MATCH = the whole score buffer bit-equal to s0's for the first and the last layer.
//   s0     engine default as launched by attn_forward: k_attn_scores_rt<4>, 128 thr/block, 4 positions per thread
//   s0t8   engine HOUSHO_ATTN_KERNEL=tiled8        s0v1   engine HOUSHO_ATTN_KERNEL=v1 (1 position per thread, 256 thr)
//   s0r    this file's kernel with the parameters of s0 (the rewrite the candidates are derived from)
//   s1a    memory only: the loads of s0 (16-bit, 4 rows per thread, thread-private rows), no arithmetic
//   s1b    memory only: the same ownership with 16-byte loads
//   s1c    memory only, coalesced: a warp reads one key-head row (512 B) per instruction, 16 bytes per lane
//   s2*    wide loads: same ownership as s0 (a thread streams its own rows), 4 / 8 / 16-byte loads; and other tiles
//   s3*    coalesced staging: the block copies NP key-head rows to shared memory with one aligned 128-byte line per warp
//          instruction (as float16 pairs, row stride hd/2 + 1 words so that the later reads are conflict-free), then
//          each thread runs the chains of its positions from shared memory
//   s4*    row tiling: R consecutive rows of one sequence share one pass over the union of their lists; a K element is
//          loaded once for the R * 12 chains. The union lists are built on the host and NOT timed (the engine would
//          need a kernel for it). Only when a sequence has a multiple of R rows in the step.
//   s5     Tensor Cores (mma m16n8k16, float16 x float16 -> float32): q rounded to float16 and the 256 products summed
//          16 at a time inside the unit. NOT bit-identical, NOT adoptable under the engine's rule; the deviation of the
//          scores is printed (ASB_DEV).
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

constexpr int PK = 12;   // query heads per key head (the engine's tiled kernels are written for 12)

__device__ __forceinline__ float h2f(unsigned short bits) {
    __half_raw r;
    r.x = bits;
    return __half2float(__half(r));
}
__device__ __forceinline__ unsigned short f2h(float v) { return static_cast<__half_raw>(__float2half(v)).x; }

// W float16 values (2 W bytes, aligned to 2 W) in one load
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

// row index in the pool of position p of a sequence slot, for one attention layer (as in layer.cu)
__device__ __forceinline__ size_t krow(const KvPoolDev & kv, int attn_index, int slot, int p) {
    const int page = kv.table[(size_t) slot * kv.max_pages_per_seq + p / kv.page_len];
    return ((size_t) page * kv.n_attn + attn_index) * kv.page_len + p % kv.page_len;
}

enum { M_MATH = 0, M_MEM = 1 };

// PT positions per thread, W float16 per load. Grid (ceil(vis_now / (threads * PT)), key heads, rows), shared memory
// 12 * hd floats: with PT = 4, W = 1, 128 threads this is k_attn_scores_rt<4>. M_MEM: the K loads only.
template <int PT, int W, int MODE>
__global__ void k_sc(const float * q, KvPoolDev kv, int attn_index, const int * slots, const int * vis, const int * nvis, int max_vis, int hd, int n_head, float kq_scale,
                     float * sc) {
    extern __shared__ __align__(16) float qs[];   // [PK][hd]
    const int kvh = blockIdx.y, t = blockIdx.z, n = nvis[t];
    if ((int) (blockIdx.x * blockDim.x) * PT >= n) return;
    if constexpr (MODE == M_MATH) {
        const float * qt = q + ((size_t) t * n_head + (size_t) kvh * PK) * hd;
        for (int i = threadIdx.x; i < PK * hd; i += blockDim.x) qs[i] = qt[i];
        __syncthreads();
    }
    const int j0 = (blockIdx.x * blockDim.x + threadIdx.x) * PT;
    if (j0 >= n) return;
    const char * kp[PT];
    const int slot = slots[t];
    for (int m = 0; m < PT; ++m) {
        const int p = vis[(size_t) t * max_vis + min(j0 + m, n - 1)];   // positions past the end repeat the last one and are not stored
        kp[m] = (const char *) kv.k + (krow(kv, attn_index, slot, p) * kv.kv_width + (size_t) kvh * hd) * 2;
    }
    unsigned short x[PT][W];
    if constexpr (MODE == M_MEM) {
        unsigned int xr[PT];
        for (int m = 0; m < PT; ++m) xr[m] = 0;
        for (int i = 0; i < hd; i += W)
            for (int m = 0; m < PT; ++m) {
                ld<W>(kp[m] + (size_t) i * 2, x[m]);
                for (int k = 0; k < W; ++k) xr[m] ^= (unsigned int) x[m][k] << (k & 1);
            }
        for (int m = 0; m < PT; ++m)
            if (j0 + m < n) sc[((size_t) t * n_head + kvh * PK) * max_vis + j0 + m] = (float) xr[m];
    } else {
        float dot[PT][PK];
        for (int m = 0; m < PT; ++m)
            for (int h = 0; h < PK; ++h) dot[m][h] = 0.0f;
        for (int i = 0; i < hd; i += W) {
            for (int m = 0; m < PT; ++m) ld<W>(kp[m] + (size_t) i * 2, x[m]);
            for (int k = 0; k < W; ++k) {
                float kval[PT];
                for (int m = 0; m < PT; ++m) kval[m] = h2f(x[m][k]);
                for (int h = 0; h < PK; ++h) {
                    const float qv = qs[h * hd + i + k];
                    for (int m = 0; m < PT; ++m) dot[m][h] = fmaf(kval[m], qv, dot[m][h]);
                }
            }
        }
        for (int m = 0; m < PT; ++m) {
            if (j0 + m >= n) break;
            for (int h = 0; h < PK; ++h) sc[((size_t) t * n_head + kvh * PK + h) * max_vis + j0 + m] = __fmul_rn(dot[m][h], kq_scale);
        }
    }
}

// Memory only, coalesced: block (512 positions, key head, row); a warp reads one key-head row per instruction, 16 bytes
// per lane (needs hd = 256). The rows are found through the same lists and page table.
__global__ void k_rows_stream(KvPoolDev kv, int attn_index, const int * slots, const int * vis, const int * nvis, int max_vis, int hd, int n_head, float * sc) {
    const int kvh = blockIdx.y, t = blockIdx.z, n = nvis[t];
    const int jb = blockIdx.x * 512, je = min(n, jb + 512);
    if (jb >= n) return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const int slot = slots[t];
    unsigned int xr = 0;
    for (int j = jb + warp; j < je; j += nw) {
        const int p = vis[(size_t) t * max_vis + j];
        const uint4 v = *(const uint4 *) ((const char *) kv.k + (krow(kv, attn_index, slot, p) * kv.kv_width + (size_t) kvh * hd) * 2 + lane * 16);
        xr ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    const int j = jb + threadIdx.x;
    if (j < n) sc[((size_t) t * n_head + kvh * PK) * max_vis + j] = (float) xr;
}

// Coalesced staging. Block (bp positions, key head, row), NT threads, NP = NT * PT positions per pass. A pass: the row
// indices of its NP positions, then the NP key-head rows copied to shared memory 4 bytes per thread (with NT a multiple
// of hd / 2 a warp reads one aligned 128-byte line of one row per instruction), then thread i runs the chains of the
// positions i, NT + i, ... of the pass from shared memory, two float16 per load. Row stride hd / 2 + 1 words: the 32
// lanes of a warp read 32 different banks. Per (row, head, position) the same chain as in k_sc.
template <int PT>
__global__ void k_sc_stage(const float * q, KvPoolDev kv, int attn_index, const int * slots, const int * vis, const int * nvis, int max_vis, int hd, int n_head,
                           float kq_scale, int bp, float * sc) {
    extern __shared__ __align__(16) float sh[];
    const int NT = blockDim.x, NP = NT * PT, HW = hd / 2, RW = HW + 1;
    float * qs = sh;                                    // [PK][hd]
    unsigned int * stage = (unsigned int *) (sh + PK * hd);   // [NP][RW]
    unsigned int * rows = stage + NP * RW;              // [NP]
    const int kvh = blockIdx.y, t = blockIdx.z, n = nvis[t];
    const int jb = blockIdx.x * bp, je = min(n, jb + bp);
    if (jb >= n) return;
    const float * qt = q + ((size_t) t * n_head + (size_t) kvh * PK) * hd;
    for (int i = threadIdx.x; i < PK * hd; i += NT) qs[i] = qt[i];
    const int slot = slots[t];
    const char * kbase = (const char *) kv.k + (size_t) kvh * hd * 2;
    for (int s0 = jb; s0 < je; s0 += NP) {
        __syncthreads();
        for (int r = threadIdx.x; r < NP; r += NT) rows[r] = (unsigned int) krow(kv, attn_index, slot, vis[(size_t) t * max_vis + min(s0 + r, n - 1)]);
        __syncthreads();
        for (int u = threadIdx.x; u < NP * HW; u += NT) {
            const int r = u / HW, wd = u - r * HW;
            stage[r * RW + wd] = *(const unsigned int *) (kbase + (size_t) rows[r] * kv.kv_width * 2 + (size_t) wd * 4);
        }
        __syncthreads();
        float dot[PT][PK];
        for (int m = 0; m < PT; ++m)
            for (int h = 0; h < PK; ++h) dot[m][h] = 0.0f;
        for (int i = 0; i < hd; i += 2) {
            unsigned int x[PT];
            for (int m = 0; m < PT; ++m) x[m] = stage[(m * NT + threadIdx.x) * RW + (i >> 1)];
            for (int k = 0; k < 2; ++k) {
                float kval[PT];
                for (int m = 0; m < PT; ++m) kval[m] = h2f((unsigned short) (x[m] >> (16 * k)));
                for (int h = 0; h < PK; ++h) {
                    const float qv = qs[h * hd + i + k];
                    for (int m = 0; m < PT; ++m) dot[m][h] = fmaf(kval[m], qv, dot[m][h]);
                }
            }
        }
        for (int m = 0; m < PT; ++m) {
            const int j = s0 + m * NT + threadIdx.x;
            if (j >= n) break;
            for (int h = 0; h < PK; ++h) sc[((size_t) t * n_head + kvh * PK + h) * max_vis + j] = __fmul_rn(dot[m][h], kq_scale);
        }
    }
}

// Row tiling. Group g = rows g * R .. g * R + R - 1 of one sequence; upos[g][0..un[g]) the ascending union of their
// lists, uidx[row][u] the index of union entry u in the row's own list or -1. Block (threads * PT union entries, key
// head, group); a thread loads the K elements of its PT positions once and runs R * 12 chains per position, also for
// the rows that do not attend the position (not stored). Per stored (row, head, position) the same chain as in k_sc.
template <int R, int PT, int W>
__global__ void k_sc_tile(const float * q, KvPoolDev kv, int attn_index, const int * slots, const int * upos, const int * un, const int * uidx, int umax, int max_vis,
                          int hd, int n_head, float kq_scale, float * sc) {
    constexpr int NC = R * PK;
    extern __shared__ __align__(16) float qs[];   // [R][PK][hd]
    const int kvh = blockIdx.y, g = blockIdx.z, n = un[g];
    if ((int) (blockIdx.x * blockDim.x) * PT >= n) return;
    for (int r = 0; r < R; ++r) {
        const float * qt = q + ((size_t) (g * R + r) * n_head + (size_t) kvh * PK) * hd;
        for (int i = threadIdx.x; i < PK * hd; i += blockDim.x) qs[r * PK * hd + i] = qt[i];
    }
    __syncthreads();
    const int j0 = (blockIdx.x * blockDim.x + threadIdx.x) * PT;
    if (j0 >= n) return;
    const char * kp[PT];
    const int slot = slots[g * R];
    for (int m = 0; m < PT; ++m) {
        const int p = upos[(size_t) g * umax + min(j0 + m, n - 1)];
        kp[m] = (const char *) kv.k + (krow(kv, attn_index, slot, p) * kv.kv_width + (size_t) kvh * hd) * 2;
    }
    unsigned short x[PT][W];
    float dot[PT][NC];
    for (int m = 0; m < PT; ++m)
        for (int c = 0; c < NC; ++c) dot[m][c] = 0.0f;
    for (int i = 0; i < hd; i += W) {
        for (int m = 0; m < PT; ++m) ld<W>(kp[m] + (size_t) i * 2, x[m]);
        for (int k = 0; k < W; ++k) {
            float kval[PT];
            for (int m = 0; m < PT; ++m) kval[m] = h2f(x[m][k]);
            for (int c = 0; c < NC; ++c) {
                const float qv = qs[c * hd + i + k];
                for (int m = 0; m < PT; ++m) dot[m][c] = fmaf(kval[m], qv, dot[m][c]);
            }
        }
    }
    for (int m = 0; m < PT; ++m) {
        if (j0 + m >= n) break;
        for (int r = 0; r < R; ++r) {
            const int t = g * R + r, j = uidx[(size_t) t * umax + j0 + m];
            if (j < 0) continue;
            for (int h = 0; h < PK; ++h) sc[((size_t) t * n_head + kvh * PK + h) * max_vis + j] = __fmul_rn(dot[m][r * PK + h], kq_scale);
        }
    }
}

// ---- s5: Tensor Cores. NOT the engine's arithmetic.
__device__ __forceinline__ void mmaf(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, float & c0, float & c1, float & c2, float & c3) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// D[16 heads][8 positions] += A[16 heads][16 dims] * B[16 dims][8 positions], 16 dims at a time. A = q rounded to
// float16 (heads 12..15 zero) from shared memory, row stride hd / 2 + 4 words (conflict-free fragment loads); B = K rows
// from global memory, each of the 8 rows read by 4 lanes, 4 bytes per load. Block (512 positions, key head, row); a warp
// takes 8 positions per pass. Lane (g = lane / 4, tq = lane % 4): A rows g and g + 8, columns 2 tq (+1) and 8 + 2 tq
// (+1); B column g, rows the same; D rows g and g + 8, columns 2 tq and 2 tq + 1.
__global__ void k_sc_mma(const float * q, KvPoolDev kv, int attn_index, const int * slots, const int * vis, const int * nvis, int max_vis, int hd, int n_head, float kq_scale,
                         float * sc) {
    extern __shared__ __align__(16) unsigned int qh[];   // [16][hd / 2 + 4] words of two float16
    const int HW = hd / 2, RW = HW + 4;
    const int kvh = blockIdx.y, t = blockIdx.z, n = nvis[t];
    const int jb = blockIdx.x * 512, je = min(n, jb + 512);
    if (jb >= n) return;
    const float * qt = q + ((size_t) t * n_head + (size_t) kvh * PK) * hd;
    for (int u = threadIdx.x; u < 16 * HW; u += blockDim.x) {
        const int h = u / HW, wd = u - h * HW;
        qh[h * RW + wd] = h < PK ? (unsigned int) f2h(qt[h * hd + 2 * wd]) | ((unsigned int) f2h(qt[h * hd + 2 * wd + 1]) << 16) : 0u;
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5, g = lane >> 2, tq = lane & 3;
    const int slot = slots[t];
    const unsigned int * qa = qh + g * RW + tq, * qb = qh + (g + 8) * RW + tq;
    for (int j8 = jb + warp * 8; j8 < je; j8 += nw * 8) {
        const int p = vis[(size_t) t * max_vis + min(j8 + g, n - 1)];
        const unsigned int * kr = (const unsigned int *) ((const char *) kv.k + (krow(kv, attn_index, slot, p) * kv.kv_width + (size_t) kvh * hd) * 2) + tq;
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        for (int w = 0; w < HW; w += 8) mmaf(qa[w], qb[w], qa[w + 4], qb[w + 4], kr[w], kr[w + 4], c0, c1, c2, c3);
        const int j = j8 + 2 * tq;
        float * o = sc + ((size_t) t * n_head + kvh * PK) * max_vis;
        if (j < n) o[(size_t) g * max_vis + j] = c0 * kq_scale;
        if (j + 1 < n) o[(size_t) g * max_vis + j + 1] = c1 * kq_scale;
        if (g + 8 < PK) {
            if (j < n) o[(size_t) (g + 8) * max_vis + j] = c2 * kq_scale;
            if (j + 1 < n) o[(size_t) (g + 8) * max_vis + j + 1] = c3 * kq_scale;
        }
    }
}

__device__ __forceinline__ unsigned int mix32(unsigned long long z) {
    z += 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return (unsigned int) ((z ^ (z >> 31)) >> 32);
}
// every float16 of the pool: uniform in [-1, 1)
__global__ void k_fill(unsigned short * p, size_t n) {
    for (size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x; e < n; e += (size_t) gridDim.x * blockDim.x)
        p[e] = f2h((float) (mix32(e) >> 8) * (2.0f / 16777216.0f) - 1.0f);
}
// number of 32-bit words that differ / that differ from a constant
__global__ void k_diff32(const unsigned int * x, const unsigned int * y, unsigned int cst, size_t n, unsigned long long * count) {
    unsigned long long c = 0;
    for (size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x; e < n; e += (size_t) gridDim.x * blockDim.x) c += x[e] != (y ? y[e] : cst);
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
    double u01() { return (double) (next() >> 11) * (1.0 / 9007199254740992.0); }
    int below(int n) { return (int) (next() % (uint64_t) n); }
};

template <class T> T * dmalloc(size_t n) {
    T * p;
    CK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
    return p;
}
template <class T> T * dupload(const std::vector<T> & v) {
    T * p = dmalloc<T>(v.size());
    if (!v.empty()) CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

enum { REF = 0, CAND = 1, MEM = 2, APPROX = 3 };
struct Variant {
    std::string id, name;
    int kind;
    std::function<void(int attn_index)> launch; // one layer call
};

struct Cfg {
    int hd = 256, n_head = 24, n_kv = 2, page_len = 64, layers = 12, top_k = 2048, ratio = 4;
    int ctx = 8192, seqs = 0, reps = 20, warm = 3, scatter = 1;
    double overlap = 0.9, slack = 1.25;
    std::vector<std::string> only;
};

unsigned long long diff32(const void * x, const void * y, unsigned int cst, size_t words, unsigned long long * d_count) {
    CK(cudaMemset(d_count, 0, 8));
    k_diff32<<<4096, 256>>>((const unsigned int *) x, (const unsigned int *) y, cst, words, d_count);
    unsigned long long c = 0;
    CK(cudaMemcpy(&c, d_count, 8, cudaMemcpyDeviceToHost));
    return c;
}

// R consecutive rows of one sequence: union of their lists and, per row, where each union entry is in the row's list
struct Tiling {
    int R = 0, umax = 0, groups = 0;
    long total = 0;                       // sum of the union sizes
    int * d_upos = nullptr, * d_un = nullptr, * d_uidx = nullptr;
};
Tiling make_tiling(int R, int T, int max_vis, const std::vector<int> & vis, const std::vector<int> & nvis) {
    Tiling tl;
    tl.R = R, tl.groups = T / R;
    std::vector<std::vector<int>> up(tl.groups);
    for (int g = 0; g < tl.groups; ++g) {
        std::vector<int> & u = up[g];
        for (int r = 0; r < R; ++r) u.insert(u.end(), &vis[(size_t) (g * R + r) * max_vis], &vis[(size_t) (g * R + r) * max_vis] + nvis[g * R + r]);
        std::sort(u.begin(), u.end());
        u.erase(std::unique(u.begin(), u.end()), u.end());
        tl.umax = std::max(tl.umax, (int) u.size());
        tl.total += (long) u.size();
    }
    std::vector<int> upos((size_t) tl.groups * tl.umax, 0), un(tl.groups), uidx((size_t) T * tl.umax, -1);
    for (int g = 0; g < tl.groups; ++g) {
        const std::vector<int> & u = up[g];
        un[g] = (int) u.size();
        std::copy(u.begin(), u.end(), &upos[(size_t) g * tl.umax]);
        for (int r = 0; r < R; ++r) {
            const int t = g * R + r;
            const int * v = &vis[(size_t) t * max_vis];
            for (int j = 0, k = 0; j < nvis[t]; ++j) {      // both ascend
                while (u[k] != v[j]) ++k;
                uidx[(size_t) t * tl.umax + k] = j;
            }
        }
    }
    tl.d_upos = dupload(upos), tl.d_un = dupload(un), tl.d_uidx = dupload(uidx);
    return tl;
}

int run_rows(const Cfg & cf, int T) {
    const int hd = cf.hd, n_head = cf.n_head, n_kv = cf.n_kv, r = cf.ratio, page_len = cf.page_len, n_attn = cf.layers;
    const int max_vis = cf.top_k + r, budget = cf.top_k + r - 1, top_blocks = cf.top_k / r;
    const int S = cf.seqs > 0 ? std::min(cf.seqs, T) : (T <= 64 ? T : 1), rps = T / S;
    if (T % S) {
        fprintf(stderr, "rows %d: not a multiple of the %d sequences\n", T, S);
        return 1;
    }
    // rows: sequence s has the rows s * rps .. (s + 1) * rps - 1 at the positions ctx + 3 s + 0, 1, ...
    std::vector<int> slots(T), pos(T), vis((size_t) T * max_vis, 0), nvis(T);
    Rng rng{2026u + (uint64_t) T};
    long attended = 0, pair_common = 0, pair_attended = 0, distinct = 0, distinct_pages = 0;
    int max_pos = 0;
    {
        std::vector<char> sel, seen, seen_page;
        std::vector<int> cand;
        for (int s = 0; s < S; ++s) {
            sel.assign(sel.size(), 0), seen.assign(seen.size(), 0), seen_page.assign(seen_page.size(), 0);
            int n_sel = 0;
            for (int k = 0; k < rps; ++k) {
                const int t = s * rps + k, p = cf.ctx + 3 * s + k, n = p + 1;
                slots[t] = s, pos[t] = p, max_pos = std::max(max_pos, p);
                int * out = &vis[(size_t) t * max_vis];
                if ((int) seen.size() < n) seen.resize(n, 0), seen_page.resize((size_t) p / page_len + 1, 0);
                if (n <= budget) {
                    for (int j = 0; j < n; ++j) out[j] = j;
                    nvis[t] = n;
                } else {
                    const int nb = n / r, M = std::min(nb, top_blocks);
                    if ((int) sel.size() < nb) sel.resize(nb, 0);
                    if (k == 0 || cf.overlap < 0) {
                        std::fill(sel.begin(), sel.end(), 0);
                        n_sel = 0;
                    } else {
                        for (int b = 0; b < nb; ++b)
                            if (sel[b] && rng.u01() >= cf.overlap) sel[b] = 0, --n_sel;
                    }
                    while (n_sel < M) {                              // M <= nb / 2 in every case of interest; plain rejection
                        const int b = rng.below(nb);
                        if (!sel[b]) sel[b] = 1, ++n_sel;
                    }
                    int at = 0;
                    for (int b = 0; b < nb; ++b)
                        if (sel[b])
                            for (int m = 0; m < r; ++m) out[at++] = b * r + m;
                    for (int q = nb * r; q < n; ++q) out[at++] = q;
                    nvis[t] = at;
                }
                attended += nvis[t];
                for (int j = 0; j < nvis[t]; ++j) {
                    if (!seen[out[j]]) seen[out[j]] = 1, ++distinct;
                    if (!seen_page[out[j] / page_len]) seen_page[out[j] / page_len] = 1, ++distinct_pages;
                }
                if (k > 0) {
                    const int * u = out - max_vis;
                    long common = 0;
                    for (int i = 0, j = 0; i < nvis[t - 1] && j < nvis[t];) {
                        if (u[i] == out[j]) ++common, ++i, ++j;
                        else if (u[i] < out[j]) ++i;
                        else ++j;
                    }
                    pair_common += common, pair_attended += nvis[t];
                }
            }
        }
    }
    const int vis_now = std::min(max_pos + 1, max_vis);
    // pool: every sequence owns its pages (no sharing); pages taken from the pool in random order
    const int pages_per_seq = (max_pos + 1 + page_len - 1) / page_len, need = S * pages_per_seq;
    const int n_pages = std::max(need, (int) std::ceil(need * cf.slack));
    KvPoolDev kv;
    kv.n_attn = n_attn, kv.page_len = page_len, kv.kv_width = n_kv * hd, kv.idx_width = 0, kv.max_pages_per_seq = pages_per_seq;
    {
        std::vector<int> order(n_pages), table((size_t) S * pages_per_seq);
        for (int i = 0; i < n_pages; ++i) order[i] = i;
        if (cf.scatter) {
            Rng pr{77};
            for (int i = n_pages - 1; i > 0; --i) std::swap(order[i], order[pr.below(i + 1)]);
        }
        for (size_t i = 0; i < table.size(); ++i) table[i] = order[i];
        kv.table = dupload(table);
    }
    const size_t pool_halves = (size_t) n_pages * n_attn * page_len * kv.kv_width;
    kv.k = dmalloc<unsigned short>(pool_halves);
    k_fill<<<4096, 256>>>((unsigned short *) kv.k, pool_halves);
    std::vector<float> q((size_t) T * n_head * hd);
    for (auto & v : q) v = rng.uni();
    const size_t sc_n = (size_t) T * n_head * max_vis;
    const int check_layers[2] = {0, n_attn - 1}, n_check = n_attn > 1 ? 2 : 1;
    float * d_q = dupload(q), * d_sc = dmalloc<float>(sc_n), * d_ref[2] = {dmalloc<float>(sc_n), n_check > 1 ? dmalloc<float>(sc_n) : nullptr};
    int * d_slots = dupload(slots), * d_vis = dupload(vis), * d_nvis = dupload(nvis);
    unsigned long long * d_count = dmalloc<unsigned long long>(1);
    CK(cudaDeviceSynchronize());
    const double traffic = (double) attended * n_kv * hd * 2;   // K bytes of one layer call
    printf("ASB_SETUP rows %d sequences %d rows_per_sequence %d first_position %d attended_per_row %.1f vis_now %d overlap_param %.3f overlap_with_previous_row %.4f "
           "distinct_rows %ld distinct_pages %ld pool_pages %d (used %d, %s) k_pool_mib %.0f score_mib %.0f k_traffic_mib_per_layer_call %.1f k_distinct_mib_per_layer %.1f\n",
           T, S, rps, cf.ctx, (double) attended / T, vis_now, cf.overlap, pair_attended ? (double) pair_common / pair_attended : 0.0, distinct, distinct_pages, n_pages, need,
           cf.scatter ? "scattered" : "in order", pool_halves * 2 / 1048576.0, sc_n * 4 / 1048576.0, traffic / 1048576.0, (double) distinct * n_kv * hd * 2 / 1048576.0);

    const float scale = 1.0f / sqrtf((float) hd);
    const size_t q_smem = (size_t) PK * hd * sizeof(float);
    std::vector<Variant> vs;
    auto engine = [=](int tile) {
        return [=](int l) {
            AttnScoreBenchArgs a{d_q, kv, l, d_slots, d_vis, d_nvis, T, max_vis, vis_now, hd, n_head, n_kv, d_sc};
            attn_score_bench(tile, a);
        };
    };
#define SC(PT, W, MODE, NT) \
    [=](int l) { k_sc<PT, W, MODE><<<dim3((vis_now + (NT) * (PT) - 1) / ((NT) * (PT)), n_kv, T), NT, q_smem>>>(d_q, kv, l, d_slots, d_vis, d_nvis, max_vis, hd, n_head, scale, d_sc); }
    vs.push_back({"s0", "engine default k_attn_scores_rt<4>: 4 pos/thread, 16-bit loads, 128 thr", REF, engine(4)});
    vs.push_back({"s0t8", "engine tiled8 k_attn_scores_rt<8>: 8 pos/thread, 16-bit loads, 128 thr", CAND, engine(8)});
    vs.push_back({"s0v1", "engine v1 k_attn_scores: 1 pos/thread, 16-bit loads, 256 thr", CAND, engine(0)});
    vs.push_back({"s0r", "this file's kernel as s0 (4 pos/thread, 16-bit loads, 128 thr)", CAND, SC(4, 1, M_MATH, 128)});
    vs.push_back({"s1a", "memory only: loads of s0 (4 rows/thread, 16-bit)", MEM, SC(4, 1, M_MEM, 128)});
    vs.push_back({"s1b", "memory only: 4 rows/thread, 16-byte loads", MEM, SC(4, 8, M_MEM, 128)});
    if (hd == 256)
        vs.push_back({"s1c", "memory only, coalesced: one 512-B row per warp instruction", MEM, [=](int l) {
                          k_rows_stream<<<dim3((vis_now + 511) / 512, n_kv, T), 128>>>(kv, l, d_slots, d_vis, d_nvis, max_vis, hd, n_head, d_sc);
                      }});
    vs.push_back({"s2a", "wide loads: 4 pos/thread, 4-byte loads, 128 thr", CAND, SC(4, 2, M_MATH, 128)});
    vs.push_back({"s2b", "wide loads: 4 pos/thread, 8-byte loads, 128 thr", CAND, SC(4, 4, M_MATH, 128)});
    vs.push_back({"s2c", "wide loads: 4 pos/thread, 16-byte loads, 128 thr", CAND, SC(4, 8, M_MATH, 128)});
    vs.push_back({"s2d", "wide loads: 8 pos/thread, 16-byte loads, 128 thr", CAND, SC(8, 8, M_MATH, 128)});
    vs.push_back({"s2e", "wide loads: 2 pos/thread, 16-byte loads, 128 thr", CAND, SC(2, 8, M_MATH, 128)});
    vs.push_back({"s2f", "wide loads: 1 pos/thread, 16-byte loads, 256 thr", CAND, SC(1, 8, M_MATH, 256)});
    vs.push_back({"s2g", "wide loads: 4 pos/thread, 16-byte loads, 64 thr", CAND, SC(4, 8, M_MATH, 64)});
#undef SC
    // staging: NT threads, PT positions per thread and pass; a block covers 512 positions as in the engine
#define STAGE(PT, NT)                                                                                                                                             \
    [=](int l) {                                                                                                                                                  \
        static bool set = false;                                                                                                                                  \
        const size_t smem = q_smem + (size_t) (NT) * (PT) * (hd / 2 + 2) * 4;                                                                                     \
        if (!set) { CK(cudaFuncSetAttribute(k_sc_stage<PT>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem)); set = true; }                                  \
        k_sc_stage<PT><<<dim3((vis_now + 511) / 512, n_kv, T), NT, smem>>>(d_q, kv, l, d_slots, d_vis, d_nvis, max_vis, hd, n_head, scale, 512, d_sc);            \
    }
    if (hd % 2 == 0) {
        vs.push_back({"s3a", "staging: 128 rows/pass in shared memory (78 KB), 1 pos/thread, 128 thr", CAND, STAGE(1, 128)});
        vs.push_back({"s3b", "staging: 64 rows/pass (45 KB), 1 pos/thread, 64 thr", CAND, STAGE(1, 64)});
        vs.push_back({"s3c", "staging: 128 rows/pass (78 KB), 2 pos/thread, 64 thr", CAND, STAGE(2, 64)});
        vs.push_back({"s3d", "staging: 256 rows/pass (144 KB), 2 pos/thread, 128 thr", CAND, STAGE(2, 128)});
        vs.push_back({"s3e", "staging: 128 rows/pass (78 KB), 4 pos/thread, 32 thr", CAND, STAGE(4, 32)});
    }
#undef STAGE
    // row tiling: only when every sequence has a multiple of R rows in the step
    std::vector<Tiling> tilings;
    auto tiling = [&](int R) -> const Tiling * {
        if (rps % R) return nullptr;
        for (auto & tl : tilings)
            if (tl.R == R) return &tl;
        tilings.reserve(8);
        tilings.push_back(make_tiling(R, T, max_vis, vis, nvis));
        const Tiling & tl = tilings.back();
        printf("ASB_TILING rows %d R %d groups %d union_per_group %.1f (rows alone %.1f) k_rows_loaded_fraction %.4f chains_wasted_fraction %.4f\n", T, R, tl.groups,
               (double) tl.total / tl.groups, (double) attended / T, (double) tl.total / attended, 1.0 - (double) attended / ((double) tl.total * R));
        return &tl;
    };
#define TILE(R, PT, W, NT, ID, NAME)                                                                                                                              \
    if (const Tiling * tp = tiling(R)) {                                                                                                                          \
        const Tiling tl = *tp;                                                                                                                                    \
        vs.push_back({ID, NAME, CAND, [=](int l) {                                                                                                                \
                          static bool set = false;                                                                                                                \
                          const size_t smem = (size_t) (R) * q_smem;                                                                                              \
                          if (!set) { CK(cudaFuncSetAttribute(k_sc_tile<R, PT, W>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem)); set = true; }           \
                          k_sc_tile<R, PT, W><<<dim3((tl.umax + (NT) * (PT) - 1) / ((NT) * (PT)), n_kv, tl.groups), NT, smem>>>(                                  \
                              d_q, kv, l, d_slots, tl.d_upos, tl.d_un, tl.d_uidx, tl.umax, max_vis, hd, n_head, scale, d_sc);                                     \
                      }});                                                                                                                                        \
    }
    TILE(2, 2, 8, 128, "s4a", "row tiling: 2 rows x 2 pos/thread, 16-byte loads, 128 thr (union lists from the host, not timed)")
    TILE(4, 1, 8, 128, "s4b", "row tiling: 4 rows x 1 pos/thread, 16-byte loads, 128 thr")
    TILE(4, 2, 8, 128, "s4c", "row tiling: 4 rows x 2 pos/thread, 16-byte loads, 128 thr")
    TILE(8, 1, 8, 128, "s4d", "row tiling: 8 rows x 1 pos/thread, 16-byte loads, 128 thr")
#undef TILE
    if (tilings.empty()) printf("ASB_TILING rows %d: s4 not applicable, a sequence has %d row(s) in the step\n", T, rps);
    if (hd % 16 == 0)
        vs.push_back({"s5", "Tensor Cores mma m16n8k16, q as float16: NOT bit-identical, NOT adoptable", APPROX, [=](int l) {
                          k_sc_mma<<<dim3((vis_now + 511) / 512, n_kv, T), 128, (size_t) 16 * (hd / 2 + 4) * 4>>>(d_q, kv, l, d_slots, d_vis, d_nvis, max_vis, hd, n_head, scale, d_sc);
                      }});
    if (!cf.only.empty()) {
        std::vector<Variant> keep;
        for (auto & v : vs)
            if (v.id == "s0" || std::find(cf.only.begin(), cf.only.end(), v.id) != cf.only.end()) keep.push_back(v);
        vs = keep;
    }

    // 1. scores against s0, bitwise: the whole buffer (unwritten elements keep the fill pattern) for the first and the last layer
    int fail = 0;
    std::vector<std::string> verdict(vs.size(), "not compared (no arithmetic)");
    std::vector<float> h_ref, h_sc;
    for (size_t i = 0; i < vs.size(); ++i) {
        if (vs[i].kind == MEM) continue;
        unsigned long long differ = 0;
        for (int c = 0; c < n_check; ++c) {
            CK(cudaMemset(d_sc, 0xff, sc_n * 4));
            vs[i].launch(check_layers[c]);
            CK(cudaDeviceSynchronize());
            CK(cudaGetLastError());
            if (vs[i].kind == REF) {
                CK(cudaMemcpy(d_ref[c], d_sc, sc_n * 4, cudaMemcpyDeviceToDevice));
                const unsigned long long written = diff32(d_sc, nullptr, 0xffffffffu, sc_n, d_count);
                printf("ASB_CHECK rows %d s0 layer %d scores_written %llu expected %ld\n", T, check_layers[c], written, attended * n_head);
                if (written != (unsigned long long) attended * n_head) ++fail, verdict[i] = "REFERENCE INCOMPLETE";
                else if (verdict[i] != "REFERENCE INCOMPLETE") verdict[i] = "reference";
                continue;
            }
            const unsigned long long d = diff32(d_sc, d_ref[c], 0, sc_n, d_count);
            differ += d;
            if (vs[i].kind == APPROX && c == 0) {
                h_ref.resize(sc_n), h_sc.resize(sc_n);
                CK(cudaMemcpy(h_ref.data(), d_ref[c], sc_n * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(h_sc.data(), d_sc, sc_n * 4, cudaMemcpyDeviceToHost));
                double max_abs = 0, max_rel = 0, sum2 = 0, sum_abs = 0;
                long cnt = 0, bad = 0;
                for (int t = 0; t < T; ++t)
                    for (int h = 0; h < n_head; ++h) {
                        const size_t at = ((size_t) t * n_head + h) * max_vis;
                        for (int j = 0; j < nvis[t]; ++j) {
                            const double a = h_ref[at + j], b = h_sc[at + j], e = std::fabs(a - b);
                            if (!(e == e)) ++bad;
                            max_abs = std::max(max_abs, e), sum_abs += e, sum2 += a * a, ++cnt;
                            if (std::fabs(a) >= 1e-2) max_rel = std::max(max_rel, e / std::fabs(a));
                        }
                    }
                printf("ASB_DEV rows %d %s layer %d scores %ld differ_bitwise %llu max_abs_diff %.6g mean_abs_diff %.6g rms_score %.6g max_abs_diff_over_rms %.6g "
                       "max_rel_diff(|score|>=0.01) %.6g nan_or_unwritten %ld\n",
                       T, vs[i].id.c_str(), check_layers[c], cnt, d, max_abs, sum_abs / std::max(cnt, 1L), std::sqrt(sum2 / std::max(cnt, 1L)),
                       max_abs / std::max(std::sqrt(sum2 / std::max(cnt, 1L)), 1e-30), max_rel, bad);
            }
        }
        if (vs[i].kind == REF) continue;
        if (vs[i].kind == APPROX) {
            verdict[i] = differ ? "DIFFER (expected, see ASB_DEV)" : "MATCH (unexpected)";
        } else {
            verdict[i] = differ ? "DIFFER" : "MATCH";
            if (differ) ++fail;
        }
        printf("ASB_CHECK rows %d %s score_words_differ %llu of %zu %s\n", T, vs[i].id.c_str(), differ, sc_n * n_check, verdict[i].c_str());
    }

    // 2. time: rounds over all variants in turn (the same temperature and clock for all), one event pair per variant
    const int rounds = cf.warm + cf.reps;
    std::vector<cudaEvent_t> e0(vs.size()), e1(vs.size());
    for (size_t i = 0; i < vs.size(); ++i) {
        CK(cudaEventCreate(&e0[i]));
        CK(cudaEventCreate(&e1[i]));
    }
    std::vector<std::vector<double>> ms(vs.size());
    for (int rd = 0; rd < rounds; ++rd) {
        for (size_t i = 0; i < vs.size(); ++i) {
            CK(cudaEventRecord(e0[i], 0));
            for (int l = 0; l < n_attn; ++l) vs[i].launch(l);
            CK(cudaEventRecord(e1[i], 0));
        }
        CK(cudaDeviceSynchronize());
        for (size_t i = 0; i < vs.size(); ++i) {
            float tm = 0;
            CK(cudaEventElapsedTime(&tm, e0[i], e1[i]));
            if (rd >= cf.warm) ms[i].push_back(tm / n_attn);
        }
    }
    CK(cudaGetLastError());
    double s0_med = 0;
    for (size_t i = 0; i < vs.size(); ++i) {
        std::sort(ms[i].begin(), ms[i].end());
        const double mn = ms[i].front(), med = ms[i][ms[i].size() / 2];
        if (vs[i].id == "s0") s0_med = med;
        printf("ASB rows %4d overlap %.3f %-4s ms_layer_min %8.4f ms_layer_median %8.4f k_traffic_gb_s %7.1f ratio_to_s0 %6.3f speedup_vs_s0 %6.2f check %-30s | %s\n", T,
               pair_attended ? (double) pair_common / pair_attended : 0.0, vs[i].id.c_str(), mn, med, traffic / 1e9 / (med * 1e-3), s0_med > 0 ? med / s0_med : 0.0,
               s0_med > 0 ? s0_med / med : 0.0, verdict[i].c_str(), vs[i].name.c_str());
    }
    for (size_t i = 0; i < vs.size(); ++i) {
        CK(cudaEventDestroy(e0[i]));
        CK(cudaEventDestroy(e1[i]));
    }
    for (auto & tl : tilings)
        for (void * p : {(void *) tl.d_upos, (void *) tl.d_un, (void *) tl.d_uidx}) CK(cudaFree(p));
    for (void * p : {(void *) kv.k, (void *) kv.table, (void *) d_q, (void *) d_sc, (void *) d_ref[0], (void *) d_ref[1], (void *) d_slots, (void *) d_vis, (void *) d_nvis,
                     (void *) d_count})
        if (p) CK(cudaFree(p));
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
    std::vector<int> rows = {32, 1024};
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i], val = argv[i + 1];
        const int v = atoi(argv[i + 1]);
        if (k == "--rows") {
            rows.clear();
            for (auto & s : split(val)) rows.push_back(atoi(s.c_str()));
        } else if (k == "--ctx") cf.ctx = v;
        else if (k == "--seqs") cf.seqs = v;
        else if (k == "--overlap") cf.overlap = atof(argv[i + 1]);
        else if (k == "--layers") cf.layers = v;
        else if (k == "--reps") cf.reps = v;
        else if (k == "--warm") cf.warm = v;
        else if (k == "--top-k") cf.top_k = v;
        else if (k == "--ratio") cf.ratio = v;
        else if (k == "--pool-slack") cf.slack = atof(argv[i + 1]);
        else if (k == "--scatter") cf.scatter = v;
        else if (k == "--only") cf.only = split(val);
        else {
            fprintf(stderr, "unknown option %s\n", argv[i]);
            return 2;
        }
    }
    if (cf.reps < 1 || cf.layers < 1 || cf.ctx < 0 || cf.ratio < 1 || cf.top_k < cf.ratio || cf.top_k % cf.ratio || cf.overlap > 1.0 || cf.slack < 1.0) {
        fprintf(stderr, "reps, layers, ratio at least 1; top-k a multiple of ratio; overlap at most 1 (negative: independent rows); pool-slack at least 1\n");
        return 2;
    }
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    printf("ASB_DEVICE %s, %d SMs, %.0f MiB\n", prop.name, prop.multiProcessorCount, prop.totalGlobalMem / 1048576.0);
    int fail = 0;
    for (int T : rows) {
        if (T < 1) continue;
        fail += run_rows(cf, T);
    }
    printf("ASB_NOTE per (row, head, position) the score is one chain of 256 FMAs in dimension order; splitting it (several accumulators, pairwise, across threads,\n"
           "ASB_NOTE   Tensor Cores) changes the rounding. Bit-identical variants can only change which thread carries which chains and how the K bytes reach it:\n"
           "ASB_NOTE   s2 (load width), s3 (coalesced copy to shared memory), s4 (rows of a step sharing the K loads). s5 is outside the rule.\n");
    printf("ASB_RESULT %s\n", fail ? "FAILED: a candidate differs from s0 (see ASB_CHECK)" : "all candidates bit-equal to s0");
    return fail ? 1 : 0;
}
