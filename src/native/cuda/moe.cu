#include "housho/native/cuda/moe.h"
#include "housho/native/cuda/stream.h"

#include "housho/native/layout.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdlib>
#include <cstring>
#include <ctime>
#include <stdexcept>
#include <string>
#include <vector>

namespace housho::native::cuda {

namespace {

void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

template <class T> T * dalloc(size_t n, size_t & total) {
    void * p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
    total += n * sizeof(T);
    return (T *) p;
}

constexpr int kGroupMax = 8; // tokens of one expert per block: the n of mma m16n8k16
constexpr int kRouterTokens = 8, kRouterSegs = 32;
constexpr int kExpertWarps = 4, kExpertTiles = 4;

__global__ void to_half(const float * x, __half * y, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}

// Router: logits[t][e] = sum_i router[e][i] * x[t][i] in float64. One thread per expert; a
// block serves up to 8 tokens (the weights are read once for all of them) and one of
// kRouterSegs equal segments of the input, so that no thread runs a long serial loop. The
// segment sums are added in segment order by moe_router_sum. Each token has its own
// accumulators and the same instruction sequence whatever else is in the batch.
__global__ void moe_router(const float * wt, const float * x, int T, int d, int ne, double * part) {
    const int e = threadIdx.x, t0 = blockIdx.x * kRouterTokens, seg = blockIdx.y;
    const float * xp[kRouterTokens];
    double a[kRouterTokens];
    for (int j = 0; j < kRouterTokens; ++j) {
        xp[j] = x + (size_t) (t0 + j < T ? t0 + j : t0) * d;
        a[j] = 0.0;
    }
    const int i1 = (int) ((long) (seg + 1) * d / kRouterSegs);
    for (int i = (int) ((long) seg * d / kRouterSegs); i < i1; ++i) {
        const double w = wt[(size_t) i * ne + e];
        for (int j = 0; j < kRouterTokens; ++j) a[j] += w * (double) xp[j][i];
    }
    for (int j = 0; j < kRouterTokens; ++j)
        if (t0 + j < T) part[((size_t) seg * T + t0 + j) * ne + e] = a[j];
}

// HOUSHO_ROUTER_NT=auto: the same kernel with NT (1, 2, 4) token slots per block instead of 8, for steps of fewer than
// 8 tokens: moe_router evaluates 8 slots per block whatever T (slots beyond T repeat a token and are not stored). A
// token's accumulator sees the same operations in the same order, so the sums are bit-identical.
template <int NT>
__global__ void moe_router_nt(const float * wt, const float * x, int T, int d, int ne, double * part) {
    const int e = threadIdx.x, t0 = blockIdx.x * NT, seg = blockIdx.y;
    const float * xp[NT];
    double a[NT];
    for (int j = 0; j < NT; ++j) {
        xp[j] = x + (size_t) (t0 + j < T ? t0 + j : t0) * d;
        a[j] = 0.0;
    }
    const int i1 = (int) ((long) (seg + 1) * d / kRouterSegs);
    for (int i = (int) ((long) seg * d / kRouterSegs); i < i1; ++i) {
        const double w = wt[(size_t) i * ne + e];
        for (int j = 0; j < NT; ++j) a[j] += w * (double) xp[j][i];
    }
    for (int j = 0; j < NT; ++j)
        if (t0 + j < T) part[((size_t) seg * T + t0 + j) * ne + e] = a[j];
}

__global__ void moe_router_sum(const double * part, int T, int ne, float * logits) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) T * ne) return;
    double a = 0.0;
    for (int seg = 0; seg < kRouterSegs; ++seg) a += part[(size_t) seg * T * ne + i];
    logits[i] = (float) a;
}

// One block per token, one thread per expert. Rank by logit (ties to the lower index),
// softmax over all experts, weights renormalized over the chosen k.
__global__ void moe_topk(const float * logits, int ne, int k, int * sel_e, float * sel_w, float * margin) {
    __shared__ float l[1024];
    __shared__ float p[1024];
    __shared__ float top_p[64];
    __shared__ float edge[2];
    __shared__ double sum;
    __shared__ float wsum;
    const int e = threadIdx.x, t = blockIdx.x;
    const float me = logits[(size_t) t * ne + e];
    l[e] = me;
    __syncthreads();
    int rank = 0;
    for (int j = 0; j < ne; ++j) rank += (l[j] > me) || (l[j] == me && j < e);
    if (rank == 0) edge[0] = me; // maximum
    __syncthreads();
    p[e] = expf(me - edge[0]);
    __syncthreads();
    if (e == 0) {
        double s = 0;
        for (int j = 0; j < ne; ++j) s += p[j];
        sum = s;
    }
    __syncthreads();
    const float pe = (float) (p[e] / sum);
    if (rank < k) {
        sel_e[t * k + rank] = e;
        top_p[rank] = pe;
    }
    __syncthreads();
    if (rank == k - 1) edge[0] = me;
    if (rank == k) edge[1] = me;
    if (e == 0) {
        float s = 0;
        for (int j = 0; j < k; ++j) s += top_p[j];
        wsum = fmaxf(s, 6.103515625e-5f);
    }
    __syncthreads();
    if (rank < k) sel_w[t * k + rank] = pe / wsum;
    if (e == 0) margin[t] = k < ne ? edge[0] - edge[1] : 0.0f;
}

// Groups the T*k (token, expert) pairs by expert. One block, one thread per expert. Pairs
// of an expert keep token order, so the layout is a pure function of the selections.
__global__ void moe_group(const int * sel_e, int T, int k, int ne, int * pair_token, int * pair_of, ExpertGroup * groups, int * n_groups, int gmax) {
    __shared__ int cnt[1024];
    __shared__ int off[1024];
    __shared__ int goff[1024];
    const int e = threadIdx.x, P = T * k;
    int c = 0;
    for (int q = 0; q < P; ++q) c += sel_e[q] == e;
    cnt[e] = c;
    __syncthreads();
    if (e == 0) {
        int o = 0, g = 0;
        for (int j = 0; j < ne; ++j) {
            off[j] = o;
            goff[j] = g;
            o += cnt[j];
            g += (cnt[j] + gmax - 1) / gmax;
        }
        *n_groups = g;
    }
    __syncthreads();
    if (c == 0) return;
    int j = 0;
    for (int q = 0; q < P; ++q)
        if (sel_e[q] == e) {
            pair_token[off[e] + j] = q / k;
            pair_of[q] = off[e] + j;
            ++j;
        }
    for (int gi = 0; gi * gmax < c; ++gi) groups[goff[e] + gi] = ExpertGroup{e, off[e] + gi * gmax, min(gmax, c - gi * gmax)};
}

// HOUSHO_MOE_GROUP_SCAN=1: moe_group with the two running sums over the experts (pair offsets, group offsets) computed by
// all threads (a scan inside each warp, then the totals of the warps before) instead of by thread 0 alone. Integers:
// the layout is the same. Needs ne to be a multiple of 32.
__global__ void moe_group_scan(const int * sel_e, int T, int k, int ne, int * pair_token, int * pair_of, ExpertGroup * groups, int * n_groups, int gmax) {
    __shared__ int wc[32];
    __shared__ int wg[32];
    const int e = threadIdx.x, P = T * k, lane = e & 31, w = e >> 5;
    int c = 0;
    for (int q = 0; q < P; ++q) c += sel_e[q] == e;
    const int g = (c + gmax - 1) / gmax;
    int ic = c, ig = g;                                          // inclusive sums over the lanes of the warp
    for (int dlt = 1; dlt < 32; dlt <<= 1) {
        const int vc = __shfl_up_sync(0xffffffffu, ic, dlt), vg = __shfl_up_sync(0xffffffffu, ig, dlt);
        if (lane >= dlt) ic += vc, ig += vg;
    }
    if (lane == 31) wc[w] = ic, wg[w] = ig;
    __syncthreads();
    int off = ic - c, goff = ig - g;
    for (int j = 0; j < w; ++j) off += wc[j], goff += wg[j];
    if (e == ne - 1) *n_groups = goff + g;
    if (c == 0) return;
    int j = 0;
    for (int q = 0; q < P; ++q)
        if (sel_e[q] == e) {
            pair_token[off + j] = q / k;
            pair_of[q] = off + j;
            ++j;
        }
    for (int gi = 0; gi * gmax < c; ++gi) groups[goff + gi] = ExpertGroup{e, off + gi * gmax, min(gmax, c - gi * gmax)};
}

constexpr int kTileA = 288, kTileB = 272, kSuperB = 8 * kTileB + 32;

__device__ __forceinline__ void mmaf(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, float & c0, float & c1, float & c2, float & c3) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// As mma2 for up to 16 tokens of one expert: the decoded weight operands are used for the tokens 0..7 (xw, c) and,
// when wide, for the tokens 8..15 (xv, e). Each token's column goes through the same operations as in mma2.
__device__ __forceinline__ void mma2w(const uint32_t * lut, uint32_t wa, uint32_t wb, const uint32_t * xw, const uint32_t * xv, bool wide, float & c0, float & c1,
                                      float & c2, float & c3, float & e0, float & e1, float & e2, float & e3) {
    uint32_t a0 = lut[wa & 255], a1 = lut[wb & 255], a2 = lut[(wa >> 8) & 255], a3 = lut[(wb >> 8) & 255];
    mmaf(a0, a1, a2, a3, xw[0], xw[1], c0, c1, c2, c3);
    if (wide) mmaf(a0, a1, a2, a3, xv[0], xv[1], e0, e1, e2, e3);
    a0 = lut[(wa >> 16) & 255], a1 = lut[(wb >> 16) & 255], a2 = lut[wa >> 24], a3 = lut[wb >> 24];
    mmaf(a0, a1, a2, a3, xw[2], xw[3], c0, c1, c2, c3);
    if (wide) mmaf(a0, a1, a2, a3, xv[2], xv[3], e0, e1, e2, e3);
}

__device__ __forceinline__ void mma2(const uint32_t * lut, uint32_t wa, uint32_t wb, const uint32_t * xw, float & c0, float & c1, float & c2, float & c3) {
    uint32_t a0 = lut[wa & 255], a1 = lut[wb & 255], a2 = lut[(wa >> 8) & 255], a3 = lut[(wb >> 8) & 255];
    uint32_t b0 = xw[0], b1 = xw[1];
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    a0 = lut[(wa >> 16) & 255], a1 = lut[(wb >> 16) & 255], a2 = lut[wa >> 24], a3 = lut[wb >> 24];
    b0 = xw[2], b1 = xw[3];
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// y[pair] = W[expert of the pair] * x[x_index[pair]] for all pairs of one group, on Tensor
// Cores (mma m16n8k16, float16 operands, float32 accumulation). Lane (gid = lane/4,
// tid = lane%4) holds rows gid and gid+8 and token gid. The k slots of the two mma of a
// 32-column block are permuted so that a lane's four code bytes of a row are one 32-bit
// word. The launch has a fixed grid; blocks beyond the number of groups return.
template <int KIND>
__global__ void moe_expert(const uint8_t * tiles, const uint32_t * lut_g, const __half * xh, const int * x_index, const ExpertGroup * groups,
                           const int * n_groups, float * y, int rows, int cols, int tpb) {
    __shared__ uint32_t lut[256];
    if ((int) blockIdx.x >= *n_groups) return;
    const ExpertGroup g = groups[blockIdx.x];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) lut[i] = lut_g[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int gid = lane >> 2, tid = lane & 3;
    const int ngrp = cols / 32, ntile = rows / 16;
    const size_t row_bytes = KIND == 0 ? (size_t) ngrp * kTileA : (size_t) (ngrp / 8) * kSuperB;
    const int tile_end = min((int) (blockIdx.y + 1) * tpb, ntile);
    // token slots beyond g.count repeat slot 0; their output columns are not stored
    const uint32_t * xb = (const uint32_t *) (xh + (size_t) x_index[g.first_pair + (gid < g.count ? gid : 0)] * cols) + 4 * tid;
    const uint32_t * xv = (const uint32_t *) (xh + (size_t) x_index[g.first_pair + (gid + 8 < g.count ? gid + 8 : 0)] * cols) + 4 * tid;
    const bool wide = g.count > 8;
    const int n0 = 2 * tid, n1 = 2 * tid + 1;
    for (int tile = blockIdx.y * tpb + warp; tile < tile_end; tile += blockDim.x / 32) {
        const uint8_t * tp = tiles + ((size_t) g.expert * ntile + tile) * row_bytes;
        float t0 = 0, t1 = 0, t2 = 0, t3 = 0, u0 = 0, u1 = 0, u2 = 0, u3 = 0;
        if (KIND == 0) {
            for (int grp = 0; grp < ngrp; ++grp, tp += kTileA) {
                const uint32_t wa = ((const uint32_t *) tp)[lane], wb = ((const uint32_t *) tp)[32 + lane];
                const __half * sc = (const __half *) (tp + 256);
                const float s0 = __half2float(sc[gid]), s1 = __half2float(sc[8 + gid]);
                float c0 = 0, c1 = 0, c2 = 0, c3 = 0, e0 = 0, e1 = 0, e2 = 0, e3 = 0;
                mma2w(lut, wa, wb, xb + grp * 16, xv + grp * 16, wide, c0, c1, c2, c3, e0, e1, e2, e3);
                t0 += s0 * c0;
                t1 += s0 * c1;
                t2 += s1 * c2;
                t3 += s1 * c3;
                if (wide) {
                    u0 += s0 * e0;
                    u1 += s0 * e1;
                    u2 += s1 * e2;
                    u3 += s1 * e3;
                }
            }
        } else {
            for (int sg = 0; sg < ngrp / 8; ++sg, tp += kSuperB) {
                const __half * dp = (const __half *) (tp + 8 * kTileB);
                const float d0 = __half2float(dp[gid]), d1 = __half2float(dp[8 + gid]);
                for (int g8 = 0; g8 < 8; ++g8) {
                    const uint8_t * cb = tp + g8 * kTileB;
                    const uint32_t wa = ((const uint32_t *) cb)[lane], wb = ((const uint32_t *) cb)[32 + lane];
                    const int8_t * mu = (const int8_t *) (cb + 256);
                    const float s0 = d0 * (float) mu[gid], s1 = d1 * (float) mu[8 + gid];
                    float c0 = 0, c1 = 0, c2 = 0, c3 = 0, e0 = 0, e1 = 0, e2 = 0, e3 = 0;
                    mma2w(lut, wa, wb, xb + (sg * 8 + g8) * 16, xv + (sg * 8 + g8) * 16, wide, c0, c1, c2, c3, e0, e1, e2, e3);
                    t0 += s0 * c0;
                    t1 += s0 * c1;
                    t2 += s1 * c2;
                    t3 += s1 * c3;
                    if (wide) {
                        u0 += s0 * e0;
                        u1 += s0 * e1;
                        u2 += s1 * e2;
                        u3 += s1 * e3;
                    }
                }
            }
        }
        const int ra = tile * 16 + gid, rb = ra + 8;
        if (n0 < g.count) {
            y[(size_t) (g.first_pair + n0) * rows + ra] = t0;
            y[(size_t) (g.first_pair + n0) * rows + rb] = t2;
        }
        if (n1 < g.count) {
            y[(size_t) (g.first_pair + n1) * rows + ra] = t1;
            y[(size_t) (g.first_pair + n1) * rows + rb] = t3;
        }
        if (n0 + 8 < g.count) {
            y[(size_t) (g.first_pair + n0 + 8) * rows + ra] = u0;
            y[(size_t) (g.first_pair + n0 + 8) * rows + rb] = u2;
        }
        if (n1 + 8 < g.count) {
            y[(size_t) (g.first_pair + n1 + 8) * rows + ra] = u1;
            y[(size_t) (g.first_pair + n1 + 8) * rows + rb] = u3;
        }
    }
}

// The same product for IQ3_S kept in the fields of the file (kind 3). A lane's 8 columns of
// a row are two grid entries of four magnitudes and one byte of signs: two 64-bit lookups
// in a shared copy of the grid (float16 magnitudes) and a sign flip in registers give the
// operands of the two mma. The operands, their order and the scales are those of the
// expanded form (kind 1), so the results are bitwise the same.
constexpr int kTileC = 216, kSuperC = 8 * kTileC + 32;

__device__ __forceinline__ void mma1(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, float & c0, float & c1, float & c2, float & c3) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// sign bits b0, b1 -> the sign bits of two float16 in a 32-bit word
__device__ __forceinline__ uint32_t sign2(uint32_t b) { return ((b & 3u) * 0x40008000u) & 0x80008000u; }

__global__ void moe_expert_iq3(const uint8_t * tiles, const uint64_t * grid_g, const __half * xh, const int * x_index, const ExpertGroup * groups, const int * n_groups,
                               float * y, int rows, int cols, int tpb) {
    __shared__ uint64_t grid[512];
    if ((int) blockIdx.x >= *n_groups) return;
    const ExpertGroup g = groups[blockIdx.x];
    for (int i = threadIdx.x; i < 512; i += blockDim.x) grid[i] = grid_g[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int gid = lane >> 2, tid = lane & 3;
    const int nsup = cols / 256, ntile = rows / 16;
    const size_t row_bytes = (size_t) nsup * kSuperC;
    const int tile_end = min((int) (blockIdx.y + 1) * tpb, ntile);
    const uint32_t * xb = (const uint32_t *) (xh + (size_t) x_index[g.first_pair + (gid < g.count ? gid : 0)] * cols) + 4 * tid;
    const uint32_t * xv = (const uint32_t *) (xh + (size_t) x_index[g.first_pair + (gid + 8 < g.count ? gid + 8 : 0)] * cols) + 4 * tid;
    const bool wide = g.count > 8;
    const int n0 = 2 * tid, n1 = 2 * tid + 1;
    for (int tile = blockIdx.y * tpb + warp; tile < tile_end; tile += blockDim.x / 32) {
        const uint8_t * tp = tiles + ((size_t) g.expert * ntile + tile) * row_bytes;
        float t0 = 0, t1 = 0, t2 = 0, t3 = 0, u0 = 0, u1 = 0, u2 = 0, u3 = 0;
        for (int sg = 0; sg < nsup; ++sg, tp += kSuperC) {
            const __half * dp = (const __half *) (tp + 8 * kTileC);
            const float d0 = __half2float(dp[gid]), d1 = __half2float(dp[8 + gid]);
            for (int g8 = 0; g8 < 8; ++g8) {
                const uint8_t * cb = tp + g8 * kTileC;
                const uint32_t q = ((const uint32_t *) cb)[lane];
                const uint32_t sb = ((const uint16_t *) (cb + 128))[lane];
                const uint32_t h = ((const uint16_t *) (cb + 192))[gid] >> (2 * tid);
                const uint32_t m = cb[208 + gid];
                const uint64_t ga1 = grid[(q & 255) | ((h & 1) << 8)], ga2 = grid[((q >> 8) & 255) | ((h & 2) << 7)];
                const uint64_t gb1 = grid[((q >> 16) & 255) | ((h >> 8 & 1) << 8)], gb2 = grid[(q >> 24) | ((h >> 9 & 1) << 8)];
                const float s0 = d0 * (float) (int) (1 + 2 * (m & 15)), s1 = d1 * (float) (int) (1 + 2 * (m >> 4));
                const uint32_t * xw = xb + (sg * 8 + g8) * 16, * xu = xv + (sg * 8 + g8) * 16;
                float c0 = 0, c1 = 0, c2 = 0, c3 = 0, e0 = 0, e1 = 0, e2 = 0, e3 = 0;
                uint32_t a0 = (uint32_t) ga1 ^ sign2(sb), a1 = (uint32_t) gb1 ^ sign2(sb >> 8), a2 = (uint32_t) (ga1 >> 32) ^ sign2(sb >> 2), a3 = (uint32_t) (gb1 >> 32) ^ sign2(sb >> 10);
                mma1(a0, a1, a2, a3, xw[0], xw[1], c0, c1, c2, c3);
                if (wide) mma1(a0, a1, a2, a3, xu[0], xu[1], e0, e1, e2, e3);
                a0 = (uint32_t) ga2 ^ sign2(sb >> 4), a1 = (uint32_t) gb2 ^ sign2(sb >> 12), a2 = (uint32_t) (ga2 >> 32) ^ sign2(sb >> 6), a3 = (uint32_t) (gb2 >> 32) ^ sign2(sb >> 14);
                mma1(a0, a1, a2, a3, xw[2], xw[3], c0, c1, c2, c3);
                if (wide) mma1(a0, a1, a2, a3, xu[2], xu[3], e0, e1, e2, e3);
                t0 += s0 * c0;
                t1 += s0 * c1;
                t2 += s1 * c2;
                t3 += s1 * c3;
                if (wide) {
                    u0 += s0 * e0;
                    u1 += s0 * e1;
                    u2 += s1 * e2;
                    u3 += s1 * e3;
                }
            }
        }
        const int ra = tile * 16 + gid, rb = ra + 8;
        if (n0 < g.count) {
            y[(size_t) (g.first_pair + n0) * rows + ra] = t0;
            y[(size_t) (g.first_pair + n0) * rows + rb] = t2;
        }
        if (n1 < g.count) {
            y[(size_t) (g.first_pair + n1) * rows + ra] = t1;
            y[(size_t) (g.first_pair + n1) * rows + rb] = t3;
        }
        if (n0 + 8 < g.count) {
            y[(size_t) (g.first_pair + n0 + 8) * rows + ra] = u0;
            y[(size_t) (g.first_pair + n0 + 8) * rows + rb] = u2;
        }
        if (n1 + 8 < g.count) {
            y[(size_t) (g.first_pair + n1 + 8) * rows + ra] = u1;
            y[(size_t) (g.first_pair + n1 + 8) * rows + rb] = u3;
        }
    }
}

// The same product for expert matrices stored as Q8_0 (the down projection of a few
// layers). Tile: 16 rows x 32 int8 codes row-major, then the 16 float16 block scales
// (544 bytes, 8.5 bits per weight as in the file). k-slot permutation as in dense.cu.
constexpr int kTileQ8 = 544;
__global__ void moe_expert_q8(const uint8_t * tiles, const __half * xh, const int * x_index, const ExpertGroup * groups, const int * n_groups, float * y, int rows,
                              int cols, int tpb) {
    __shared__ uint16_t lut[256];
    if ((int) blockIdx.x >= *n_groups) return;
    const ExpertGroup g = groups[blockIdx.x];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) lut[i] = __half_as_ushort(__float2half((float) (int8_t) i));
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int gid = lane >> 2, tid = lane & 3;
    const int ngrp = cols / 32, ntile = rows / 16;
    const int tile_end = min((int) (blockIdx.y + 1) * tpb, ntile);
    const uint32_t * xb = (const uint32_t *) (xh + (size_t) x_index[g.first_pair + (gid < g.count ? gid : 0)] * cols) + 2 * tid;
    const uint32_t * xv = (const uint32_t *) (xh + (size_t) x_index[g.first_pair + (gid + 8 < g.count ? gid + 8 : 0)] * cols) + 2 * tid;
    const bool wide = g.count > 8;
    const int n0 = 2 * tid, n1 = 2 * tid + 1;
    for (int tile = blockIdx.y * tpb + warp; tile < tile_end; tile += blockDim.x / 32) {
        const uint8_t * tp = tiles + ((size_t) g.expert * ntile + tile) * ngrp * kTileQ8;
        float t0 = 0, t1 = 0, t2 = 0, t3 = 0, u0 = 0, u1 = 0, u2 = 0, u3 = 0;
        for (int grp = 0; grp < ngrp; ++grp, tp += kTileQ8) {
            const uint32_t * wp = (const uint32_t *) tp;
            const uint32_t wa0 = wp[gid * 8 + tid], wa1 = wp[gid * 8 + 4 + tid];
            const uint32_t wb0 = wp[(gid + 8) * 8 + tid], wb1 = wp[(gid + 8) * 8 + 4 + tid];
            const __half * sc = (const __half *) (tp + 512);
            const float s0 = __half2float(sc[gid]), s1 = __half2float(sc[gid + 8]);
            const uint32_t * xw = xb + grp * 16, * xu = xv + grp * 16;
            float c0 = 0, c1 = 0, c2 = 0, c3 = 0, e0 = 0, e1 = 0, e2 = 0, e3 = 0;
            uint32_t a0 = (uint32_t) lut[wa0 & 255] | ((uint32_t) lut[(wa0 >> 8) & 255] << 16), a1 = (uint32_t) lut[wb0 & 255] | ((uint32_t) lut[(wb0 >> 8) & 255] << 16);
            uint32_t a2 = (uint32_t) lut[(wa0 >> 16) & 255] | ((uint32_t) lut[wa0 >> 24] << 16), a3 = (uint32_t) lut[(wb0 >> 16) & 255] | ((uint32_t) lut[wb0 >> 24] << 16);
            mmaf(a0, a1, a2, a3, xw[0], xw[1], c0, c1, c2, c3);
            if (wide) mmaf(a0, a1, a2, a3, xu[0], xu[1], e0, e1, e2, e3);
            a0 = (uint32_t) lut[wa1 & 255] | ((uint32_t) lut[(wa1 >> 8) & 255] << 16), a1 = (uint32_t) lut[wb1 & 255] | ((uint32_t) lut[(wb1 >> 8) & 255] << 16);
            a2 = (uint32_t) lut[(wa1 >> 16) & 255] | ((uint32_t) lut[wa1 >> 24] << 16), a3 = (uint32_t) lut[(wb1 >> 16) & 255] | ((uint32_t) lut[wb1 >> 24] << 16);
            mmaf(a0, a1, a2, a3, xw[8], xw[9], c0, c1, c2, c3);
            if (wide) mmaf(a0, a1, a2, a3, xu[8], xu[9], e0, e1, e2, e3);
            t0 += s0 * c0;
            t1 += s0 * c1;
            t2 += s1 * c2;
            t3 += s1 * c3;
            if (wide) {
                u0 += s0 * e0;
                u1 += s0 * e1;
                u2 += s1 * e2;
                u3 += s1 * e3;
            }
        }
        const int ra = tile * 16 + gid, rb = ra + 8;
        if (n0 < g.count) {
            y[(size_t) (g.first_pair + n0) * rows + ra] = t0;
            y[(size_t) (g.first_pair + n0) * rows + rb] = t2;
        }
        if (n1 < g.count) {
            y[(size_t) (g.first_pair + n1) * rows + ra] = t1;
            y[(size_t) (g.first_pair + n1) * rows + rb] = t3;
        }
        if (n0 + 8 < g.count) {
            y[(size_t) (g.first_pair + n0 + 8) * rows + ra] = u0;
            y[(size_t) (g.first_pair + n0 + 8) * rows + rb] = u2;
        }
        if (n1 + 8 < g.count) {
            y[(size_t) (g.first_pair + n1 + 8) * rows + ra] = u1;
            y[(size_t) (g.first_pair + n1 + 8) * rows + rb] = u3;
        }
    }
}

// h = up * silu(gate), stored as float16 for the down projection
__global__ void moe_act(const float * up, const float * gate, __half * h, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gt = gate[i];
    h[i] = __float2half(up[i] * (gt / (1.0f + expf(-gt))));
}

// y[t] = sum over the token's k experts, in order of weight, of weight * down[pair]
__global__ void moe_reduce(const float * dn, const int * pair_of, const float * sel_w, int k, int d, float * y) {
    const int t = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= d) return;
    float a = 0;
    for (int i = 0; i < k; ++i) a += sel_w[t * k + i] * dn[(size_t) pair_of[t * k + i] * d + j];
    y[(size_t) t * d + j] = a;
}

ExpertMat upload_expert(const GTensor & t, size_t & total) {
    ExpertMat m;
    m.cols = (int) t.dim(0);
    m.rows = (int) t.dim(1);
    const int ne = (int) t.dim(2), ngrp = m.cols / 32, ntile = m.rows / 16;
    if (m.cols % 32 || m.rows % 16) throw std::runtime_error(t.name + ": shape not a multiple of the tile");
    if (t.type == GType::Q8_0) {
        // Q8_0 block: float16 scale, 32 int8 codes; blocks run along a row
        m.kind = 2;
        std::vector<uint8_t> tiles((size_t) ne * ntile * ngrp * kTileQ8);
#pragma omp parallel for
        for (int e = 0; e < ne; ++e)
            for (int tl = 0; tl < ntile; ++tl)
                for (int gr = 0; gr < ngrp; ++gr) {
                    uint8_t * tt = &tiles[(((size_t) e * ntile + tl) * ngrp + gr) * kTileQ8];
                    for (int r = 0; r < 16; ++r) {
                        const uint8_t * blk = t.data + (((size_t) e * m.rows + tl * 16 + r) * ngrp + gr) * 34;
                        memcpy(tt + 512 + r * 2, blk, 2);
                        memcpy(tt + r * 32, blk + 2, 32);
                    }
                }
        m.bytes = tiles.size();
        m.tiles = dalloc<uint8_t>(tiles.size(), total);
        ck(cudaMemcpy(m.tiles, tiles.data(), tiles.size(), cudaMemcpyHostToDevice), "upload tiles");
        return m;
    }
    if (t.type == GType::IQ3_S && !getenv("HOUSHO_IQ3S_EXPAND")) {
        if (m.cols % 256) throw std::runtime_error(t.name + ": row length is not a multiple of the 256-value block");
        m.kind = 3;
        const int nsup = m.cols / 256;
        std::vector<uint8_t> tiles((size_t) ne * ntile * nsup * kSuperC, 0);
#pragma omp parallel for
        for (int e = 0; e < ne; ++e)
            for (int tl = 0; tl < ntile; ++tl)
                for (int sg = 0; sg < nsup; ++sg) {
                    uint8_t * sp = &tiles[(((size_t) e * ntile + tl) * nsup + sg) * kSuperC];
                    for (int r = 0; r < 16; ++r) {
                        // file block: float16 d, 64 low index bytes, 8 high-bit bytes, 32 sign bytes, 4 bytes of scale nibbles
                        const uint8_t * blk = t.data + (((size_t) e * m.rows + tl * 16 + r) * nsup + sg) * 110;
                        const int gid = r & 7, hi = r >> 3;
                        memcpy(sp + 8 * kTileC + r * 2, blk, 2);
                        for (int ib = 0; ib < 8; ++ib) {
                            uint8_t * cb = sp + ib * kTileC;
                            const uint8_t * qs = blk + 2 + ib * 8, * sn = blk + 74 + ib * 4;
                            for (int tid = 0; tid < 4; ++tid) {
                                uint8_t * q = cb + (gid * 4 + tid) * 4 + hi * 2;
                                q[0] = qs[2 * tid], q[1] = qs[2 * tid + 1];
                                cb[128 + (gid * 4 + tid) * 2 + hi] = sn[tid];
                            }
                            cb[192 + gid * 2 + hi] = blk[66 + ib];
                            const int nib = (blk[106 + ib / 2] >> (4 * (ib % 2))) & 0xf;
                            cb[208 + gid] |= (uint8_t) (nib << (4 * hi));
                        }
                    }
                }
        m.bytes = tiles.size();
        m.tiles = dalloc<uint8_t>(tiles.size(), total);
        ck(cudaMemcpy(m.tiles, tiles.data(), tiles.size(), cudaMemcpyHostToDevice), "upload tiles");
        uint64_t grid[512];
        const uint32_t * gt = iq3s_grid();
        for (int i = 0; i < 512; ++i) {
            grid[i] = 0;
            for (int j = 0; j < 4; ++j) {
                const unsigned v = (gt[i] >> (8 * j)) & 255;
                if (!(v & 1) || v > 15) throw std::runtime_error("IQ3_S grid value is not an odd number up to 15");
                const __half hv = __float2half((float) v);
                uint16_t b;
                memcpy(&b, &hv, 2);
                grid[i] |= (uint64_t) b << (16 * j);
            }
        }
        m.grid = dalloc<uint64_t>(512, total);
        ck(cudaMemcpy(m.grid, grid, sizeof(grid), cudaMemcpyHostToDevice), "upload grid");
        return m;
    }
    if (!n4_supported(t.type)) throw std::runtime_error(t.name + ": expert encoding is not supported");
    const N4Tensor n4 = to_n4(t, 0, t.elements());
    m.kind = n4.mult.empty() ? 0 : 1;
    if (m.kind == 1 && m.cols % 256) throw std::runtime_error(t.name + ": row length is not a multiple of the 256-value block");
    const size_t row_bytes = m.kind == 0 ? (size_t) ngrp * kTileA : (size_t) (ngrp / 8) * kSuperB;
    std::vector<uint8_t> tiles((size_t) ne * ntile * row_bytes);
#pragma omp parallel for
    for (int e = 0; e < ne; ++e)
        for (int tl = 0; tl < ntile; ++tl) {
            uint8_t * base = &tiles[((size_t) e * ntile + tl) * row_bytes];
            for (int gr = 0; gr < ngrp; ++gr) {
                uint8_t * cb = m.kind == 0 ? base + (size_t) gr * kTileA : base + (size_t) (gr / 8) * kSuperB + (gr % 8) * kTileB;
                for (int r = 0; r < 16; ++r) {
                    const size_t row = (size_t) e * m.rows + tl * 16 + r;
                    const size_t grp_index = row * ngrp + gr; // 32-value group of the tensor
                    memcpy(cb + r * 16, &n4.codes[grp_index * 16], 16);
                    if (m.kind == 0) {
                        memcpy(cb + 256 + r * 2, &n4.d[grp_index], 2);
                    } else {
                        cb[256 + r] = (uint8_t) n4.mult[grp_index];
                        if (gr % 8 == 0) memcpy(base + (size_t) (gr / 8) * kSuperB + 8 * kTileB + r * 2, &n4.d[grp_index / 8], 2);
                    }
                }
            }
        }
    m.bytes = tiles.size();
    m.tiles = dalloc<uint8_t>(tiles.size(), total);
    ck(cudaMemcpy(m.tiles, tiles.data(), tiles.size(), cudaMemcpyHostToDevice), "upload tiles");
    uint32_t lut[256];
    for (int i = 0; i < 256; ++i) {
        const __half lo = __float2half((float) n4.table[i & 0xf]), hi = __float2half((float) n4.table[i >> 4]);
        uint16_t a, b;
        memcpy(&a, &lo, 2);
        memcpy(&b, &hi, 2);
        lut[i] = (uint32_t) a | ((uint32_t) b << 16);
    }
    m.lut = dalloc<uint32_t>(256, total);
    ck(cudaMemcpy(m.lut, lut, sizeof(lut), cudaMemcpyHostToDevice), "upload lut");
    return m;
}

} // namespace

MoeWeights moe_upload(const Gguf & g, int layer) {
    const std::string p = "blk." + std::to_string(layer) + ".";
    MoeWeights w;
    const GTensor & r = g.get(p + "ffn_gate_inp.weight");
    if (r.type != GType::F32) throw std::runtime_error("router weights are expected in float32");
    w.d = (int) r.dim(0);
    w.ne = (int) r.dim(1);
    w.k = (int) g.u64(g.str("general.architecture") + ".expert_used_count");
    if (w.ne > 1024 || w.k > 64) throw std::runtime_error("expert counts beyond the kernel limits");
    std::vector<float> rw((size_t) w.d * w.ne), rt(rw.size());
    dequantize(r, 0, rw.size(), rw.data());
    for (int e = 0; e < w.ne; ++e)
        for (int i = 0; i < w.d; ++i) rt[(size_t) i * w.ne + e] = rw[(size_t) e * w.d + i];
    w.router_t = dalloc<float>(rt.size(), w.bytes);
    ck(cudaMemcpy(w.router_t, rt.data(), rt.size() * 4, cudaMemcpyHostToDevice), "upload router");
    w.up = upload_expert(g.get(p + "ffn_up_exps.weight"), w.bytes);
    w.gate = upload_expert(g.get(p + "ffn_gate_exps.weight"), w.bytes);
    w.down = upload_expert(g.get(p + "ffn_down_exps.weight"), w.bytes);
    w.nf = w.up.rows;
    return w;
}

MoeWorkspace moe_workspace(const MoeWeights & w, int max_tokens) {
    MoeWorkspace s;
    s.max_tokens = max_tokens;
    const size_t T = max_tokens, P = T * w.k;
    s.max_groups = (int) std::min<size_t>(P, w.ne + P / kGroupMax);
    s.xh = dalloc<__half>(T * w.d, s.bytes);
    s.logits = dalloc<float>(T * w.ne, s.bytes);
    s.router_part = dalloc<double>(kRouterSegs * T * w.ne, s.bytes);
    s.sel_e = dalloc<int>(P, s.bytes);
    s.sel_w = dalloc<float>(P, s.bytes);
    s.margin = dalloc<float>(T, s.bytes);
    s.pair_token = dalloc<int>(P, s.bytes);
    s.pair_of = dalloc<int>(P, s.bytes);
    s.ident = dalloc<int>(P, s.bytes);
    s.groups = dalloc<ExpertGroup>(s.max_groups, s.bytes);
    s.n_groups = dalloc<int>(1, s.bytes);
    s.up = dalloc<float>(P * w.nf, s.bytes);
    s.gate = dalloc<float>(P * w.nf, s.bytes);
    s.hh = dalloc<__half>(P * w.nf, s.bytes);
    s.dn = dalloc<float>(P * w.d, s.bytes);
    std::vector<int> id(P);
    for (size_t i = 0; i < P; ++i) id[i] = (int) i;
    ck(cudaMemcpy(s.ident, id.data(), P * 4, cudaMemcpyHostToDevice), "upload ident");
    return s;
}

// Optional per-kernel timing (synchronizes after every launch): for profiling only.
double g_moe_prof[8];
bool g_moe_prof_on = false;
namespace {
struct Tick {
    int slot;
    double t0 = 0;
    static double now() {
        timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        return ts.tv_sec + ts.tv_nsec * 1e-9;
    }
    explicit Tick(int s) : slot(s) {
        if (g_moe_prof_on) t0 = now();
    }
    ~Tick() {
        if (g_moe_prof_on) {
            cudaDeviceSynchronize();
            g_moe_prof[slot] += now() - t0;
        }
    }
};
} // namespace

// Tokens of one expert per block: 8 (default, one mma column set) or 16 (HOUSHO_MOE_GROUP=16 or set_moe_group):
// the decoded weights of a block then serve two column sets, so an expert's weights are read half as often.
static int g_moe_group = 0;
static int moe_group_max() {
    if (!g_moe_group) {
        const char * e = getenv("HOUSHO_MOE_GROUP");
        g_moe_group = e && atoi(e) == 16 ? 16 : 8;
    }
    return g_moe_group;
}
void set_moe_group(int n) { g_moe_group = n == 16 ? 16 : 8; }

static bool g_moe_stats_on = false;
static MoeStats g_moe_stats;
void moe_stats_enable(bool on) { g_moe_stats_on = on; }
bool moe_measuring() { return g_moe_prof_on || g_moe_stats_on; }   // measurements that read back inside a step
MoeStats moe_stats_take() { MoeStats r = g_moe_stats; g_moe_stats = MoeStats(); return r; }

void moe_forward(const MoeWeights & w, MoeWorkspace & s, const float * d_x, int T, float * d_y) {
    if (T > s.max_tokens) throw std::runtime_error("moe_forward: more tokens than the workspace holds");
    const int P = T * w.k;
    const int groups = (int) std::min<size_t>(P, w.ne + P / kGroupMax);
    const size_t nx = (size_t) T * w.d, nh = (size_t) P * w.nf;
    {
        Tick t(0);
        to_half<<<(unsigned) ((nx + 255) / 256), 256, 0, hs()>>>(d_x, (__half *) s.xh, nx);
    }
    {
        Tick t(1);
        static const bool nt_auto = [] { const char * e = getenv("HOUSHO_ROUTER_NT"); return e && !strcmp(e, "auto"); }();
        if (nt_auto && T == 1) moe_router_nt<1><<<dim3(1, kRouterSegs), w.ne, 0, hs()>>>(w.router_t, d_x, T, w.d, w.ne, s.router_part);
        else if (nt_auto && T == 2) moe_router_nt<2><<<dim3(1, kRouterSegs), w.ne, 0, hs()>>>(w.router_t, d_x, T, w.d, w.ne, s.router_part);
        else if (nt_auto && T <= 4) moe_router_nt<4><<<dim3(1, kRouterSegs), w.ne, 0, hs()>>>(w.router_t, d_x, T, w.d, w.ne, s.router_part);
        else
        moe_router<<<dim3((T + kRouterTokens - 1) / kRouterTokens, kRouterSegs), w.ne, 0, hs()>>>(w.router_t, d_x, T, w.d, w.ne, s.router_part);
        moe_router_sum<<<(unsigned) (((size_t) T * w.ne + 255) / 256), 256, 0, hs()>>>(s.router_part, T, w.ne, s.logits);
    }
    {
        Tick t(2);
        moe_topk<<<T, w.ne, 0, hs()>>>(s.logits, w.ne, w.k, s.sel_e, s.sel_w, s.margin);
    }
    {
        Tick t(3);
        static const bool scan = [] { const char * e = getenv("HOUSHO_MOE_GROUP_SCAN"); return e && atoi(e) != 0; }();
        if (scan && w.ne % 32 == 0 && w.ne <= 1024) moe_group_scan<<<1, w.ne, 0, hs()>>>(s.sel_e, T, w.k, w.ne, s.pair_token, s.pair_of, s.groups, s.n_groups, moe_group_max());
        else
        moe_group<<<1, w.ne, 0, hs()>>>(s.sel_e, T, w.k, w.ne, s.pair_token, s.pair_of, s.groups, s.n_groups, moe_group_max());
    }
    if (g_moe_stats_on) {                                        // measurement only: one readback per layer and step
        cudaDeviceSynchronize();
        std::vector<int> sel((size_t) P);
        int ng = 0;
        cudaMemcpy(sel.data(), s.sel_e, (size_t) P * sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(&ng, s.n_groups, sizeof(int), cudaMemcpyDeviceToHost);
        std::vector<int> cnt((size_t) w.ne, 0);
        for (int e : sel) cnt[(size_t) e]++;
        int distinct = 0, mx = 0;
        for (int c : cnt) distinct += c > 0, mx = std::max(mx, c);
        MoeStats & st = g_moe_stats;
        st.calls++;
        st.tokens += T;
        st.pairs += P;
        st.groups += ng;
        st.distinct += distinct;
        st.max_share += (double) mx / P;
        const double per_expert = (double) (w.up.bytes + w.gate.bytes + w.down.bytes) / w.ne;
        st.bytes_grouped += ng * per_expert;
        st.bytes_once += distinct * per_expert;
        st.bytes_per_pair += P * per_expert;
    }
    auto expert = [&](const ExpertMat & m, const void * xh, const int * index, float * y) {
        const dim3 grid(groups, (m.rows / 16 + kExpertTiles - 1) / kExpertTiles);
        if (m.kind == 2) moe_expert_q8<<<grid, kExpertWarps * 32, 0, hs()>>>(m.tiles, (const __half *) xh, index, s.groups, s.n_groups, y, m.rows, m.cols, kExpertTiles);
        else if (m.kind == 3) moe_expert_iq3<<<grid, kExpertWarps * 32, 0, hs()>>>(m.tiles, m.grid, (const __half *) xh, index, s.groups, s.n_groups, y, m.rows, m.cols, kExpertTiles);
        else if (m.kind == 0) moe_expert<0><<<grid, kExpertWarps * 32, 0, hs()>>>(m.tiles, m.lut, (const __half *) xh, index, s.groups, s.n_groups, y, m.rows, m.cols, kExpertTiles);
        else moe_expert<1><<<grid, kExpertWarps * 32, 0, hs()>>>(m.tiles, m.lut, (const __half *) xh, index, s.groups, s.n_groups, y, m.rows, m.cols, kExpertTiles);
    };
    {
        Tick t(4);
        expert(w.up, s.xh, s.pair_token, s.up);
        expert(w.gate, s.xh, s.pair_token, s.gate);
    }
    {
        Tick t(5);
        moe_act<<<(unsigned) ((nh + 255) / 256), 256, 0, hs()>>>(s.up, s.gate, (__half *) s.hh, nh);
    }
    {
        Tick t(6);
        expert(w.down, s.hh, s.ident, s.dn);
    }
    {
        Tick t(7);
        moe_reduce<<<dim3((w.d + 255) / 256, T), 256, 0, hs()>>>(s.dn, s.pair_of, s.sel_w, w.k, w.d, d_y);
    }
    ck(cudaGetLastError(), "moe_forward");
}

} // namespace housho::native::cuda
