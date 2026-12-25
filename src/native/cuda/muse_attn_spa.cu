// Shared-prefix attention for the global layers of Muse Glimmer (EXPERIMENTAL; see muse_attn_spa.h and
// docs/muse-shared-prefix-attention.md). The helpers that define the arithmetic of the scalar families (load_k,
// load_v, scores, add_page, reduce_max, group_max, the flash merges) are copies of those of muse_attn.cu, so that
// the same operations run on the same values in the same order.
#include "muse_attn_spa.h"

#include "housho/native/cuda/stream.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <stdexcept>
#include <unordered_map>

namespace housho::native::cuda {

namespace {

constexpr int HD = 128, PL = 64, KS = 66, SEG = 8, PW = 2 + HD, CW = 2 + HD;

struct DevArgs {
    const __half * K, * V;
    const int * table, * slots, * pos;
    int max_pages, n_attn, page_len, kv_width, layer;
    int n_head, per_kv, window;
    float scale;
    int layer_lo;       // DG & 16: plane of the low float16 terms
    const __half * idx; // DG & 32: scales of the int16 rows; DG & 64: scales of the int8 residuals
    int idx_width;
    int lo8;            // DG & 64: 0 / 1 = the residuals are in the K / V array of the plane layer_lo
    int lo8_recent;     // DG & 64, > 0: residuals only of positions s with p - s < lo8_recent
    const __half * lo_K, * lo_V;        // DG & 64, lo_table != null: the residual plane is in this other pool
    const int * lo_table;
    int lo_max_pages, lo_n_attn;
};
struct DevWs {
    float * S, * mx, * P, * C;
    const __half * qh, * ql;
    int sp_cap, n_seg;
};

__device__ __forceinline__ const __half * attn_row(const DevArgs & A, const int * tab, const __half * base, int s) {
    return base + ((((size_t) tab[s / A.page_len] * A.n_attn + A.layer) * A.page_len) + s % A.page_len) * A.kv_width;
}

__device__ __forceinline__ const __half * attn_row_lo(const DevArgs & A, const int * tab, const __half * base, int s) {
    return base + ((((size_t) tab[s / A.page_len] * A.n_attn + A.layer_lo) * A.page_len) + s % A.page_len) * A.kv_width;
}

constexpr int LB = 8;
template <int NT> __device__ __forceinline__ void load_k(const DevArgs & A, const int * tab, int kvh, int s0, int j0, int j1, __half * Kt) {
    const __half * src = attn_row(A, tab, A.K, s0 + j0) + (size_t) kvh * HD;
    const int n = (j1 - j0 + 1) * (HD / 8);
    for (int u = threadIdx.x; u < n; u += LB * NT) {
        uint4 x[LB];
        for (int b = 0; b < LB; ++b) {
            const int ub = u + b * NT;
            if (ub < n) x[b] = *(const uint4 *) (src + (size_t) (ub / (HD / 8)) * A.kv_width + ub % (HD / 8) * 8);
        }
        for (int b = 0; b < LB; ++b) {
            const int ub = u + b * NT;
            if (ub < n) {
                const int r = ub / (HD / 8), c = ub % (HD / 8) * 8;
                const __half * xh = (const __half *) &x[b];
                for (int e = 0; e < 8; ++e) Kt[(c + e) * KS + j0 + r] = xh[e];
            }
        }
    }
}
template <int NT> __device__ __forceinline__ void load_v(const DevArgs & A, const int * tab, int kvh, int s0, int j0, int j1, __half * Vs) {
    const __half * src = attn_row(A, tab, A.V, s0 + j0) + (size_t) kvh * HD;
    const int n = (j1 - j0 + 1) * (HD / 8);
    for (int u = threadIdx.x; u < n; u += LB * NT) {
        uint4 x[LB];
        for (int b = 0; b < LB; ++b) {
            const int ub = u + b * NT;
            if (ub < n) x[b] = *(const uint4 *) (src + (size_t) (ub / (HD / 8)) * A.kv_width + ub % (HD / 8) * 8);
        }
        for (int b = 0; b < LB; ++b) {
            const int ub = u + b * NT;
            if (ub < n) *(uint4 *) (Vs + (j0 + ub / (HD / 8)) * HD + ub % (HD / 8) * 8) = x[b];
        }
    }
}
template <int HPT> __device__ __forceinline__ void scores(const float * qs, const __half * Kt, int hg, int sl, float scale, float * sc) {
    float a[HPT];
    for (int x = 0; x < HPT; ++x) a[x] = 0.0f;
    for (int j = 0; j < HD; ++j) {
        const float k = __half2float(Kt[j * KS + sl]);
        for (int x = 0; x < HPT; ++x) a[x] = __fmaf_rn(qs[(hg + x) * HD + j], k, a[x]);
    }
    for (int x = 0; x < HPT; ++x) sc[x] = __fmul_rn(a[x], scale);
}
template <int HPT> __device__ __forceinline__ void reduce_max(float * w, int hg, int sl, float * m) {
    __syncthreads();
    for (int x = 0; x < HPT; ++x) w[(hg + x) * PL + sl] = m[x];
    __syncthreads();
    for (int wd = PL >> 1; wd > 0; wd >>= 1) {
        if (sl < wd)
            for (int x = 0; x < HPT; ++x) w[(hg + x) * PL + sl] = fmaxf(w[(hg + x) * PL + sl], w[(hg + x) * PL + sl + wd]);
        __syncthreads();
    }
    for (int x = 0; x < HPT; ++x) m[x] = w[(hg + x) * PL];
}
template <int HPT> __device__ __forceinline__ void add_page(const float * w, const __half * Vs, int hg, int sl, int j0, int j1, float * acc0, float * acc1, float & total) {
    for (int j = j0; j <= j1; ++j) {
        const float v0 = __half2float(Vs[j * HD + sl]), v1 = __half2float(Vs[j * HD + sl + PL]);
        for (int x = 0; x < HPT; ++x) {
            const float wj = w[(hg + x) * PL + j];
            acc0[x] = __fmaf_rn(wj, v0, acc0[x]);
            acc1[x] = __fmaf_rn(wj, v1, acc1[x]);
        }
        if (sl < HPT) total = __fadd_rn(total, w[(hg + sl) * PL + j]);
    }
}
template <int HPT> __device__ __forceinline__ void group_max(float * red, int hg, int sl, float * v) {
    for (int x = 0; x < HPT; ++x)
        for (int o = 16; o > 0; o >>= 1) v[x] = fmaxf(v[x], __shfl_xor_sync(0xffffffffu, v[x], o));
    if ((sl & 31) == 0)
        for (int x = 0; x < HPT; ++x) red[(hg + x) * 2 + (sl >> 5)] = v[x];
    __syncthreads();
    for (int x = 0; x < HPT; ++x) v[x] = fmaxf(red[(hg + x) * 2], red[(hg + x) * 2 + 1]);
}
__device__ __forceinline__ void flash_merge(float & M, float & A0, float & A1, float ms, float a0, float a1) {
    const float Mn = fmaxf(M, ms), fa = expf(__fsub_rn(M, Mn)), fb = expf(__fsub_rn(ms, Mn));
    A0 = __fmaf_rn(a0, fb, __fmul_rn(A0, fa));
    A1 = __fmaf_rn(a1, fb, __fmul_rn(A1, fa));
    M = Mn;
}
__device__ __forceinline__ void flash_merge_t(float M, float & T, float ms, float t) {
    const float Mn = fmaxf(M, ms), fa = expf(__fsub_rn(M, Mn)), fb = expf(__fsub_rn(ms, Mn));
    T = __fmaf_rn(t, fb, __fmul_rn(T, fa));
}

// ---- scalar families. A block: one item x HPB query heads of one K/V head; thread (row of the item, group of HPT
// heads, sl) as in muse_attn.cu. The page of K / V is loaded by all threads of the block, once for all its rows.
//   MODE 0  scores of the item's pages into S, their maximum per head into mx[row][head][segment]
//   MODE 1  weights and sums in position order over the item's pages (from the carry record, to it or to the output)
//   MODE 2  the flash arithmetic of one segment: the partial (m, t, a) into P[row][head][segment]
template <int G, int HPB, int HPT, int MODE> __global__ void k_sg(DevArgs A, const SpaItem * items, DevWs W, const float * q, const float * gate, float * out) {
    constexpr int GP = HPB / HPT, NT = G * GP * PL;
    extern __shared__ __align__(16) unsigned char sm[];
    float * qs_all = (float *) sm;                          // [G][HPB][HD]
    float * w_all = qs_all + G * HPB * HD;                  // [G][HPB][PL]
    float * tots_all = w_all + G * HPB * PL;                // [G][HPB][2]
    __half * Kt = (__half *) (tots_all + G * HPB * 2);
    __half * Vs = Kt + HD * KS;
    const SpaItem & it = items[blockIdx.x];
    const int h0 = blockIdx.y * HPB, kvh = h0 / A.per_kv, tid = threadIdx.x;
    const int ri = tid / (GP * PL), sl = tid % PL, hg = (tid / PL) % GP * HPT;
    const bool active = ri < it.n;
    const int t = it.rows[active ? ri : 0], p = A.pos[t], pa = it.pa, pb = it.pb, plim = it.plim, flags = it.flags;
    const int * tab = A.table + (size_t) A.slots[it.rows[0]] * A.max_pages;
    const size_t qat = ((size_t) t * A.n_head + h0) * HD;
    float * qs = qs_all + ri * HPB * HD, * w = w_all + ri * HPB * PL, * tots = tots_all + ri * HPB * 2;
    const size_t rh = (size_t) t * A.n_head + h0 + hg;      // (row, first head of the thread)

    if (MODE == 0) {
        if (active)
            for (int e = (tid % (GP * PL)); e < HPB * HD; e += GP * PL) qs[e] = q[qat + e];
        float m[HPT];
        for (int x = 0; x < HPT; ++x) m[x] = -INFINITY;
        float * So = W.S + rh * W.sp_cap + sl;
        for (int pg = pa; pg <= pb; ++pg) {
            const int s0 = pg * PL, jl = min(plim, s0 + PL - 1) - s0;
            __syncthreads();
            load_k<NT>(A, tab, kvh, s0, 0, jl, Kt);
            __syncthreads();
            if (active && s0 + sl <= p) {
                float sc[HPT];
                scores<HPT>(qs, Kt, hg, sl, A.scale, sc);
                for (int x = 0; x < HPT; ++x) {
                    m[x] = fmaxf(m[x], sc[x]);
                    So[(size_t) x * W.sp_cap + s0] = sc[x];
                }
            }
        }
        reduce_max<HPT>(w, hg, sl, m);
        if (active && sl == 0)
            for (int x = 0; x < HPT; ++x) W.mx[(rh + x) * W.n_seg + pa / SEG] = m[x];
    } else if (MODE == 1) {
        float m[HPT], acc0[HPT], acc1[HPT], total = 0.0f;
        const int ns = p / PL / SEG + 1;
        for (int x = 0; x < HPT; ++x) {
            float v = -INFINITY;
            if (active) {
                const float * mh = W.mx + (rh + x) * W.n_seg;
                for (int c = 0; c < ns; ++c) v = fmaxf(v, mh[c]);
            }
            m[x] = v, acc0[x] = 0.0f, acc1[x] = 0.0f;
        }
        if (active && (flags & 1)) {
            for (int x = 0; x < HPT; ++x) acc0[x] = W.C[(rh + x) * CW + sl], acc1[x] = W.C[(rh + x) * CW + sl + PL];
            if (sl < HPT) total = W.C[(rh + sl) * CW + HD];
        }
        const float * Si = W.S + rh * W.sp_cap + sl;
        for (int pg = pa; pg <= pb; ++pg) {
            const int s0 = pg * PL, jl = min(plim, s0 + PL - 1) - s0, j1 = min(p, s0 + PL - 1) - s0;
            __syncthreads();
            load_v<NT>(A, tab, kvh, s0, 0, jl, Vs);
            if (active && sl <= j1)
                for (int x = 0; x < HPT; ++x) w[(hg + x) * PL + sl] = expf(__fsub_rn(Si[(size_t) x * W.sp_cap + s0], m[x]));
            __syncthreads();
            if (active) add_page<HPT>(w, Vs, hg, sl, 0, j1, acc0, acc1, total);
        }
        if (flags & 2) {
            if (active) {
                for (int x = 0; x < HPT; ++x) W.C[(rh + x) * CW + sl] = acc0[x], W.C[(rh + x) * CW + sl + PL] = acc1[x];
                if (sl < HPT) W.C[(rh + sl) * CW + HD] = total;
            }
        } else {
            if (active && sl < HPT) tots[hg + sl] = total;
            __syncthreads();
            if (active)
                for (int x = 0; x < HPT; ++x) {
                    const float tot = tots[hg + x];
                    const size_t at = qat + (size_t) (hg + x) * HD + sl;
                    const double g0 = 1.0 / (1.0 + exp(-(double) gate[at])), g1 = 1.0 / (1.0 + exp(-(double) gate[at + PL]));
                    out[at] = (float) ((double) __fdiv_rn(acc0[x], tot) * g0);
                    out[at + PL] = (float) ((double) __fdiv_rn(acc1[x], tot) * g1);
                }
        }
    } else {
        if (active)
            for (int e = (tid % (GP * PL)); e < HPB * HD; e += GP * PL) qs[e] = q[qat + e];
        float M[HPT], a0[HPT], a1[HPT], ts = 0.0f;
        for (int x = 0; x < HPT; ++x) M[x] = -INFINITY, a0[x] = 0.0f, a1[x] = 0.0f;
        for (int pg = pa; pg <= pb; ++pg) {
            const int s0 = pg * PL, jl = min(plim, s0 + PL - 1) - s0, j1 = min(p, s0 + PL - 1) - s0;
            __syncthreads();
            load_k<NT>(A, tab, kvh, s0, 0, jl, Kt);
            load_v<NT>(A, tab, kvh, s0, 0, jl, Vs);
            __syncthreads();
            const bool in = active && sl <= j1;
            float sc[HPT], mp[HPT];
            if (in) scores<HPT>(qs, Kt, hg, sl, A.scale, sc);
            for (int x = 0; x < HPT; ++x) mp[x] = in ? sc[x] : -INFINITY;
            group_max<HPT>(tots, hg, sl, mp);
            for (int x = 0; x < HPT; ++x) {
                const float Mn = fmaxf(M[x], mp[x]), f = expf(__fsub_rn(M[x], Mn));
                a0[x] = __fmul_rn(a0[x], f), a1[x] = __fmul_rn(a1[x], f);
                if (x == sl) ts = __fmul_rn(ts, f);
                M[x] = Mn;
                if (in) w[(hg + x) * PL + sl] = expf(__fsub_rn(sc[x], Mn));
            }
            __syncthreads();
            if (active) add_page<HPT>(w, Vs, hg, sl, 0, j1, a0, a1, ts);
        }
        if (active)
            for (int x = 0; x < HPT; ++x) {
                float * o = W.P + ((rh + x) * W.n_seg + pa / SEG) * PW;
                if (sl == 0) o[0] = M[x];
                if (sl == x) o[1] = ts;
                o[2 + sl] = a0[x], o[2 + PL + sl] = a1[x];
            }
    }
}

// the segments' partials of a row and head, in segment order (the fold of k_flash_merge)
__global__ void k_spa_merge(DevArgs A, DevWs W, const float * gate, float * out) {
    const int t = blockIdx.y, h = blockIdx.x * 4 + threadIdx.x / PL, sl = threadIdx.x % PL;
    const int p = A.pos[t], lo = A.window > 0 ? max(0, p - A.window + 1) : 0;
    const int ns = p / PL / SEG - lo / PL / SEG + 1;
    const float * in = W.P + ((size_t) t * A.n_head + h) * W.n_seg * PW;
    float M = -INFINITY, A0 = 0.0f, A1 = 0.0f, T = 0.0f;
    for (int g = 0; g < ns; ++g) {
        const float * o = in + (size_t) g * PW;
        const float ms = o[0];
        flash_merge_t(M, T, ms, o[1]);
        flash_merge(M, A0, A1, ms, o[2 + sl], o[2 + PL + sl]);
    }
    const size_t at = ((size_t) t * A.n_head + h) * HD + sl;
    const double g0 = 1.0 / (1.0 + exp(-(double) gate[at])), g1 = 1.0 / (1.0 + exp(-(double) gate[at + PL]));
    out[at] = (float) ((double) __fdiv_rn(A0, T) * g0);
    out[at + PL] = (float) ((double) __fdiv_rn(A1, T) * g1);
}

// ---- Tensor Cores
// q = hi + lo in float16: hi = fl16(q), lo = fl16(q - hi)
__global__ void k_q_split(const float * q, __half * qh, __half * ql, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const __half h = __float2half_rn(q[i]);
    qh[i] = h, ql[i] = __float2half_rn(__fsub_rn(q[i], __half2float(h)));
}

// DIAGNOSIS: q = hi + lo + lo2
__global__ void k_q_split3(const float * q, __half * qh, __half * ql, __half * qm, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const __half h = __float2half_rn(q[i]);
    const float r1 = __fsub_rn(q[i], __half2float(h));
    const __half l = __float2half_rn(r1);
    qh[i] = h, ql[i] = l, qm[i] = __float2half_rn(__fsub_rn(r1, __half2float(l)));
}

// c += a * b; a 16 x 16 (row-major fragments), b 16 x 8, float16; c 16 x 8 float32
__device__ __forceinline__ void mma(float * c, const uint32_t * a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack2(__half a, __half b) { return (uint32_t) __half_as_ushort(a) | ((uint32_t) __half_as_ushort(b) << 16); }

// A block: one item x one K/V head; warp wp carries row wp of the item: its 16 query heads are the m dimension of
// every product (fragment rows gid and gid + 8 = heads; a lane is (gid, tig)).
// Per page (64 positions), from K and V of the page in shared memory (loaded once per block by all its warps):
//   scores   8 tiles of 8 positions x 8 steps of 16 values of the head dimension: c = Q[16 x 16] x K^T[16 x 8],
//            steps ascending (hi, then lo); score = fl32(c * scale); positions beyond the row's are -inf
//   online softmax by page as in the flash family: mp = max of the page, Mn = max(M, mp), f = expf(M - Mn),
//            a = a * f, t = t * f, M = Mn, w = expf(score - M)
//   weights  the score fragment of tile pairs IS the weight fragment of a 16-position step (same lanes): wh =
//            fl16(w), wl = fl16(w - wh); t = t + the page's sum of (wh + wl) (lane's 16 values ascending, then the
//            4 lanes of a head pairwise)
//   sums     4 steps of 16 positions x 16 tiles of 8 output values: a = a + W[16 x 16] x V[16 x 8] (hi, then lo)
// Per segment: the partial (M, t, a) to P (parallel form), or folded into the carry record (serial form: the fold
// of k_spa_merge in the same order).
// ASYNC: the page after the one being computed is already on its way into a second pair of buffers (cp.async), so
// that the loads overlap the products; the values and the order of the arithmetic are the same.
__device__ __forceinline__ void cp_async16(void * smem, const void * gmem) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(a), "l"(gmem) : "memory");
}
constexpr int kTcBuf = PL * HD;     // float16 values of a page of one K/V head
// IMPL: no items; the block is (K/V head, row[, segment of the row]) and attends the row's own positions (a window
// layer: from lo = p - window + 1; segments keep their absolute boundaries). The engine's form (HOUSHO_MUSE_ATTN=tc).
// DG (DIAGNOSIS ONLY, HOUSHO_MUSE_ATTN_TC_DIAG; needs NW > 1, LO, no ASYNC; 0 = the kernel as validated, no code changes):
//   1  the pool holds float32 K / V rows: each value enters the products as two float16 terms (hi + lo)
//   2  q and the weights as three float16 terms
//   4  weights multiplied by 2^14 before they are split (no float16 underflow of small weights; t and a carry the
//      same factor, which cancels in a / t)
//   8  scores as float32 fma chains from the float32 q (W.S) instead of Tensor-Core products
//   16 (HOUSHO_MUSE_KV_LO, not set by HOUSHO_MUSE_ATTN_TC_DIAG; alone) the float16 pool holds a second plane
//      (A.layer_lo) with the low term lo = float16(x - hi) of every K / V value: the two terms enter the products
//      exactly as with 1 (same bits as 1 on a float32 pool that holds the same x)
//   32 (HOUSHO_MUSE_KV_I16; alone) the pool holds int16 values n and A.idx a float16 scale per (row, K/V head): the
//      value x = n * scale (float32) is split into two float16 terms as with 1
template <int NW, bool LO, bool SERIAL, bool ASYNC, bool IMPL, int DG = 0> __global__ void k_tc(DevArgs A, const SpaItem * items, DevWs W, const float * gate, float * out) {
    constexpr int NT = NW * 32;
    extern __shared__ __align__(16) __half tc_sm[];     // V page(s), then K page(s) (K only when NW > 1)
    __half * Vs = tc_sm, * Ks = tc_sm + (ASYNC ? 2 : 1) * kTcBuf;
    __half * Vl = tc_sm + 2 * kTcBuf, * Kl = tc_sm + 3 * kTcBuf;      // DG & 113: the lo terms
    constexpr int EW = (DG & 1) ? 2 : 1;        // float16 units per K / V value in the pool
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    int n_rows, t, row0, pa, pb, plim, flags, kvh, lo = 0, seg0 = 0;
    if (IMPL) {
        kvh = blockIdx.x, n_rows = 1, t = row0 = blockIdx.y, flags = 0;
        const int pp = A.pos[t];
        lo = A.window > 0 ? max(0, pp - A.window + 1) : 0;
        const int pg0 = lo / PL, pg1 = pp / PL;
        seg0 = pg0 / SEG, plim = pp;
        if (SERIAL) pa = pg0, pb = pg1;
        else {
            const int sg = seg0 + (int) blockIdx.z;
            if (sg > pg1 / SEG) return;         // the whole block
            pa = max(pg0, sg * SEG), pb = min(pg1, sg * SEG + SEG - 1);
        }
    } else {
        const SpaItem & it = items[blockIdx.x];
        kvh = blockIdx.y, n_rows = it.n, row0 = it.rows[0], t = it.rows[wp < it.n ? wp : 0], pa = it.pa, pb = it.pb, plim = it.plim, flags = it.flags;
    }
    const bool active = wp < n_rows;
    const int h0 = kvh * A.per_kv, p = A.pos[t];
    const int * tab = A.table + (size_t) A.slots[row0] * A.max_pages;
    const size_t rh0 = (size_t) t * A.n_head + h0 + gid, rh1 = rh0 + 8;

    uint32_t qa[8][4], qb[8][4];      // qb, wb, hl: used with LO only (full size: no index of dead code leaves an array)
    uint32_t qc[8][4];                // DG & 2
    if (active) {
        const __half * q0 = W.qh + rh0 * HD + tig * 2, * q1 = q0 + 8 * HD;
        for (int kk = 0; kk < 8; ++kk) {
            qa[kk][0] = *(const uint32_t *) (q0 + kk * 16), qa[kk][1] = *(const uint32_t *) (q1 + kk * 16);
            qa[kk][2] = *(const uint32_t *) (q0 + kk * 16 + 8), qa[kk][3] = *(const uint32_t *) (q1 + kk * 16 + 8);
        }
        if (LO) {
            const __half * l0 = W.ql + rh0 * HD + tig * 2, * l1 = l0 + 8 * HD;
            for (int kk = 0; kk < 8; ++kk) {
                qb[kk][0] = *(const uint32_t *) (l0 + kk * 16), qb[kk][1] = *(const uint32_t *) (l1 + kk * 16);
                qb[kk][2] = *(const uint32_t *) (l0 + kk * 16 + 8), qb[kk][3] = *(const uint32_t *) (l1 + kk * 16 + 8);
            }
        }
        if (DG & 2) {
            const __half * l0 = (const __half *) W.mx + rh0 * HD + tig * 2, * l1 = l0 + 8 * HD;
            for (int kk = 0; kk < 8; ++kk) {
                qc[kk][0] = *(const uint32_t *) (l0 + kk * 16), qc[kk][1] = *(const uint32_t *) (l1 + kk * 16);
                qc[kk][2] = *(const uint32_t *) (l0 + kk * 16 + 8), qc[kk][3] = *(const uint32_t *) (l1 + kk * 16 + 8);
            }
        }
    }
    bool have = flags & 1;
    const int sg_a = pa / SEG, sg_b = pb >= pa ? pb / SEG : sg_a - 1;
    // ASYNC: this thread's 16-byte units of page pg into buffer pg & 1 (rows beyond the loaded positions: zeros)
    auto issue = [&](int pg) {
        const int s0 = pg * PL, j0 = max(lo, s0) - s0, jl = min(plim, s0 + PL - 1) - s0;
        const __half * ksrc = attn_row(A, tab, A.K, s0) + (size_t) kvh * HD, * vsrc = attn_row(A, tab, A.V, s0) + (size_t) kvh * HD;
        __half * vb = Vs + (pg & 1) * kTcBuf, * kb = Ks + (pg & 1) * kTcBuf;
        for (int u = tid; u < PL * (HD / 8); u += NT) {
            const int r = u / (HD / 8), c = u % (HD / 8) * 8;
            if (r >= j0 && r <= jl) {
                cp_async16(vb + r * HD + c, vsrc + (size_t) r * A.kv_width + c);
                if (NW > 1) cp_async16(kb + r * HD + c, ksrc + (size_t) r * A.kv_width + c);
            } else {
                *(uint4 *) (vb + r * HD + c) = make_uint4(0, 0, 0, 0);
                if (NW > 1) *(uint4 *) (kb + r * HD + c) = make_uint4(0, 0, 0, 0);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    if (ASYNC && pb >= pa) issue(pa);
    for (int sg = sg_a; sg <= sg_b || (SERIAL && sg == sg_a && sg_b < sg_a); ++sg) {
        float acc[16][4], M0 = -INFINITY, M1 = -INFINITY, t0 = 0.0f, t1 = 0.0f;
        for (int n = 0; n < 16; ++n) acc[n][0] = 0.0f, acc[n][1] = 0.0f, acc[n][2] = 0.0f, acc[n][3] = 0.0f;
        const bool empty = sg > sg_b;       // serial form, an item without pages: the carry record becomes the output
        for (int pg = max(pa, sg * SEG); !empty && pg <= min(pb, sg * SEG + SEG - 1); ++pg) {
            const int s0 = pg * PL, j0 = max(lo, s0) - s0, jl = min(plim, s0 + PL - 1) - s0, j1 = min(p, s0 + PL - 1) - s0;
            const __half * ksrc = attn_row(A, tab, A.K, s0) + (size_t) kvh * HD * EW, * vsrc = attn_row(A, tab, A.V, s0) + (size_t) kvh * HD * EW;
            __syncthreads();        // the previous page has been used by every warp
            if (ASYNC) {
                if (pg < pb) {
                    issue(pg + 1);
                    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
                } else asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            } else if (DG & 1) {
                for (int u = tid; u < PL * (HD / 8); u += NT) {
                    const int r = u / (HD / 8), c = u % (HD / 8) * 8;
                    const bool in = r >= j0 && r <= jl;
                    const float * vf = (const float *) (vsrc + (size_t) r * A.kv_width) + c, * kf = (const float *) (ksrc + (size_t) r * A.kv_width) + c;
                    for (int e = 0; e < 8; ++e) {
                        const float xv = in ? vf[e] : 0.0f, xk = in ? kf[e] : 0.0f;
                        const __half hv = __float2half_rn(xv), hk = __float2half_rn(xk);
                        Vs[r * HD + c + e] = hv, Vl[r * HD + c + e] = __float2half_rn(__fsub_rn(xv, __half2float(hv)));
                        Ks[r * HD + c + e] = hk, Kl[r * HD + c + e] = __float2half_rn(__fsub_rn(xk, __half2float(hk)));
                    }
                }
            } else if (DG & 32) {
                const __half * sc = A.idx + ((((size_t) tab[s0 / A.page_len] * A.n_attn + A.layer) * A.page_len) + s0 % A.page_len) * A.idx_width;
                const int n_kv = A.idx_width / 2;
                for (int u = tid; u < PL * (HD / 8); u += NT) {
                    const int r = u / (HD / 8), c = u % (HD / 8) * 8;
                    const bool in = r >= j0 && r <= jl;
                    const short * vi = (const short *) (vsrc + (size_t) r * A.kv_width) + c, * ki = (const short *) (ksrc + (size_t) r * A.kv_width) + c;
                    const float sk = in ? __half2float(sc[(size_t) r * A.idx_width + kvh]) : 0.0f, sv = in ? __half2float(sc[(size_t) r * A.idx_width + n_kv + kvh]) : 0.0f;
                    for (int e = 0; e < 8; ++e) {
                        const float xv = in ? __fmul_rn((float) vi[e], sv) : 0.0f, xk = in ? __fmul_rn((float) ki[e], sk) : 0.0f;
                        const __half hv = __float2half_rn(xv), hk = __float2half_rn(xk);
                        Vs[r * HD + c + e] = hv, Vl[r * HD + c + e] = __float2half_rn(__fsub_rn(xv, __half2float(hv)));
                        Ks[r * HD + c + e] = hk, Kl[r * HD + c + e] = __float2half_rn(__fsub_rn(xk, __half2float(hk)));
                    }
                }
            } else if (DG & 64) {
                // float16 rows + int8 residuals (HOUSHO_MUSE_KV_LO8): lo = float16(n * scale)
                const __half * sc = A.idx + ((((size_t) tab[s0 / A.page_len] * A.n_attn + A.layer) * A.page_len) + s0 % A.page_len) * A.idx_width;
                const int n_kv = A.idx_width / 2;
                const signed char * lsrc = (const signed char *) attn_row_lo(A, tab, A.lo8 ? A.V : A.K, s0);
                if (A.lo_table) {
                    // the residuals live in the other pool: its page of s0, only if a row of it is recent enough
                    const bool any = jl >= j0 && p - (s0 + jl) < A.lo8_recent;
                    const int lp = any ? A.lo_table[(size_t) A.slots[row0] * A.lo_max_pages + s0 / A.page_len] : 0;
                    lsrc = (const signed char *) ((A.lo8 ? A.lo_V : A.lo_K) + (((size_t) lp * A.lo_n_attn + A.layer_lo) * A.page_len) * A.kv_width);
                }
                for (int u = tid; u < PL * (HD / 8); u += NT) {
                    const int r = u / (HD / 8), c = u % (HD / 8) * 8;
                    const bool in = r >= j0 && r <= jl;
                    uint4 x = make_uint4(0, 0, 0, 0), y = x;
                    float sk = 0.0f, sv = 0.0f;
                    if (in) {
                        x = *(const uint4 *) (vsrc + (size_t) r * A.kv_width + c), y = *(const uint4 *) (ksrc + (size_t) r * A.kv_width + c);
                        sk = __half2float(sc[(size_t) r * A.idx_width + kvh]), sv = __half2float(sc[(size_t) r * A.idx_width + n_kv + kvh]);
                    }
                    *(uint4 *) (Vs + r * HD + c) = x, *(uint4 *) (Ks + r * HD + c) = y;
                    const signed char * lr = lsrc + (size_t) r * A.kv_width * 2 + (size_t) kvh * HD + c;
                    const bool inl = in && (A.lo8_recent <= 0 || p - (s0 + r) < A.lo8_recent);
                    for (int e = 0; e < 8; ++e) {
                        Kl[r * HD + c + e] = __float2half_rn(inl ? __fmul_rn((float) lr[e], sk) : 0.0f);
                        Vl[r * HD + c + e] = __float2half_rn(inl ? __fmul_rn((float) lr[(size_t) n_kv * HD + e], sv) : 0.0f);
                    }
                }
            } else if (DG & 16) {
                const __half * ksl = attn_row_lo(A, tab, A.K, s0) + (size_t) kvh * HD, * vsl = attn_row_lo(A, tab, A.V, s0) + (size_t) kvh * HD;
                for (int u = tid; u < PL * (HD / 8); u += NT) {
                    const int r = u / (HD / 8), c = u % (HD / 8) * 8;
                    uint4 x = make_uint4(0, 0, 0, 0), y = x, xl = x, yl = x;
                    if (r >= j0 && r <= jl) {
                        x = *(const uint4 *) (vsrc + (size_t) r * A.kv_width + c), xl = *(const uint4 *) (vsl + (size_t) r * A.kv_width + c);
                        y = *(const uint4 *) (ksrc + (size_t) r * A.kv_width + c), yl = *(const uint4 *) (ksl + (size_t) r * A.kv_width + c);
                    }
                    *(uint4 *) (Vs + r * HD + c) = x, *(uint4 *) (Vl + r * HD + c) = xl;
                    *(uint4 *) (Ks + r * HD + c) = y, *(uint4 *) (Kl + r * HD + c) = yl;
                }
            } else
                for (int u = tid; u < PL * (HD / 8); u += NT) {
                    const int r = u / (HD / 8), c = u % (HD / 8) * 8;
                    uint4 x = make_uint4(0, 0, 0, 0), y = x;
                    if (r >= j0 && r <= jl) {
                        x = *(const uint4 *) (vsrc + (size_t) r * A.kv_width + c);
                        if (NW > 1) y = *(const uint4 *) (ksrc + (size_t) r * A.kv_width + c);
                    }
                    *(uint4 *) (Vs + r * HD + c) = x;
                    if (NW > 1) *(uint4 *) (Ks + r * HD + c) = y;
                }
            __syncthreads();
            const __half * Vp = Vs + (ASYNC ? (pg & 1) * kTcBuf : 0), * Kp = Ks + (ASYNC ? (pg & 1) * kTcBuf : 0);
            if (!active) continue;
            float sc[8][4];
            float mp0 = -INFINITY, mp1 = -INFINITY;
            for (int nt = 0; nt < 8; ++nt) {
                float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                // every lane of the warp takes part in every mma (no lane-dependent branch around it): a position
                // beyond the loaded ones reads the last loaded row instead and its score is replaced below
                const int row = nt * 8 + gid;
                const __half * kr = (NW > 1 ? Kp + row * HD : ksrc + (size_t) min(max(row, j0), jl) * A.kv_width) + tig * 2;
                for (int kk = 0; kk < 8; ++kk) {
                    const uint32_t b0 = *(const uint32_t *) (kr + kk * 16), b1 = *(const uint32_t *) (kr + kk * 16 + 8);
                    if (DG & 8) continue;
                    mma(c, qa[kk], b0, b1);
                    if (LO) mma(c, qb[kk], b0, b1);
                    if (DG & 2) mma(c, qc[kk], b0, b1);
                    if (DG & 113) {
                        const __half * kl = Kl + row * HD + tig * 2;
                        mma(c, qa[kk], *(const uint32_t *) (kl + kk * 16), *(const uint32_t *) (kl + kk * 16 + 8));
                    }
                }
                if (DG & 8)
                    for (int e = 0; e < 4; ++e) {
                        const float * qf = W.S + (e < 2 ? rh0 : rh1) * HD;
                        const int pr = nt * 8 + tig * 2 + (e & 1);
                        float sum = 0.0f;
                        for (int dd = 0; dd < HD; ++dd) {
                            float kv = __half2float(Kp[pr * HD + dd]);
                            if (DG & 113) kv = __fadd_rn(kv, __half2float(Kl[pr * HD + dd]));
                            sum = __fmaf_rn(qf[dd], kv, sum);
                        }
                        c[e] = sum;
                    }
                const int c0 = nt * 8 + tig * 2;
                const bool in0 = c0 >= j0 && c0 <= j1, in1 = c0 + 1 >= j0 && c0 + 1 <= j1;
                sc[nt][0] = in0 ? __fmul_rn(c[0], A.scale) : -INFINITY;
                sc[nt][1] = in1 ? __fmul_rn(c[1], A.scale) : -INFINITY;
                sc[nt][2] = in0 ? __fmul_rn(c[2], A.scale) : -INFINITY;
                sc[nt][3] = in1 ? __fmul_rn(c[3], A.scale) : -INFINITY;
                mp0 = fmaxf(mp0, fmaxf(sc[nt][0], sc[nt][1])), mp1 = fmaxf(mp1, fmaxf(sc[nt][2], sc[nt][3]));
            }
            mp0 = fmaxf(mp0, __shfl_xor_sync(0xffffffffu, mp0, 1)), mp0 = fmaxf(mp0, __shfl_xor_sync(0xffffffffu, mp0, 2));
            mp1 = fmaxf(mp1, __shfl_xor_sync(0xffffffffu, mp1, 1)), mp1 = fmaxf(mp1, __shfl_xor_sync(0xffffffffu, mp1, 2));
            {
                const float Mn0 = fmaxf(M0, mp0), Mn1 = fmaxf(M1, mp1), f0 = expf(__fsub_rn(M0, Mn0)), f1 = expf(__fsub_rn(M1, Mn1));
                for (int n = 0; n < 16; ++n) {
                    acc[n][0] = __fmul_rn(acc[n][0], f0), acc[n][1] = __fmul_rn(acc[n][1], f0);
                    acc[n][2] = __fmul_rn(acc[n][2], f1), acc[n][3] = __fmul_rn(acc[n][3], f1);
                }
                t0 = __fmul_rn(t0, f0), t1 = __fmul_rn(t1, f1), M0 = Mn0, M1 = Mn1;
            }
            uint32_t wa[4][4], wb[4][4], wc[4][4];
            float tp0 = 0.0f, tp1 = 0.0f;
            for (int nt = 0; nt < 8; ++nt) {
                __half hh[4], hl[4], hm[4];
                for (int e = 0; e < 4; ++e) {
                    float wv = expf(__fsub_rn(sc[nt][e], e < 2 ? M0 : M1));
                    if (DG & 4) wv = __fmul_rn(wv, 16384.0f);
                    hh[e] = __float2half_rn(wv);
                    float rep = __half2float(hh[e]);
                    if (LO) {
                        hl[e] = __float2half_rn(__fsub_rn(wv, rep));
                        rep = __fadd_rn(rep, __half2float(hl[e]));
                    }
                    if (DG & 2) {
                        hm[e] = __float2half_rn(__fsub_rn(wv, rep));
                        rep = __fadd_rn(rep, __half2float(hm[e]));
                    }
                    if (e < 2) tp0 = __fadd_rn(tp0, rep);
                    else tp1 = __fadd_rn(tp1, rep);
                }
                const int ks = nt >> 1, o = (nt & 1) * 2;
                wa[ks][o] = pack2(hh[0], hh[1]), wa[ks][o + 1] = pack2(hh[2], hh[3]);
                if (LO) wb[ks][o] = pack2(hl[0], hl[1]), wb[ks][o + 1] = pack2(hl[2], hl[3]);
                if (DG & 2) wc[ks][o] = pack2(hm[0], hm[1]), wc[ks][o + 1] = pack2(hm[2], hm[3]);
            }
            tp0 = __fadd_rn(tp0, __shfl_xor_sync(0xffffffffu, tp0, 1)), tp0 = __fadd_rn(tp0, __shfl_xor_sync(0xffffffffu, tp0, 2));
            tp1 = __fadd_rn(tp1, __shfl_xor_sync(0xffffffffu, tp1, 1)), tp1 = __fadd_rn(tp1, __shfl_xor_sync(0xffffffffu, tp1, 2));
            t0 = __fadd_rn(t0, tp0), t1 = __fadd_rn(t1, tp1);
            for (int ks = 0; ks < 4; ++ks) {
                const __half * vr = Vp + (ks * 16 + tig * 2) * HD + gid;
                for (int n = 0; n < 16; ++n) {
                    const __half * v = vr + n * 8;
                    const uint32_t b0 = pack2(v[0], v[HD]), b1 = pack2(v[8 * HD], v[9 * HD]);
                    mma(acc[n], wa[ks], b0, b1);
                    if (LO) mma(acc[n], wb[ks], b0, b1);
                    if (DG & 2) mma(acc[n], wc[ks], b0, b1);
                    if (DG & 113) {
                        const __half * vl = Vl + (ks * 16 + tig * 2) * HD + gid + n * 8;
                        mma(acc[n], wa[ks], pack2(vl[0], vl[HD]), pack2(vl[8 * HD], vl[9 * HD]));
                    }
                }
            }
        }
        if (!active) continue;
        if (!SERIAL) {
            float * o0 = W.P + (rh0 * W.n_seg + sg - seg0) * PW, * o1 = W.P + (rh1 * W.n_seg + sg - seg0) * PW;
            if (tig == 0) o0[0] = M0, o0[1] = t0, o1[0] = M1, o1[1] = t1;
            for (int n = 0; n < 16; ++n) {
                const int i = 2 + n * 8 + tig * 2;
                o0[i] = acc[n][0], o0[i + 1] = acc[n][1], o1[i] = acc[n][2], o1[i + 1] = acc[n][3];
            }
            continue;
        }
        // serial form: fold this segment into the running state of the row (the carry record)
        float * c0 = W.C + rh0 * CW, * c1 = W.C + rh1 * CW;
        float R0 = -INFINITY, R1 = -INFINITY, T0 = 0.0f, T1 = 0.0f;
        if (have) R0 = c0[HD + 1], R1 = c1[HD + 1], T0 = c0[HD], T1 = c1[HD];
        const bool last = sg >= sg_b && !(flags & 2);
        float Mn0 = R0, Mn1 = R1;
        if (!empty) {
            flash_merge_t(R0, T0, M0, t0), flash_merge_t(R1, T1, M1, t1);
            Mn0 = fmaxf(R0, M0), Mn1 = fmaxf(R1, M1);
        }
        for (int n = 0; n < 16; ++n) {
            const int i = n * 8 + tig * 2;
            float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
            if (have) a00 = c0[i], a01 = c0[i + 1], a10 = c1[i], a11 = c1[i + 1];
            if (!empty) {
                float m0 = R0, m1 = R1;
                flash_merge(m0, a00, a01, M0, acc[n][0], acc[n][1]);
                flash_merge(m1, a10, a11, M1, acc[n][2], acc[n][3]);
            }
            if (last) {
                const size_t at0 = rh0 * HD + i, at1 = rh1 * HD + i;
                out[at0] = (float) ((double) __fdiv_rn(a00, T0) * (1.0 / (1.0 + exp(-(double) gate[at0]))));
                out[at0 + 1] = (float) ((double) __fdiv_rn(a01, T0) * (1.0 / (1.0 + exp(-(double) gate[at0 + 1]))));
                out[at1] = (float) ((double) __fdiv_rn(a10, T1) * (1.0 / (1.0 + exp(-(double) gate[at1]))));
                out[at1 + 1] = (float) ((double) __fdiv_rn(a11, T1) * (1.0 / (1.0 + exp(-(double) gate[at1 + 1]))));
            } else c0[i] = a00, c0[i + 1] = a01, c1[i] = a10, c1[i + 1] = a11;
        }
        if (!last && tig == 0) c0[HD] = T0, c0[HD + 1] = Mn0, c1[HD] = T1, c1[HD + 1] = Mn1;
        have = true;
    }
}

void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("muse_attn_spa: ") + what + ": " + cudaGetErrorString(e));
}

template <int G, int HPB, int MODE> int launch_sg(const DevArgs & A, const SpaItem * items, int n, const DevWs & W, const float * q, const float * gate, float * out) {
    if (!n) return 0;
    constexpr int HPT = HPB / 2;
    const size_t sh = (size_t) G * HPB * (HD + PL + 2) * 4 + (size_t) HD * KS * 2 + (size_t) PL * HD * 2;
    static bool set = false;
    if (!set) ck(cudaFuncSetAttribute(k_sg<G, HPB, HPT, MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sh), "shared memory size"), set = true;
    k_sg<G, HPB, HPT, MODE><<<dim3((unsigned) n, (unsigned) (A.n_head / HPB)), G * 2 * PL, sh, hs()>>>(A, items, W, q, gate, out);
    ck(cudaGetLastError(), "launch of a scalar kernel");
    return 1;
}
template <int MODE> int launch_sg_shape(int g, int hpb, const DevArgs & A, const SpaItem * items, int n, const DevWs & W, const float * q, const float * gate, float * out) {
    switch (g * 100 + hpb) {
#define HOUSHO_SPA(G, B) case G * 100 + B: return launch_sg<G, B, MODE>(A, items, n, W, q, gate, out);
        HOUSHO_SPA(1, 4) HOUSHO_SPA(1, 8) HOUSHO_SPA(1, 16) HOUSHO_SPA(2, 4) HOUSHO_SPA(2, 8) HOUSHO_SPA(2, 16) HOUSHO_SPA(4, 4) HOUSHO_SPA(4, 8) HOUSHO_SPA(4, 16)
        HOUSHO_SPA(8, 4) HOUSHO_SPA(8, 8) HOUSHO_SPA(8, 16)
#undef HOUSHO_SPA
        default: throw std::logic_error("muse_attn_spa: scalar shape not built (rows per group 1, 2, 4, 8; heads per block 4, 8, 16)");
    }
}
template <int NW, bool LO, bool SERIAL, bool ASYNC> int launch_tc(const DevArgs & A, const SpaItem * items, int n, const DevWs & W, const float * gate, float * out) {
    if (!n) return 0;
    const size_t sh = (size_t) (ASYNC ? 2 : 1) * (NW > 1 ? 2 : 1) * kTcBuf * 2;
    static bool set = false;
    if (!set) ck(cudaFuncSetAttribute(k_tc<NW, LO, SERIAL, ASYNC, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sh), "shared memory size"), set = true;
    k_tc<NW, LO, SERIAL, ASYNC, false><<<dim3((unsigned) n, (unsigned) (A.n_head / A.per_kv)), NW * 32, sh, hs()>>>(A, items, W, gate, out);
    ck(cudaGetLastError(), "launch of a tensor-core kernel");
    return 1;
}
int launch_tc_shape(int nw, int lo, int serial, int async, const DevArgs & A, const SpaItem * items, int n, const DevWs & W, const float * gate, float * out) {
    switch (nw * 1000 + lo * 100 + serial * 10 + async) {
#define HOUSHO_SPA1(N, L, S, C) case N * 1000 + L * 100 + S * 10 + C: return launch_tc<N, L, S, C>(A, items, n, W, gate, out);
#define HOUSHO_SPA(N) \
    HOUSHO_SPA1(N, 0, 0, 0) HOUSHO_SPA1(N, 0, 0, 1) HOUSHO_SPA1(N, 0, 1, 0) HOUSHO_SPA1(N, 0, 1, 1) HOUSHO_SPA1(N, 1, 0, 0) HOUSHO_SPA1(N, 1, 0, 1) HOUSHO_SPA1(N, 1, 1, 0) HOUSHO_SPA1(N, 1, 1, 1)
        HOUSHO_SPA(1) HOUSHO_SPA(2) HOUSHO_SPA(4) HOUSHO_SPA(8)     // 16 warps: more registers than an SM has (the launch fails)
#undef HOUSHO_SPA
#undef HOUSHO_SPA1
        default: throw std::logic_error("muse_attn_spa: tensor-core shape not built (warps 1, 2, 4, 8)");
    }
}

// the engine's form: two float16 terms, one row per block; n_seg = 0: serial
template <int NW, bool SERIAL, bool ASYNC> void launch_atc(const DevArgs & A, int T, int n_seg, const DevWs & W, const float * gate, float * out) {
    const size_t sh = (size_t) (ASYNC ? 2 : 1) * (NW > 1 ? 2 : 1) * kTcBuf * 2;
    static bool set = false;
    if (!set) ck(cudaFuncSetAttribute(k_tc<NW, true, SERIAL, ASYNC, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sh), "shared memory size"), set = true;
    k_tc<NW, true, SERIAL, ASYNC, true><<<dim3((unsigned) (A.n_head / A.per_kv), (unsigned) T, (unsigned) (SERIAL ? 1 : n_seg)), NW * 32, sh, hs()>>>(A, nullptr, W, gate, out);
    ck(cudaGetLastError(), "launch of the tensor-core attention");
}
void launch_atc_shape(int nw, int serial, int async, const DevArgs & A, int T, int n_seg, const DevWs & W, const float * gate, float * out) {
    switch (nw * 100 + serial * 10 + async) {
#define HOUSHO_SPA(N) \
    case N * 100: return launch_atc<N, false, false>(A, T, n_seg, W, gate, out); \
    case N * 100 + 1: return launch_atc<N, false, true>(A, T, n_seg, W, gate, out); \
    case N * 100 + 10: return launch_atc<N, true, false>(A, T, n_seg, W, gate, out); \
    case N * 100 + 11: return launch_atc<N, true, true>(A, T, n_seg, W, gate, out);
        HOUSHO_SPA(1) HOUSHO_SPA(2) HOUSHO_SPA(4)
#undef HOUSHO_SPA
        default: throw std::logic_error("muse_attn_tc: 1, 2 or 4 warps per block");
    }
}
// DIAGNOSIS: 4 warps per block, pages through shared memory, no cp.async
template <bool SERIAL, int DG> void launch_dtc(const DevArgs & A, int T, int n_seg, const DevWs & W, const float * gate, float * out) {
    const size_t sh = (size_t) ((DG & 113) ? 4 : 2) * kTcBuf * 2;
    static bool set = false;
    if (!set) ck(cudaFuncSetAttribute(k_tc<4, true, SERIAL, false, true, DG>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sh), "shared memory size"), set = true;
    k_tc<4, true, SERIAL, false, true, DG><<<dim3((unsigned) (A.n_head / A.per_kv), (unsigned) T, (unsigned) (SERIAL ? 1 : n_seg)), 4 * 32, sh, hs()>>>(A, nullptr, W, gate, out);
    ck(cudaGetLastError(), "launch of the tensor-core attention (diagnosis)");
}
void launch_dtc_shape(int dg, int serial, const DevArgs & A, int T, int n_seg, const DevWs & W, const float * gate, float * out) {
    switch (dg * 10 + serial) {
#define HOUSHO_SPA(N) \
    case N * 10: return launch_dtc<false, N>(A, T, n_seg, W, gate, out); \
    case N * 10 + 1: return launch_dtc<true, N>(A, T, n_seg, W, gate, out);
        HOUSHO_SPA(1) HOUSHO_SPA(2) HOUSHO_SPA(4) HOUSHO_SPA(6) HOUSHO_SPA(7) HOUSHO_SPA(8) HOUSHO_SPA(14) HOUSHO_SPA(15) HOUSHO_SPA(16) HOUSHO_SPA(32) HOUSHO_SPA(64)
#undef HOUSHO_SPA
        default: throw std::logic_error("muse_attn_tc: HOUSHO_MUSE_ATTN_TC_DIAG is one of 1, 2, 4, 6, 7, 8, 14, 15");
    }
}
int g_tc_diag = -1;
struct TcWs {
    float * P = nullptr, * C = nullptr;
    __half * qh = nullptr, * ql = nullptr, * qm = nullptr;
    size_t P_floats = 0;
    int rows = 0;
} g_tc;

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

} // namespace

void muse_spa_plan(const int * table, int max_pages, const int * slots, const int * pos, int T, int gcap, SpaPlan & plan) {
    if (gcap < 1 || gcap > kSpaMaxRows) throw std::logic_error("muse_spa_plan: 1..16 rows per group");
    const double t_start = now_s();
    plan.gcap = gcap;
    plan.seg_group.clear(), plan.seg_single.clear(), plan.run_group.clear(), plan.run_single.clear();
    // distinct slots
    int max_slot = 0;
    for (int i = 0; i < T; ++i) max_slot = std::max(max_slot, slots[i]);
    std::vector<int> uof((size_t) max_slot + 1, -1), uslot;
    std::vector<std::vector<int>> urows;
    std::vector<int> ufull;                              // complete segments of the slot's deepest row
    auto fsegs = [&](int r) { return (pos[r] + 1) / PL / SEG; };
    for (int i = 0; i < T; ++i) {
        int & u = uof[(size_t) slots[i]];
        if (u < 0) u = (int) uslot.size(), uslot.push_back(slots[i]), urows.emplace_back(), ufull.push_back(0);
        urows[(size_t) u].push_back(i), ufull[(size_t) u] = std::max(ufull[(size_t) u], fsegs(i));
    }
    const int U = (int) uslot.size();
    auto tab = [&](int u) { return table + (size_t) uslot[(size_t) u] * max_pages; };
    auto single_seg = [&](int r, int sg) {
        SpaItem it;
        it.n = 1, it.pa = sg * SEG, it.pb = std::min(pos[r] / PL, sg * SEG + SEG - 1), it.plim = pos[r], it.rows[0] = r;
        plan.seg_single.push_back(it);
    };
    // segment items: per segment, the slots whose 8 page ids are equal
    int max_full = 0;
    for (int u = 0; u < U; ++u) max_full = std::max(max_full, ufull[(size_t) u]);
    std::vector<int> act, grp;
    for (int sg = 0; sg < max_full; ++sg) {
        act.clear();
        for (int u = 0; u < U; ++u)
            if (ufull[(size_t) u] > sg) act.push_back(u);
        if (act.size() > 1)
            std::sort(act.begin(), act.end(), [&](int a, int b) {
                const int c = memcmp(tab(a) + sg * SEG, tab(b) + sg * SEG, SEG * sizeof(int));
                return c ? c < 0 : a < b;
            });
        for (size_t i = 0; i < act.size();) {
            size_t j = i + 1;
            while (j < act.size() && memcmp(tab(act[i]) + sg * SEG, tab(act[j]) + sg * SEG, SEG * sizeof(int)) == 0) ++j;
            grp.clear();
            for (size_t k = i; k < j; ++k)
                for (int r : urows[(size_t) act[k]])
                    if (fsegs(r) > sg) grp.push_back(r);
            for (size_t k = 0; k < grp.size(); k += (size_t) gcap) {
                const int n = (int) std::min(grp.size() - k, (size_t) gcap);
                if (n == 1) {
                    single_seg(grp[k], sg);
                    continue;
                }
                SpaItem it;
                it.n = n, it.pa = sg * SEG, it.pb = sg * SEG + SEG - 1, it.plim = it.pb * PL + PL - 1;
                for (int e = 0; e < n; ++e) it.rows[e] = grp[k + (size_t) e];
                plan.seg_group.push_back(it);
            }
            i = j;
        }
    }
    for (int r = 0; r < T; ++r)
        for (int sg = fsegs(r); sg <= pos[r] / PL / SEG; ++sg) single_seg(r, sg);
    // run items: rows in the lexicographic order of their page lists, cut into groups with a common prefix
    std::vector<int> ord((size_t) T);
    for (int i = 0; i < T; ++i) ord[(size_t) i] = i;
    auto lcp = [&](int a, int b) {      // common complete segments of two rows
        const int lim = std::min(fsegs(a), fsegs(b));
        if (slots[a] == slots[b]) return lim;
        const int * ta = table + (size_t) slots[a] * max_pages, * tb = table + (size_t) slots[b] * max_pages;
        int k = 0;
        while (k < lim * SEG && ta[k] == tb[k]) ++k;
        return k / SEG;
    };
    std::sort(ord.begin(), ord.end(), [&](int a, int b) {
        if (slots[a] == slots[b]) return pos[a] != pos[b] ? pos[a] < pos[b] : a < b;
        const int lim = std::min((pos[a] + 1) / PL, (pos[b] + 1) / PL);
        const int * ta = table + (size_t) slots[a] * max_pages, * tb = table + (size_t) slots[b] * max_pages;
        for (int k = 0; k < lim; ++k)
            if (ta[k] != tb[k]) return ta[k] < tb[k];
        return slots[a] < slots[b];
    });
    auto single_run = [&](int r, int pa, int flags) {
        SpaItem it;
        it.n = 1, it.pa = pa, it.pb = pos[r] / PL, it.plim = pos[r], it.flags = flags, it.rows[0] = r;
        plan.run_single.push_back(it);
    };
    for (size_t i = 0; i < ord.size();) {
        int c = fsegs(ord[i]);
        size_t j = i + 1;
        while (j < ord.size() && j - i < (size_t) gcap) {
            const int l = std::min(c, lcp(ord[i], ord[j]));
            if (l < 1 || 2 * l < c) break;
            c = l, ++j;
        }
        if (j - i < 2 || c < 1) {
            single_run(ord[i], 0, 0);
            ++i;
            continue;
        }
        SpaItem it;
        it.n = (int) (j - i), it.pa = 0, it.pb = c * SEG - 1, it.plim = c * SEG * PL - 1, it.flags = 2;
        for (size_t k = i; k < j; ++k) it.rows[k - i] = ord[k], single_run(ord[k], c * SEG, 1);
        plan.run_group.push_back(it);
        i = j;
    }
    plan.host_s = now_s() - t_start;
    // statistics (not part of the planning time)
    auto loaded = [&](const std::vector<SpaItem> & v) {
        long s = 0;
        for (const SpaItem & it : v)
            if (it.pb >= it.pa) s += std::min(it.plim, it.pb * PL + PL - 1) - it.pa * PL + 1;
        return s;
    };
    plan.pos_loaded_seg = loaded(plan.seg_group) + loaded(plan.seg_single);
    plan.pos_loaded_run = loaded(plan.run_group) + loaded(plan.run_single);
    plan.pos_rows = 0;
    std::unordered_map<int, int> seen;
    for (int r = 0; r < T; ++r) {
        plan.pos_rows += pos[r] + 1;
        const int * tr = table + (size_t) slots[r] * max_pages;
        for (int pg = 0; pg <= pos[r] / PL; ++pg) {
            int & v = seen[tr[pg]];
            v = std::max(v, std::min(pos[r], pg * PL + PL - 1) - pg * PL + 1);
        }
    }
    plan.pos_unique = 0;
    for (auto & kv : seen) plan.pos_unique += kv.second;
}

void muse_spa_ws_alloc(SpaDev & d, int rows_cap, size_t S_bytes, size_t P_bytes) {
    d.rows_cap = rows_cap, d.S_floats = S_bytes / 4, d.P_floats = P_bytes / 4;
    ck(cudaMalloc(&d.S, S_bytes), "scores");
    ck(cudaMalloc(&d.mx, S_bytes / (PL * SEG) + (size_t) rows_cap * 32 * 4), "maxima");
    ck(cudaMalloc(&d.P, P_bytes), "partials");
    ck(cudaMalloc(&d.C, (size_t) rows_cap * 32 * CW * 4), "carry");
    ck(cudaMalloc(&d.qh, (size_t) rows_cap * 32 * HD * 2), "q hi");
    ck(cudaMalloc(&d.ql, (size_t) rows_cap * 32 * HD * 2), "q lo");
}

void muse_spa_upload(SpaDev & d, const SpaPlan & plan) {
    const size_t need = std::max(std::max(plan.seg_group.size(), plan.seg_single.size()), std::max(plan.run_group.size(), plan.run_single.size()));
    if (need > d.item_cap) {
        for (SpaItem ** p : {&d.seg_group, &d.seg_single, &d.run_group, &d.run_single}) {
            if (*p) cudaFree(*p);
            ck(cudaMalloc(p, need * 2 * sizeof(SpaItem)), "items");
        }
        d.item_cap = need * 2;
    }
    auto up = [&](SpaItem * dst, const std::vector<SpaItem> & v, int & n) {
        n = (int) v.size();
        if (n) ck(cudaMemcpy(dst, v.data(), v.size() * sizeof(SpaItem), cudaMemcpyHostToDevice), "items");
    };
    up(d.seg_group, plan.seg_group, d.n_seg_group), up(d.seg_single, plan.seg_single, d.n_seg_single);
    up(d.run_group, plan.run_group, d.n_run_group), up(d.run_single, plan.run_single, d.n_run_single);
    d.gcap = plan.gcap;
}

void muse_spa_poison(const SpaDev & d, int T, int max_pos) {
    const size_t pages = (size_t) max_pos / PL + 1, segs = (pages + SEG - 1) / SEG, rh = (size_t) T * 32;
    ck(cudaMemset(d.S, 0xff, std::min(d.S_floats, rh * pages * PL) * 4), "poison");
    ck(cudaMemset(d.mx, 0xff, std::min(d.S_floats / (PL * SEG), rh * segs) * 4), "poison");
    ck(cudaMemset(d.P, 0xff, std::min(d.P_floats, rh * segs * PW) * 4), "poison");
    ck(cudaMemset(d.C, 0xff, rh * CW * 4), "poison");
    ck(cudaMemset(d.qh, 0xff, rh * HD * 2), "poison");
    ck(cudaMemset(d.ql, 0xff, rh * HD * 2), "poison");
}

bool muse_spa_fits(const SpaDev & d, int family, int serial, int T, int max_pos, int n_head) {
    if (T > d.rows_cap || n_head != 32) return false;
    const size_t pages = (size_t) max_pos / PL + 1, segs = (pages + SEG - 1) / SEG;
    if (family == kSpaSg) return (size_t) T * n_head * pages * PL <= d.S_floats;
    if (serial) return true;
    return (size_t) T * n_head * segs * PW <= d.P_floats;
}

int muse_attn_spa(const MuseAttnArgs & a, const float * q, const float * gate, float * out, int T, int max_pos, const SpaDev & d, const SpaRun & r) {
    if (a.hd != HD || a.page_len != PL || a.kv_width % 8 || a.window != 0 || a.per_kv != 16)
        throw std::logic_error("muse_attn_spa: global layers with heads of 128 values, 16 query heads per K/V head and pages of 64 positions expected");
    if (T < 1) return 0;
    if (!muse_spa_fits(d, r.family, r.serial, T, max_pos, a.n_head)) throw std::runtime_error("muse_attn_spa: the step does not fit the workspace");
    DevArgs A;
    A.K = (const __half *) a.K, A.V = (const __half *) a.V, A.table = a.table, A.slots = a.slots, A.pos = a.pos;
    A.max_pages = a.max_pages, A.n_attn = a.n_attn, A.page_len = a.page_len, A.kv_width = a.kv_width, A.layer = a.layer;
    A.n_head = a.n_head, A.per_kv = a.per_kv, A.window = a.window, A.scale = a.scale;
    A.layer_lo = -1, A.idx = nullptr, A.idx_width = 0, A.lo8 = -1, A.lo8_recent = 0, A.lo_K = nullptr, A.lo_V = nullptr, A.lo_table = nullptr, A.lo_max_pages = 0, A.lo_n_attn = 0;
    DevWs W;
    W.S = d.S, W.mx = d.mx, W.P = d.P, W.C = d.C, W.qh = (const __half *) d.qh, W.ql = (const __half *) d.ql;
    W.sp_cap = (max_pos / PL + 1) * PL, W.n_seg = max_pos / PL / SEG + 1;
    int launches = 0;
    if (r.family == kSpaSg) {
        launches += launch_sg_shape<0>(d.gcap, r.hpb_g, A, d.seg_group, d.n_seg_group, W, q, gate, out);
        launches += launch_sg_shape<0>(1, r.hpb_s, A, d.seg_single, d.n_seg_single, W, q, gate, out);
        launches += launch_sg_shape<1>(d.gcap, r.hpb_g, A, d.run_group, d.n_run_group, W, q, gate, out);
        launches += launch_sg_shape<1>(1, r.hpb_s, A, d.run_single, d.n_run_single, W, q, gate, out);
        return launches;
    }
    if (r.family == kSpaFg) {
        launches += launch_sg_shape<2>(d.gcap, r.hpb_g, A, d.seg_group, d.n_seg_group, W, q, gate, out);
        launches += launch_sg_shape<2>(1, r.hpb_s, A, d.seg_single, d.n_seg_single, W, q, gate, out);
        k_spa_merge<<<dim3((unsigned) (a.n_head / 4), (unsigned) T), 4 * PL, 0, hs()>>>(A, W, gate, out);
        return launches + 1;
    }
    const size_t nq = (size_t) T * a.n_head * HD;
    k_q_split<<<(unsigned) ((nq + 255) / 256), 256, 0, hs()>>>(q, (__half *) d.qh, (__half *) d.ql, nq);
    ++launches;
    if (r.serial) {
        launches += launch_tc_shape(d.gcap, r.lo, 1, r.async, A, d.run_group, d.n_run_group, W, gate, out);
        launches += launch_tc_shape(r.nw_s, r.lo, 1, r.async, A, d.run_single, d.n_run_single, W, gate, out);
        return launches;
    }
    launches += launch_tc_shape(d.gcap, r.lo, 0, r.async, A, d.seg_group, d.n_seg_group, W, gate, out);
    launches += launch_tc_shape(r.nw_s, r.lo, 0, r.async, A, d.seg_single, d.n_seg_single, W, gate, out);
    k_spa_merge<<<dim3((unsigned) (a.n_head / 4), (unsigned) T), 4 * PL, 0, hs()>>>(A, W, gate, out);
    return launches + 1;
}

size_t muse_attn_tc_ws_bytes() { return g_tc.P_floats * 4 + (size_t) g_tc.rows * 32 * (CW * 4 + HD * 4); }

void muse_attn_tc_diag(int mask) { g_tc_diag = mask; }

void muse_attn_tc(const MuseAttnArgs & a, const float * q, const float * gate, float * out, int T, int max_pos, int form, int nw, int async) {
    if (g_tc_diag < 0) {
        const char * e = getenv("HOUSHO_MUSE_ATTN_TC_DIAG");
        g_tc_diag = e && *e ? atoi(e) : 0;
        if (g_tc_diag) fprintf(stderr, "muse_attn_tc: HOUSHO_MUSE_ATTN_TC_DIAG=%d (DIAGNOSIS ONLY: other arithmetic, slow)\n", g_tc_diag);
    }
    const int dg = a.lo8 >= 0 ? 64 : a.layer_lo >= 0 ? 16 : a.idx ? 32 : g_tc_diag;
    if (a.lo8 < 0 && a.layer_lo >= 0 && a.idx) throw std::logic_error("muse_attn_tc: a layer has low-term planes or int16 rows, not both");
    if (a.lo8 >= 0 && (a.layer_lo < 0 || !a.idx || a.lo8 > 1)) throw std::logic_error("muse_attn_tc: int8 residuals need their plane and the scales");
    if (a.idx && (a.idx_width < 2 || a.idx_width % 2)) throw std::logic_error("muse_attn_tc: int16 rows need a scale per K head and per V head");
    if ((a.layer_lo >= 0 || a.idx) && g_tc_diag) throw std::runtime_error("muse_attn_tc: HOUSHO_MUSE_KV_LO and HOUSHO_MUSE_ATTN_TC_DIAG exclude each other");
    if (a.hd != HD || a.page_len != PL || a.kv_width % 8 || a.per_kv != 16 || a.n_head != 32)
        throw std::logic_error("muse_attn_tc: 32 query heads of 128 values, 16 per K/V head, pages of 64 positions expected");
    if (T < 1) return;
    static const int env_form = [] { const char * e = getenv("HOUSHO_MUSE_ATTN_TC_FORM"); return e && *e ? atoi(e) : -1; }();
    static const int env_nw = [] { const char * e = getenv("HOUSHO_MUSE_ATTN_TC_NW"); return e && *e ? atoi(e) : 0; }();
    static const int env_async = [] { const char * e = getenv("HOUSHO_MUSE_ATTN_TC_ASYNC"); return e && *e ? atoi(e) : -1; }();
    static const size_t ws_mb = [] { const char * e = getenv("HOUSHO_MUSE_ATTN_TC_WS_MB"); return (size_t) (e && *e ? std::max(0, atoi(e)) : 272); }();
    if (form < 0) form = env_form;
    if (!nw) nw = env_nw;
    if (async < 0) async = env_async;
    if (T > g_tc.rows) {
        // the rows' q as two float16 terms and the carry records: grown to the largest step seen (a step is never
        // being computed with the old buffers: the stream is drained first)
        ck(cudaStreamSynchronize(hs()), "synchronize");
        if (g_tc.C) cudaFree(g_tc.C), cudaFree(g_tc.qh), cudaFree(g_tc.ql), cudaFree(g_tc.qm);
        g_tc.rows = std::max(T, 1024);
        ck(cudaMalloc(&g_tc.C, (size_t) g_tc.rows * 32 * CW * 4), "carry records");
        ck(cudaMalloc(&g_tc.qh, (size_t) g_tc.rows * 32 * HD * 2), "q hi");
        ck(cudaMalloc(&g_tc.ql, (size_t) g_tc.rows * 32 * HD * 2), "q lo");
        ck(cudaMalloc(&g_tc.qm, (size_t) g_tc.rows * 32 * HD * 2), "q lo2");
    }
    if (!g_tc.P && ws_mb) {
        g_tc.P_floats = ws_mb * 1048576 / 4;
        ck(cudaMalloc(&g_tc.P, g_tc.P_floats * 4), "partials (HOUSHO_MUSE_ATTN_TC_WS_MB)");
    }
    DevArgs A;
    A.K = (const __half *) a.K, A.V = (const __half *) a.V, A.table = a.table, A.slots = a.slots, A.pos = a.pos;
    A.max_pages = a.max_pages, A.n_attn = a.n_attn, A.page_len = a.page_len, A.kv_width = a.kv_width, A.layer = a.layer;
    A.n_head = a.n_head, A.per_kv = a.per_kv, A.window = a.window, A.scale = a.scale;
    A.layer_lo = a.layer_lo, A.idx = (const __half *) a.idx, A.idx_width = a.idx_width, A.lo8 = a.lo8, A.lo8_recent = a.lo8_recent;
    A.lo_K = (const __half *) a.lo_K, A.lo_V = (const __half *) a.lo_V, A.lo_table = a.lo_table, A.lo_max_pages = a.lo_max_pages, A.lo_n_attn = a.lo_n_attn;
    if (a.lo_table && (a.lo8 < 0 || a.lo8_recent <= 0 || !a.lo_K || !a.lo_V)) throw std::logic_error("muse_attn_tc: residuals in another pool need the int8 form and the recent rule");
    if (dg & 1) A.kv_width = a.kv_width * 2;        // a.kv_width counts float32 values; the kernel steps in float16 units
    // segments a row of this step can have
    const int pages = max_pos < 0 ? 0 : a.window > 0 ? std::min(max_pos / PL + 1, (a.window + PL - 2) / PL + 1) : max_pos / PL + 1;
    const int n_seg = (pages + SEG - 2) / SEG + 1;
    const bool fits = pages > 0 && g_tc.P && (size_t) T * a.n_head * n_seg * PW <= g_tc.P_floats;
    if (form == 1 && !fits) throw std::runtime_error("muse_attn_tc: the parallel form was asked for but its partials do not fit the workspace (or the largest position is unknown)");
    const bool par = form < 0 ? fits : form == 1;
    DevWs W;
    W.S = nullptr, W.mx = nullptr, W.P = g_tc.P, W.C = g_tc.C, W.qh = g_tc.qh, W.ql = g_tc.ql, W.sp_cap = 0, W.n_seg = n_seg;
    const size_t nq = (size_t) T * a.n_head * HD;
    if (dg) {
        // W.S: the float32 q (DG & 8); W.mx: the third float16 term of q (DG & 2)
        W.S = const_cast<float *>(q), W.mx = (float *) g_tc.qm;
        k_q_split3<<<(unsigned) ((nq + 255) / 256), 256, 0, hs()>>>(q, g_tc.qh, g_tc.ql, g_tc.qm, nq);
        launch_dtc_shape(dg, par ? 0 : 1, A, T, n_seg, W, gate, out);
        if (par) k_spa_merge<<<dim3((unsigned) (a.n_head / 4), (unsigned) T), 4 * PL, 0, hs()>>>(A, W, gate, out);
        return;
    }
    k_q_split<<<(unsigned) ((nq + 255) / 256), 256, 0, hs()>>>(q, g_tc.qh, g_tc.ql, nq);
    // decode-sized steps (<= 128 rows, fewer than 8,192 blocks): 4 warps load a page with cp.async (one computes);
    // prompt chunks and the largest decode steps: one warp per block, K read straight from the pool. Chosen from
    // results/muse-spa/913_spa_tci2.sh.log (the former rule, blocks < 216, was up to 29 % behind the best form in
    // decode cells of 8..128 rows); a performance choice only: every form gives the same bits.
    const long blocks = (long) T * 2 * (par ? n_seg : 1);
    if (!nw) nw = T <= 128 && blocks < 8192 ? 4 : 1;
    if (async < 0) async = nw > 1;
    launch_atc_shape(nw, par ? 0 : 1, async, A, T, n_seg, W, gate, out);
    if (par) k_spa_merge<<<dim3((unsigned) (a.n_head / 4), (unsigned) T), 4 * PL, 0, hs()>>>(A, W, gate, out);
}

} // namespace housho::native::cuda
