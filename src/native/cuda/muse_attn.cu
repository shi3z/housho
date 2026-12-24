// Muse Glimmer on the GPU: the fast attention kernel (see cuda/muse_attn.h for the arithmetic, which is that of
// k_attn in muse_layer.cu operation by operation).
//
// Why the ref kernel is slow, and what is different here:
//   * ref: every query head reads K itself, twice (maximum pass, weight pass), one row per thread: a warp's load
//     touches 32 rows (32 cache lines for 64 bytes used), and the 16 query heads of a K/V head repeat it. V is read
//     once per query head, with a page-table lookup and an integer division per element.
//     Traffic per row and layer: 32 heads x (2 K + 1 V) x 256 B per position = 24.6 kB per position, 96 % of it
//     duplicated.
//   * here: a block serves HPB query heads of one K/V head for one row. Page by page (64 positions) it copies the
//     page's K rows of the K/V head into shared memory with 16-byte loads along the rows (transposed, so that the
//     score threads read without bank conflicts), computes the scores of all its heads for the 64 positions, and in
//     the second pass also copies the V rows and adds them up in position order. One page-table lookup per thread
//     and page. A thread carries HPT heads: one K value is loaded once for HPT products.
//     Traffic per row and layer: (16 / HPB) x 2 K/V heads x (2 K + 1 V) x 256 B = 1.5 kB per position at HPB = 16.
// Threads of a block: (HPB / HPT) groups x 64; thread (g, sl) owns
//   scores   position sl of the page, heads g * HPT .. g * HPT + HPT - 1 (a chain of 128 fused multiply-adds each)
//   sums     output elements sl and sl + 64 of the same heads (chains over the positions, in position order)
//   total    (sl < HPT) the sum of the weights of head g * HPT + sl
// The two passes exist because the exact maximum must be known before the first weight; scores are computed again
// in the second pass by the same instructions on the same values.
#include "housho/native/cuda/muse_attn.h"
#include "housho/native/cuda/stream.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace housho::native::cuda {

namespace {

constexpr int HD = 128;     // values per head
constexpr int PL = 64;      // positions per page
constexpr int KS = 66;      // stride (in float16) of a row of the transposed K page: 33 words, so that a warp's
                            // 32 stores of one position (j ascending) fall into 32 different banks

struct DevArgs {
    const __half * K, * V;
    const int * table, * slots, * pos;
    int max_pages, n_attn, page_len, kv_width, layer;
    int n_head, per_kv, window;
    float scale;
};

// The one place of this file that turns (sequence, position) into an address of the pool: the K or V row of
// position s (all K/V heads) of the layer. The rows of one page follow each other at a distance of kv_width; the
// kernel calls this once per page and thread, with the first row of the page it needs.
__device__ __forceinline__ const __half * attn_row(const DevArgs & A, const int * tab, const __half * base, int s) {
    return base + ((((size_t) tab[s / A.page_len] * A.n_attn + A.layer) * A.page_len) + s % A.page_len) * A.kv_width;
}

constexpr int LB = 8;      // 16-byte loads issued before their values are stored: a thread does not wait for each one

// Rows j0 .. j1 of the page that holds position s0 (a multiple of 64), values of K/V head kvh, into shared memory.
// K transposed: Kt[j * KS + row].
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
// V as stored: Vs[row * HD + i].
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
// load_v in two steps, so that a page's loads are under way while the previous page is being added up: fetch issues
// the thread's 16-byte loads of the page (at most LBV: a block has at least 64 threads, a page 1,024 such units),
// store writes them to shared memory.
constexpr int LBV = 16;
template <int NT> __device__ __forceinline__ void fetch_v(const DevArgs & A, const int * tab, int kvh, int s0, int j0, int j1, uint4 * x) {
    const __half * src = attn_row(A, tab, A.V, s0 + j0) + (size_t) kvh * HD;
    const int n = (j1 - j0 + 1) * (HD / 8);
    for (int b = 0; b < LBV; ++b) {
        const int ub = threadIdx.x + b * NT;
        if (ub < n) x[b] = *(const uint4 *) (src + (size_t) (ub / (HD / 8)) * A.kv_width + ub % (HD / 8) * 8);
    }
}
template <int NT> __device__ __forceinline__ void store_v(int j0, int j1, const uint4 * x, __half * Vs) {
    const int n = (j1 - j0 + 1) * (HD / 8);
    for (int b = 0; b < LBV; ++b) {
        const int ub = threadIdx.x + b * NT;
        if (ub < n) *(uint4 *) (Vs + (j0 + ub / (HD / 8)) * HD + ub % (HD / 8) * 8) = x[b];
    }
}
// The scores of position sl of the page in shared memory for the heads hg .. hg + HPT - 1 of the block.
template <int HPT> __device__ __forceinline__ void scores(const float * qs, const __half * Kt, int hg, int sl, float scale, float * sc) {
    float a[HPT];
    for (int x = 0; x < HPT; ++x) a[x] = 0.0f;
    for (int j = 0; j < HD; ++j) {
        const float k = __half2float(Kt[j * KS + sl]);
        for (int x = 0; x < HPT; ++x) a[x] = __fmaf_rn(qs[(hg + x) * HD + j], k, a[x]);
    }
    for (int x = 0; x < HPT; ++x) sc[x] = __fmul_rn(a[x], scale);
}
// The maxima the 64 threads of a group hold for their heads, reduced over the threads; result back in m.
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
// The sums of one page: weights w[head][row] and V rows in shared memory; thread (hg, sl) adds to its chains.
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
template <int HPT> __device__ __forceinline__ void finish(float * tots, int hg, int sl, size_t qat, const float * gate, float * out, const float * acc0, const float * acc1, float total) {
    if (sl < HPT) tots[hg + sl] = total;
    __syncthreads();
    for (int x = 0; x < HPT; ++x) {
        const float tot = tots[hg + x];
        const size_t at = qat + (size_t) (hg + x) * HD + sl;
        const double g0 = 1.0 / (1.0 + exp(-(double) gate[at])), g1 = 1.0 / (1.0 + exp(-(double) gate[at + PL]));
        out[at] = (float) ((double) __fdiv_rn(acc0[x], tot) * g0);
        out[at + PL] = (float) ((double) __fdiv_rn(acc1[x], tot) * g1);
    }
}

// ---- streaming: both passes in one block per (row, HPB heads); no workspace outside the block
template <int HPB, int HPT> __global__ void k_attn_fast(DevArgs A, const float * q, const float * gate, float * out) {
    constexpr int NT = HPB / HPT * PL;
    __shared__ float qs[HPB * HD];
    __shared__ float w[HPB * PL];
    __shared__ float tots[HPB];
    __shared__ __align__(16) __half Kt[HD * KS];
    __shared__ __align__(16) __half Vs[PL * HD];
    const int t = blockIdx.y, h0 = blockIdx.x * HPB, kvh = h0 / A.per_kv, tid = threadIdx.x;
    const int sl = tid % PL, hg = tid / PL * HPT;      // position in the page; first head (in the block) of the thread
    const int p = A.pos[t], lo = A.window > 0 ? max(0, p - A.window + 1) : 0;
    const int * tab = A.table + (size_t) A.slots[t] * A.max_pages;
    const size_t qat = ((size_t) t * A.n_head + h0) * HD;
    for (int e = tid; e < HPB * HD; e += NT) qs[e] = q[qat + e];

    // pass 1: the maximum score of every head
    float m[HPT];
    for (int x = 0; x < HPT; ++x) m[x] = -INFINITY;
    const int pg0 = lo / PL, pg1 = p / PL;
    for (int pg = pg0; pg <= pg1; ++pg) {
        const int s0 = pg * PL, j0 = max(lo, s0) - s0, j1 = min(p, s0 + PL - 1) - s0;
        __syncthreads();        // the previous page's scores are done (first page: qs is complete)
        load_k<NT>(A, tab, kvh, s0, j0, j1, Kt);
        __syncthreads();
        if (sl >= j0 && sl <= j1) {
            float sc[HPT];
            scores<HPT>(qs, Kt, hg, sl, A.scale, sc);
            for (int x = 0; x < HPT; ++x) m[x] = fmaxf(m[x], sc[x]);
        }
    }
    reduce_max<HPT>(w, hg, sl, m);

    // pass 2: weights, sums in position order
    float acc0[HPT], acc1[HPT], total = 0.0f;
    for (int x = 0; x < HPT; ++x) acc0[x] = 0.0f, acc1[x] = 0.0f;
    for (int pg = pg0; pg <= pg1; ++pg) {
        const int s0 = pg * PL, j0 = max(lo, s0) - s0, j1 = min(p, s0 + PL - 1) - s0;
        __syncthreads();        // everything read from shared memory for the previous page (or the maxima)
        load_k<NT>(A, tab, kvh, s0, j0, j1, Kt);
        load_v<NT>(A, tab, kvh, s0, j0, j1, Vs);
        __syncthreads();
        if (sl >= j0 && sl <= j1) {
            float sc[HPT];
            scores<HPT>(qs, Kt, hg, sl, A.scale, sc);
            for (int x = 0; x < HPT; ++x) w[(hg + x) * PL + sl] = expf(__fsub_rn(sc[x], m[x]));
        }
        __syncthreads();
        add_page<HPT>(w, Vs, hg, sl, j0, j1, acc0, acc1, total);
    }
    finish<HPT>(tots, hg, sl, qat, gate, out, acc0, acc1, total);
}

// ---- split: the scores of a step are kept in a workspace S[row][head][position - first position of the row's
// first page] (float32, exactly the values the streaming kernel computes twice), so that
//   k_attn_scores   one block per (row, HPB heads, chunk of cp pages): scores and their maximum per head and chunk.
//                   The chunks of a row run in parallel: a single long context spreads over the whole GPU.
//   k_attn_sum      one block per (row, HPB heads): the maximum over the chunks (order-free), then page by page the
//                   weights expf(score - m) and the sums in position order.
// The same operations on the same values in the same order as the streaming kernel: bit-identical results.
template <int HPB, int HPT> __global__ void k_attn_scores(DevArgs A, const float * q, float * S, float * mx, int sp_cap, int cp, int n_chunks) {
    constexpr int NT = HPB / HPT * PL;
    __shared__ float qs[HPB * HD];
    __shared__ float w[HPB * PL];
    __shared__ __align__(16) __half Kt[HD * KS];
    const int t = blockIdx.y, h0 = blockIdx.x * HPB, kvh = h0 / A.per_kv, tid = threadIdx.x, chunk = blockIdx.z;
    const int sl = tid % PL, hg = tid / PL * HPT;
    const int p = A.pos[t], lo = A.window > 0 ? max(0, p - A.window + 1) : 0;
    const int pg0 = lo / PL, pg1 = p / PL, pga = pg0 + chunk * cp;
    float * mxo = mx + ((size_t) t * A.n_head + h0) * n_chunks + chunk;
    if (pga > pg1) {
        if (tid < HPB) mxo[(size_t) tid * n_chunks] = -INFINITY;
        return;
    }
    const int * tab = A.table + (size_t) A.slots[t] * A.max_pages;
    const size_t qat = ((size_t) t * A.n_head + h0) * HD;
    for (int e = tid; e < HPB * HD; e += NT) qs[e] = q[qat + e];
    float m[HPT];
    for (int x = 0; x < HPT; ++x) m[x] = -INFINITY;
    float * So = S + ((size_t) t * A.n_head + h0 + hg) * sp_cap + sl;
    for (int pg = pga; pg <= min(pg1, pga + cp - 1); ++pg) {
        const int s0 = pg * PL, j0 = max(lo, s0) - s0, j1 = min(p, s0 + PL - 1) - s0;
        __syncthreads();
        load_k<NT>(A, tab, kvh, s0, j0, j1, Kt);
        __syncthreads();
        if (sl >= j0 && sl <= j1) {
            float sc[HPT];
            scores<HPT>(qs, Kt, hg, sl, A.scale, sc);
            for (int x = 0; x < HPT; ++x) {
                m[x] = fmaxf(m[x], sc[x]);
                So[(size_t) x * sp_cap + (pg - pg0) * PL] = sc[x];
            }
        }
    }
    reduce_max<HPT>(w, hg, sl, m);
    if (sl == 0)
        for (int x = 0; x < HPT; ++x) mxo[(size_t) (hg + x) * n_chunks] = m[x];
}

template <int HPB, int HPT> __global__ void k_attn_sum(DevArgs A, const float * S, const float * mx, int sp_cap, int n_chunks, const float * gate, float * out) {
    constexpr int NT = HPB / HPT * PL;
    __shared__ float w[HPB * PL];
    __shared__ float tots[HPB];
    __shared__ __align__(16) __half Vs[PL * HD];
    const int t = blockIdx.y, h0 = blockIdx.x * HPB, kvh = h0 / A.per_kv, tid = threadIdx.x;
    const int sl = tid % PL, hg = tid / PL * HPT;
    const int p = A.pos[t], lo = A.window > 0 ? max(0, p - A.window + 1) : 0;
    const int * tab = A.table + (size_t) A.slots[t] * A.max_pages;
    const size_t qat = ((size_t) t * A.n_head + h0) * HD;
    const int pg0 = lo / PL, pg1 = p / PL;
    // the maximum of the thread's heads over the chunks (order-free; every thread reads the few values itself)
    float m[HPT];
    for (int x = 0; x < HPT; ++x) {
        const float * mh = mx + ((size_t) t * A.n_head + h0 + hg + x) * n_chunks;
        float v = -INFINITY;
        for (int c = 0; c < n_chunks; ++c) v = fmaxf(v, mh[c]);
        m[x] = v;
    }
    const float * Si = S + ((size_t) t * A.n_head + h0 + hg) * sp_cap + sl;
    float acc0[HPT], acc1[HPT], total = 0.0f;
    for (int x = 0; x < HPT; ++x) acc0[x] = 0.0f, acc1[x] = 0.0f;
    // The V rows and scores of a page are requested one page ahead (registers), stored and used when their turn comes.
    uint4 vx[LBV];
    float sc[HPT];
    auto ahead = [&](int pg) {
        const int s0 = pg * PL, j0 = max(lo, s0) - s0, j1 = min(p, s0 + PL - 1) - s0;
        fetch_v<NT>(A, tab, kvh, s0, j0, j1, vx);
        if (sl >= j0 && sl <= j1)
            for (int x = 0; x < HPT; ++x) sc[x] = Si[(size_t) x * sp_cap + (pg - pg0) * PL];
    };
    ahead(pg0);
    for (int pg = pg0; pg <= pg1; ++pg) {
        const int s0 = pg * PL, j0 = max(lo, s0) - s0, j1 = min(p, s0 + PL - 1) - s0;
        __syncthreads();        // the previous page's weights and V rows have been used
        store_v<NT>(j0, j1, vx, Vs);
        if (sl >= j0 && sl <= j1)
            for (int x = 0; x < HPT; ++x) w[(hg + x) * PL + sl] = expf(__fsub_rn(sc[x], m[x]));
        if (pg < pg1) ahead(pg + 1);
        __syncthreads();
        add_page<HPT>(w, Vs, hg, sl, j0, j1, acc0, acc1, total);
    }
    finish<HPT>(tots, hg, sl, qat, gate, out, acc0, acc1, total);
}

const int kShapes[][2] = {{1, 1}, {2, 1}, {2, 2}, {4, 1}, {4, 2}, {4, 4}, {8, 2}, {8, 4}, {8, 8}, {16, 2}, {16, 4}, {16, 8}, {16, 16}, {0, 0}};

struct SplitWs {
    const float * q, * gate;
    float * out, * S, * mx;
    int sp_cap, cp, n_chunks, T;
};
template <int HPB, int HPT> void launch(int kind, const DevArgs & A, const SplitWs & w) {
    const unsigned nt = HPB / HPT * PL, bx = (unsigned) (A.n_head / HPB);
    if (kind == 0) k_attn_fast<HPB, HPT><<<dim3(bx, (unsigned) w.T), nt, 0, hs()>>>(A, w.q, w.gate, w.out);
    else if (kind == 1) k_attn_scores<HPB, HPT><<<dim3(bx, (unsigned) w.T, (unsigned) w.n_chunks), nt, 0, hs()>>>(A, w.q, w.S, w.mx, w.sp_cap, w.cp, w.n_chunks);
    else k_attn_sum<HPB, HPT><<<dim3(bx, (unsigned) w.T), nt, 0, hs()>>>(A, w.S, w.mx, w.sp_cap, w.n_chunks, w.gate, w.out);
}
void launch_shape(int hpb, int hpt, int kind, const DevArgs & A, const SplitWs & w) {
    if (hpb < 1 || A.per_kv % hpb || A.n_head % hpb) throw std::logic_error("muse_attn_fast: heads per block must divide the query heads per K/V head");
    switch (hpb * 100 + hpt) {
#define HOUSHO_SHAPE(B, H) case B * 100 + H: launch<B, H>(kind, A, w); break;
        HOUSHO_SHAPE(1, 1) HOUSHO_SHAPE(2, 1) HOUSHO_SHAPE(2, 2) HOUSHO_SHAPE(4, 1) HOUSHO_SHAPE(4, 2) HOUSHO_SHAPE(4, 4) HOUSHO_SHAPE(8, 2) HOUSHO_SHAPE(8, 4) HOUSHO_SHAPE(8, 8)
        HOUSHO_SHAPE(16, 2) HOUSHO_SHAPE(16, 4) HOUSHO_SHAPE(16, 8) HOUSHO_SHAPE(16, 16)
#undef HOUSHO_SHAPE
        default: throw std::logic_error("muse_attn_fast: shape not built");
    }
}

int env_int(const char * name, int dflt) {
    const char * e = getenv(name);
    return e && *e ? atoi(e) : dflt;
}

// The score workspace of the split kernels: allocated once, at the first step that uses it, at its full fixed size
// (HOUSHO_MUSE_ATTN_WS_MB, default 256 MiB, + 1/64 of it for the chunk maxima). Steps whose scores do not fit
// (rows x 32 heads x positions x 4 B) use the streaming kernel.
struct ScoreWs {
    float * S = nullptr, * mx = nullptr;
    size_t floats = 0;
} g_ws;
int g_step_max_pos = -1;

bool ensure_ws() {
    if (g_ws.S) return true;
    const size_t mb = (size_t) std::max(0, env_int("HOUSHO_MUSE_ATTN_WS_MB", 256));
    if (!mb) return false;
    g_ws.floats = mb * 1048576 / 4;
    if (cudaMalloc(&g_ws.S, g_ws.floats * 4) != cudaSuccess || cudaMalloc(&g_ws.mx, g_ws.floats / PL * 4) != cudaSuccess)
        throw std::runtime_error("muse_attn_fast: score workspace allocation failed (HOUSHO_MUSE_ATTN_WS_MB)");
    return true;
}

} // namespace

const int (* muse_attn_shapes())[2] { return kShapes; }
size_t muse_attn_ws_bytes() { return g_ws.S ? g_ws.floats * 4 + g_ws.floats / PL * 4 : 0; }
void muse_attn_step(int max_pos) { g_step_max_pos = max_pos; }

int muse_attn_mode() {
    static const int m = [] {
        const char * e = getenv("HOUSHO_MUSE_ATTN");
        if (!e || !*e || std::string(e) == "ref") return kMuseAttnRef;
        if (std::string(e) == "fast") return kMuseAttnFast;
        throw std::runtime_error("HOUSHO_MUSE_ATTN: ref or fast expected");
    }();
    return m;
}
const char * muse_attn_name(int mode) {
    return mode == kMuseAttnFast ? "fast (a page of K/V in shared memory per block of query heads; the ref arithmetic)" : "ref (one block per row and query head)";
}

void muse_attn_fast(const MuseAttnArgs & a, const float * q, const float * gate, float * out, int T, const MuseAttnPlan & plan_in) {
    if (a.hd != HD || a.page_len != PL || a.kv_width % 8) throw std::logic_error("muse_attn_fast: heads of 128 values and pages of 64 positions expected");
    if (T < 1) return;
    static const int env_split = env_int("HOUSHO_MUSE_ATTN_SPLIT", -1);
    MuseAttnPlan pl = plan_in;
    if (pl.split < 0) pl.split = env_split;
    if (pl.max_pos < 0) pl.max_pos = g_step_max_pos;
    DevArgs A;
    A.K = (const __half *) a.K, A.V = (const __half *) a.V, A.table = a.table, A.slots = a.slots, A.pos = a.pos;
    A.max_pages = a.max_pages, A.n_attn = a.n_attn, A.page_len = a.page_len, A.kv_width = a.kv_width, A.layer = a.layer;
    A.n_head = a.n_head, A.per_kv = a.per_kv, A.window = a.window, A.scale = a.scale;
    SplitWs w{q, gate, out, nullptr, nullptr, 0, 0, 0, T};
    // pages a row of this step can attend to: all up to the largest position, or the window's
    const int pages = pl.max_pos < 0 ? 0 : a.window > 0 ? std::min(pl.max_pos / PL + 1, (a.window + PL - 2) / PL + 1) : pl.max_pos / PL + 1;
    bool split = pl.split != 0 && pages > 0 && ensure_ws() && (size_t) T * a.n_head * pages * PL <= g_ws.floats;
    if (pl.split > 0 && !split) throw std::runtime_error("muse_attn_fast: the split kernels were asked for but the scores do not fit the workspace (or the largest position is unknown)");
    const int groups = a.n_head / a.per_kv;
    if (!split) {
        int b = pl.b1, t = pl.t1;
        if (!b) {
            static const int eb = env_int("HOUSHO_MUSE_ATTN_SHAPE_B", 0), et = env_int("HOUSHO_MUSE_ATTN_SHAPE_T", 0);
            b = eb, t = et;
        }
        if (!b) {
            // by the number of rows, from tests/muse_attn_bench.cu
            if (T <= 2) b = 2, t = 1;
            else if (T <= 16) b = 4, t = 1;
            else if (T <= 64) b = 8, t = 4;
            else b = 16, t = 8;
        }
        launch_shape(b, t, 0, A, w);
        return;
    }
    w.S = g_ws.S, w.mx = g_ws.mx, w.sp_cap = pages * PL;
    int b1 = pl.b1, t1 = pl.t1, b2 = pl.b2, t2 = pl.t2, cp = pl.cp;
    const long tiles = (long) T * groups * pages;       // (row, K/V head, page) units of score work
    if (!b1) {
        // enough blocks to occupy the SMs, else the fewest instructions per score
        if (tiles >= 432) b1 = 16, t1 = 8;
        else b1 = 8, t1 = 4;
    }
    if (!cp) cp = tiles >= 8192 ? 4 : 1;
    if (!b2) {
        // few rows: many small blocks (the sums of a row are chains over its context: they spread over the SMs
        // only by head); many rows: the fewest loads and instructions per row
        if (T <= 2) b2 = 2, t2 = 1;
        else if (T <= 32) b2 = 4, t2 = 2;
        else if (T <= 128) b2 = 8, t2 = 4;
        else b2 = 16, t2 = 8;
    }
    w.cp = cp, w.n_chunks = (pages + cp - 1) / cp;
    if (pl.only != 2) launch_shape(b1, t1, 1, A, w);
    if (pl.only != 1) launch_shape(b2, t2, 2, A, w);
}

} // namespace housho::native::cuda
