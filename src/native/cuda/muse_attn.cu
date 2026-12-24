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

    // rows j0 .. j1 of the page that holds position s0 (a multiple of 64) into shared memory
    auto load_k = [&](int s0, int j0, int j1) {
        const __half * src = attn_row(A, tab, A.K, s0 + j0) + (size_t) kvh * HD;
        for (int u = tid; u < (j1 - j0 + 1) * (HD / 8); u += NT) {
            const int r = u / (HD / 8), c = u % (HD / 8) * 8;
            const uint4 x = *(const uint4 *) (src + (size_t) r * A.kv_width + c);
            const __half * xh = (const __half *) &x;
            for (int e = 0; e < 8; ++e) Kt[(c + e) * KS + j0 + r] = xh[e];
        }
    };
    auto load_v = [&](int s0, int j0, int j1) {
        const __half * src = attn_row(A, tab, A.V, s0 + j0) + (size_t) kvh * HD;
        for (int u = tid; u < (j1 - j0 + 1) * (HD / 8); u += NT) {
            const int r = u / (HD / 8), c = u % (HD / 8) * 8;
            *(uint4 *) (Vs + (j0 + r) * HD + c) = *(const uint4 *) (src + (size_t) r * A.kv_width + c);
        }
    };
    // the scores of position sl of the page in shared memory, for the thread's heads
    auto scores = [&](float * sc) {
        float a[HPT];
        for (int x = 0; x < HPT; ++x) a[x] = 0.0f;
        for (int j = 0; j < HD; ++j) {
            const float k = __half2float(Kt[j * KS + sl]);
            for (int x = 0; x < HPT; ++x) a[x] = __fmaf_rn(qs[(hg + x) * HD + j], k, a[x]);
        }
        for (int x = 0; x < HPT; ++x) sc[x] = __fmul_rn(a[x], A.scale);
    };

    // ---- pass 1: the maximum score of every head
    float m[HPT];
    for (int x = 0; x < HPT; ++x) m[x] = -INFINITY;
    const int pg0 = lo / PL, pg1 = p / PL;
    for (int pg = pg0; pg <= pg1; ++pg) {
        const int s0 = pg * PL, j0 = max(lo, s0) - s0, j1 = min(p, s0 + PL - 1) - s0;
        __syncthreads();        // the previous page's scores are done (first page: qs is complete)
        load_k(s0, j0, j1);
        __syncthreads();
        if (sl >= j0 && sl <= j1) {
            float sc[HPT];
            scores(sc);
            for (int x = 0; x < HPT; ++x) m[x] = fmaxf(m[x], sc[x]);
        }
    }
    __syncthreads();
    for (int x = 0; x < HPT; ++x) w[(hg + x) * PL + sl] = m[x];
    __syncthreads();
    for (int wd = PL >> 1; wd > 0; wd >>= 1) {
        if (sl < wd)
            for (int x = 0; x < HPT; ++x) w[(hg + x) * PL + sl] = fmaxf(w[(hg + x) * PL + sl], w[(hg + x) * PL + sl + wd]);
        __syncthreads();
    }
    for (int x = 0; x < HPT; ++x) m[x] = w[(hg + x) * PL];

    // ---- pass 2: weights, sums in position order
    float acc0[HPT], acc1[HPT], total = 0.0f;
    for (int x = 0; x < HPT; ++x) acc0[x] = 0.0f, acc1[x] = 0.0f;
    for (int pg = pg0; pg <= pg1; ++pg) {
        const int s0 = pg * PL, j0 = max(lo, s0) - s0, j1 = min(p, s0 + PL - 1) - s0;
        __syncthreads();        // everything read from shared memory for the previous page (or the maxima)
        load_k(s0, j0, j1);
        load_v(s0, j0, j1);
        __syncthreads();
        if (sl >= j0 && sl <= j1) {
            float sc[HPT];
            scores(sc);
            for (int x = 0; x < HPT; ++x) w[(hg + x) * PL + sl] = expf(__fsub_rn(sc[x], m[x]));
        }
        __syncthreads();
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

const int kShapes[][2] = {{1, 1}, {2, 1}, {2, 2}, {4, 1}, {4, 2}, {4, 4}, {8, 2}, {8, 4}, {8, 8}, {16, 2}, {16, 4}, {16, 8}, {16, 16}, {0, 0}};

template <int HPB, int HPT> void launch(const DevArgs & A, const float * q, const float * gate, float * out, int T) {
    k_attn_fast<HPB, HPT><<<dim3((unsigned) (A.n_head / HPB), (unsigned) T), HPB / HPT * PL, 0, hs()>>>(A, q, gate, out);
}

// HOUSHO_MUSE_ATTN_SHAPE=B,T: one shape for every step (experiments)
void env_shape(int & b, int & t) {
    static int eb = -1, et = -1;
    if (eb < 0) {
        eb = et = 0;
        const char * e = getenv("HOUSHO_MUSE_ATTN_SHAPE");
        if (e && *e && sscanf(e, "%d,%d", &eb, &et) != 2) throw std::runtime_error("HOUSHO_MUSE_ATTN_SHAPE: B,T expected");
    }
    b = eb, t = et;
}

} // namespace

const int (* muse_attn_shapes())[2] { return kShapes; }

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

void muse_attn_fast(const MuseAttnArgs & a, const float * q, const float * gate, float * out, int T, int hpb, int hpt) {
    if (a.hd != HD || a.page_len != PL || a.kv_width % 8) throw std::logic_error("muse_attn_fast: heads of 128 values and pages of 64 positions expected");
    if (T < 1) return;
    if (!hpb) env_shape(hpb, hpt);
    if (!hpb) {
        // Chosen by the number of rows from the measurements of tests/muse_attn_bench.cu: few rows want many small
        // blocks (the chains of a row spread over the SMs), many rows the least traffic and instructions per row.
        if (T <= 2) hpb = 1, hpt = 1;
        else if (T <= 8) hpb = 4, hpt = 2;
        else hpb = 16, hpt = 8;
    }
    if (a.per_kv % hpb || a.n_head % hpb) throw std::logic_error("muse_attn_fast: heads per block must divide the query heads per K/V head");
    DevArgs A;
    A.K = (const __half *) a.K, A.V = (const __half *) a.V, A.table = a.table, A.slots = a.slots, A.pos = a.pos;
    A.max_pages = a.max_pages, A.n_attn = a.n_attn, A.page_len = a.page_len, A.kv_width = a.kv_width, A.layer = a.layer;
    A.n_head = a.n_head, A.per_kv = a.per_kv, A.window = a.window, A.scale = a.scale;
    switch (hpb * 100 + hpt) {
#define HOUSHO_SHAPE(B, H) case B * 100 + H: launch<B, H>(A, q, gate, out, T); break;
        HOUSHO_SHAPE(1, 1) HOUSHO_SHAPE(2, 1) HOUSHO_SHAPE(2, 2) HOUSHO_SHAPE(4, 1) HOUSHO_SHAPE(4, 2) HOUSHO_SHAPE(4, 4) HOUSHO_SHAPE(8, 2) HOUSHO_SHAPE(8, 4) HOUSHO_SHAPE(8, 8)
        HOUSHO_SHAPE(16, 2) HOUSHO_SHAPE(16, 4) HOUSHO_SHAPE(16, 8) HOUSHO_SHAPE(16, 16)
#undef HOUSHO_SHAPE
        default: throw std::logic_error("muse_attn_fast: shape not built");
    }
}

} // namespace housho::native::cuda
