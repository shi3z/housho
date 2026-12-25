// Muse Glimmer on the GPU: kernels and launches of one block and of the output head (see cuda/muse_layer.h).
#include "housho/native/cuda/muse_layer.h"
#include "housho/native/cuda/muse_attn.h"
#include "housho/native/cuda/stream.h"
#include "muse_attn_spa.h"
#include "housho/native/muse_ref.h"

#include <array>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sstream>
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
float * upload_f32(const GTensor & t, size_t n, size_t & total) {
    if (t.type != GType::F32 || t.elements() != n) throw std::runtime_error(t.name + ": not float32 of the expected size");
    float * p = dalloc<float>(n, total);
    ck(cudaMemcpy(p, t.data, n * 4, cudaMemcpyHostToDevice), "upload");
    return p;
}

constexpr int kNormThreads = 256;

// A K/V row element of the page pool: float16 (the engine) or float32 (diagnosis only: HOUSHO_MUSE_KV_F32).
__device__ __forceinline__ float kv_load(const __half * p) { return __half2float(*p); }
__device__ __forceinline__ float kv_load(const float * p) { return *p; }
__device__ __forceinline__ void kv_store(__half * p, float v) { *p = __float2half_rn(v); }
__device__ __forceinline__ void kv_store(float * p, float v) { *p = v; }
// 16-bit fixed point (HOUSHO_MUSE_KV_I16): the scale of a head whose largest magnitude is m, and a value's integer.
__device__ __forceinline__ __half kv_scale(float m, float lim = 32767.0f) {
    if (!(m > 0.0f)) return __float2half_rn(1.0f);
    const float sf = m / lim;
    __half h = __float2half_rn(sf);
    if (__half2float(h) < sf) h = __ushort_as_half((unsigned short) (__half_as_ushort(h) + 1));     // the next float16 above
    return h;
}
__device__ __forceinline__ short kv_fix(float x, float s) { return (short) fminf(32767.0f, fmaxf(-32767.0f, rintf(x / s))); }
// The low term of a value stored as two float16 terms: x - float16(x) (exact in float32), rounded to float16 by kv_store.
__device__ __forceinline__ float kv_lo(float x) { return __fsub_rn(x, __half2float(__float2half_rn(x))); }

// The sum of the per-thread values in s[0 .. n) (n a power of two), pairs added in a fixed tree. Result in s[0].
__device__ __forceinline__ void tree_sum(double * s, int n) {
    for (int w = n >> 1; w > 0; w >>= 1) {
        if ((int) threadIdx.x < w) s[threadIdx.x] += s[threadIdx.x + w];
        __syncthreads();
    }
}

// One block per row: out = x / sqrt(mean(x^2) + eps) * gain (gain null: 1); add != 0: out += that instead.
// x == out is allowed. Sums in float64: thread i adds the squares of elements i, i + 256, ... in order.
__global__ void k_rms(const float * x, int n, float eps, const float * gain, float * out, int add) {
    __shared__ double part[kNormThreads];
    const float * xr = x + (size_t) blockIdx.x * n;
    float * o = out + (size_t) blockIdx.x * n;
    double s = 0;
    for (int i = threadIdx.x; i < n; i += kNormThreads) s += (double) xr[i] * (double) xr[i];
    part[threadIdx.x] = s;
    __syncthreads();
    tree_sum(part, kNormThreads);
    const double r = 1.0 / sqrt(part[0] / n + (double) eps);
    for (int i = threadIdx.x; i < n; i += kNormThreads) {
        const float v = (float) (gain ? (double) xr[i] * r * (double) gain[i] : (double) xr[i] * r);
        o[i] = add ? __fadd_rn(o[i], v) : v;
    }
}

// Two consecutive norms of a row in one launch (HOUSHO_MUSE_NORM=fused), the operations of
//   k_rms(b, n, eps1, gain1, x, 1)   x += b / sqrt(mean(b^2) + eps1) * gain1
//   k_rms(x, n, eps2, gain2, h, 0)   h  = x / sqrt(mean(x^2) + eps2) * gain2
// in the same order: a thread owns the elements i, i + 256, ... in both, so the second sum reads what the same thread
// has just written.
__global__ void k_rms2(const float * b, int n, float eps1, const float * gain1, float * x, float eps2, const float * gain2, float * h) {
    __shared__ double part[kNormThreads];
    const float * br = b + (size_t) blockIdx.x * n;
    float * xr = x + (size_t) blockIdx.x * n;
    float * hr = h + (size_t) blockIdx.x * n;
    double s = 0;
    for (int i = threadIdx.x; i < n; i += kNormThreads) s += (double) br[i] * (double) br[i];
    part[threadIdx.x] = s;
    __syncthreads();
    tree_sum(part, kNormThreads);
    const double r1 = 1.0 / sqrt(part[0] / n + (double) eps1);
    __syncthreads();
    s = 0;
    for (int i = threadIdx.x; i < n; i += kNormThreads) {
        const float v = (float) ((double) br[i] * r1 * (double) gain1[i]);
        const float y = __fadd_rn(xr[i], v);
        xr[i] = y;
        s += (double) y * (double) y;
    }
    part[threadIdx.x] = s;
    __syncthreads();
    tree_sum(part, kNormThreads);
    const double r2 = 1.0 / sqrt(part[0] / n + (double) eps2);
    for (int i = threadIdx.x; i < n; i += kNormThreads) hr[i] = (float) ((double) xr[i] * r2 * (double) gain2[i]);
}

// Norm and rotation of the heads of Q or K. One block per (token, head), one thread per pair (2i, 2i + 1) of the
// head's hd = 2 * blockDim.x values:
//   y = x / sqrt(mean(x^2) + eps) * gain          rounded to float32
//   rotary (inv_freq != null): the pair turns by pos * inv_freq[i], angle, sine and cosine in float64
// Query heads (kdst == null): written back to x as float32.
// K heads (kdst != null): written as float16 to the K row of (slot, pos, layer) in the page pool; the same threads
// copy the V values of the head (v) to the V row as float16. (KT = float: the diagnostic float32 pool.)
template <typename KT>
__global__ void k_qk_prep(float * x, int n_units, int hd, float eps, const float * gain, const double * inv_freq, const int * pos, const int * slots, KT * kdst,
                          KT * vdst, const float * v, const int * table, int max_pages, int n_attn, int page_len, int kv_width, int layer, int layer_lo = -1, int lo_terms = 3, KT * idx = nullptr, int idx_width = 0,
                          int lo8 = -1, KT * lo_k = nullptr, KT * lo_v = nullptr, const int * lo_table = nullptr, int lo_max_pages = 0, int lo_n_attn = 0, int lo8_lim = 127 | 127 << 8) {
    __shared__ double part[64];
    __shared__ float mxk[64], mxv[64];
    const int t = blockIdx.y, u = blockIdx.x, i = threadIdx.x;
    float * xh = x + ((size_t) t * n_units + u) * hd;
    const double a = xh[2 * i], b = xh[2 * i + 1];
    part[i] = a * a + b * b;
    __syncthreads();
    tree_sum(part, 64);
    const double r = 1.0 / sqrt(part[0] / hd + (double) eps);
    float ya = (float) (a * r * (double) gain[2 * i]), yb = (float) (b * r * (double) gain[2 * i + 1]);
    if (inv_freq) {
        double sn, cs;
        sincos((double) pos[t] * inv_freq[i], &sn, &cs);
        const double da = ya, db = yb;
        ya = (float) (da * cs - db * sn);
        yb = (float) (da * sn + db * cs);
    }
    if (!kdst) {
        xh[2 * i] = ya, xh[2 * i + 1] = yb;
        return;
    }
    const int p = pos[t], page = table[(size_t) slots[t] * max_pages + p / page_len];
    const size_t at = ((((size_t) page * n_attn + layer) * page_len) + p % page_len) * kv_width + (size_t) u * hd;
    const float * vh = v + ((size_t) t * n_units + u) * hd;
    if (idx && lo8 >= 0) {
        // HOUSHO_MUSE_KV_LO8: float16 rows and, in half lo8 of the plane layer_lo, the residuals x - float16(x) as
        // int8: scale = the smallest float16 >= max|residual| / 127 per head (1 if all zero), n = rint(residual / scale).
        const float ka = kv_lo(ya), kb = kv_lo(yb), va = kv_lo(vh[2 * i]), vb = kv_lo(vh[2 * i + 1]);
        mxk[i] = fmaxf(fabsf(ka), fabsf(kb)), mxv[i] = fmaxf(fabsf(va), fabsf(vb));
        __syncthreads();
        for (int w = 32; w > 0; w >>= 1) {
            if (i < w) mxk[i] = fmaxf(mxk[i], mxk[i + w]), mxv[i] = fmaxf(mxv[i], mxv[i + w]);
            __syncthreads();
        }
        // lo8_lim (HOUSHO_MUSE_KV_LO8_BITS, STUDY ONLY): the largest |n| of the K (low byte) and V residuals: 127 = 8 bits,
        // 7 = 4 bits, 0 = no residual (stored as 0, scale 1)
        const float limk = (float) (lo8_lim & 255), limv = (float) (lo8_lim >> 8 & 255);
        const __half hk = kv_scale(limk > 0.0f ? mxk[0] : 0.0f, limk), hv = kv_scale(limv > 0.0f ? mxv[0] : 0.0f, limv);
        const float sk = __half2float(hk), sv = __half2float(hv);
        kv_store(kdst + at + 2 * i, ya), kv_store(kdst + at + 2 * i + 1, yb);
        kv_store(vdst + at + 2 * i, vh[2 * i]), kv_store(vdst + at + 2 * i + 1, vh[2 * i + 1]);
        // lo_table: the residual plane is in another pool (the ring of the sliding layers), same row of its page
        const int lpage = lo_table ? lo_table[(size_t) slots[t] * lo_max_pages + p / page_len] : page;
        const size_t row = ((((size_t) lpage * (lo_table ? lo_n_attn : n_attn) + layer_lo) * page_len) + p % page_len) * kv_width;
        signed char * lo = (signed char *) ((lo_table ? (lo8 ? lo_v : lo_k) : (lo8 ? vdst : kdst)) + row);
        auto fix8 = [](float x, float s, float lim) { return (signed char) fminf(lim, fmaxf(-lim, rintf(x / s))); };
        signed char * lk = lo + (size_t) u * hd, * lv = lo + (size_t) (n_units + u) * hd;
        lk[2 * i] = fix8(ka, sk, limk), lk[2 * i + 1] = fix8(kb, sk, limk);
        lv[2 * i] = fix8(va, sv, limv), lv[2 * i + 1] = fix8(vb, sv, limv);
        if (i == 0) {
            __half * sc = (__half *) idx + ((((size_t) page * n_attn + layer) * page_len) + p % page_len) * idx_width;
            sc[u] = hk, sc[idx_width / 2 + u] = hv;
        }
        return;
    }
    if (idx) {
        // HOUSHO_MUSE_KV_I16: 16-bit fixed point per head. scale = the smallest float16 >= max|x| / 32767 (1 if the
        // head is all zero), n = rint(x / scale) in [-32767, 32767]; scales in the index plane, K heads then V heads.
        mxk[i] = fmaxf(fabsf(ya), fabsf(yb)), mxv[i] = fmaxf(fabsf(vh[2 * i]), fabsf(vh[2 * i + 1]));
        __syncthreads();
        for (int w = 32; w > 0; w >>= 1) {
            if (i < w) mxk[i] = fmaxf(mxk[i], mxk[i + w]), mxv[i] = fmaxf(mxv[i], mxv[i + w]);
            __syncthreads();
        }
        const __half hk = kv_scale(mxk[0]), hv = kv_scale(mxv[0]);
        const float sk = __half2float(hk), sv = __half2float(hv);
        short * ki = (short *) (kdst + at), * vi = (short *) (vdst + at);
        ki[2 * i] = kv_fix(ya, sk), ki[2 * i + 1] = kv_fix(yb, sk);
        vi[2 * i] = kv_fix(vh[2 * i], sv), vi[2 * i + 1] = kv_fix(vh[2 * i + 1], sv);
        if (i == 0) {
            __half * sc = (__half *) idx + ((((size_t) page * n_attn + layer) * page_len) + p % page_len) * idx_width;
            sc[u] = hk, sc[idx_width / 2 + u] = hv;
        }
        return;
    }
    kv_store(kdst + at + 2 * i, ya), kv_store(kdst + at + 2 * i + 1, yb);
    kv_store(vdst + at + 2 * i, vh[2 * i]), kv_store(vdst + at + 2 * i + 1, vh[2 * i + 1]);
    if (layer_lo >= 0) {
        // HOUSHO_MUSE_KV_LO: the low terms, in the plane layer_lo of the same page and row
        const size_t al = ((((size_t) page * n_attn + layer_lo) * page_len) + p % page_len) * kv_width + (size_t) u * hd;
        // lo_terms (HOUSHO_MUSE_KV_LO_TERMS, study only): bit 0 = K, bit 1 = V; the other low term is stored as 0
        const bool lk = lo_terms & 1, lv = lo_terms & 2;
        kv_store(kdst + al + 2 * i, lk ? kv_lo(ya) : 0.0f), kv_store(kdst + al + 2 * i + 1, lk ? kv_lo(yb) : 0.0f);
        kv_store(vdst + al + 2 * i, lv ? kv_lo(vh[2 * i]) : 0.0f), kv_store(vdst + al + 2 * i + 1, lv ? kv_lo(vh[2 * i + 1]) : 0.0f);
    }
}

template <typename KT> struct AttnArgs {
    const KT * K, * V;          // pool
    const int * table, * slots, * pos;
    int max_pages, n_attn, page_len, kv_width, layer;
    int n_head, hd, per_kv;
    int window;                 // > 0: attend iff 0 <= pos - s < window; 0: every s <= pos
    float scale;                // 1 / sqrt(hd)
};

// Attention of one query head of one token over the positions lo .. pos of its sequence, streamed: the block keeps
// hd floats of the query, one weight per thread and one sum per thread, whatever the number of positions. No score
// is stored beyond the hd weights of the chunk in work.
//   pass 1   thread j computes the scores of positions lo + j, lo + j + hd, ... and their maximum; the block's
//            maximum m is the maximum of those (exact, order-free)
//   pass 2   positions in chunks of hd, in order: thread j computes w_j = exp(score(c0 + j) - m) (the same score, the
//            same arithmetic); then thread i adds w_j * V[c0 + j][i] for j = 0, 1, ... in position order to its sum of
//            output element i, and every thread adds the w_j in the same order to the total weight
//   out[i] = sum_i / total * sigmoid(gate[i])
// score(s) = fl32(fl32(sum_i q[i] * K[s][i], i ascending, fused multiply-add) * scale)
template <typename KT> __global__ void k_attn(AttnArgs<KT> A, const float * q, const float * gate, float * out) {
    __shared__ float qs[128], w[128], red[128];
    const int t = blockIdx.y, h = blockIdx.x, kvh = h / A.per_kv, i = threadIdx.x, hd = A.hd;
    const int p = A.pos[t], lo = A.window > 0 ? max(0, p - A.window + 1) : 0;
    const int * tab = A.table + (size_t) A.slots[t] * A.max_pages;
    const size_t qat = ((size_t) t * A.n_head + h) * hd;
    qs[i] = q[qat + i];
    __syncthreads();
    auto row = [&](const KT * base, int s) {
        return base + ((((size_t) tab[s / A.page_len] * A.n_attn + A.layer) * A.page_len) + s % A.page_len) * A.kv_width + (size_t) kvh * hd;
    };
    auto score = [&](int s) {
        const KT * kr = row(A.K, s);
        float a = 0.0f;
        for (int j = 0; j < hd; ++j) a = __fmaf_rn(qs[j], kv_load(kr + j), a);
        return __fmul_rn(a, A.scale);
    };
    float m = -INFINITY;
    for (int s = lo + i; s <= p; s += hd) m = fmaxf(m, score(s));
    red[i] = m;
    __syncthreads();
    for (int wd = hd >> 1; wd > 0; wd >>= 1) {
        if (i < wd) red[i] = fmaxf(red[i], red[i + wd]);
        __syncthreads();
    }
    m = red[0];
    float acc = 0.0f, total = 0.0f;
    for (int c0 = lo; c0 <= p; c0 += hd) {
        const int s = c0 + i, cn = min(hd, p - c0 + 1);
        w[i] = s <= p ? expf(__fsub_rn(score(s), m)) : 0.0f;
        __syncthreads();
        for (int j = 0; j < cn; ++j) {
            acc = __fmaf_rn(w[j], kv_load(row(A.V, c0 + j) + i), acc);
            total = __fadd_rn(total, w[j]);
        }
        __syncthreads();
    }
    const double g = 1.0 / (1.0 + exp(-(double) gate[qat + i]));
    out[qat + i] = (float) ((double) __fdiv_rn(acc, total) * g);
}

// fg = silu(fg) * fu, per element in float64
__global__ void k_silu_mul(float * fg, const float * fu, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double g = fg[i];
    fg[i] = (float) (g / (1.0 + exp(-g)) * (double) fu[i]);
}

// x = cap * tanh(x * scale / cap), per element in float64
__global__ void k_softcap(float * x, size_t n, double scale, double cap) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] = (float) (cap * tanh((double) x[i] * scale / cap));
}

// One thread per token: counts the page-table entries in the token's read range that are not a page of the pool.
// out[0] += bad entries; out[1] = max over tokens of the pages in the read range (what the attention kernels of this
// pool load for one row of one layer); out[2] = max over tokens of the entries of the token's sequence that are pages
// of the pool at all (an attention kernel can dereference nothing else: any other entry is not an address in the pool).
__global__ void k_table_check(const int * table, int max_pages, int page_len, int n_pages, const int * slots, const int * pos, int T, int window, unsigned long long * out) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    const int p = pos[t], lo = window > 0 ? max(0, p - window + 1) : 0;
    const int * tab = table + (size_t) slots[t] * max_pages;
    unsigned long long n = 0, held = 0;
    for (int lp = lo / page_len; lp <= p / page_len; ++lp) n += tab[lp] < 0 || tab[lp] >= n_pages;
    for (int lp = 0; lp < max_pages; ++lp) held += tab[lp] >= 0 && tab[lp] < n_pages;
    if (n) atomicAdd(out, n);
    atomicMax(out + 1, (unsigned long long) (p / page_len - lo / page_len + 1));
    atomicMax(out + 2, held);
}

void rms(const float * x, int T, int n, float eps, const float * gain, float * out, int add) {
    k_rms<<<T, kNormThreads, 0, hs()>>>(x, n, eps, gain, out, add);
}
// x += norm(b) * gain1, then h = norm(x) * gain2: one launch when the norms are fused, else the two launches.
bool norm_fused() {
    static const bool on = [] {
        const char * e = getenv("HOUSHO_MUSE_NORM");
        if (!e || !*e || std::string(e) == "separate") return false;
        if (std::string(e) == "fused") return true;
        throw std::runtime_error("HOUSHO_MUSE_NORM: separate or fused expected");
    }();
    return on;
}
void rms2(const float * b, int T, int n, float eps1, const float * gain1, float * x, float eps2, const float * gain2, float * h) {
    if (norm_fused()) {
        k_rms2<<<T, kNormThreads, 0, hs()>>>(b, n, eps1, gain1, x, eps2, gain2, h);
    } else {
        rms(b, T, n, eps1, gain1, x, 1);
        rms(x, T, n, eps2, gain2, h, 0);
    }
}

// ---- step profile: events on the compute stream
struct Prof {
    bool on = false, init = false;
    std::vector<cudaEvent_t> ev;
    std::vector<int> comp;
    size_t n = 0;
    double ms[kMuseProfN] = {};
    long steps = 0;
};
Prof g_prof;
float g_tc_stats[5] = {};
bool tc_stats_on() {
    static const bool on = getenv("HOUSHO_MUSE_TC_STATS") && atoi(getenv("HOUSHO_MUSE_TC_STATS"));
    return on;
}

// y += a * x, per element (the low part of a split product)
__global__ void k_axpy(float * y, const float * x, float a, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __fmaf_rn(a, x[i], y[i]);
}

// The one place that chooses the kernel of a product: y[t] = W x[t]; in = the prepared form of x (tc family).
// lo != null: also the low part of the split representation (precision study).
// HOUSHO_MUSE_TC_SPLIT_FORM=joined (default: two): the low parts of a split product are T more "tokens" of the same
// launch (rows T .. 2T of the prepared input), so the matrix is read and its codes are converted once for both terms.
// The kernels' result per (row, token) does not depend on the tiling or on the other tokens of the launch, so the
// bits are those of the two launches.
// HOUSHO_MUSE_TC_SPLIT_FORM=lo8: the low part is an int8 term inside the launch of the float16 term (q4k_tc.h:
// one integer instruction where the float16 low part takes two): its own arithmetic, NOT the bits of two / joined.
// The head product (stored layout) keeps the two-launch form.
int split_form() {      // 0 two launches, 1 joined, 2 int8 low term
    static const int j = [] {
        const char * e = getenv("HOUSHO_MUSE_TC_SPLIT_FORM");
        const std::string v = e ? e : "two";
        if (v != "two" && v != "joined" && v != "lo8") throw std::runtime_error("HOUSHO_MUSE_TC_SPLIT_FORM: two, joined or lo8");
        return v == "joined" ? 1 : v == "lo8" ? 2 : 0;
    }();
    return j;
}
bool split_joined() { return split_form() == 1; }
// y[i] = lo[i] * a + hi[i] (as k_axpy on the two launches)
__global__ void k_join(float * y, const float * hi, const float * lo, float a, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __fmaf_rn(a, lo[i], hi[i]);
}
void prep(const MuseWs & s, const float * x, int T, TcIn & in, int cols, int stat, TcIn * lo = nullptr, int joined = 0) {
    if (s.gemm != kMuseGemmTc) return;
    if (tc_stats_on()) g_tc_stats[stat] = std::max(g_tc_stats[stat], q4k_tc_max_abs(x, (size_t) T * cols));
    q4k_tc_prep(x, T, in);
    if (lo && joined == 2) q4k_tc_prep_lo8(x, T, in);
    else if (lo && joined) {
        TcIn v = in;        // rows T .. 2T of the same buffers
        v.xh = (__half *) in.xh + (size_t) T * cols, v.s0 = in.s0 + (size_t) T * (cols / 256), v.max_tokens = in.max_tokens - T;
        q4k_tc_prep_lo(x, in, T, v);
    } else if (lo) q4k_tc_prep_lo(x, in, T, *lo);
}
void matmul(const MuseWs & s, const Q4KMat & m, const float * x, const TcIn & in, int T, float * y, const TcIn * lo = nullptr, float * y2 = nullptr, int joined = 0) {
    if (s.gemm == kMuseGemmTc) {
        if (lo && joined == 2) {
            q4k_tc_matmul_lo8(m, in, T, y);
            return;
        }
        if (lo && joined) {
            q4k_tc_matmul(m, in, 2 * T, y2);
            const size_t n = (size_t) T * m.rows;
            k_join<<<(unsigned) ((n + 255) / 256), 256, 0, hs()>>>(y, y2, y2 + n, 1.0f / kTcSplitScale, n);
            return;
        }
        q4k_tc_matmul(m, in, T, y);
        if (lo) {
            q4k_tc_matmul(m, *lo, T, y2);
            const size_t n = (size_t) T * m.rows;
            k_axpy<<<(unsigned) ((n + 255) / 256), 256, 0, hs()>>>(y, y2, 1.0f / kTcSplitScale, n);
        }
    } else q4k_matmul_f32(m, x, T, y);
}

struct SplitSpec {
    bool any = false;
    std::vector<char> on[kSplitN];
};
const SplitSpec & split_spec() {
    static const SplitSpec sp = [] {
        SplitSpec r;
        const int NL = 256;
        for (auto & v : r.on) v.assign(NL, 0);
        const char * e = getenv("HOUSHO_MUSE_TC_SPLIT");
        if (!e || !*e || std::string(e) == "0") return r;
        static const char * names[kSplitN] = {"q", "k", "v", "gate", "o", "fgate", "fup", "fdown", "head"};
        std::stringstream ss(e);
        std::string item;
        while (std::getline(ss, item, ',')) {
            const bool neg = !item.empty() && item[0] == '-';
            if (neg) item = item.substr(1);
            const size_t at = item.find('@');
            const std::string name = item.substr(0, at), ls = at == std::string::npos ? "" : item.substr(at + 1);
            std::vector<char> layers(NL, ls.empty() ? 1 : 0);
            std::stringstream ls_s(ls);
            std::string part;
            while (std::getline(ls_s, part, '+')) {
                const size_t dash = part.find('-');
                const int a = atoi(part.c_str()), b = dash == std::string::npos ? a : atoi(part.c_str() + dash + 1);
                for (int i = std::max(0, a); i <= b && i < NL; ++i) layers[(size_t) i] = 1;
            }
            bool known = false;
            for (int c = 0; c < kSplitN; ++c) {
                const bool in = name == names[c] || name == "all" || (name == "h1" && c <= kSplitGate) || (name == "h2" && (c == kSplitFGate || c == kSplitFUp));
                if (!in) continue;
                known = true;
                for (int i = 0; i < NL; ++i)
                    if (layers[(size_t) i]) r.on[c][(size_t) i] = neg ? 0 : 1;
            }
            if (!known) throw std::runtime_error("HOUSHO_MUSE_TC_SPLIT: unknown class " + name);
        }
        for (auto & v : r.on)
            for (char c : v) r.any = r.any || c;
        if (r.any) fprintf(stderr, "muse-glimmer: HOUSHO_MUSE_TC_SPLIT=%s: split activations for the chosen Tensor-Core products (precision study, default off)\n", e);
        return r;
    }();
    return sp;
}

} // namespace

bool muse_tc_split(int cls, int layer) { return muse_gemm_family() == kMuseGemmTc && layer >= 0 && layer < 256 && split_spec().on[cls][(size_t) layer]; }
bool muse_tc_split_any() { return muse_gemm_family() == kMuseGemmTc && split_spec().any; }

int muse_gemm_family() {
    static const int f = [] {
        const char * e = getenv("HOUSHO_MUSE_GEMM");
        if (!e || !*e || std::string(e) == "tc") return kMuseGemmTc;      // the default since muse-int (validated with fast attention)
        if (std::string(e) == "scalar") return kMuseGemmScalar;
        throw std::runtime_error("HOUSHO_MUSE_GEMM: scalar or tc expected");
    }();
    return f;
}
const char * muse_gemm_name(int family) { return family == kMuseGemmTc ? "tc (Tensor Cores, float16 activations)" : "scalar (float32 products)"; }

void muse_prof_enable(bool on) {
    // HOUSHO_MUSE_PROFILE=0 (explicit): no tool turns the stream events on (timing without them, the graph probe)
    static const bool never = getenv("HOUSHO_MUSE_PROFILE") && *getenv("HOUSHO_MUSE_PROFILE") && atoi(getenv("HOUSHO_MUSE_PROFILE")) == 0;
    g_prof.init = true;
    g_prof.on = on && !never;
}
bool muse_prof_on() {
    if (!g_prof.init) {
        g_prof.init = true;
        if (getenv("HOUSHO_MUSE_PROFILE") && atoi(getenv("HOUSHO_MUSE_PROFILE"))) g_prof.on = true;
    }
    return g_prof.on;
}
void muse_prof_mark(int component) {
    if (!muse_prof_on()) return;
    if (g_prof.n == g_prof.ev.size()) {
        cudaEvent_t e;
        ck(cudaEventCreateWithFlags(&e, cudaEventDefault), "event");
        g_prof.ev.push_back(e), g_prof.comp.push_back(0);
    }
    ck(cudaEventRecord(g_prof.ev[g_prof.n], hs()), "event record");
    g_prof.comp[g_prof.n++] = component;
}
void muse_prof_step_end() {
    if (!g_prof.n) return;
    for (size_t i = 1; i < g_prof.n; ++i) {
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, g_prof.ev[i - 1], g_prof.ev[i]), "event time");
        if (g_prof.comp[i] >= 0) g_prof.ms[g_prof.comp[i]] += ms;
    }
    g_prof.n = 0;
    ++g_prof.steps;
}
void muse_prof_reset() {
    for (double & v : g_prof.ms) v = 0;
    g_prof.steps = 0, g_prof.n = 0;
}
const double * muse_prof_ms() { return g_prof.ms; }
long muse_prof_steps() { return g_prof.steps; }
const char * muse_prof_name(int c) {
    static const char * names[kMuseProfN] = {"embedding (decode rows, norm)", "norms (4 per layer)", "tc input preparation", "attn q product", "attn k, v products", "attn gate product",
                                             "Q norm, global layers", "attention, global layers", "attn o product", "ffn gate product", "ffn up product", "SiLU x up",
                                             "ffn down product", "head (rows, norm, product, cap)", "argmax",
                                             "attention, local layers", "Q norm + RoPE, local layers", "K norm, K/V write, global layers", "K norm + RoPE, K/V write, local"};
    return c >= 0 && c < kMuseProfN ? names[c] : "?";
}
const float * muse_tc_stats() { return g_tc_stats; }

MuseLayerW muse_layer_upload(const Gguf & g, const MuseConfig & c, int layer) {
    MuseLayerW w;
    const std::string p = "blk." + std::to_string(layer) + ".";
    auto mat = [&](const char * name) {
        Q4KMat m = q4k_upload(g.get(p + name));
        if (muse_gemm_family() == kMuseGemmTc && q4k_tc_nonuniform(m)) throw std::runtime_error(p + name + ": blocks with more than one scale or minimum; HOUSHO_MUSE_GEMM=tc does not apply");
        // The tc family holds the layer matrices in the tile layout of its kernels instead of the stored blocks (same
        // codes and scales, reordered at load; same results). HOUSHO_MUSE_TC_LAYOUT=stored keeps the stored blocks
        // only, =both keeps both.
        static const std::string layout = getenv("HOUSHO_MUSE_TC_LAYOUT") && *getenv("HOUSHO_MUSE_TC_LAYOUT") ? getenv("HOUSHO_MUSE_TC_LAYOUT") : "tile";
        if (layout != "tile" && layout != "both" && layout != "stored") throw std::runtime_error("HOUSHO_MUSE_TC_LAYOUT: tile, both or stored expected");
        if (muse_gemm_family() == kMuseGemmTc && layout != "stored") q4k_tc_to_tiles(m, layout == "both");
        w.bytes += m.bytes;
        return m;
    };
    w.q = mat("attn_q.weight"), w.k = mat("attn_k.weight"), w.v = mat("attn_v.weight"), w.gate = mat("attn_gate.weight"), w.o = mat("attn_output.weight");
    w.ffn_gate = mat("ffn_gate.weight"), w.ffn_up = mat("ffn_up.weight"), w.ffn_down = mat("ffn_down.weight");
    w.attn_norm = upload_f32(g.get(p + "attn_norm.weight"), c.n_embd, w.bytes);
    w.post_attn_norm = upload_f32(g.get(p + "post_attention_norm.weight"), c.n_embd, w.bytes);
    w.ffn_norm = upload_f32(g.get(p + "ffn_norm.weight"), c.n_embd, w.bytes);
    w.post_ffw_norm = upload_f32(g.get(p + "post_ffw_norm.weight"), c.n_embd, w.bytes);
    w.q_norm = upload_f32(g.get(p + "attn_q_norm.weight"), c.key_length, w.bytes);
    w.k_norm = upload_f32(g.get(p + "attn_k_norm.weight"), c.key_length, w.bytes);
    w.sliding = c.sliding[(size_t) layer] != 0;
    w.index = layer;
    return w;
}

MuseHeadW muse_head_upload(const Gguf & g, const MuseConfig & c) {
    MuseHeadW w;
    w.out = q4k_upload(g.get("output.weight"));
    if (muse_gemm_family() == kMuseGemmTc && q4k_tc_nonuniform(w.out)) throw std::runtime_error("output.weight: blocks with more than one scale or minimum; HOUSHO_MUSE_GEMM=tc does not apply");
    w.bytes = w.out.bytes;
    w.out_norm = upload_f32(g.get("output_norm.weight"), c.n_embd, w.bytes);
    return w;
}

MuseWs muse_workspace(const MuseConfig & c, int max_tokens) {
    // The attention kernels are written for heads of 128 values rotated over all of them, as the model has.
    if (c.key_length != 128 || c.value_length != 128 || c.n_rot != 128 || c.n_head % c.n_head_kv || c.n_embd % 256 || c.n_ff % 256)
        throw std::runtime_error("muse-glimmer: head geometry not supported by the GPU kernels (key_length 128 expected)");
    if (c.rope_freq_base != c.rope_freq_base_swa) throw std::runtime_error("muse-glimmer: different rotation bases per layer kind are not supported");
    MuseWs s;
    const size_t T = (size_t) max_tokens;
    s.max_tokens = max_tokens;
    s.h = dalloc<float>(T * c.n_embd, s.bytes);
    s.q = dalloc<float>(T * c.q_dim(), s.bytes);
    s.k = dalloc<float>(T * c.kv_dim(), s.bytes);
    s.v = dalloc<float>(T * c.kv_dim(), s.bytes);
    s.gate = dalloc<float>(T * c.q_dim(), s.bytes);
    s.att = dalloc<float>(T * c.q_dim(), s.bytes);
    s.br = dalloc<float>(T * c.n_embd, s.bytes);
    s.fg = dalloc<float>(T * c.n_ff, s.bytes);
    s.fu = dalloc<float>(T * c.n_ff, s.bytes);
    const int half = c.key_length / 2;
    s.inv_freq = dalloc<double>((size_t) half, s.bytes);
    std::vector<double> f((size_t) half);
    for (int i = 0; i < half; ++i) f[(size_t) i] = std::pow((double) c.rope_freq_base_swa, -2.0 * i / c.key_length);   // as MuseRef
    ck(cudaMemcpy(s.inv_freq, f.data(), f.size() * 8, cudaMemcpyHostToDevice), "upload");
    s.gemm = muse_gemm_family();
    if (s.gemm == kMuseGemmTc) {
        if (c.n_embd % 16 || c.q_dim() % 16 || c.kv_dim() % 16 || c.n_ff % 16 || c.n_vocab % 16 || c.q_dim() % 256)
            throw std::runtime_error("muse-glimmer: matrix shapes not supported by the Tensor-Core kernels");
        const int mt = muse_tc_split_any() && split_joined() ? 2 * max_tokens : max_tokens;
        s.tc_d = q4k_tc_in_alloc(mt, c.n_embd), s.tc_q = q4k_tc_in_alloc(mt, c.q_dim()), s.tc_ff = q4k_tc_in_alloc(mt, c.n_ff);
        s.bytes += s.tc_d.bytes + s.tc_q.bytes + s.tc_ff.bytes;
        if (muse_tc_split_any()) {
            s.tc_d_lo = q4k_tc_in_alloc(max_tokens, c.n_embd), s.tc_q_lo = q4k_tc_in_alloc(max_tokens, c.q_dim()), s.tc_ff_lo = q4k_tc_in_alloc(max_tokens, c.n_ff);
            s.bytes += s.tc_d_lo.bytes + s.tc_q_lo.bytes + s.tc_ff_lo.bytes;
            s.y2 = dalloc<float>((split_joined() ? 2 : 1) * T * c.n_ff, s.bytes);
            if (split_form() == 2) {
                const size_t before = s.tc_d.bytes + s.tc_q.bytes + s.tc_ff.bytes;
                q4k_tc_in_alloc_lo8(s.tc_d), q4k_tc_in_alloc_lo8(s.tc_q), q4k_tc_in_alloc_lo8(s.tc_ff);
                s.bytes += s.tc_d.bytes + s.tc_q.bytes + s.tc_ff.bytes - before;
            }
        }
    }
    return s;
}

void muse_attn_ref(const MuseAttnArgs & a, const float * q, const float * gate, float * out, int T) {
    AttnArgs<__half> A;
    A.K = (const __half *) a.K, A.V = (const __half *) a.V, A.table = a.table, A.slots = a.slots, A.pos = a.pos;
    A.max_pages = a.max_pages, A.n_attn = a.n_attn, A.page_len = a.page_len, A.kv_width = a.kv_width, A.layer = a.layer;
    A.n_head = a.n_head, A.hd = a.hd, A.per_kv = a.per_kv, A.window = a.window, A.scale = a.scale;
    k_attn<__half><<<dim3(a.n_head, T), a.hd, 0, hs()>>>(A, q, gate, out);
}

void muse_embed_norm(const MuseConfig & c, const float * d_emb, int T, float * d_x) {
    rms(d_emb, T, c.n_embd, c.eps, nullptr, d_x, 0);
    ck(cudaGetLastError(), "muse embed");
}

namespace {

// The attention part between the projections and the output matrix, for a pool of float16 rows (KT = __half, the
// engine) or of float32 rows (KT = float, diagnosis: reference attention kernel only).
template <typename KT>
void attention(const MuseLayerW & w, const MuseConfig & c, MuseWs & s, const KvPoolDev & kv, const int * d_slots, const int * d_pos, int T, int plane, bool fast, int plane_lo = -1,
               int kv_fmt = 0, const KvPoolDev * kv_lo = nullptr) {
    const bool kv_i16 = kv_fmt == 1;
    const int lo8 = kv_fmt >= 2 ? kv_fmt - 2 : -1;      // HOUSHO_MUSE_KV_LO8: the half of the plane plane_lo
    const int hd = c.key_length, H = c.n_head, Hkv = c.n_head_kv, kvd = c.kv_dim();
    const double * inv_freq = w.sliding ? s.inv_freq : nullptr;
    // HOUSHO_MUSE_KV_LO8_BITS=Kg,Vg,Kl,Vl (STUDY ONLY): bits of the int8 K / V residuals in global and sliding layers
    // (0 or 2..8; 8,8,8,8 = the format). Fewer bits are stored in the same bytes: the arithmetic of a narrower format.
    static const std::array<int, 2> lo8_lim = [] {
        std::array<int, 2> r = {127 | 127 << 8, 127 | 127 << 8};
        const char * e = getenv("HOUSHO_MUSE_KV_LO8_BITS");
        if (!e || !*e) return r;
        int b[4];
        if (sscanf(e, "%d,%d,%d,%d", &b[0], &b[1], &b[2], &b[3]) != 4) throw std::runtime_error("HOUSHO_MUSE_KV_LO8_BITS: Kglobal,Vglobal,Klocal,Vlocal");
        for (int x : b)
            if (x != 0 && (x < 2 || x > 8)) throw std::runtime_error("HOUSHO_MUSE_KV_LO8_BITS: every count is 0 or 2..8");
        auto lim = [](int x) { return x ? (1 << (x - 1)) - 1 : 0; };
        r[0] = lim(b[0]) | lim(b[1]) << 8, r[1] = lim(b[2]) | lim(b[3]) << 8;
        fprintf(stderr, "muse-glimmer: HOUSHO_MUSE_KV_LO8_BITS=%s (STUDY ONLY: K/V residuals of %d / %d bits in global and %d / %d bits in sliding layers)\n", e, b[0], b[1], b[2], b[3]);
        return r;
    }();
    static const int lo_terms = [] {
        const char * e = getenv("HOUSHO_MUSE_KV_LO_TERMS");
        const std::string t = e ? e : "kv";
        if (t != "k" && t != "v" && t != "kv") throw std::runtime_error("HOUSHO_MUSE_KV_LO_TERMS: k, v or kv");
        if (t != "kv") fprintf(stderr, "muse-glimmer: HOUSHO_MUSE_KV_LO_TERMS=%s (STUDY ONLY: the other low term is stored as zero)\n", t.c_str());
        return t == "k" ? 1 : t == "v" ? 2 : 3;
    }();
    k_qk_prep<KT><<<dim3(H, T), hd / 2, 0, hs()>>>(s.q, H, hd, c.eps, w.q_norm, inv_freq, d_pos, d_slots, nullptr, nullptr, nullptr, kv.table, kv.max_pages_per_seq, kv.n_attn, kv.page_len,
                                                   kvd, plane);
    muse_prof_mark(w.sliding ? kProfQPrepLocal : kProfQkPrep);
    k_qk_prep<KT><<<dim3(Hkv, T), hd / 2, 0, hs()>>>(s.k, Hkv, hd, c.eps, w.k_norm, inv_freq, d_pos, d_slots, (KT *) kv.k, (KT *) kv.v, s.v, kv.table, kv.max_pages_per_seq,
                                                     kv.n_attn, kv.page_len, kvd, plane, plane_lo, lo_terms, kv_fmt ? (KT *) kv.idx : nullptr, kv.idx_width, lo8,
                                                     kv_lo ? (KT *) kv_lo->k : nullptr, kv_lo ? (KT *) kv_lo->v : nullptr, kv_lo ? kv_lo->table : nullptr, kv_lo ? kv_lo->max_pages_per_seq : 0,
                                                     kv_lo ? kv_lo->n_attn : 0, lo8_lim[w.sliding ? 1 : 0]);
    muse_prof_mark(w.sliding ? kProfKPrepLocal : kProfKPrep);
    const int window = w.sliding ? c.sliding_window : 0;
    const float scale = (float) (1.0 / std::sqrt((double) hd));
    if (plane_lo >= 0 || kv_i16) {
        // HOUSHO_MUSE_KV_LO / HOUSHO_MUSE_KV_I16: the Tensor-Core kernel with two float16 terms of every K / V value
        MuseAttnArgs F;
        if (kv_fmt) F.idx = kv.idx, F.idx_width = kv.idx_width, F.lo8 = lo8;
        // HOUSHO_MUSE_KV_LO8_RECENT=N (STUDY ONLY): in the global layers the int8 residuals of the N most recent positions only
        static const int lo8_recent = [] {
            const char * e = getenv("HOUSHO_MUSE_KV_LO8_RECENT");
            const int n = e && *e ? atoi(e) : 0;
            if (n > 0) fprintf(stderr, "muse-glimmer: HOUSHO_MUSE_KV_LO8_RECENT=%d (STUDY ONLY: global layers use the K/V residuals of the %d most recent positions)\n", n, n);
            return n;
        }();
        if (lo8 >= 0 && !w.sliding) F.lo8_recent = lo8_recent;
        if (kv_lo) {
            if (lo8 < 0 || w.sliding || lo8_recent <= 0 || kv_lo->page_len != kv.page_len || kv_lo->kv_width != kv.kv_width)
                throw std::logic_error("muse layer: residuals in the ring pool need a global layer, the int8 form and HOUSHO_MUSE_KV_LO8_RECENT");
            F.lo_K = kv_lo->k, F.lo_V = kv_lo->v, F.lo_table = kv_lo->table, F.lo_max_pages = kv_lo->max_pages_per_seq, F.lo_n_attn = kv_lo->n_attn;
        }
        F.K = kv.k, F.V = kv.v, F.table = kv.table, F.slots = d_slots, F.pos = d_pos;
        F.max_pages = kv.max_pages_per_seq, F.n_attn = kv.n_attn, F.page_len = kv.page_len, F.kv_width = kvd, F.layer = plane, F.layer_lo = plane_lo;
        F.n_head = H, F.hd = hd, F.per_kv = H / Hkv, F.window = window, F.scale = scale;
        static const bool serial = [] { const char * e = getenv("HOUSHO_MUSE_KV_LO_FORM"); return e && std::string(e) == "serial"; }();
        muse_attn_tc(F, s.q, s.gate, s.att, T, serial ? -1 : muse_attn_step_max_pos());
    } else if (fast) {
        MuseAttnArgs F;
        F.K = kv.k, F.V = kv.v, F.table = kv.table, F.slots = d_slots, F.pos = d_pos;
        F.max_pages = kv.max_pages_per_seq, F.n_attn = kv.n_attn, F.page_len = kv.page_len, F.kv_width = kvd, F.layer = plane;
        F.n_head = H, F.hd = hd, F.per_kv = H / Hkv, F.window = window, F.scale = scale;
        if (sizeof(KT) == 4) {
            // DIAGNOSIS (HOUSHO_MUSE_KV_F32=1 with HOUSHO_MUSE_ATTN=tc): the tensor-core kernel on float32 rows, both
            // float16 terms of every K / V value in the products (docs/muse-shared-prefix-attention.md, section 8)
            static const int dg = [] { const char * e = getenv("HOUSHO_MUSE_ATTN_TC_DIAG"); const int v = (e && *e ? atoi(e) : 0) | 1; muse_attn_tc_diag(v); return v; }();
            (void) dg;
            muse_attn_tc(F, s.q, s.gate, s.att, T, -1);
        } else muse_attn_fast(F, s.q, s.gate, s.att, T);
    } else {
        AttnArgs<KT> A;
        A.K = (const KT *) kv.k, A.V = (const KT *) kv.v, A.table = kv.table, A.slots = d_slots, A.pos = d_pos;
        A.max_pages = kv.max_pages_per_seq, A.n_attn = kv.n_attn, A.page_len = kv.page_len, A.kv_width = kvd, A.layer = plane;
        A.n_head = H, A.hd = hd, A.per_kv = H / Hkv, A.window = window, A.scale = scale;
        k_attn<KT><<<dim3(H, T), hd, 0, hs()>>>(A, s.q, s.gate, s.att);
    }
    muse_prof_mark(w.sliding ? kProfAttnLocal : kProfAttn);
}

// Diagnosis: rows [T][n] of a device buffer appended to <dir>/L<layer>.<name>.f32 (synchronous). Returns the rows.
const std::vector<float> & diag_rows(MuseDiag & dg, int layer, const char * name, const float * dev, int T, int n, bool write) {
    dg.host.resize((size_t) T * n);
    ck(cudaMemcpy(dg.host.data(), dev, dg.host.size() * 4, cudaMemcpyDeviceToHost), "diag readback");
    if (write) {
        const std::string path = dg.dir + "/L" + std::to_string(layer) + "." + name + ".f32";
        FILE * f = fopen(path.c_str(), "ab");
        if (!f || fwrite(dg.host.data(), 4, dg.host.size(), f) != dg.host.size()) throw std::runtime_error("diag: cannot write " + path);
        fclose(f);
    }
    return dg.host;
}

bool diag_on(const std::vector<char> & mask, int layer) { return (size_t) layer < mask.size() && mask[(size_t) layer]; }

void diag_append(const MuseDiag & dg, int layer, const std::string & name, const float * rows, size_t n) {
    const std::string path = dg.dir + "/L" + std::to_string(layer) + "." + name + ".f32";
    FILE * f = fopen(path.c_str(), "ab");
    if (!f || fwrite(rows, 4, n, f) != n) throw std::runtime_error("diag: cannot write " + path);
    fclose(f);
}

// Precision study: the rows of the step that are probe positions (indices into the step).
std::vector<int> lin_sel(const MuseDiag & dg, int T) {
    std::vector<int> r;
    for (int p : dg.lin_rows)
        if (p >= dg.row0 && p < dg.row0 + T) r.push_back(p - dg.row0);
    return r;
}
// The input rows x[sel] of a product ([T][cols] on the device) to <in_name> (null: not written) and into dg.lin_in.
void lin_input(MuseDiag & dg, int layer, const char * in_name, const float * x, int cols, const std::vector<int> & sel) {
    if (sel.empty()) return;
    if (!dg.lin_in) {
        ck(cudaMalloc(&dg.lin_in, dg.lin_rows.size() * (size_t) 32768 * 4), "cudaMalloc");
        ck(cudaMalloc(&dg.lin_out, dg.lin_rows.size() * (size_t) 32768 * 4), "cudaMalloc");
    }
    if (cols > 32768) throw std::logic_error("diag: probe row too long");
    ck(cudaStreamSynchronize(hs()), "synchronize");
    dg.host.resize(sel.size() * (size_t) cols);
    for (size_t i = 0; i < sel.size(); ++i) ck(cudaMemcpy(dg.host.data() + i * cols, x + (size_t) sel[i] * cols, (size_t) cols * 4, cudaMemcpyDeviceToHost), "diag readback");
    ck(cudaMemcpy(dg.lin_in, dg.host.data(), dg.host.size() * 4, cudaMemcpyHostToDevice), "diag upload");
    if (in_name) diag_append(dg, layer, std::string("in_") + in_name, dg.host.data(), dg.host.size());
}
// The engine's output rows y[sel] and the scalar family's product of the rows left in dg.lin_in by lin_input.
void lin_output(MuseDiag & dg, int layer, const char * name, const Q4KMat & m, const float * y, const std::vector<int> & sel) {
    if (sel.empty()) return;
    if (!m.blocks) throw std::runtime_error("diag: the linear probe needs HOUSHO_MUSE_TC_LAYOUT=both");
    ck(cudaStreamSynchronize(hs()), "synchronize");
    dg.host.resize(sel.size() * (size_t) m.rows);
    for (size_t i = 0; i < sel.size(); ++i) ck(cudaMemcpy(dg.host.data() + i * m.rows, y + (size_t) sel[i] * m.rows, (size_t) m.rows * 4, cudaMemcpyDeviceToHost), "diag readback");
    diag_append(dg, layer, std::string(name) + ".tc", dg.host.data(), dg.host.size());
    q4k_matmul_f32(m, dg.lin_in, (int) sel.size(), dg.lin_out);
    ck(cudaStreamSynchronize(hs()), "synchronize");
    ck(cudaMemcpy(dg.host.data(), dg.lin_out, dg.host.size() * 4, cudaMemcpyDeviceToHost), "diag readback");
    diag_append(dg, layer, std::string(name) + ".sc", dg.host.data(), dg.host.size());
}

void diag_count(const std::vector<float> & x, MuseDiagCount & n) {
    for (float v : x) {
        const float a = std::fabs(v);
        n.elements += 1;
        n.overflow += a > 65504.0f;                     // beyond the largest float16 (also NaN-free: a NaN counts nowhere)
        n.subnormal += a < 6.103515625e-05f && a >= 2.98023223876953125e-08f;   // [2^-25, 2^-14): float16 subnormal
        n.to_zero += a < 2.98023223876953125e-08f && a > 0.0f;                  // rounds to 0
        n.not_finite += !std::isfinite(v);
        if (a > n.max_abs) n.max_abs = a;
    }
}

} // namespace

void muse_layer_forward(const MuseLayerW & w, const MuseConfig & c, MuseWs & s, const KvPoolDev & kv, const int * d_slots, const int * d_pos, float * d_x, int T, const MuseLayerW * next,
                        MuseDiag * diag, int plane, int plane_lo, int kv_fmt, const KvPoolDev * kv_lo) {
    const bool kv_i16 = kv_fmt == 1;
    const int d = c.n_embd, hd = c.key_length, H = c.n_head, Hkv = c.n_head_kv;
    if (plane < 0) plane = w.index;
    const int jn = split_form();
    if (T > s.max_tokens) throw std::logic_error("muse layer: more tokens than the workspace holds");
    const bool kv_f32 = kv.kv_width == 2 * c.kv_dim();     // diagnosis: a row of float32 values in twice the bytes
    if (kv_i16 && (kv.idx_width != 2 * c.n_head_kv || plane_lo >= 0 || kv_f32 || c.key_length != 128)) throw std::logic_error("muse layer: int16 K/V rows need the scales' index plane");
    if (kv_fmt >= 2 && (kv_fmt > 3 || kv.idx_width != 2 * c.n_head_kv || plane_lo < 0 || kv_f32 || c.key_length != 128)) throw std::logic_error("muse layer: int8 K/V residuals need their plane and the scales' index plane");
    if ((kv.kv_width != c.kv_dim() && !kv_f32) || plane >= kv.n_attn || plane_lo >= (kv_lo ? kv_lo->n_attn : kv.n_attn) || (plane_lo >= 0 && kv_f32))
        throw std::logic_error("muse layer: page pool of another shape");
    const bool dmp = diag && diag->dump && (diag->layers.empty() || diag_on(diag->layers, w.index));
    std::vector<int> lsel;
    if (diag && diag_on(diag->lin_layers, w.index)) {
        if (s.gemm != kMuseGemmTc) throw std::runtime_error("diag: the linear probe needs HOUSHO_MUSE_GEMM=tc");
        lsel = lin_sel(*diag, T);
    }
    if (diag && w.index > 0 && diag_on(diag->inject, w.index)) {
        // reverse injection (precision study): this layer runs on the rows of another pass
        const std::string path = diag->inject_dir + "/L" + std::to_string(w.index - 1) + ".xf.f32";
        FILE * f = fopen(path.c_str(), "rb");
        diag->host.resize((size_t) T * d);
        if (!f || fseek(f, (long) diag->row0 * d * 4, SEEK_SET) || fread(diag->host.data(), 4, diag->host.size(), f) != diag->host.size()) throw std::runtime_error("diag: cannot read " + path);
        fclose(f);
        ck(cudaStreamSynchronize(hs()), "synchronize");
        ck(cudaMemcpy(d_x, diag->host.data(), diag->host.size() * 4, cudaMemcpyHostToDevice), "diag inject");
        s.h_ready = false;
    }
    // ---- attention
    if (!s.h_ready) rms(d_x, T, d, c.eps, w.attn_norm, s.h, 0);     // else: done with the previous layer's last norm
    s.h_ready = false;
    muse_prof_mark(kProfNorm);
    const int li = w.index;
    auto sp = [&](int cls, TcIn & lo) -> TcIn * { return muse_tc_split(cls, li) ? &lo : nullptr; };
    const bool sp_h1 = muse_tc_split(kSplitQ, li) || muse_tc_split(kSplitK, li) || muse_tc_split(kSplitV, li) || muse_tc_split(kSplitGate, li);
    prep(s, s.h, T, s.tc_d, d, 0, sp_h1 ? &s.tc_d_lo : nullptr, jn);
    muse_prof_mark(kProfPrep);
    matmul(s, w.q, s.h, s.tc_d, T, s.q, sp(kSplitQ, s.tc_d_lo), s.y2, jn);
    muse_prof_mark(kProfQ);
    matmul(s, w.k, s.h, s.tc_d, T, s.k, sp(kSplitK, s.tc_d_lo), s.y2, jn);
    matmul(s, w.v, s.h, s.tc_d, T, s.v, sp(kSplitV, s.tc_d_lo), s.y2, jn);
    muse_prof_mark(kProfKV);
    matmul(s, w.gate, s.h, s.tc_d, T, s.gate, sp(kSplitGate, s.tc_d_lo), s.y2, jn);
    muse_prof_mark(kProfGate);
    if (!lsel.empty()) {
        lin_input(*diag, w.index, "h1", s.h, d, lsel);
        lin_output(*diag, w.index, "q", w.q, s.q, lsel), lin_output(*diag, w.index, "k", w.k, s.k, lsel);
        lin_output(*diag, w.index, "v", w.v, s.v, lsel), lin_output(*diag, w.index, "gate", w.gate, s.gate, lsel);
    }
    if (diag) {
        // The float32 K rows exactly as the store kernel forms them before its cast (the same kernel in its query
        // mode on a copy of the projections, in s.br, which is free here), and the float32 V rows: counted for
        // what a float16 cast does to them, and dumped.
        const int kvd = c.kv_dim();
        ck(cudaMemcpyAsync(s.br, s.k, (size_t) T * kvd * 4, cudaMemcpyDeviceToDevice, hs()), "diag copy");
        k_qk_prep<float><<<dim3(Hkv, T), hd / 2, 0, hs()>>>(s.br, Hkv, hd, c.eps, w.k_norm, w.sliding ? s.inv_freq : nullptr, d_pos, d_slots, nullptr, nullptr, nullptr, kv.table,
                                                            kv.max_pages_per_seq, kv.n_attn, kv.page_len, kvd, plane);
        if (diag->k.size() <= (size_t) w.index) diag->k.resize((size_t) w.index + 1), diag->v.resize((size_t) w.index + 1);
        diag_count(diag_rows(*diag, w.index, "k", s.br, T, kvd, dmp), diag->k[(size_t) w.index]);
        diag_count(diag_rows(*diag, w.index, "v", s.v, T, kvd, dmp), diag->v[(size_t) w.index]);
    }
    if (kv_f32) {
        // the reference kernel (the fast kernels read float16 rows); diagnosis of the tensor-core kernel: its float32-row form
        attention<float>(w, c, s, kv, d_slots, d_pos, T, plane, muse_attn_mode() == kMuseAttnTc);
    } else {
        attention<__half>(w, c, s, kv, d_slots, d_pos, T, plane, muse_attn_mode() != kMuseAttnRef, plane_lo, kv_fmt, kv_lo);
    }
    prep(s, s.att, T, s.tc_q, c.q_dim(), 1, sp(kSplitO, s.tc_q_lo), jn);
    muse_prof_mark(kProfPrep);
    matmul(s, w.o, s.att, s.tc_q, T, s.br, sp(kSplitO, s.tc_q_lo), s.y2, jn);
    muse_prof_mark(kProfO);
    if (!lsel.empty()) lin_input(*diag, w.index, "att", s.att, c.q_dim(), lsel), lin_output(*diag, w.index, "o", w.o, s.br, lsel);
    // ---- feed-forward
    rms2(s.br, T, d, kMusePostNormEps, w.post_attn_norm, d_x, c.eps, w.ffn_norm, s.h);
    if (dmp) {
        diag_rows(*diag, w.index, "att", s.att, T, c.q_dim(), true);
        diag_rows(*diag, w.index, "xa", d_x, T, d, true);
    }
    muse_prof_mark(kProfNorm);
    prep(s, s.h, T, s.tc_d, d, 2, muse_tc_split(kSplitFGate, li) || muse_tc_split(kSplitFUp, li) ? &s.tc_d_lo : nullptr, jn);
    muse_prof_mark(kProfPrep);
    matmul(s, w.ffn_gate, s.h, s.tc_d, T, s.fg, sp(kSplitFGate, s.tc_d_lo), s.y2, jn);
    muse_prof_mark(kProfFfnGate);
    matmul(s, w.ffn_up, s.h, s.tc_d, T, s.fu, sp(kSplitFUp, s.tc_d_lo), s.y2, jn);
    muse_prof_mark(kProfFfnUp);
    if (!lsel.empty()) {
        lin_input(*diag, w.index, "h2", s.h, d, lsel);
        lin_output(*diag, w.index, "ffn_gate", w.ffn_gate, s.fg, lsel), lin_output(*diag, w.index, "ffn_up", w.ffn_up, s.fu, lsel);
    }
    const size_t n = (size_t) T * c.n_ff;
    k_silu_mul<<<(unsigned) ((n + 255) / 256), 256, 0, hs()>>>(s.fg, s.fu, n);
    muse_prof_mark(kProfSilu);
    prep(s, s.fg, T, s.tc_ff, c.n_ff, 3, sp(kSplitFDown, s.tc_ff_lo), jn);
    muse_prof_mark(kProfPrep);
    matmul(s, w.ffn_down, s.fg, s.tc_ff, T, s.br, sp(kSplitFDown, s.tc_ff_lo), s.y2, jn);
    muse_prof_mark(kProfFfnDown);
    if (!lsel.empty()) lin_input(*diag, w.index, "ff", s.fg, c.n_ff, lsel), lin_output(*diag, w.index, "ffn_down", w.ffn_down, s.br, lsel);
    if (next && norm_fused() && !diag) {
        // the next layer's first norm with this layer's last (s.br is free again only after the next layer's products)
        k_rms2<<<T, kNormThreads, 0, hs()>>>(s.br, d, kMusePostNormEps, w.post_ffw_norm, d_x, c.eps, next->attn_norm, s.h);
        s.h_ready = true;
    } else {
        rms(s.br, T, d, kMusePostNormEps, w.post_ffw_norm, d_x, 1);
    }
    muse_prof_mark(kProfNorm);
    if (dmp) diag_rows(*diag, w.index, "xf", d_x, T, d, true);
    ck(cudaGetLastError(), "muse layer");
}

long muse_kv_table_check(const KvPoolDev & kv, int n_pages, const int * d_slots, const int * d_pos, int T, int window, long * read_pages_max, long * held_pages_max) {
    unsigned long long * d_out = nullptr, out[3] = {0, 0, 0};
    ck(cudaMalloc(&d_out, sizeof(out)), "cudaMalloc");
    ck(cudaMemcpyAsync(d_out, out, sizeof(out), cudaMemcpyHostToDevice, hs()), "upload");
    k_table_check<<<(T + 127) / 128, 128, 0, hs()>>>(kv.table, kv.max_pages_per_seq, kv.page_len, n_pages, d_slots, d_pos, T, window, d_out);
    ck(cudaStreamSynchronize(hs()), "synchronize");
    ck(cudaMemcpy(out, d_out, sizeof(out), cudaMemcpyDeviceToHost), "table check");
    cudaFree(d_out);
    if (read_pages_max) *read_pages_max = (long) out[1];
    if (held_pages_max) *held_pages_max = (long) out[2];
    return (long) out[0];
}

void muse_head_forward(const MuseHeadW & w, const MuseConfig & c, MuseWs & s, const float * d_x, int T, float * d_y, float * d_logits) {
    rms(d_x, T, c.n_embd, c.eps, w.out_norm, d_y, 0);
    const bool sph = muse_tc_split(kSplitHead, 0);
    static float * y2h = nullptr;       // precision study only: the low product of the head, [max_tokens][n_vocab]
    if (sph && !y2h) ck(cudaMalloc(&y2h, (size_t) s.max_tokens * c.n_vocab * 4), "cudaMalloc");
    prep(s, d_y, T, s.tc_d, c.n_embd, 4, sph ? &s.tc_d_lo : nullptr);
    matmul(s, w.out, d_y, s.tc_d, T, d_logits, sph ? &s.tc_d_lo : nullptr, y2h);
    const size_t n = (size_t) T * c.n_vocab;
    k_softcap<<<(unsigned) ((n + 255) / 256), 256, 0, hs()>>>(d_logits, n, (double) c.logit_scale, (double) c.final_logit_softcapping);
    ck(cudaGetLastError(), "muse head");
}

} // namespace housho::native::cuda
