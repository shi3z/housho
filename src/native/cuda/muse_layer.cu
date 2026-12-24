// Muse Glimmer on the GPU: kernels and launches of one block and of the output head (see cuda/muse_layer.h).
#include "housho/native/cuda/muse_layer.h"
#include "housho/native/cuda/stream.h"
#include "housho/native/muse_ref.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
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

// Norm and rotation of the heads of Q or K. One block per (token, head), one thread per pair (2i, 2i + 1) of the
// head's hd = 2 * blockDim.x values:
//   y = x / sqrt(mean(x^2) + eps) * gain          rounded to float32
//   rotary (inv_freq != null): the pair turns by pos * inv_freq[i], angle, sine and cosine in float64
// Query heads (kdst == null): written back to x as float32.
// K heads (kdst != null): written as float16 to the K row of (slot, pos, layer) in the page pool; the same threads
// copy the V values of the head (v) to the V row as float16. (KT = float: the diagnostic float32 pool.)
template <typename KT>
__global__ void k_qk_prep(float * x, int n_units, int hd, float eps, const float * gain, const double * inv_freq, const int * pos, const int * slots, KT * kdst,
                          KT * vdst, const float * v, const int * table, int max_pages, int n_attn, int page_len, int kv_width, int layer) {
    __shared__ double part[64];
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
    kv_store(kdst + at + 2 * i, ya), kv_store(kdst + at + 2 * i + 1, yb);
    const float * vh = v + ((size_t) t * n_units + u) * hd;
    kv_store(vdst + at + 2 * i, vh[2 * i]), kv_store(vdst + at + 2 * i + 1, vh[2 * i + 1]);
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

void rms(const float * x, int T, int n, float eps, const float * gain, float * out, int add) {
    k_rms<<<T, kNormThreads, 0, hs()>>>(x, n, eps, gain, out, add);
}

} // namespace

MuseLayerW muse_layer_upload(const Gguf & g, const MuseConfig & c, int layer) {
    MuseLayerW w;
    const std::string p = "blk." + std::to_string(layer) + ".";
    auto mat = [&](const char * name) {
        Q4KMat m = q4k_upload(g.get(p + name));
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
    return s;
}

void muse_embed_norm(const MuseConfig & c, const float * d_emb, int T, float * d_x) {
    rms(d_emb, T, c.n_embd, c.eps, nullptr, d_x, 0);
    ck(cudaGetLastError(), "muse embed");
}

namespace {

// The attention part between the projections and the output matrix, for a pool of float16 rows (KT = __half, the
// engine) or of float32 rows (KT = float, diagnosis).
template <typename KT>
void attention(const MuseLayerW & w, const MuseConfig & c, MuseWs & s, const KvPoolDev & kv, const int * d_slots, const int * d_pos, int T) {
    const int hd = c.key_length, H = c.n_head, Hkv = c.n_head_kv, kvd = c.kv_dim();
    const double * inv_freq = w.sliding ? s.inv_freq : nullptr;
    k_qk_prep<KT><<<dim3(H, T), hd / 2, 0, hs()>>>(s.q, H, hd, c.eps, w.q_norm, inv_freq, d_pos, d_slots, nullptr, nullptr, nullptr, kv.table, kv.max_pages_per_seq, kv.n_attn, kv.page_len,
                                                   kvd, w.index);
    k_qk_prep<KT><<<dim3(Hkv, T), hd / 2, 0, hs()>>>(s.k, Hkv, hd, c.eps, w.k_norm, inv_freq, d_pos, d_slots, (KT *) kv.k, (KT *) kv.v, s.v, kv.table, kv.max_pages_per_seq,
                                                     kv.n_attn, kv.page_len, kvd, w.index);
    AttnArgs<KT> A;
    A.K = (const KT *) kv.k, A.V = (const KT *) kv.v, A.table = kv.table, A.slots = d_slots, A.pos = d_pos;
    A.max_pages = kv.max_pages_per_seq, A.n_attn = kv.n_attn, A.page_len = kv.page_len, A.kv_width = kvd, A.layer = w.index;
    A.n_head = H, A.hd = hd, A.per_kv = H / Hkv;
    A.window = w.sliding ? c.sliding_window : 0;
    A.scale = (float) (1.0 / std::sqrt((double) hd));
    k_attn<KT><<<dim3(H, T), hd, 0, hs()>>>(A, s.q, s.gate, s.att);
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

void muse_layer_forward(const MuseLayerW & w, const MuseConfig & c, MuseWs & s, const KvPoolDev & kv, const int * d_slots, const int * d_pos, float * d_x, int T, MuseDiag * diag) {
    const int d = c.n_embd, hd = c.key_length, H = c.n_head, Hkv = c.n_head_kv;
    if (T > s.max_tokens) throw std::logic_error("muse layer: more tokens than the workspace holds");
    const bool kv_f32 = kv.kv_width == 2 * c.kv_dim();     // diagnosis: a row of float32 values in twice the bytes
    if ((kv.kv_width != c.kv_dim() && !kv_f32) || w.index >= kv.n_attn) throw std::logic_error("muse layer: page pool of another shape");
    // ---- attention
    rms(d_x, T, d, c.eps, w.attn_norm, s.h, 0);
    q4k_matmul_f32(w.q, s.h, T, s.q);
    q4k_matmul_f32(w.k, s.h, T, s.k);
    q4k_matmul_f32(w.v, s.h, T, s.v);
    q4k_matmul_f32(w.gate, s.h, T, s.gate);
    if (diag) {
        // The float32 K rows exactly as the store kernel forms them before its cast (the same kernel in its query
        // mode on a copy of the projections, in s.br, which is free here), and the float32 V rows: counted for
        // what a float16 cast does to them, and dumped.
        const int kvd = c.kv_dim();
        ck(cudaMemcpyAsync(s.br, s.k, (size_t) T * kvd * 4, cudaMemcpyDeviceToDevice, hs()), "diag copy");
        k_qk_prep<float><<<dim3(Hkv, T), hd / 2, 0, hs()>>>(s.br, Hkv, hd, c.eps, w.k_norm, w.sliding ? s.inv_freq : nullptr, d_pos, d_slots, nullptr, nullptr, nullptr, kv.table,
                                                            kv.max_pages_per_seq, kv.n_attn, kv.page_len, kvd, w.index);
        if (diag->k.size() <= (size_t) w.index) diag->k.resize((size_t) w.index + 1), diag->v.resize((size_t) w.index + 1);
        diag_count(diag_rows(*diag, w.index, "k", s.br, T, kvd, diag->dump), diag->k[(size_t) w.index]);
        diag_count(diag_rows(*diag, w.index, "v", s.v, T, kvd, diag->dump), diag->v[(size_t) w.index]);
    }
    if (kv_f32) attention<float>(w, c, s, kv, d_slots, d_pos, T);
    else attention<__half>(w, c, s, kv, d_slots, d_pos, T);
    q4k_matmul_f32(w.o, s.att, T, s.br);
    rms(s.br, T, d, kMusePostNormEps, w.post_attn_norm, d_x, 1);
    if (diag && diag->dump) {
        diag_rows(*diag, w.index, "att", s.att, T, c.q_dim(), true);
        diag_rows(*diag, w.index, "xa", d_x, T, d, true);
    }
    // ---- feed-forward
    rms(d_x, T, d, c.eps, w.ffn_norm, s.h, 0);
    q4k_matmul_f32(w.ffn_gate, s.h, T, s.fg);
    q4k_matmul_f32(w.ffn_up, s.h, T, s.fu);
    const size_t n = (size_t) T * c.n_ff;
    k_silu_mul<<<(unsigned) ((n + 255) / 256), 256, 0, hs()>>>(s.fg, s.fu, n);
    q4k_matmul_f32(w.ffn_down, s.fg, T, s.br);
    rms(s.br, T, d, kMusePostNormEps, w.post_ffw_norm, d_x, 1);
    if (diag && diag->dump) diag_rows(*diag, w.index, "xf", d_x, T, d, true);
    ck(cudaGetLastError(), "muse layer");
}

void muse_head_forward(const MuseHeadW & w, const MuseConfig & c, const float * d_x, int T, float * d_y, float * d_logits) {
    rms(d_x, T, c.n_embd, c.eps, w.out_norm, d_y, 0);
    q4k_matmul_f32(w.out, d_y, T, d_logits);
    const size_t n = (size_t) T * c.n_vocab;
    k_softcap<<<(unsigned) ((n + 255) / 256), 256, 0, hs()>>>(d_logits, n, (double) c.logit_scale, (double) c.final_logit_softcapping);
    ck(cudaGetLastError(), "muse head");
}

} // namespace housho::native::cuda
