// Muse Glimmer on the GPU: kernels and launches of one block and of the output head (see cuda/muse_layer.h).
#include "housho/native/cuda/muse_layer.h"
#include "housho/native/cuda/muse_attn.h"
#include "housho/native/cuda/stream.h"
#include "housho/native/muse_ref.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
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
// copy the V values of the head (v) to the V row as float16.
__global__ void k_qk_prep(float * x, int n_units, int hd, float eps, const float * gain, const double * inv_freq, const int * pos, const int * slots, __half * kdst,
                          __half * vdst, const float * v, const int * table, int max_pages, int n_attn, int page_len, int kv_width, int layer) {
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
    kdst[at + 2 * i] = __float2half_rn(ya), kdst[at + 2 * i + 1] = __float2half_rn(yb);
    const float * vh = v + ((size_t) t * n_units + u) * hd;
    vdst[at + 2 * i] = __float2half_rn(vh[2 * i]), vdst[at + 2 * i + 1] = __float2half_rn(vh[2 * i + 1]);
}

struct AttnArgs {
    const __half * K, * V;      // pool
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
__global__ void k_attn(AttnArgs A, const float * q, const float * gate, float * out) {
    __shared__ float qs[128], w[128], red[128];
    const int t = blockIdx.y, h = blockIdx.x, kvh = h / A.per_kv, i = threadIdx.x, hd = A.hd;
    const int p = A.pos[t], lo = A.window > 0 ? max(0, p - A.window + 1) : 0;
    const int * tab = A.table + (size_t) A.slots[t] * A.max_pages;
    const size_t qat = ((size_t) t * A.n_head + h) * hd;
    qs[i] = q[qat + i];
    __syncthreads();
    auto row = [&](const __half * base, int s) {
        return base + ((((size_t) tab[s / A.page_len] * A.n_attn + A.layer) * A.page_len) + s % A.page_len) * A.kv_width + (size_t) kvh * hd;
    };
    auto score = [&](int s) {
        const __half * kr = row(A.K, s);
        float a = 0.0f;
        for (int j = 0; j < hd; ++j) a = __fmaf_rn(qs[j], __half2float(kr[j]), a);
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
            acc = __fmaf_rn(w[j], __half2float(row(A.V, c0 + j)[i]), acc);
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

// The one place that chooses the kernel of a product: y[t] = W x[t]; in = the prepared form of x (tc family).
void prep(const MuseWs & s, const float * x, int T, TcIn & in, int cols, int stat) {
    if (s.gemm != kMuseGemmTc) return;
    if (tc_stats_on()) g_tc_stats[stat] = std::max(g_tc_stats[stat], q4k_tc_max_abs(x, (size_t) T * cols));
    q4k_tc_prep(x, T, in);
}
void matmul(const MuseWs & s, const Q4KMat & m, const float * x, const TcIn & in, int T, float * y) {
    if (s.gemm == kMuseGemmTc) q4k_tc_matmul(m, in, T, y);
    else q4k_matmul_f32(m, x, T, y);
}

} // namespace

int muse_gemm_family() {
    static const int f = [] {
        const char * e = getenv("HOUSHO_MUSE_GEMM");
        if (!e || !*e || std::string(e) == "scalar") return kMuseGemmScalar;
        if (std::string(e) == "tc") return kMuseGemmTc;
        throw std::runtime_error("HOUSHO_MUSE_GEMM: scalar or tc expected");
    }();
    return f;
}
const char * muse_gemm_name(int family) { return family == kMuseGemmTc ? "tc (Tensor Cores, float16 activations)" : "scalar (float32 products)"; }

void muse_prof_enable(bool on) { g_prof.on = on; }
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
        s.tc_d = q4k_tc_in_alloc(max_tokens, c.n_embd), s.tc_q = q4k_tc_in_alloc(max_tokens, c.q_dim()), s.tc_ff = q4k_tc_in_alloc(max_tokens, c.n_ff);
        s.bytes += s.tc_d.bytes + s.tc_q.bytes + s.tc_ff.bytes;
    }
    return s;
}

void muse_attn_ref(const MuseAttnArgs & a, const float * q, const float * gate, float * out, int T) {
    AttnArgs A;
    A.K = (const __half *) a.K, A.V = (const __half *) a.V, A.table = a.table, A.slots = a.slots, A.pos = a.pos;
    A.max_pages = a.max_pages, A.n_attn = a.n_attn, A.page_len = a.page_len, A.kv_width = a.kv_width, A.layer = a.layer;
    A.n_head = a.n_head, A.hd = a.hd, A.per_kv = a.per_kv, A.window = a.window, A.scale = a.scale;
    k_attn<<<dim3(a.n_head, T), a.hd, 0, hs()>>>(A, q, gate, out);
}

void muse_embed_norm(const MuseConfig & c, const float * d_emb, int T, float * d_x) {
    rms(d_emb, T, c.n_embd, c.eps, nullptr, d_x, 0);
    ck(cudaGetLastError(), "muse embed");
}

void muse_layer_forward(const MuseLayerW & w, const MuseConfig & c, MuseWs & s, const KvPoolDev & kv, const int * d_slots, const int * d_pos, float * d_x, int T, const MuseLayerW * next) {
    const int d = c.n_embd, hd = c.key_length, H = c.n_head, Hkv = c.n_head_kv;
    if (T > s.max_tokens) throw std::logic_error("muse layer: more tokens than the workspace holds");
    if (kv.kv_width != c.kv_dim() || w.index >= kv.n_attn) throw std::logic_error("muse layer: page pool of another shape");
    // ---- attention
    if (!s.h_ready) rms(d_x, T, d, c.eps, w.attn_norm, s.h, 0);     // else: done with the previous layer's last norm
    s.h_ready = false;
    muse_prof_mark(kProfNorm);
    prep(s, s.h, T, s.tc_d, d, 0);
    muse_prof_mark(kProfPrep);
    matmul(s, w.q, s.h, s.tc_d, T, s.q);
    muse_prof_mark(kProfQ);
    matmul(s, w.k, s.h, s.tc_d, T, s.k);
    matmul(s, w.v, s.h, s.tc_d, T, s.v);
    muse_prof_mark(kProfKV);
    matmul(s, w.gate, s.h, s.tc_d, T, s.gate);
    muse_prof_mark(kProfGate);
    const double * inv_freq = w.sliding ? s.inv_freq : nullptr;
    k_qk_prep<<<dim3(H, T), hd / 2, 0, hs()>>>(s.q, H, hd, c.eps, w.q_norm, inv_freq, d_pos, d_slots, nullptr, nullptr, nullptr, kv.table, kv.max_pages_per_seq, kv.n_attn, kv.page_len,
                                               kv.kv_width, w.index);
    muse_prof_mark(w.sliding ? kProfQPrepLocal : kProfQkPrep);
    k_qk_prep<<<dim3(Hkv, T), hd / 2, 0, hs()>>>(s.k, Hkv, hd, c.eps, w.k_norm, inv_freq, d_pos, d_slots, (__half *) kv.k, (__half *) kv.v, s.v, kv.table, kv.max_pages_per_seq,
                                                 kv.n_attn, kv.page_len, kv.kv_width, w.index);
    muse_prof_mark(w.sliding ? kProfKPrepLocal : kProfKPrep);
    AttnArgs A;
    A.K = (const __half *) kv.k, A.V = (const __half *) kv.v, A.table = kv.table, A.slots = d_slots, A.pos = d_pos;
    A.max_pages = kv.max_pages_per_seq, A.n_attn = kv.n_attn, A.page_len = kv.page_len, A.kv_width = kv.kv_width, A.layer = w.index;
    A.n_head = H, A.hd = hd, A.per_kv = H / Hkv;
    A.window = w.sliding ? c.sliding_window : 0;
    A.scale = (float) (1.0 / std::sqrt((double) hd));
    if (muse_attn_mode() != kMuseAttnRef) {
        MuseAttnArgs F;
        F.K = kv.k, F.V = kv.v, F.table = kv.table, F.slots = d_slots, F.pos = d_pos;
        F.max_pages = A.max_pages, F.n_attn = A.n_attn, F.page_len = A.page_len, F.kv_width = A.kv_width, F.layer = A.layer;
        F.n_head = H, F.hd = hd, F.per_kv = A.per_kv, F.window = A.window, F.scale = A.scale;
        muse_attn_fast(F, s.q, s.gate, s.att, T);
    } else {
        k_attn<<<dim3(H, T), hd, 0, hs()>>>(A, s.q, s.gate, s.att);
    }
    muse_prof_mark(w.sliding ? kProfAttnLocal : kProfAttn);
    prep(s, s.att, T, s.tc_q, c.q_dim(), 1);
    muse_prof_mark(kProfPrep);
    matmul(s, w.o, s.att, s.tc_q, T, s.br);
    muse_prof_mark(kProfO);
    // ---- feed-forward
    rms2(s.br, T, d, kMusePostNormEps, w.post_attn_norm, d_x, c.eps, w.ffn_norm, s.h);
    muse_prof_mark(kProfNorm);
    prep(s, s.h, T, s.tc_d, d, 2);
    muse_prof_mark(kProfPrep);
    matmul(s, w.ffn_gate, s.h, s.tc_d, T, s.fg);
    muse_prof_mark(kProfFfnGate);
    matmul(s, w.ffn_up, s.h, s.tc_d, T, s.fu);
    muse_prof_mark(kProfFfnUp);
    const size_t n = (size_t) T * c.n_ff;
    k_silu_mul<<<(unsigned) ((n + 255) / 256), 256, 0, hs()>>>(s.fg, s.fu, n);
    muse_prof_mark(kProfSilu);
    prep(s, s.fg, T, s.tc_ff, c.n_ff, 3);
    muse_prof_mark(kProfPrep);
    matmul(s, w.ffn_down, s.fg, s.tc_ff, T, s.br);
    muse_prof_mark(kProfFfnDown);
    if (next && norm_fused()) {
        // the next layer's first norm with this layer's last (s.br is free again only after the next layer's products)
        k_rms2<<<T, kNormThreads, 0, hs()>>>(s.br, d, kMusePostNormEps, w.post_ffw_norm, d_x, c.eps, next->attn_norm, s.h);
        s.h_ready = true;
    } else {
        rms(s.br, T, d, kMusePostNormEps, w.post_ffw_norm, d_x, 1);
    }
    muse_prof_mark(kProfNorm);
    ck(cudaGetLastError(), "muse layer");
}

void muse_head_forward(const MuseHeadW & w, const MuseConfig & c, MuseWs & s, const float * d_x, int T, float * d_y, float * d_logits) {
    rms(d_x, T, c.n_embd, c.eps, w.out_norm, d_y, 0);
    prep(s, d_y, T, s.tc_d, c.n_embd, 4);
    matmul(s, w.out, d_y, s.tc_d, T, d_logits);
    const size_t n = (size_t) T * c.n_vocab;
    k_softcap<<<(unsigned) ((n + 255) / 256), 256, 0, hs()>>>(d_logits, n, (double) c.logit_scale, (double) c.final_logit_softcapping);
    ck(cudaGetLastError(), "muse head");
}

} // namespace housho::native::cuda
