#include "housho/native/cuda/glimmer_gpu.h"
#include "housho/native/cuda/glimmer_i4.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <string>

namespace housho::native::cuda {

namespace {

using C = GlimmerConfig;
using bf16 = __nv_bfloat16;

constexpr int H = C::hidden, FF = C::ffn, NH = C::n_head, NKV = C::n_kv, HD = C::head_dim, V = C::vocab;
constexpr int QD = NH * HD;          // 4096
constexpr int KD = NKV * HD;         // 256
constexpr int QKVG = QD + KD + KD + QD;   // fused projection output per token: q, k, v, gate

void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void ckb(cublasStatus_t s, const char * what) {
    if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string("cublas ") + what + " failed: " + std::to_string((int) s));
}

// ---- kernels -------------------------------------------------------------------------------------------------

__device__ float block_sum(float v, float * sh) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int w = threadIdx.x / 32, nw = blockDim.x / 32;
    __syncthreads();
    if (threadIdx.x % 32 == 0) sh[w] = v;
    __syncthreads();
    float s = 0.f;
    for (int i = 0; i < nw; ++i) s += sh[i];
    return s;
}

// x[t] = rms(embedding row) without weight
__global__ void k_embed(const bf16 * emb, const int * tok, float * x) {
    __shared__ float sh[32];
    const bf16 * e = emb + (size_t) tok[blockIdx.x] * H;
    float ss = 0.f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float f = __bfloat162float(e[i]);
        ss += f * f;
    }
    const float r = rsqrtf(block_sum(ss, sh) / H + C::rms_eps);
    for (int i = threadIdx.x; i < H; i += blockDim.x) x[(size_t) blockIdx.x * H + i] = __bfloat162float(e[i]) * r;
}

// One row of the residual stream per block, 416 threads x 4 float4 = 6656 values, loaded once into registers.
constexpr int NB = 416;
static_assert(NB * 16 == H, "row layout");

__device__ __forceinline__ void load_row(const float * row, float4 (&v)[4], float & ss) {
    ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = ((const float4 *) row)[threadIdx.x + i * NB];
        ss += v[i].x * v[i].x + v[i].y * v[i].y + v[i].z * v[i].z + v[i].w * v[i].w;
    }
}

__device__ __forceinline__ float4 load_w4(const bf16 * w, int idx4) {
    const uint2 u = ((const uint2 *) w)[idx4];
    const __nv_bfloat162 a = *(const __nv_bfloat162 *) &u.x, b = *(const __nv_bfloat162 *) &u.y;
    return make_float4(__low2float(a), __high2float(a), __low2float(b), __high2float(b));
}

__device__ __forceinline__ void store_bf16x4(bf16 * out, int idx4, float a, float b, float c, float d) {
    __nv_bfloat162 lo = __floats2bfloat162_rn(a, b), hi = __floats2bfloat162_rn(c, d);
    ((uint2 *) out)[idx4] = make_uint2(*(uint32_t *) &lo, *(uint32_t *) &hi);
}

// out = bf16( x * rsqrt(mean(x^2)+eps) * (1 + w) )
__global__ void __launch_bounds__(NB) k_cnorm(const float * x, const bf16 * w, float eps, bf16 * out) {
    __shared__ float sh[32];
    float4 v[4];
    float ss;
    load_row(x + (size_t) blockIdx.x * H, v, ss);
    const float r = rsqrtf(block_sum(ss, sh) / H + eps);
    for (int i = 0; i < 4; ++i) {
        const int i4 = threadIdx.x + i * NB;
        const float4 g = load_w4(w, i4);
        store_bf16x4(out + (size_t) blockIdx.x * H, i4, v[i].x * r * (1.f + g.x), v[i].y * r * (1.f + g.y), v[i].z * r * (1.f + g.z),
                     v[i].w * r * (1.f + g.w));
    }
}

// x += cnorm(tmp, w_post, post_eps); then, when w_next is given, out = bf16(cnorm(x, w_next, eps)): the end of one
// sub-layer and the start of the next in one pass over the row.
__global__ void __launch_bounds__(NB) k_post_add_norm(const float * tmp, const bf16 * w_post, float post_eps, float * x, const bf16 * w_next,
                                                      float eps, bf16 * out) {
    __shared__ float sh[32];
    float4 t[4], xv[4];
    float ss;
    load_row(tmp + (size_t) blockIdx.x * H, t, ss);
    const float r1 = rsqrtf(block_sum(ss, sh) / H + post_eps);
    float ss2 = 0.f;
    for (int i = 0; i < 4; ++i) {
        const int i4 = threadIdx.x + i * NB;
        const float4 g = load_w4(w_post, i4);
        float4 o = ((const float4 *) (x + (size_t) blockIdx.x * H))[i4];
        o.x += t[i].x * r1 * (1.f + g.x);
        o.y += t[i].y * r1 * (1.f + g.y);
        o.z += t[i].z * r1 * (1.f + g.z);
        o.w += t[i].w * r1 * (1.f + g.w);
        ((float4 *) (x + (size_t) blockIdx.x * H))[i4] = o;
        xv[i] = o;
        ss2 += o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
    }
    if (!w_next) return;
    const float r2 = rsqrtf(block_sum(ss2, sh) / H + eps);
    for (int i = 0; i < 4; ++i) {
        const int i4 = threadIdx.x + i * NB;
        const float4 g = load_w4(w_next, i4);
        store_bf16x4(out + (size_t) blockIdx.x * H, i4, xv[i].x * r2 * (1.f + g.x), xv[i].y * r2 * (1.f + g.y), xv[i].z * r2 * (1.f + g.z),
                     xv[i].w * r2 * (1.f + g.w));
    }
}

// q/k per-head RMS norm, q scale, RoPE (sliding layers), K and V into the cache. grid (n, 36), block 128.
// Heads 0..31: q, 32..33: k, 34..35: v.
__global__ void k_qkprep(const float * qkvg, const int * pos, const int * seq, bool rope, bool full, int slots,
                         float * q_out, bf16 * kc, bf16 * vc) {
    __shared__ float sh[32];
    __shared__ float rot[HD];
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const float * base = qkvg + (size_t) t * QKVG;
    const int p = pos[t], s = seq[t];
    const int slot = full ? p : p % slots;
    const size_t cache_at = ((size_t) s * slots + slot) * KD;
    if (h >= NH + NKV) {
        const int vh = h - NH - NKV;
        vc[cache_at + vh * HD + d] = __float2bfloat16(base[QD + KD + vh * HD + d]);
        return;
    }
    float x = h < NH ? base[h * HD + d] : base[QD + (h - NH) * HD + d];
    const float r = rsqrtf(block_sum(x * x, sh) / HD + C::rms_eps);
    x *= r;
    if (h < NH) x *= C::qk_scale;
    if (rope) {
        rot[d] = x;
        __syncthreads();
        const int i = d & (HD / 2 - 1);
        const float ang = (float) p * powf(C::rope_theta, -2.0f * i / HD);
        float sn, cs;
        sincosf(ang, &sn, &cs);
        const float o = rot[d ^ (HD / 2)];
        x = d < HD / 2 ? x * cs - o * sn : x * cs + o * sn;
    }
    if (h < NH) q_out[(size_t) t * QD + h * HD + d] = x;
    else kc[cache_at + (h - NH) * HD + d] = __float2bfloat16(x);
}

// Attention of one (item, head) per block: 4 warps split the keys, merged with online-softmax statistics.
// The output is multiplied by sigmoid(gate) and stored as bf16 for o_proj. grid (n, 32), block 128.
// Split over the keys (grid z = S blocks per (item, head), keys interleaved over the 4*S warps) so that one long sequence
// fills the GPU; k_attn_merge combines the partial softmax states in a fixed order (deterministic).
__global__ void k_attn(const float * q, const int * pos, const int * seq, const bf16 * kc, const bf16 * vc, bool full,
                       int slots, float * pacc, float * pml) {
    __shared__ float sm[4], sl[4];
    __shared__ float sacc[4][HD];
    const int t = blockIdx.x, head = blockIdx.y, w = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int kvh = head / (NH / NKV);
    const int p = pos[t], s = seq[t];
    const int j0 = full ? 0 : max(0, p - C::window + 1);
    float qv[4];
    for (int i = 0; i < 4; ++i) qv[i] = q[(size_t) t * QD + head * HD + lane * 4 + i];
    const float scale = rsqrtf((float) HD);
    float m = -INFINITY, l = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
    const int S = gridDim.z;
    for (int j = j0 + blockIdx.z * 4 + w; j <= p; j += 4 * S) {
        const int slot = full ? j : j % slots;
        const size_t at = ((size_t) s * slots + slot) * KD + kvh * HD + lane * 4;
        float kf[4], vf[4];
        for (int i = 0; i < 4; ++i) {
            kf[i] = __bfloat162float(kc[at + i]);
            vf[i] = __bfloat162float(vc[at + i]);
        }
        float dot = qv[0] * kf[0] + qv[1] * kf[1] + qv[2] * kf[2] + qv[3] * kf[3];
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        const float sc = dot * scale;
        const float mn = fmaxf(m, sc);
        const float a = __expf(m - mn), e = __expf(sc - mn);
        l = l * a + e;
        for (int i = 0; i < 4; ++i) acc[i] = acc[i] * a + e * vf[i];
        m = mn;
    }
    if (lane == 0) sm[w] = m, sl[w] = l;
    for (int i = 0; i < 4; ++i) sacc[w][lane * 4 + i] = acc[i];
    __syncthreads();
    const int d = threadIdx.x;
    float M = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    float L = 0.f, o = 0.f;
    if (M != -INFINITY)
        for (int i = 0; i < 4; ++i) {
            const float e = sm[i] == -INFINITY ? 0.f : __expf(sm[i] - M);
            L += sl[i] * e;
            o += sacc[i][d] * e;
        }
    const size_t at = ((size_t) t * NH + head) * S + blockIdx.z;
    pacc[at * HD + d] = o;
    if (d == 0) pml[at * 2] = M, pml[at * 2 + 1] = L;
}

// out = bf16( softmax-weighted merge of the S partial states * sigmoid(gate) ), grid (n, 32), block 128
__global__ void k_attn_merge(const float * qkvg, const float * pacc, const float * pml, int S, bf16 * out) {
    const int t = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    const size_t base = ((size_t) t * NH + head) * S;
    float M = -INFINITY;
    for (int i = 0; i < S; ++i) M = fmaxf(M, pml[(base + i) * 2]);
    float L = 0.f, o = 0.f;
    for (int i = 0; i < S; ++i) {
        const float mi = pml[(base + i) * 2];
        const float e = mi == -INFINITY ? 0.f : __expf(mi - M);
        L += pml[(base + i) * 2 + 1] * e;
        o += pacc[(base + i) * HD + d] * e;
    }
    const float g = qkvg[(size_t) t * QKVG + QD + 2 * KD + head * HD + d];
    out[(size_t) t * QD + head * HD + d] = __float2bfloat16(o / L / (1.0f + __expf(-g)));
}

// act = bf16( silu(gate) * up ); gu rows are [gate (FF) | up (FF)]
__global__ void k_swiglu(const float * gu, bf16 * act, int n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) n * FF) return;
    const size_t t = i / FF, c = i % FF;
    const float g = gu[t * 2 * FF + c], u = gu[t * 2 * FF + FF + c];
    act[i] = __float2bfloat16(g / (1.0f + __expf(-g)) * u);
}

// final norm of the wanted rows: bf16( x * rsqrt(mean+eps) * w )
__global__ void k_final_norm(const float * x, const int * rows, const bf16 * w, bf16 * out) {
    __shared__ float sh[32];
    const float * row = x + (size_t) rows[blockIdx.x] * H;
    float ss = 0.f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) ss += row[i] * row[i];
    const float r = rsqrtf(block_sum(ss, sh) / H + C::rms_eps);
    for (int i = threadIdx.x; i < H; i += blockDim.x)
        out[(size_t) blockIdx.x * H + i] = __float2bfloat16(row[i] * r * __bfloat162float(w[i]));
}

__global__ void k_softcap(float * z, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) z[i] = C::softcap * tanhf(z[i] * C::logit_mult / C::softcap);
}

__global__ void k_argmax(const float * z, int * out) {
    __shared__ float bv[256];
    __shared__ int bi[256];
    const float * row = z + (size_t) blockIdx.x * V;
    float v = -INFINITY;
    int idx = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x)
        if (row[i] > v) v = row[i], idx = i;
    bv[threadIdx.x] = v;
    bi[threadIdx.x] = idx;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            const float ov = bv[threadIdx.x + s];
            const int oi = bi[threadIdx.x + s];
            if (ov > bv[threadIdx.x] || (ov == bv[threadIdx.x] && oi < bi[threadIdx.x])) bv[threadIdx.x] = ov, bi[threadIdx.x] = oi;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = bi[0];
}

}  // namespace

// ---- engine ----------------------------------------------------------------------------------------------------

struct GlimmerGpu::Impl {
    Options opt;
    int slots_swa = 0;            // ring length of the sliding layers
    cublasHandle_t cublas = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    size_t bytes = 0;

    // A projection: bf16 weights, or the INT4 form (glimmer_i4.h)
    struct Linear {
        bf16 * w = nullptr;
        I4Matrix q;
        bool i4 = false;
        int out = 0, in = 0;
    };
    struct Layer {
        bf16 *w_in, *w_pa, *w_pf, *w_po;      // norms
        Linear wqkvg, wo, wgu, wdown;         // fused q|k|v|gate, o, fused gate|up, down
        bf16 *kc, *vc;                         // caches of all sequence slots
    };
    std::vector<Layer> layers;
    bf16 *emb = nullptr, *w_final = nullptr;
    Linear lm_head;
    std::vector<void *> owned;                 // every cudaMalloc made through alloc()
    std::vector<I4Matrix> i4_owned;
    void * cublas_ws = nullptr;                // fixed workspace: cuBLAS must not allocate while a graph is captured
    std::map<long, cudaGraphExec_t> graphs;    // whole-step graphs by (items, wanted rows), for steps of up to 64 items
    std::map<long, int> seen;
    bf16 * scratch = nullptr;                  // dequantised weights for steps of more than 64 tokens
    size_t scratch_elems = 0;

    // step buffers
    float *x = nullptr, *tmp = nullptr, *qkvg = nullptr, *q = nullptr, *gu = nullptr, *logits_d = nullptr;
    float *pacc = nullptr, *pml = nullptr;
    bf16 *hb = nullptr, *attb = nullptr, *actb = nullptr, *hfin = nullptr;
    int *d_tok = nullptr, *d_pos = nullptr, *d_seq = nullptr, *d_rows = nullptr, *d_arg = nullptr;

    std::vector<float> logits_h;
    std::vector<int> argmax_h;
    int n_wanted = 0;
    double ms = 0;
    std::vector<int> cap_layers;
    std::vector<float> cap_embed;
    std::map<int, std::vector<float>> cap;

    template <class T> T * alloc(size_t n) {
        void * p = nullptr;
        ck(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
        bytes += n * sizeof(T);
        owned.push_back(p);
        return (T *) p;
    }
    bf16 * upload(const uint16_t * host, size_t n) {
        bf16 * d = alloc<bf16>(n);
        ck(cudaMemcpy(d, host, n * 2, cudaMemcpyHostToDevice), "upload");
        return d;
    }
    const uint16_t * tensor(const SafeTensors & st, const std::string & name, size_t numel) {
        const StTensor & t = st.get(name);
        if (t.dtype != StDtype::BF16 || (size_t) t.numel() != numel) throw std::runtime_error("glimmer: unexpected tensor " + name);
        return (const uint16_t *) t.data;
    }
    bf16 * upload_cat(const SafeTensors & st, const std::vector<std::pair<std::string, size_t>> & parts) {
        size_t total = 0;
        for (auto & p : parts) total += p.second;
        bf16 * d = alloc<bf16>(total);
        size_t off = 0;
        for (auto & p : parts) {
            ck(cudaMemcpy(d + off, tensor(st, p.first, p.second), p.second * 2, cudaMemcpyHostToDevice), "upload");
            off += p.second;
        }
        return d;
    }

    // Load the listed tensors (stacked in rows) as one projection of shape [out][in].
    Linear make_linear(const SafeTensors & st, const std::vector<std::pair<std::string, size_t>> & parts, int out, int in, bool i4) {
        Linear l;
        l.out = out, l.in = in, l.i4 = i4;
        size_t total = 0;
        for (auto & p : parts) total += p.second;
        if (total != (size_t) out * in) throw std::runtime_error("glimmer: projection shape mismatch");
        if (!i4) {
            l.w = upload_cat(st, parts);
            return l;
        }
        bf16 * tmp = nullptr;
        ck(cudaMalloc(&tmp, total * 2), "cudaMalloc");
        size_t off = 0;
        for (auto & p : parts) {
            ck(cudaMemcpy(tmp + off, tensor(st, p.first, p.second), p.second * 2, cudaMemcpyHostToDevice), "upload");
            off += p.second;
        }
        i4_alloc(l.q, out, in, opt.group);
        i4_quantize(l.q, tmp, stream);
        ck(cudaStreamSynchronize(stream), "quantize");
        cudaFree(tmp);
        bytes += l.q.bytes();
        i4_owned.push_back(l.q);
        return l;
    }

    // Y[n][out] (float32) = X[n][in] (bf16) * W[out][in]^T
    void gemm(const Linear & l, const bf16 * X, int n, float * Y) {
        if (!l.i4) {
            const float alpha = 1.f, beta = 0.f;
            ckb(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, l.out, n, l.in, &alpha, l.w, CUDA_R_16BF, l.in, X, CUDA_R_16BF, l.in, &beta, Y,
                             CUDA_R_32F, l.out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                "GemmEx");
            return;
        }
        if (n <= I4_MAX_TOKENS) {
            i4_gemm(l.q, X, n, Y, stream);
        } else if ((size_t) l.out * l.in <= scratch_elems) {
            // many tokens: the step is compute bound, so expand the weights once and let cuBLAS do the product
            i4_dequant(l.q, scratch, stream);
            const float alpha = 1.f, beta = 0.f;
            ckb(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, l.out, n, l.in, &alpha, scratch, CUDA_R_16BF, l.in, X, CUDA_R_16BF, l.in, &beta, Y,
                             CUDA_R_32F, l.out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                "GemmEx");
        } else {
            for (int c = 0; c < n; c += I4_MAX_TOKENS)
                i4_gemm(l.q, X + (size_t) c * l.in, std::min(I4_MAX_TOKENS, n - c), Y + (size_t) c * l.out, stream);
        }
    }
};

GlimmerGpu::GlimmerGpu(const SafeTensors & st, const Options & opt) : p_(new Impl) {
    Impl & m = *p_;
    m.opt = opt;
    if (opt.max_tokens < 1 || opt.n_seq < 1 || opt.ctx_max < 1) throw std::runtime_error("glimmer: bad options");
    ck(cudaSetDevice(opt.device), "cudaSetDevice");
    ck(cudaStreamCreate(&m.stream), "stream");
    ck(cudaEventCreate(&m.ev0), "event");
    ck(cudaEventCreate(&m.ev1), "event");
    ckb(cublasCreate(&m.cublas), "create");
    ckb(cublasSetStream(m.cublas, m.stream), "setstream");
    m.cublas_ws = m.alloc<char>(64u << 20);
    ckb(cublasSetWorkspace(m.cublas, m.cublas_ws, 64u << 20), "workspace");
    m.slots_swa = C::window + opt.max_tokens;

    const std::string L = "model.language_model.";
    m.emb = m.upload(m.tensor(st, L + "embed_tokens.weight", (size_t) V * H), (size_t) V * H);
    m.lm_head = m.make_linear(st, {{"lm_head.weight", (size_t) V * H}}, V, H, opt.int4 && opt.lm_head_int4);
    m.w_final = m.upload(m.tensor(st, L + "norm.weight", H), H);

    m.layers.resize(C::n_layer);
    for (int l = 0; l < C::n_layer; ++l) {
        const std::string p = L + "layers." + std::to_string(l) + ".";
        Impl::Layer & y = m.layers[l];
        y.w_in = m.upload(m.tensor(st, p + "input_layernorm.weight", H), H);
        y.w_pa = m.upload(m.tensor(st, p + "post_attention_layernorm.weight", H), H);
        y.w_pf = m.upload(m.tensor(st, p + "pre_feedforward_layernorm.weight", H), H);
        y.w_po = m.upload(m.tensor(st, p + "post_feedforward_layernorm.weight", H), H);
        y.wqkvg = m.make_linear(st, {{p + "self_attn.q_proj.weight", (size_t) QD * H},
                                     {p + "self_attn.k_proj.weight", (size_t) KD * H},
                                     {p + "self_attn.v_proj.weight", (size_t) KD * H},
                                     {p + "self_attn.gate_proj.weight", (size_t) QD * H}}, QKVG, H, opt.int4);
        y.wo = m.make_linear(st, {{p + "self_attn.o_proj.weight", (size_t) H * QD}}, H, QD, opt.int4);
        y.wgu = m.make_linear(st, {{p + "mlp.gate_proj.weight", (size_t) FF * H}, {p + "mlp.up_proj.weight", (size_t) FF * H}}, 2 * FF, H, opt.int4);
        y.wdown = m.make_linear(st, {{p + "mlp.down_proj.weight", (size_t) H * FF}}, H, FF, opt.int4);
        const size_t slots = C::is_full(l) ? (size_t) opt.ctx_max : (size_t) m.slots_swa;
        y.kc = m.alloc<bf16>((size_t) opt.n_seq * slots * KD);
        y.vc = m.alloc<bf16>((size_t) opt.n_seq * slots * KD);
        ck(cudaMemset(y.kc, 0, (size_t) opt.n_seq * slots * KD * 2), "memset");
        ck(cudaMemset(y.vc, 0, (size_t) opt.n_seq * slots * KD * 2), "memset");
    }

    if (opt.int4) {
        m.scratch_elems = (size_t) 2 * FF * H;
        m.scratch = m.alloc<bf16>(m.scratch_elems);
    }
    const size_t T = opt.max_tokens;
    m.x = m.alloc<float>(T * H);
    m.tmp = m.alloc<float>(T * H);
    m.qkvg = m.alloc<float>(T * QKVG);
    m.q = m.alloc<float>(T * QD);
    m.gu = m.alloc<float>(T * 2 * FF);
    m.hb = m.alloc<bf16>(T * H);
    m.attb = m.alloc<bf16>(T * QD);
    m.pacc = m.alloc<float>(std::max<size_t>(4 * T, 128) * NH * HD);
    m.pml = m.alloc<float>(std::max<size_t>(4 * T, 128) * NH * 2);
    m.actb = m.alloc<bf16>(T * FF);
    m.hfin = m.alloc<bf16>(T * H);
    m.logits_d = m.alloc<float>(T * (size_t) V);
    m.d_tok = m.alloc<int>(T);
    m.d_pos = m.alloc<int>(T);
    m.d_seq = m.alloc<int>(T);
    m.d_rows = m.alloc<int>(T);
    m.d_arg = m.alloc<int>(T);
}

GlimmerGpu::~GlimmerGpu() {
    if (!p_) return;
    Impl & m = *p_;
    cudaDeviceSynchronize();
    for (auto & g : m.graphs) cudaGraphExecDestroy(g.second);
    for (void * q : m.owned) cudaFree(q);
    for (I4Matrix & q : m.i4_owned) i4_free(q);
    if (m.cublas) cublasDestroy(m.cublas);
    if (m.ev0) cudaEventDestroy(m.ev0);
    if (m.ev1) cudaEventDestroy(m.ev1);
    if (m.stream) cudaStreamDestroy(m.stream);
}

void GlimmerGpu::step(const std::vector<GlimmerItem> & items) {
    Impl & m = *p_;
    const int n = (int) items.size();
    if (n < 1 || n > m.opt.max_tokens) throw std::runtime_error("glimmer: step size out of range");
    std::vector<int> tok(n), pos(n), seq(n), rows;
    for (int i = 0; i < n; ++i) {
        const GlimmerItem & it = items[i];
        if (it.token < 0 || it.token >= V) throw std::runtime_error("glimmer: token id out of range");
        if (it.seq < 0 || it.seq >= m.opt.n_seq) throw std::runtime_error("glimmer: sequence slot out of range");
        if (it.pos < 0 || it.pos >= m.opt.ctx_max) throw std::runtime_error("glimmer: position beyond ctx_max");
        tok[i] = it.token, pos[i] = it.pos, seq[i] = it.seq;
        if (it.want_logits) rows.push_back(i);
    }
    ck(cudaMemcpyAsync(m.d_tok, tok.data(), n * 4, cudaMemcpyHostToDevice, m.stream), "copy");
    ck(cudaMemcpyAsync(m.d_pos, pos.data(), n * 4, cudaMemcpyHostToDevice, m.stream), "copy");
    ck(cudaMemcpyAsync(m.d_seq, seq.data(), n * 4, cudaMemcpyHostToDevice, m.stream), "copy");
    ck(cudaEventRecord(m.ev0, m.stream), "event");

    const int nw = (int) rows.size();
    m.n_wanted = nw;
    if (nw > 0) ck(cudaMemcpyAsync(m.d_rows, rows.data(), nw * 4, cudaMemcpyHostToDevice, m.stream), "copy");

    auto launch_all = [&]() {
    k_embed<<<n, 256, 0, m.stream>>>(m.emb, m.d_tok, m.x);
    m.cap.clear();
    if (!m.cap_layers.empty()) {
        m.cap_embed.resize((size_t) n * H);
        ck(cudaMemcpyAsync(m.cap_embed.data(), m.x, (size_t) n * H * 4, cudaMemcpyDeviceToHost, m.stream), "capture");
        ck(cudaStreamSynchronize(m.stream), "capture");
    }

    k_cnorm<<<n, NB, 0, m.stream>>>(m.x, m.layers[0].w_in, C::rms_eps, m.hb);
    for (int l = 0; l < C::n_layer; ++l) {
        const Impl::Layer & y = m.layers[l];
        const bool full = C::is_full(l);
        const int slots = full ? m.opt.ctx_max : m.slots_swa;

        m.gemm(y.wqkvg, m.hb, n, m.qkvg);
        k_qkprep<<<dim3(n, NH + 2 * NKV), HD, 0, m.stream>>>(m.qkvg, m.d_pos, m.d_seq, !full, full, slots, m.q, y.kc, y.vc);
        const int S = n >= 16 ? 4 : n >= 4 ? 8 : 16;
        k_attn<<<dim3(n, NH, S), 128, 0, m.stream>>>(m.q, m.d_pos, m.d_seq, y.kc, y.vc, full, slots, m.pacc, m.pml);
        k_attn_merge<<<dim3(n, NH), 128, 0, m.stream>>>(m.qkvg, m.pacc, m.pml, S, m.attb);
        m.gemm(y.wo, m.attb, n, m.tmp);
        k_post_add_norm<<<n, NB, 0, m.stream>>>(m.tmp, y.w_pa, C::post_eps, m.x, y.w_pf, C::rms_eps, m.hb);

        m.gemm(y.wgu, m.hb, n, m.gu);
        k_swiglu<<<(unsigned) (((size_t) n * FF + 255) / 256), 256, 0, m.stream>>>(m.gu, m.actb, n);
        m.gemm(y.wdown, m.actb, n, m.tmp);
        const bool last = l + 1 == C::n_layer;
        k_post_add_norm<<<n, NB, 0, m.stream>>>(m.tmp, y.w_po, C::post_eps, m.x, last ? nullptr : m.layers[l + 1].w_in, C::rms_eps, m.hb);

        if (std::find(m.cap_layers.begin(), m.cap_layers.end(), l) != m.cap_layers.end()) {
            std::vector<float> & dst = m.cap[l];
            dst.resize((size_t) n * H);
            ck(cudaMemcpyAsync(dst.data(), m.x, (size_t) n * H * 4, cudaMemcpyDeviceToHost, m.stream), "capture");
            ck(cudaStreamSynchronize(m.stream), "capture");
        }
    }

    if (nw > 0) {
        k_final_norm<<<nw, 256, 0, m.stream>>>(m.x, m.d_rows, m.w_final, m.hfin);
        m.gemm(m.lm_head, m.hfin, nw, m.logits_d);
        k_softcap<<<(unsigned) (((size_t) nw * V + 255) / 256), 256, 0, m.stream>>>(m.logits_d, (size_t) nw * V);
        k_argmax<<<nw, 256, 0, m.stream>>>(m.logits_d, m.d_arg);
    }
    };

    // Steps of up to 64 items repeat with the same shape while decoding: run the whole kernel sequence as one graph.
    // The first step of a shape runs directly (it sets up kernel attributes), the second captures the graph.
    const bool graphable = m.cap_layers.empty() && n <= I4_MAX_TOKENS;
    if (!graphable) {
        launch_all();
    } else {
        const long key = (long) n * 4096 + nw;
        auto it = m.graphs.find(key);
        if (it == m.graphs.end()) {
            if (m.seen[key]++ == 0) {
                launch_all();
            } else {
                cudaGraph_t graph;
                ck(cudaStreamBeginCapture(m.stream, cudaStreamCaptureModeThreadLocal), "capture");
                launch_all();
                ck(cudaStreamEndCapture(m.stream, &graph), "capture");
                cudaGraphExec_t exec;
                ck(cudaGraphInstantiate(&exec, graph, 0), "graph instantiate");
                cudaGraphDestroy(graph);
                it = m.graphs.emplace(key, exec).first;
                ck(cudaGraphLaunch(it->second, m.stream), "graph launch");
            }
        } else {
            ck(cudaGraphLaunch(it->second, m.stream), "graph launch");
        }
    }
    ck(cudaEventRecord(m.ev1, m.stream), "event");
    ck(cudaGetLastError(), "kernel launch");
    ck(cudaEventSynchronize(m.ev1), "step");
    float ms = 0;
    ck(cudaEventElapsedTime(&ms, m.ev0, m.ev1), "event");
    m.ms = ms;
    m.logits_h.resize((size_t) nw * V);
    m.argmax_h.resize(nw);
    if (nw > 0) {
        ck(cudaMemcpy(m.logits_h.data(), m.logits_d, (size_t) nw * V * 4, cudaMemcpyDeviceToHost), "logits copy");
        ck(cudaMemcpy(m.argmax_h.data(), m.d_arg, nw * 4, cudaMemcpyDeviceToHost), "argmax copy");
    }
}

int GlimmerGpu::n_wanted() const { return p_->n_wanted; }
const std::vector<float> & GlimmerGpu::logits() const { return p_->logits_h; }
const std::vector<int> & GlimmerGpu::argmax() const { return p_->argmax_h; }
void GlimmerGpu::capture(const std::vector<int> & layers) { p_->cap_layers = layers; }
const std::vector<float> & GlimmerGpu::captured_embed() const { return p_->cap_embed; }
const std::vector<float> & GlimmerGpu::captured_layer(int layer) const {
    const auto it = p_->cap.find(layer);
    if (it == p_->cap.end()) throw std::runtime_error("glimmer: layer not captured");
    return it->second;
}
size_t GlimmerGpu::device_bytes() const { return p_->bytes; }
double GlimmerGpu::last_step_ms() const { return p_->ms; }

}  // namespace housho::native::cuda
