#include "housho/native/cuda/layer.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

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
float * upload_f32(const GTensor & t, size_t & total) {
    std::vector<float> v(t.elements());
    dequantize(t, 0, v.size(), v.data());
    float * p = dalloc<float>(v.size(), total);
    ck(cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice), "upload");
    return p;
}

__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float siluf(float x) { return x * sigmoidf(x); }
__device__ __forceinline__ float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

// Sum of the per-thread values of a block in a fixed tree order. blockDim.x must be a
// power of two no larger than 256.
__device__ __forceinline__ double block_sum(double mine, double * sh) {
    sh[threadIdx.x] = mine;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    return sh[0];
}

// xn[t][s] = rms_norm(res[t][s]) * w[s]; one block per (stream, token)
__global__ void k_mix_norm(const float * res, const float * w, int d, float eps, float * xn, __half * xnh) {
    __shared__ double sh[256];
    const size_t base = ((size_t) blockIdx.y * gridDim.x + blockIdx.x) * d;
    const float * x = res + base;
    double a = 0;
    for (int i = threadIdx.x; i < d; i += blockDim.x) a += (double) x[i] * x[i];
    const float scale = 1.0f / sqrtf((float) (block_sum(a, sh) / d) + eps);
    const float * ws = w + (size_t) blockIdx.x * d;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float v = x[i] * scale;
        v = v * ws[i];
        xn[base + i] = v;
        xnh[base + i] = __float2half(v);
    }
}

__global__ void k_mix_low(const float * lo, __half * loh, size_t n, float inv_hc) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) loh[i] = __float2half(siluf(lo[i] * inv_hc));
}

// cur[t][i] = mean over streams of xn[t][s][i] * sigmoid(gate[t][s][i])
__global__ void k_mix_out(const float * xn, const float * gate, int hc, int d, float * cur, __half * curh) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d) return;
    float a = 0;
    for (int s = 0; s < hc; ++s) {
        const size_t j = ((size_t) t * hc + s) * d + i;
        a += xn[j] * sigmoidf(gate[j]);
    }
    a /= (float) hc;
    cur[(size_t) t * d + i] = a;
    curh[(size_t) t * d + i] = __float2half(a);
}

// y[t][r] = sum_i w[r][i] * x[t][i] in float64; one block per (row, token)
__global__ void k_dot(const float * w, const float * x, int cols, float * y) {
    __shared__ double sh[256];
    const int r = blockIdx.x, t = blockIdx.y;
    const float * wr = w + (size_t) r * cols;
    const float * xt = x + (size_t) t * cols;
    double a = 0;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) a += (double) wr[i] * (double) xt[i];
    const double s = block_sum(a, sh);
    if (threadIdx.x == 0) y[(size_t) t * gridDim.x + r] = (float) s;
}

// res[t][s] += block[t] * 2 * sigmoid(inject[t][s] / hc)
__global__ void k_combine(float * res, const float * block, const float * inject, int hc, int d) {
    const int t = blockIdx.z, s = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d) return;
    const float wgt = 2.0f * sigmoidf(inject[t * hc + s] / (float) hc);
    res[((size_t) t * hc + s) * d + i] += block[(size_t) t * d + i] * wgt;
}

// causal depthwise convolution over the last K inputs of the sequence, silu, window shift
__global__ void k_gdn_conv(float * qkv, float * conv_state, const float * cw, const int * slots, int cd, int K) {
    const int t = blockIdx.y, ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= cd) return;
    float * cs = conv_state + (size_t) slots[t] * (K - 1) * cd;
    const float in = qkv[(size_t) t * cd + ch];
    float acc = 0;
    for (int k = 0; k < K - 1; ++k) acc += cs[(size_t) k * cd + ch] * cw[(size_t) ch * K + k];
    acc += in * cw[(size_t) ch * K + (K - 1)];
    for (int k = 0; k + 2 < K; ++k) cs[(size_t) k * cd + ch] = cs[(size_t) (k + 1) * cd + ch];
    if (K > 1) cs[(size_t) (K - 2) * cd + ch] = in;
    qkv[(size_t) t * cd + ch] = siluf(acc);
}

// l2 normalization of the query and key heads; one block per (head, token), Sd threads
__global__ void k_l2(float * co, int cd, int Sd, float eps) {
    __shared__ double sh[256];
    float * x = co + (size_t) blockIdx.y * cd + (size_t) blockIdx.x * Sd;
    const float v = x[threadIdx.x];
    const double sum = block_sum((double) v * v, sh);
    x[threadIdx.x] = v * (1.0f / fmaxf(sqrtf((float) sum), eps));
}

// Delta rule on one value head of one sequence; one block per (head, token), one thread
// per state column j. State element (i, j) is stored at [i][j], so the threads of a block
// read and write coalesced rows.
__global__ void k_gdn_update(const float * co, const float * alpha, const float * beta, const float * dt, const float * a, float * state, const int * slots,
                             int Sd, int Hk, int Hv, float * o) {
    __shared__ float kh[256];
    __shared__ float qh[256];
    const int h = blockIdx.x, t = blockIdx.y, j = threadIdx.x;
    const int kd = Sd * Hk, cd = 2 * kd + Sd * Hv;
    const float * c = co + (size_t) t * cd;
    qh[j] = c[(h % Hk) * Sd + j];
    kh[j] = c[kd + (h % Hk) * Sd + j];
    __syncthreads();
    const float vj = c[2 * kd + h * Sd + j];
    const float g = expf(softplusf(alpha[t * Hv + h] + dt[h]) * a[h]);
    const float b = sigmoidf(beta[t * Hv + h]);
    const float qscale = 1.0f / sqrtf((float) Sd);
    float * S = state + ((size_t) slots[t] * Hv + h) * Sd * Sd + j;
    float sk = 0;
    for (int i = 0; i < Sd; ++i) sk += (S[(size_t) i * Sd] * g) * kh[i];
    const float dj = (vj - sk) * b;
    float acc = 0;
    for (int i = 0; i < Sd; ++i) {
        float v = S[(size_t) i * Sd] * g;
        v += kh[i] * dj;
        S[(size_t) i * Sd] = v;
        acc += v * qh[i] * qscale;
    }
    o[(size_t) t * Sd * Hv + h * Sd + j] = acc;
}

// rms norm of each head, weight, sigmoid of the gate projection
__global__ void k_gdn_gate(const float * o, const float * z, const float * norm, int Sd, int Hv, float eps, __half * oh) {
    __shared__ double sh[256];
    const size_t at = ((size_t) blockIdx.y * Hv + blockIdx.x) * Sd + threadIdx.x;
    const float v = o[at];
    const double sum = block_sum((double) v * v, sh);
    const float scale = 1.0f / sqrtf((float) (sum / Sd) + eps);
    oh[at] = __float2half((v * scale) * (norm[threadIdx.x] * sigmoidf(z[at])));
}

__global__ void k_silu_mul(const float * up, const float * gate, __half * h, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = __float2half(up[i] * siluf(gate[i]));
}

// block[t] = experts[t] + sigmoid(gdot[t]) * shared[t]
__global__ void k_ffn_out(const float * moe, const float * sdn, const float * gdot, int d, float * block) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d) return;
    block[(size_t) t * d + i] = moe[(size_t) t * d + i] + sigmoidf(gdot[t]) * sdn[(size_t) t * d + i];
}

MixerW upload_mixer(const Gguf & g, const std::string & p, bool inject, size_t & total) {
    MixerW m;
    m.norm = upload_f32(g.get(p + "_norm.weight"), total);
    m.down = q8_upload(g.get(p + "_down.weight"));
    m.up = q8_upload(g.get(p + "_up.weight"));
    total += m.down.bytes + m.up.bytes;
    if (inject) m.inject = upload_f32(g.get(p + "_inject.weight"), total);
    return m;
}

// hyper-connection mix of the residual: cur (float32 and float16) and the injection logits
void mixer(const MixerW & m, const RecLayerW & w, LayerWs & s, const float * d_res, int T) {
    const int hcd = w.hcd();
    k_mix_norm<<<dim3(w.hc, T), 256>>>(d_res, m.norm, w.d, w.eps, s.xn, (__half *) s.xnh);
    q8_forward(m.down, s.xnh, T, s.lo);
    const size_t nl = (size_t) T * w.low;
    k_mix_low<<<(unsigned) ((nl + 255) / 256), 256>>>(s.lo, (__half *) s.loh, nl, 1.0f / (float) w.hc);
    q8_forward(m.up, s.loh, T, s.gate);
    k_mix_out<<<dim3((w.d + 255) / 256, T), 256>>>(s.xn, s.gate, w.hc, w.d, s.cur, (__half *) s.curh);
    if (m.inject) k_dot<<<dim3(w.hc, T), 256>>>(m.inject, s.xn, hcd, s.inject);
}

} // namespace

RecLayerW rec_upload(const Gguf & g, const QwenConfig & c, int layer) {
    if (!c.is_recurrent[layer]) throw std::runtime_error("rec_upload: not a recurrent layer");
    if (c.is_ple[layer]) throw std::runtime_error("rec_upload: PLE layers are not supported yet");
    const std::string p = "blk." + std::to_string(layer) + ".";
    RecLayerW w;
    w.d = c.n_embd, w.hc = c.hc, w.low = c.hc_low_rank, w.Sd = c.ssm_state, w.Hk = c.ssm_groups, w.Hv = c.ssm_rank, w.K = c.ssm_conv, w.nfs = c.n_ff_shexp;
    w.eps = c.eps;
    if (w.Sd > 256 || (w.Sd & (w.Sd - 1))) throw std::runtime_error("rec_upload: state size must be a power of two up to 256");
    w.mix_attn = upload_mixer(g, p + "hc_attn", true, w.bytes);
    w.mix_ffn = upload_mixer(g, p + "hc_ffn", true, w.bytes);
    w.qkv = q8_upload(g.get(p + "attn_qkv.weight"));
    w.zgate = q8_upload(g.get(p + "attn_gate.weight"));
    w.out = q8_upload(g.get(p + "ssm_out.weight"));
    w.sh_up = q8_upload(g.get(p + "ffn_up_shexp.weight"));
    w.sh_gate = q8_upload(g.get(p + "ffn_gate_shexp.weight"));
    w.sh_down = q8_upload(g.get(p + "ffn_down_shexp.weight"));
    w.bytes += w.qkv.bytes + w.zgate.bytes + w.out.bytes + w.sh_up.bytes + w.sh_gate.bytes + w.sh_down.bytes;
    w.alpha = upload_f32(g.get(p + "ssm_alpha.weight"), w.bytes);
    w.beta = upload_f32(g.get(p + "ssm_beta.weight"), w.bytes);
    w.conv = upload_f32(g.get(p + "ssm_conv1d.weight"), w.bytes);
    w.dt = upload_f32(g.get(p + "ssm_dt.bias"), w.bytes);
    w.a = upload_f32(g.get(p + "ssm_a"), w.bytes);
    w.norm = upload_f32(g.get(p + "ssm_norm.weight"), w.bytes);
    w.sh_gate_inp = upload_f32(g.get(p + "ffn_gate_inp_shexp.weight"), w.bytes);
    w.moe = moe_upload(g, layer);
    w.bytes += w.moe.bytes;
    return w;
}

RecState rec_state(const RecLayerW & w, int n_slots) {
    RecState st;
    st.n_slots = n_slots;
    const size_t nc = (size_t) n_slots * (w.K - 1) * w.cd(), ns = (size_t) n_slots * w.Hv * w.Sd * w.Sd;
    st.conv = dalloc<float>(nc, st.bytes);
    st.s = dalloc<float>(ns, st.bytes);
    ck(cudaMemset(st.conv, 0, nc * 4), "memset");
    ck(cudaMemset(st.s, 0, ns * 4), "memset");
    return st;
}

LayerWs layer_workspace(const RecLayerW & w, int max_tokens) {
    LayerWs s;
    s.max_tokens = max_tokens;
    const size_t T = max_tokens, hcd = w.hcd();
    s.xn = dalloc<float>(T * hcd, s.bytes);
    s.xnh = dalloc<__half>(T * hcd, s.bytes);
    s.lo = dalloc<float>(T * w.low, s.bytes);
    s.loh = dalloc<__half>(T * w.low, s.bytes);
    s.gate = dalloc<float>(T * hcd, s.bytes);
    s.cur = dalloc<float>(T * w.d, s.bytes);
    s.curh = dalloc<__half>(T * w.d, s.bytes);
    s.inject = dalloc<float>(T * w.hc, s.bytes);
    s.qkv = dalloc<float>(T * w.cd(), s.bytes);
    s.z = dalloc<float>(T * w.vd(), s.bytes);
    s.alpha = dalloc<float>(T * w.Hv, s.bytes);
    s.beta = dalloc<float>(T * w.Hv, s.bytes);
    s.o = dalloc<float>(T * w.vd(), s.bytes);
    s.oh = dalloc<__half>(T * w.vd(), s.bytes);
    s.block = dalloc<float>(T * w.d, s.bytes);
    s.sup = dalloc<float>(T * w.nfs, s.bytes);
    s.sgt = dalloc<float>(T * w.nfs, s.bytes);
    s.suph = dalloc<__half>(T * w.nfs, s.bytes);
    s.sdn = dalloc<float>(T * w.d, s.bytes);
    s.sg = dalloc<float>(T, s.bytes);
    s.moe_y = dalloc<float>(T * w.d, s.bytes);
    s.moe = moe_workspace(w.moe, max_tokens);
    s.bytes += s.moe.bytes;
    return s;
}

void rec_forward(const RecLayerW & w, LayerWs & s, RecState & st, const int * d_slots, float * d_res, int T) {
    if (T > s.max_tokens) throw std::runtime_error("rec_forward: more tokens than the workspace holds");
    const int d = w.d, cd = w.cd(), Sd = w.Sd;
    // ---- delta-net
    mixer(w.mix_attn, w, s, d_res, T);
    q8_forward(w.qkv, s.curh, T, s.qkv);
    q8_forward(w.zgate, s.curh, T, s.z);
    k_dot<<<dim3(w.Hv, T), 256>>>(w.alpha, s.cur, d, s.alpha);
    k_dot<<<dim3(w.Hv, T), 256>>>(w.beta, s.cur, d, s.beta);
    k_gdn_conv<<<dim3((cd + 255) / 256, T), 256>>>(s.qkv, st.conv, w.conv, d_slots, cd, w.K);
    k_l2<<<dim3(2 * w.Hk, T), Sd>>>(s.qkv, cd, Sd, w.eps);
    k_gdn_update<<<dim3(w.Hv, T), Sd>>>(s.qkv, s.alpha, s.beta, w.dt, w.a, st.s, d_slots, Sd, w.Hk, w.Hv, s.o);
    k_gdn_gate<<<dim3(w.Hv, T), Sd>>>(s.o, s.z, w.norm, Sd, w.Hv, w.eps, (__half *) s.oh);
    q8_forward(w.out, s.oh, T, s.block);
    k_combine<<<dim3((d + 255) / 256, w.hc, T), 256>>>(d_res, s.block, s.inject, w.hc, d);
    // ---- experts and shared expert
    mixer(w.mix_ffn, w, s, d_res, T);
    moe_forward(w.moe, s.moe, s.cur, T, s.moe_y);
    q8_forward(w.sh_up, s.curh, T, s.sup);
    q8_forward(w.sh_gate, s.curh, T, s.sgt);
    const size_t nf = (size_t) T * w.nfs;
    k_silu_mul<<<(unsigned) ((nf + 255) / 256), 256>>>(s.sup, s.sgt, (__half *) s.suph, nf);
    q8_forward(w.sh_down, s.suph, T, s.sdn);
    k_dot<<<dim3(1, T), 256>>>(w.sh_gate_inp, s.cur, d, s.sg);
    k_ffn_out<<<dim3((d + 255) / 256, T), 256>>>(s.moe_y, s.sdn, s.sg, d, s.block);
    k_combine<<<dim3((d + 255) / 256, w.hc, T), 256>>>(d_res, s.block, s.inject, w.hc, d);
    ck(cudaGetLastError(), "rec_forward");
}

} // namespace housho::native::cuda
