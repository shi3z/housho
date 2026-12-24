#include "housho/native/cuda/layer.h"
#include "housho/native/cuda/stream.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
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
__global__ void k_gdn_conv(float * qkv, float * conv_state, size_t stride, const float * cw, const int * run_start, const int * run_len, const int * run_buf, int cd, int K) {
    const int r = blockIdx.y, ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= cd) return;
    float * cs = (float *) ((char *) conv_state + (size_t) run_buf[r] * stride);
    float win[8]; // the K-1 previous inputs, oldest first
    for (int k = 0; k < K - 1; ++k) win[k] = cs[(size_t) k * cd + ch];
    for (int t = run_start[r], te = t + run_len[r]; t < te; ++t) {
        const float in = qkv[(size_t) t * cd + ch];
        float acc = 0;
        for (int k = 0; k < K - 1; ++k) acc += win[k] * cw[(size_t) ch * K + k];
        acc += in * cw[(size_t) ch * K + (K - 1)];
        for (int k = 0; k + 2 < K; ++k) win[k] = win[k + 1];
        if (K > 1) win[K - 2] = in;
        qkv[(size_t) t * cd + ch] = siluf(acc);
    }
    for (int k = 0; k < K - 1; ++k) cs[(size_t) k * cd + ch] = win[k];
}

__global__ void k_trivial_runs(int * start, int * len, int T) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < T) start[t] = t, len[t] = 1;
}

// l2 normalization of the query and key heads; one block per (head, token), Sd threads
__global__ void k_l2(float * co, int cd, int Sd, float eps) {
    __shared__ double sh[256];
    float * x = co + (size_t) blockIdx.y * cd + (size_t) blockIdx.x * Sd;
    const float v = x[threadIdx.x];
    const double sum = block_sum((double) v * v, sh);
    x[threadIdx.x] = v * (1.0f / fmaxf(sqrtf((float) sum), eps));
}

__device__ __forceinline__ float c_load(const float * co, int t, int cd, int off) { return co[(size_t) t * cd + off]; }

// Delta rule on one value head of one sequence; one block per (head, token), one thread
// per state column j. State element (i, j) is stored at [i][j], so the threads of a block
// read and write coalesced rows.
__global__ void k_gdn_update(const float * co, const float * alpha, const float * beta, const float * dt, const float * a, void * state, size_t stride, int half_store,
                             const int * sim, const int * slots, int Sd, int Hk, int Hv, float * o) {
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
    char * base = (char *) state + (size_t) slots[t] * stride;
    float sk = 0, acc = 0;
    if (half_store) {
        // float16 storage: the state is read, updated and used in float32; only the value
        // written back is rounded
        __half * S = (__half *) base + (size_t) h * Sd * Sd + j;
        for (int i = 0; i < Sd; ++i) sk += (__half2float(S[(size_t) i * Sd]) * g) * kh[i];
        const float dj = (vj - sk) * b;
        for (int i = 0; i < Sd; ++i) {
            float v = __half2float(S[(size_t) i * Sd]) * g;
            v += kh[i] * dj;
            S[(size_t) i * Sd] = __float2half(v);
            acc += v * qh[i] * qscale;
        }
    } else {
        float * S = (float *) base + (size_t) h * Sd * Sd + j;
        for (int i = 0; i < Sd; ++i) sk += (S[(size_t) i * Sd] * g) * kh[i];
        const float dj = (vj - sk) * b;
        const int mode = sim ? sim[slots[t]] : 0;
        for (int i = 0; i < Sd; ++i) {
            float v = S[(size_t) i * Sd] * g;
            v += kh[i] * dj;
            acc += v * qh[i] * qscale;
            if (mode == 1) {
                v = __half2float(__float2half(v));
            } else if (mode == 2) {
                uint32_t u = __float_as_uint(v);
                u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
                v = __uint_as_float(u);
            } else if (mode == 5) {
                // control: the smallest possible change, the last mantissa bit cleared
                v = __uint_as_float(__float_as_uint(v) & ~1u);
            }
            S[(size_t) i * Sd] = v;
        }
        if (mode == 3 || mode == 4) {
            const int B = mode == 3 ? Sd : 16;
            for (int i0 = 0; i0 < Sd; i0 += B) {
                float m = 0;
                for (int i = i0; i < i0 + B; ++i) m = fmaxf(m, fabsf(S[(size_t) i * Sd]));
                if (m == 0) continue;
                const float sc = m / 127.0f;
                for (int i = i0; i < i0 + B; ++i) S[(size_t) i * Sd] = rintf(S[(size_t) i * Sd] / sc) * sc;
            }
        }
    }
    o[(size_t) t * Sd * Hv + h * Sd + j] = acc;
}

// The delta rule along runs: one block per (head, run), one thread per state column, the
// column held in the thread while the run's tokens are applied in order. With float16
// storage the column is rounded to float16 after every token, exactly what storing and
// reloading it between single-token steps does.
__global__ void k_gdn_update_run(const float * co, const float * alpha, const float * beta, const float * dt, const float * a, void * state, size_t stride, int half_store,
                                 const int * run_start, const int * run_len, const int * run_buf, int Sd, int Hk, int Hv, float * o) {
    __shared__ float kh[128];
    __shared__ float qh[128];
    const int h = blockIdx.x, r = blockIdx.y, j = threadIdx.x;
    const int kd = Sd * Hk, cd = 2 * kd + Sd * Hv;
    const float qscale = 1.0f / sqrtf((float) Sd);
    char * base = (char *) state + (size_t) run_buf[r] * stride;
    float col[128];
    if (half_store) {
        const __half * S = (const __half *) base + (size_t) h * Sd * Sd + j;
        for (int i = 0; i < Sd; ++i) col[i] = __half2float(S[(size_t) i * Sd]);
    } else {
        const float * S = (const float *) base + (size_t) h * Sd * Sd + j;
        for (int i = 0; i < Sd; ++i) col[i] = S[(size_t) i * Sd];
    }
    for (int t = run_start[r], te = t + run_len[r]; t < te; ++t) {
        const float * c = co + (size_t) t * cd;
        __syncthreads();
        qh[j] = c[(h % Hk) * Sd + j];
        kh[j] = c[kd + (h % Hk) * Sd + j];
        __syncthreads();
        const float vj = c[2 * kd + h * Sd + j];
        const float g = expf(softplusf(alpha[t * Hv + h] + dt[h]) * a[h]);
        const float b = sigmoidf(beta[t * Hv + h]);
        float sk = 0, acc = 0;
        for (int i = 0; i < Sd; ++i) sk += (col[i] * g) * kh[i];
        const float dj = (vj - sk) * b;
        for (int i = 0; i < Sd; ++i) {
            float v = col[i] * g;
            v += kh[i] * dj;
            acc += v * qh[i] * qscale;
            col[i] = half_store ? __half2float(__float2half(v)) : v;
        }
        o[(size_t) t * Sd * Hv + h * Sd + j] = acc;
    }
    if (half_store) {
        __half * S = (__half *) base + (size_t) h * Sd * Sd + j;
        for (int i = 0; i < Sd; ++i) S[(size_t) i * Sd] = __float2half(col[i]);
    } else {
        float * S = (float *) base + (size_t) h * Sd * Sd + j;
        for (int i = 0; i < Sd; ++i) S[(size_t) i * Sd] = col[i];
    }
}

// The delta rule over a run in chunks of C tokens (C <= 32), instead of token by token.
//
// Within a chunk the state after token t is a linear function of the state S0 at the chunk's start:
//   S_t = G0(t) S0 + sum_{s<=t} G(t,s) k_s u_s^T,      G(t,s) = prod_{r=s+1..t} g_r,  G0(t) = prod_{r<=t} g_r
// with the corrections u_s the solution of a unit lower-triangular system (this is not a prefix sum: every
// token's correction depends on all earlier ones through the keys' inner products and the gates between them)
//   u_s = b_s ( v_s - G0(s) S0^T k_s - sum_{r<s} G(s,r) (k_r . k_s) u_r )
// and the outputs  o_t = ( G0(t) S0^T q_t + sum_{s<=t} G(t,s) (k_s . q_t) u_s ) / sqrt(d).
// The products with S0, the inner products, the outputs and the new state are independent per element and are
// spread over all threads of the block; only the substitution is sequential, over C steps per column.
// With float16 storage the state is rounded once per chunk, not once per token: the result is closer to the
// float32 rule than the token-by-token path and therefore not bit-equal to it.
// One block per (head, run), 512 threads. ws: two float arrays of C * Sd per block (S0^T k -> u, and S0^T q).
__global__ void k_gdn_update_chunk(const float * co, const float * alpha, const float * beta, const float * dt, const float * a, void * state, size_t stride,
                                   int half_store, const int * run_start, const int * run_len, const int * run_buf, int Sd, int Hk, int Hv, int C, float * ws,
                                   float * o) {
    __shared__ float K[32 * 128];
    __shared__ float Q[32 * 128];
    __shared__ float A[32 * 32];          // A[s][r] = k_s . k_r
    __shared__ float P[32 * 32];          // P[t][s] = q_t . k_s
    __shared__ float L[32];               // log G0(s), inclusive
    __shared__ float Bt[32];
    const int h = blockIdx.x, r = blockIdx.y, tid = threadIdx.x, nt = blockDim.x;
    const int kd = Sd * Hk, cd = 2 * kd + Sd * Hv;
    const float qscale = 1.0f / sqrtf((float) Sd);
    char * base = (char *) state + (size_t) run_buf[r] * stride;
    float * U = ws + ((size_t) r * Hv + h) * 2 * C * Sd;
    float * QS = U + (size_t) C * Sd;
    const int per = nt / Sd;              // threads per state column
    const int j = tid % Sd, part = tid / Sd;
    for (int t0 = run_start[r], te = run_start[r] + run_len[r]; t0 < te; t0 += C) {
        const int n = min(C, te - t0);
        __syncthreads();
        for (int e = tid; e < n * Sd; e += nt) {
            const float * c = co + (size_t) (t0 + e / Sd) * cd;
            Q[e] = c[(h % Hk) * Sd + e % Sd];
            K[e] = c[kd + (h % Hk) * Sd + e % Sd];
        }
        if (tid == 0) {
            float acc = 0;
            for (int s = 0; s < n; ++s) {
                acc += softplusf(alpha[(t0 + s) * Hv + h] + dt[h]) * a[h];
                L[s] = acc;
                Bt[s] = sigmoidf(beta[(t0 + s) * Hv + h]);
            }
        }
        __syncthreads();
        for (int e = tid; e < n * n; e += nt) {
            const int x = e / n, y = e % n;
            float ak = 0, pq = 0;
            if (y <= x) {
                for (int i = 0; i < Sd; ++i) {
                    ak += K[x * Sd + i] * K[y * Sd + i];
                    pq += Q[x * Sd + i] * K[y * Sd + i];
                }
            }
            A[x * 32 + y] = ak;
            P[x * 32 + y] = pq;
        }
        // S0^T k_s and S0^T q_t for this thread's column and its share of the tokens
        {
            float col[128];
            if (half_store) {
                const __half * S = (const __half *) base + (size_t) h * Sd * Sd + j;
                for (int i = 0; i < Sd; ++i) col[i] = __half2float(S[(size_t) i * Sd]);
            } else {
                const float * S = (const float *) base + (size_t) h * Sd * Sd + j;
                for (int i = 0; i < Sd; ++i) col[i] = S[(size_t) i * Sd];
            }
            for (int s = part; s < n; s += per) {
                float ks = 0, qs = 0;
                for (int i = 0; i < Sd; ++i) {
                    ks += col[i] * K[s * Sd + i];
                    qs += col[i] * Q[s * Sd + i];
                }
                U[s * Sd + j] = ks;
                QS[s * Sd + j] = qs;
            }
        }
        __syncthreads();
        if (part == 0) {                  // substitution: one thread per column
            float u[32];
            for (int s = 0; s < n; ++s) {
                float x = c_load(co, t0 + s, cd, 2 * kd + h * Sd + j) - expf(L[s]) * U[s * Sd + j];
                for (int q = 0; q < s; ++q) x -= expf(L[s] - L[q]) * A[s * 32 + q] * u[q];
                u[s] = Bt[s] * x;
            }
            for (int s = 0; s < n; ++s) U[s * Sd + j] = u[s];
        }
        __syncthreads();
        for (int t = part; t < n; t += per) {
            float acc = expf(L[t]) * QS[t * Sd + j];
            for (int s = 0; s <= t; ++s) acc += expf(L[t] - L[s]) * P[t * 32 + s] * U[s * Sd + j];
            o[(size_t) (t0 + t) * Sd * Hv + h * Sd + j] = acc * qscale;
        }
        {                                 // the state at the chunk's end, rows shared among the column's threads
            const float gall = expf(L[n - 1]);
            float w[32];
            for (int s = 0; s < n; ++s) w[s] = expf(L[n - 1] - L[s]) * U[s * Sd + j];
            for (int i = part; i < Sd; i += per) {
                float add = 0;
                for (int s = 0; s < n; ++s) add += K[s * Sd + i] * w[s];
                if (half_store) {
                    __half * S = (__half *) base + (size_t) h * Sd * Sd + (size_t) i * Sd + j;
                    *S = __float2half(__half2float(*S) * gall + add);
                } else {
                    float * S = (float *) base + (size_t) h * Sd * Sd + (size_t) i * Sd + j;
                    *S = *S * gall + add;
                }
            }
        }
    }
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
template <class W> void mixer(const MixerW & m, const W & w, LayerWs & s, const float * d_res, int T) {
    const int hcd = w.hcd();
    k_mix_norm<<<dim3(w.hc, T), 256, 0, hs()>>>(d_res, m.norm, w.d, w.eps, s.xn, (__half *) s.xnh);
    q8_forward(m.down, s.xnh, T, s.lo);
    const size_t nl = (size_t) T * w.low;
    k_mix_low<<<(unsigned) ((nl + 255) / 256), 256, 0, hs()>>>(s.lo, (__half *) s.loh, nl, 1.0f / (float) w.hc);
    q8_forward(m.up, s.loh, T, s.gate);
    k_mix_out<<<dim3((w.d + 255) / 256, T), 256, 0, hs()>>>(s.xn, s.gate, w.hc, w.d, s.cur, (__half *) s.curh);
    if (m.inject) k_dot<<<dim3(w.hc, T), 256, 0, hs()>>>(m.inject, s.xn, hcd, s.inject);
}

// experts and shared expert, residual update
template <class W> void ffn_part(const W & w, LayerWs & s, float * d_res, int T) {
    const int d = w.d;
    mixer(w.mix_ffn, w, s, d_res, T);
    moe_forward(w.moe, s.moe, s.cur, T, s.moe_y);
    q8_forward(w.sh_up, s.curh, T, s.sup);
    q8_forward(w.sh_gate, s.curh, T, s.sgt);
    const size_t nf = (size_t) T * w.nfs;
    k_silu_mul<<<(unsigned) ((nf + 255) / 256), 256, 0, hs()>>>(s.sup, s.sgt, (__half *) s.suph, nf);
    q8_forward(w.sh_down, s.suph, T, s.sdn);
    k_dot<<<dim3(1, T), 256, 0, hs()>>>(w.sh_gate_inp, s.cur, d, s.sg);
    k_ffn_out<<<dim3((d + 255) / 256, T), 256, 0, hs()>>>(s.moe_y, s.sdn, s.sg, d, s.block);
    k_combine<<<dim3((d + 255) / 256, w.hc, T), 256, 0, hs()>>>(d_res, s.block, s.inject, w.hc, d);
}

// ---------------------------------------------------------------- per-layer embedding

__global__ void k_to_half(const float * x, __half * y, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}

// gated[t][s] = value[t] * sigmoid(sign(sc) * sqrt(max(|sc|, 1e-6))), sc = <key, query> / sqrt(d)
__global__ void k_ple_gate(const float * key, const float * query, const float * value, int d, float * gated) {
    __shared__ double sh[256];
    const size_t base = ((size_t) blockIdx.y * gridDim.x + blockIdx.x) * d;
    double a = 0;
    for (int i = threadIdx.x; i < d; i += blockDim.x) a += (double) key[base + i] * (double) query[base + i];
    const float sc = (float) block_sum(a, sh) / sqrtf((float) d);
    const float sgn = sc > 0 ? 1.0f : (sc < 0 ? -1.0f : 0.0f);
    const float gate = sigmoidf(sgn * sqrtf(fmaxf(fabsf(sc), 1e-6f)));
    const float * v = value + (size_t) blockIdx.y * d;
    for (int i = threadIdx.x; i < d; i += blockDim.x) gated[base + i] = v[i] * gate;
}

// dilated causal convolution over the sequence's history of normalized values, silu,
// residual update, history shift. One thread per (channel, token).
__global__ void k_ple_conv(const float * normalized, const float * gated, float * hist, size_t stride, const float * cw, const int * run_start, const int * run_len,
                           const int * run_buf, int hcd, int K, int dil, float * res) {
    const int r = blockIdx.y, ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= hcd) return;
    const int H = (K - 1) * dil; // <= 32, checked by ple_upload
    float * hs = (float *) ((char *) hist + (size_t) run_buf[r] * stride) + ch;
    float hl[32];
    for (int j = 0; j < H; ++j) hl[j] = hs[(size_t) j * hcd];
    for (int t = run_start[r], te = t + run_len[r]; t < te; ++t) {
        const float cur = normalized[(size_t) t * hcd + ch];
        float acc = 0;
        for (int k = 0; k < K; ++k) {
            const int back = (K - 1 - k) * dil;
            const float x = back == 0 ? cur : hl[H - back];
            acc += cw[(size_t) ch * K + k] * x;
        }
        for (int j = 0; j + 1 < H; ++j) hl[j] = hl[j + 1];
        if (H > 0) hl[H - 1] = cur;
        res[(size_t) t * hcd + ch] += gated[(size_t) t * hcd + ch] + siluf(acc);
    }
    for (int j = 0; j < H; ++j) hs[(size_t) j * hcd] = hl[j];
}

// ---------------------------------------------------------------- attention kernels

// rotation of the first n_rot dimensions by the position, angles as the reference forms them
__device__ __forceinline__ void rope_pair(float & x0, float & x1, int i, float theta_scale, int pos) {
    float theta = (float) pos;
    for (int j = 0; j < i; ++j) theta *= theta_scale;
    const float c = cosf(theta), s = sinf(theta);
    const float a = x0, b = x1;
    x0 = a * c - b * s;
    x1 = a * s + b * c;
}

// rms norm of a head, weight, rotation. One block per (head, token), head_dim threads.
// mode 0: query heads from qfull (query and gate interleaved per head) -> q, gate
// mode 1: key heads from kcur -> float16 K row of the token's page; V row and indexer key stored as they are
__global__ void k_attn_prep(int mode, const float * src, const float * norm, const int * pos, const int * slots, KvPoolDev kv, int attn_index, int hd, int n_rot,
                            float theta_scale, float eps, float * q, float * gate, const float * vcur, const float * ik) {
    __shared__ double sh[256];
    __shared__ float xs[256];
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const int n_heads = gridDim.x;
    const float * x = mode == 0 ? src + ((size_t) t * n_heads + h) * 2 * hd : src + ((size_t) t * n_heads + h) * hd;
    // (mode 2: indexer query heads, norm and rotation only)
    const float v = x[i];
    const double sum = block_sum((double) v * v, sh);
    const float scale = 1.0f / sqrtf((float) (sum / hd) + eps);
    xs[i] = (v * scale) * norm[i];
    __syncthreads();
    float out = xs[i];
    const int half = n_rot / 2;
    if (i < n_rot) {
        const int lo = i < half ? i : i - half;
        float x0 = xs[lo], x1 = xs[lo + half];
        rope_pair(x0, x1, lo, theta_scale, pos[t]);
        out = i < half ? x0 : x1;
    }
    if (mode != 1) {
        q[((size_t) t * n_heads + h) * hd + i] = out;
        if (mode == 0) gate[((size_t) t * n_heads + h) * hd + i] = x[hd + i];
        return;
    }
    const int p = pos[t], page = kv.table[(size_t) slots[t] * kv.max_pages_per_seq + p / kv.page_len];
    const size_t row = ((size_t) page * kv.n_attn + attn_index) * kv.page_len + p % kv.page_len;
    ((__half *) kv.k)[row * kv.kv_width + h * hd + i] = __float2half(out);
    ((__half *) kv.v)[row * kv.kv_width + h * hd + i] = __float2half(vcur[((size_t) t * n_heads + h) * hd + i]);
    if (h == 0 && i < kv.idx_width) ((__half *) kv.idx)[row * kv.idx_width + i] = __float2half(ik[(size_t) t * kv.idx_width + i]);
}

// every position up to the token's own is attended
__global__ void k_vis_all(const int * pos, int max_vis, int * vis, int * nvis) {
    const int t = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j <= pos[t] && j < max_vis) vis[(size_t) t * max_vis + j] = j;
    if (j == 0) nvis[t] = pos[t] + 1;
}

// Indexer score of one complete block of r positions for one token: mean of the block's
// indexer keys, rms norm, weight, rotation by the block's first position, then the sum
// over the indexer heads of the positive part of the dot product with the token's query.
// One block per (position block, token), one thread per indexer dimension. Sums that the
// reference forms in float32 are formed in the same order without contraction, because
// the ranking of nearly equal scores depends on them.
__global__ void k_idx_score(const float * iq, KvPoolDev kv, int attn_index, const int * slots, const int * pos, int r, int budget, int idx_heads, const float * knorm,
                            int n_rot, float theta_scale, float eps, int nb_max, float * score) {
    __shared__ double sh[256];
    __shared__ float xs[256];
    __shared__ float ps[256];
    const int b = blockIdx.x, t = blockIdx.y, i = threadIdx.x, dim = blockDim.x;
    const int n = pos[t] + 1;
    if (n <= budget || b >= n / r) return;
    const int slot = slots[t];
    float v = 0.0f;
    for (int m = 0; m < r; ++m) {
        const int p = b * r + m;
        const int page = kv.table[(size_t) slot * kv.max_pages_per_seq + p / kv.page_len];
        v = __fadd_rn(v, __half2float(((const __half *) kv.idx)[(((size_t) page * kv.n_attn + attn_index) * kv.page_len + p % kv.page_len) * kv.idx_width + i]));
    }
    v = __fmul_rn(v, 1.0f / (float) r);
    const double sum = block_sum((double) v * v, sh);
    const float scale = 1.0f / sqrtf((float) (sum / dim) + eps);
    xs[i] = __fmul_rn(__fmul_rn(v, scale), knorm[i]);
    __syncthreads();
    float out = xs[i];
    const int half = n_rot / 2;
    if (i < n_rot) {
        const int lo = i < half ? i : i - half;
        float x0 = xs[lo], x1 = xs[lo + half];
        rope_pair(x0, x1, lo, theta_scale, b * r);
        out = i < half ? x0 : x1;
    }
    ps[i] = out;
    __syncthreads();
    if (i != 0) return;
    const float * q = iq + (size_t) t * idx_heads * dim;
    float sc = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        float dot = 0.0f;
        for (int j = 0; j < dim; ++j) dot = __fadd_rn(dot, __fmul_rn(q[h * dim + j], ps[j]));
        sc = __fadd_rn(sc, fmaxf(dot, 0.0f));
    }
    score[(size_t) t * nb_max + b] = sc;
}

__device__ __forceinline__ int block_sum_int(int mine, int * sh) {
    sh[threadIdx.x] = mine;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    const int total = sh[0];
    __syncthreads();
    return total;
}

// The attended positions of each token, ascending. Up to `budget` positions: all of them.
// Beyond: the top_k/r complete blocks with the highest indexer score (equal scores in
// position order) plus the incomplete tail block. One block of 1024 threads per token;
// thread c owns a contiguous chunk of the position blocks. The threshold score is found
// by bisection on the bit pattern (scores are non-negative), the output is compacted in
// block order, so no sort is needed.
__global__ void k_idx_select(const float * score, const int * pos, int r, int budget, int top_blocks, int nb_max, int max_vis, int * vis, int * nvis) {
    __shared__ int sh[1024];
    __shared__ int off[1024];
    const int t = blockIdx.x, c = threadIdx.x, nt = blockDim.x;
    const int n = pos[t] + 1;
    int * out = vis + (size_t) t * max_vis;
    if (n <= budget) {
        for (int j = c; j < n; j += nt) out[j] = j;
        if (c == 0) nvis[t] = n;
        return;
    }
    const int nb = n / r, M = min(nb, top_blocks);
    const int chunk = (nb + nt - 1) / nt, b0 = c * chunk, b1 = min(nb, b0 + chunk);
    const unsigned * key = (const unsigned *) (score + (size_t) t * nb_max);
    unsigned K = 0; // the M-th largest key
    for (int bit = 31; bit >= 0; --bit) {
        const unsigned cand = K | (1u << bit);
        int cnt = 0;
        for (int b = b0; b < b1; ++b) cnt += key[b] >= cand;
        if (block_sum_int(cnt, sh) >= M) K = cand;
    }
    int gt = 0, eq = 0;
    for (int b = b0; b < b1; ++b) gt += key[b] > K, eq += key[b] == K;
    const int need = M - block_sum_int(gt, sh); // how many of the blocks at the threshold are taken, lowest first
    sh[c] = eq;
    __syncthreads();
    if (c == 0) {
        int a = 0;
        for (int j = 0; j < nt; ++j) off[j] = a, a += sh[j];
    }
    __syncthreads();
    int seen = off[c], mine = 0;
    for (int b = b0; b < b1; ++b) mine += key[b] > K || (key[b] == K && seen++ < need);
    __syncthreads();
    sh[c] = mine;
    __syncthreads();
    const int eq_before = off[c];
    __syncthreads();
    if (c == 0) {
        int a = 0;
        for (int j = 0; j < nt; ++j) off[j] = a, a += sh[j];
    }
    __syncthreads();
    int at = off[c];
    seen = eq_before;
    for (int b = b0; b < b1; ++b)
        if (key[b] > K || (key[b] == K && seen++ < need)) {
            for (int m = 0; m < r; ++m) out[at * r + m] = b * r + m;
            ++at;
        }
    const int tail_start = nb * r;
    for (int j = c; j < n - tail_start; j += nt) out[M * r + j] = tail_start + j;
    if (c == 0) nvis[t] = M * r + (n - tail_start);
}

// scores of all query heads of one key head against the attended positions. One thread
// per attended position; the dot product runs over the head dimension in index order.
__global__ void k_attn_scores(const float * q, KvPoolDev kv, int attn_index, const int * slots, const int * vis, const int * nvis, int max_vis, int hd, int per_kv,
                              int n_head, float kq_scale, float * sc) {
    extern __shared__ float qs[]; // [per_kv][hd]
    const int kvh = blockIdx.y, t = blockIdx.z;
    if ((int) (blockIdx.x * blockDim.x) >= nvis[t]) return;
    const float * qt = q + ((size_t) t * n_head + (size_t) kvh * per_kv) * hd;
    for (int i = threadIdx.x; i < per_kv * hd; i += blockDim.x) qs[i] = qt[i];
    __syncthreads();
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= nvis[t]) return;
    const int p = vis[(size_t) t * max_vis + j];
    const int page = kv.table[(size_t) slots[t] * kv.max_pages_per_seq + p / kv.page_len];
    const __half * kp = (const __half *) kv.k + (((size_t) page * kv.n_attn + attn_index) * kv.page_len + p % kv.page_len) * kv.kv_width + (size_t) kvh * hd;
    float dot[16];
    for (int h = 0; h < per_kv; ++h) dot[h] = 0.0f;
    for (int i = 0; i < hd; ++i) {
        const float kval = __half2float(kp[i]);
        for (int h = 0; h < per_kv; ++h) dot[h] += qs[h * hd + i] * kval;
    }
    for (int h = 0; h < per_kv; ++h) sc[((size_t) t * n_head + kvh * per_kv + h) * max_vis + j] = dot[h] * kq_scale;
}

// softmax over the attended positions of one (head, token), in place
__global__ void k_attn_softmax(float * sc, const int * nvis, int max_vis) {
    __shared__ double sh[256];
    __shared__ float mxs[256];
    const int t = blockIdx.y, n = nvis[t];
    float * x = sc + ((size_t) t * gridDim.x + blockIdx.x) * max_vis;
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < n; j += blockDim.x) mx = fmaxf(mx, x[j]);
    mxs[threadIdx.x] = mx;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) mxs[threadIdx.x] = fmaxf(mxs[threadIdx.x], mxs[threadIdx.x + s]);
        __syncthreads();
    }
    mx = mxs[0];
    double a = 0;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const float e = expf(x[j] - mx);
        x[j] = e;
        a += e;
    }
    const double sum = block_sum(a, sh);
    for (int j = threadIdx.x; j < n; j += blockDim.x) x[j] = (float) ((double) x[j] / sum);
}

// att[h] = sum over attended positions, in position order, of weight * V row; then the
// output gate. One block per (key head, token), one thread per head dimension; the V rows
// are read once for all query heads of the key head.
__global__ void k_attn_out(const float * wgt, KvPoolDev kv, int attn_index, const int * slots, const int * vis, const int * nvis, int max_vis, int hd, int per_kv,
                           int n_head, const float * gate, __half * atth) {
    constexpr int CH = 128;
    __shared__ float ws[16 * CH];
    __shared__ int ps[CH];
    const int kvh = blockIdx.x, t = blockIdx.y, i = threadIdx.x, n = nvis[t];
    const float * wt = wgt + ((size_t) t * n_head + (size_t) kvh * per_kv) * max_vis;
    const int slot = slots[t];
    float acc[16];
    for (int h = 0; h < per_kv; ++h) acc[h] = 0.0f;
    for (int j0 = 0; j0 < n; j0 += CH) {
        const int m = min(CH, n - j0);
        __syncthreads();
        for (int u = threadIdx.x; u < per_kv * CH; u += blockDim.x) {
            const int h = u / CH, j = u % CH;
            ws[u] = j < m ? wt[(size_t) h * max_vis + j0 + j] : 0.0f;
        }
        for (int j = threadIdx.x; j < m; j += blockDim.x) ps[j] = vis[(size_t) t * max_vis + j0 + j];
        __syncthreads();
        for (int j = 0; j < m; ++j) {
            const int p = ps[j];
            const int page = kv.table[(size_t) slot * kv.max_pages_per_seq + p / kv.page_len];
            const float v = __half2float(((const __half *) kv.v)[(((size_t) page * kv.n_attn + attn_index) * kv.page_len + p % kv.page_len) * kv.kv_width + (size_t) kvh * hd + i]);
            for (int h = 0; h < per_kv; ++h) acc[h] += ws[h * CH + j] * v;
        }
    }
    for (int h = 0; h < per_kv; ++h) {
        const size_t at = ((size_t) t * n_head + kvh * per_kv + h) * hd + i;
        atth[at] = __float2half(acc[h] * sigmoidf(gate[at]));
    }
}

} // namespace

PleW ple_upload(const Gguf & g, const QwenConfig & c, int layer) {
    if (!c.is_ple[layer]) throw std::runtime_error("ple_upload: the layer has no per-layer embedding");
    const std::string p = "blk." + std::to_string(layer) + ".";
    PleW w;
    w.key = q8_upload(g.get(p + "ple_key.weight"));
    w.value = q8_upload(g.get(p + "ple_value.weight"));
    w.bytes += w.key.bytes + w.value.bytes;
    w.norm_key = upload_f32(g.get(p + "ple_norm_key.weight"), w.bytes);
    w.norm_query = upload_f32(g.get(p + "ple_norm_query.weight"), w.bytes);
    w.norm_conv = upload_f32(g.get(p + "ple_norm_conv.weight"), w.bytes);
    w.conv = upload_f32(g.get(p + "ple_conv1d.weight"), w.bytes);
    w.K = c.ple_conv, w.dil = c.ple_ngram, w.hist = (w.K - 1) * w.dil;
    if (w.hist > 32) throw std::runtime_error("per-layer embedding history beyond the kernel limit");
    return w;
}

PleState ple_state(const QwenConfig & c, const PleW & w, int n_slots) {
    PleState st;
    st.n_slots = n_slots;
    const size_t n = (size_t) n_slots * w.hist * c.hc_dim();
    st.stride = (size_t) w.hist * c.hc_dim() * 4;
    st.hist = dalloc<float>(n, st.bytes);
    ck(cudaMemset(st.hist, 0, n * 4), "memset");
    return st;
}

void ple_rows(const QwenConfig & c, const int32_t * window, int have, int32_t token, int pos, uint64_t * rows) {
    const int n_gram = c.ple_ngram;
    std::vector<int64_t> ctx(n_gram);
    ctx[0] = token;
    bool cut = false;
    for (int s = 1; s < n_gram; ++s) {
        int64_t t = (int64_t) c.ple_eos;
        if (!cut && s <= have && pos - s >= 0) t = window[have - s];
        ctx[s] = cut ? (int64_t) c.ple_eos : t;
        if (ctx[s] == (int64_t) c.ple_eos) cut = true;
    }
    for (int n = 2; n <= n_gram; ++n) {
        uint64_t mixed = (uint64_t) ctx[0] * c.ple_mult[0];
        for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * c.ple_mult[j];
        for (int gi = 0; gi < c.ple_heads_per_ngram; ++gi) {
            const int h = (n - 2) * c.ple_heads_per_ngram + gi;
            rows[h] = mixed % c.ple_vocab[h] + c.ple_offsets[h];
        }
    }
}

void ple_gather(const Gguf & g, const QwenConfig & c, const int32_t * window, int have, int32_t token, int pos, float * emb) {
    const GTensor & table = g.get("per_layer_token_embd.weight");
    std::vector<uint64_t> rows(c.ple_heads());
    ple_rows(c, window, have, token, pos, rows.data());
    for (int h = 0; h < c.ple_heads(); ++h) dequantize(table, rows[h] * (uint64_t) c.ple_dim, (uint64_t) c.ple_dim, emb + (size_t) h * c.ple_dim);
}

void ple_forward(const PleW & w, const QwenConfig & c, LayerWs & s, PleState & st, const int * d_slots, const float * d_emb, float * d_res, int T) {
    k_trivial_runs<<<(T + 255) / 256, 256, 0, hs()>>>(s.run_start, s.run_len, T);
    ple_forward(w, c, s, st, Runs{T, s.run_start, s.run_len, d_slots}, d_emb, d_res, T);
}

void ple_forward(const PleW & w, const QwenConfig & c, LayerWs & s, PleState & st, const Runs & runs, const float * d_emb, float * d_res, int T) {
    const int d = c.n_embd, hc = c.hc, hcd = c.hc_dim();
    const size_t ne = (size_t) T * d;
    k_to_half<<<(unsigned) ((ne + 255) / 256), 256, 0, hs()>>>(d_emb, (__half *) s.embh, ne);
    q8_forward(w.key, s.embh, T, s.gate);
    q8_forward(w.value, s.embh, T, s.block);
    k_mix_norm<<<dim3(hc, T), 256, 0, hs()>>>(s.gate, w.norm_key, d, c.eps, s.xn, (__half *) s.xnh);
    k_mix_norm<<<dim3(hc, T), 256, 0, hs()>>>(d_res, w.norm_query, d, c.eps, s.ple_a, (__half *) s.xnh);
    k_ple_gate<<<dim3(hc, T), 256, 0, hs()>>>(s.xn, s.ple_a, s.block, d, s.ple_b);
    k_mix_norm<<<dim3(hc, T), 256, 0, hs()>>>(s.ple_b, w.norm_conv, d, c.eps, s.ple_a, (__half *) s.xnh);
    k_ple_conv<<<dim3((hcd + 255) / 256, runs.n), 256, 0, hs()>>>(s.ple_a, s.ple_b, st.hist, st.stride, w.conv, runs.start, runs.len, runs.buf, hcd, w.K, w.dil, d_res);
    ck(cudaGetLastError(), "ple_forward");
}

// the output mixer (no injection): leaves the model's final hidden state in ws.cur / ws.curh
namespace {
struct HeadDims {
    int d, hc, low;
    float eps;
    int hcd() const { return hc * d; }
};
} // namespace
void head_forward(const MixerW & m, const QwenConfig & c, LayerWs & s, const float * d_res, int T) {
    const HeadDims w{c.n_embd, c.hc, c.hc_low_rank, c.eps};
    mixer(m, w, s, d_res, T);
    ck(cudaGetLastError(), "head_forward");
}
MixerW head_upload(const Gguf & g, size_t & bytes) { return upload_mixer(g, "output_hc", false, bytes); }

AttnLayerW attn_upload(const Gguf & g, const QwenConfig & c, int layer) {
    if (c.is_recurrent[layer]) throw std::runtime_error("attn_upload: not an attention layer");
    const std::string p = "blk." + std::to_string(layer) + ".";
    AttnLayerW w;
    w.d = c.n_embd, w.hc = c.hc, w.low = c.hc_low_rank, w.nfs = c.n_ff_shexp, w.eps = c.eps;
    w.n_head = c.n_head, w.n_head_kv = c.n_head_kv, w.head_dim = c.head_dim, w.n_rot = c.n_rot, w.freq_base = c.rope_freq_base;
    w.ratio = c.compress_ratio[layer], w.top_k = c.idx_top_k, w.idx_heads = c.idx_heads, w.idx_dim = c.idx_dim;
    for (int i = 0; i < layer; ++i) w.attn_index += !c.is_recurrent[i];
    if (w.head_dim > 256 || (w.head_dim & (w.head_dim - 1)) || w.n_head / w.n_head_kv > 16) throw std::runtime_error("attn_upload: head shape beyond the kernel limits");
    w.mix_attn = upload_mixer(g, p + "hc_attn", true, w.bytes);
    w.mix_ffn = upload_mixer(g, p + "hc_ffn", true, w.bytes);
    w.wq = q8_upload(g.get(p + "attn_q.weight"));
    w.wk = q8_upload(g.get(p + "attn_k.weight"));
    w.wv = q8_upload(g.get(p + "attn_v.weight"));
    w.wo = q8_upload(g.get(p + "attn_output.weight"));
    w.sh_up = q8_upload(g.get(p + "ffn_up_shexp.weight"));
    w.sh_gate = q8_upload(g.get(p + "ffn_gate_shexp.weight"));
    w.sh_down = q8_upload(g.get(p + "ffn_down_shexp.weight"));
    w.bytes += w.wq.bytes + w.wk.bytes + w.wv.bytes + w.wo.bytes + w.sh_up.bytes + w.sh_gate.bytes + w.sh_down.bytes;
    w.q_norm = upload_f32(g.get(p + "attn_q_norm.weight"), w.bytes);
    w.k_norm = upload_f32(g.get(p + "attn_k_norm.weight"), w.bytes);
    w.idx_k = upload_f32(g.get(p + "indexer.k_proj.weight"), w.bytes);
    w.idx_q = upload_f32(g.get(p + "indexer.q_proj.weight"), w.bytes);
    w.idx_k_norm = upload_f32(g.get(p + "indexer.k_norm.weight"), w.bytes);
    w.idx_q_norm = upload_f32(g.get(p + "indexer.q_norm.weight"), w.bytes);
    w.sh_gate_inp = upload_f32(g.get(p + "ffn_gate_inp_shexp.weight"), w.bytes);
    w.moe = moe_upload(g, layer);
    w.bytes += w.moe.bytes;
    return w;
}

constexpr int kAttnChunk = 256; // attended positions per block of k_attn_out_part

AttnWs attn_workspace(const AttnLayerW & w, int max_tokens, int max_positions) {
    AttnWs a;
    a.max_tokens = max_tokens;
    a.nb_max = std::max(1, max_positions / w.ratio);
    a.iqraw = dalloc<float>((size_t) max_tokens * w.idx_heads * w.idx_dim, a.bytes);
    a.iq = dalloc<float>((size_t) max_tokens * w.idx_heads * w.idx_dim, a.bytes);
    a.score = dalloc<float>((size_t) max_tokens * a.nb_max, a.bytes);
    // pooled indexer keys of the runs of a step: as many runs as fit in 256 MiB (steps with more use k_idx_score)
    a.max_runs = (int) std::min<size_t>((size_t) max_tokens, ((size_t) 256 << 20) / ((size_t) a.nb_max * w.idx_dim * sizeof(float)));
    if (a.max_runs > 0) {
        a.pooled = dalloc<float>((size_t) a.max_runs * a.nb_max * w.idx_dim, a.bytes);
        a.run_of = dalloc<int>((size_t) max_tokens, a.bytes);
    }
    a.max_vis = w.max_visible();
    const size_t T = max_tokens, hd = w.head_dim;
    a.qfull = dalloc<float>(T * w.n_head * 2 * hd, a.bytes);
    a.kcur = dalloc<float>(T * w.n_head_kv * hd, a.bytes);
    a.vcur = dalloc<float>(T * w.n_head_kv * hd, a.bytes);
    a.ik = dalloc<float>(T * w.idx_dim, a.bytes);
    a.q = dalloc<float>(T * w.n_head * hd, a.bytes);
    a.qgate = dalloc<float>(T * w.n_head * hd, a.bytes);
    a.sc = dalloc<float>(T * w.n_head * a.max_vis, a.bytes);
    a.vis = dalloc<int>(T * a.max_vis, a.bytes);
    a.nvis = dalloc<int>(T, a.bytes);
    a.atth = dalloc<__half>(T * w.n_head * hd, a.bytes);
    // HOUSHO_ATTN_OUT=serial keeps the first version (one block per kv head and token)
    const char * mode = getenv("HOUSHO_ATTN_OUT");
    if (!(mode && std::string(mode) == "serial")) {
        a.n_chunk = (a.max_vis + kAttnChunk - 1) / kAttnChunk;
        a.part = dalloc<float>(T * a.n_chunk * w.n_head * hd, a.bytes);
    }
    return a;
}

// The weighted sum of value rows, split over the attended positions: block (kv head, chunk
// of kAttnChunk positions, token) sums its chunk into a partial; k_attn_out_sum adds the
// partials in chunk order. The same arithmetic for a token whatever else is in the batch.
// Row addresses are resolved once per position, not once per thread.
__global__ void k_attn_out_part(const float * wgt, KvPoolDev kv, int attn_index, const int * slots, const int * vis, const int * nvis, int max_vis, int hd, int per_kv,
                                int n_head, int n_chunk, float * part) {
    constexpr int CH = 128;
    __shared__ float ws[16 * CH];
    __shared__ unsigned int rows[CH];
    const int kvh = blockIdx.x, c = blockIdx.y, t = blockIdx.z, i = threadIdx.x, n = nvis[t];
    const int jb = c * kAttnChunk, je = min(n, jb + kAttnChunk);
    float acc[16];
    for (int h = 0; h < per_kv; ++h) acc[h] = 0.0f;
    if (jb < je) {
        const float * wt = wgt + ((size_t) t * n_head + (size_t) kvh * per_kv) * max_vis;
        const int slot = slots[t];
        const __half * vbase = (const __half *) kv.v + (size_t) kvh * hd + i;
        for (int j0 = jb; j0 < je; j0 += CH) {
            const int m = min(CH, je - j0);
            __syncthreads();
            for (int u = threadIdx.x; u < per_kv * CH; u += blockDim.x) {
                const int h = u / CH, j = u % CH;
                ws[u] = j < m ? wt[(size_t) h * max_vis + j0 + j] : 0.0f;
            }
            for (int j = threadIdx.x; j < m; j += blockDim.x) {
                const int p = vis[(size_t) t * max_vis + j0 + j];
                const int page = kv.table[(size_t) slot * kv.max_pages_per_seq + p / kv.page_len];
                rows[j] = (unsigned int) (((size_t) page * kv.n_attn + attn_index) * kv.page_len + p % kv.page_len); // row index in the pool
            }
            __syncthreads();
            for (int j = 0; j < m; ++j) {
                const float v = __half2float(vbase[(size_t) rows[j] * kv.kv_width]);
                for (int h = 0; h < per_kv; ++h) acc[h] += ws[h * CH + j] * v;
            }
        }
    }
    for (int h = 0; h < per_kv; ++h) part[(((size_t) t * n_chunk + c) * n_head + kvh * per_kv + h) * hd + i] = acc[h];
}

// Register-tiled forms of k_attn_scores and k_attn_out_part for 12 query heads per key head. Every dot product and
// every weighted sum is the same chain of float32 operations in the same order as in the first kernels, so the
// results are bitwise the same; what changes is how many chains a thread carries. A thread of the first kernels
// loads 13 operands for 12 multiply-adds; here it loads PT + 12 for 12 * PT.
//   HOUSHO_ATTN_KERNEL=v1 selects the first kernels.
template <int PT>
__global__ void k_attn_scores_rt(const float * q, KvPoolDev kv, int attn_index, const int * slots, const int * vis, const int * nvis, int max_vis, int hd, int n_head,
                                 float kq_scale, float * sc) {
    constexpr int PK = 12;
    extern __shared__ float qs[]; // [PK][hd]
    const int kvh = blockIdx.y, t = blockIdx.z, n = nvis[t];
    if ((int) (blockIdx.x * blockDim.x) * PT >= n) return;
    const float * qt = q + ((size_t) t * n_head + (size_t) kvh * PK) * hd;
    for (int i = threadIdx.x; i < PK * hd; i += blockDim.x) qs[i] = qt[i];
    __syncthreads();
    const int j0 = (blockIdx.x * blockDim.x + threadIdx.x) * PT;
    if (j0 >= n) return;
    const __half * kp[PT];
    const int slot = slots[t];
    for (int m = 0; m < PT; ++m) {
        const int p = vis[(size_t) t * max_vis + min(j0 + m, n - 1)];   // positions past the end repeat the last one and are not stored
        const int page = kv.table[(size_t) slot * kv.max_pages_per_seq + p / kv.page_len];
        kp[m] = (const __half *) kv.k + (((size_t) page * kv.n_attn + attn_index) * kv.page_len + p % kv.page_len) * kv.kv_width + (size_t) kvh * hd;
    }
    float dot[PT][PK];
    for (int m = 0; m < PT; ++m)
        for (int h = 0; h < PK; ++h) dot[m][h] = 0.0f;
    for (int i = 0; i < hd; ++i) {
        float kval[PT];
        for (int m = 0; m < PT; ++m) kval[m] = __half2float(kp[m][i]);
        for (int h = 0; h < PK; ++h) {
            const float qv = qs[h * hd + i];
            for (int m = 0; m < PT; ++m) dot[m][h] += qv * kval[m];
        }
    }
    for (int m = 0; m < PT; ++m) {
        if (j0 + m >= n) break;
        for (int h = 0; h < PK; ++h) sc[((size_t) t * n_head + kvh * PK + h) * max_vis + j0 + m] = dot[m][h] * kq_scale;
    }
}

template <int NI>
__global__ void k_attn_out_part_rt(const float * wgt, KvPoolDev kv, int attn_index, const int * slots, const int * vis, const int * nvis, int max_vis, int hd, int n_head,
                                   int n_chunk, float * part) {
    constexpr int CH = 128, PK = 12;
    __shared__ float ws[PK * CH];
    __shared__ unsigned int rows[CH];
    const int kvh = blockIdx.x, c = blockIdx.y, t = blockIdx.z, i0 = threadIdx.x * NI, n = nvis[t];
    const int jb = c * kAttnChunk, je = min(n, jb + kAttnChunk);
    float acc[NI][PK];
    for (int m = 0; m < NI; ++m)
        for (int h = 0; h < PK; ++h) acc[m][h] = 0.0f;
    if (jb < je) {
        const float * wt = wgt + ((size_t) t * n_head + (size_t) kvh * PK) * max_vis;
        const int slot = slots[t];
        const __half * vbase = (const __half *) kv.v + (size_t) kvh * hd + i0;
        for (int j0 = jb; j0 < je; j0 += CH) {
            const int m_ = min(CH, je - j0);
            __syncthreads();
            for (int u = threadIdx.x; u < PK * CH; u += blockDim.x) {
                const int h = u / CH, j = u % CH;
                ws[u] = j < m_ ? wt[(size_t) h * max_vis + j0 + j] : 0.0f;
            }
            for (int j = threadIdx.x; j < m_; j += blockDim.x) {
                const int p = vis[(size_t) t * max_vis + j0 + j];
                const int page = kv.table[(size_t) slot * kv.max_pages_per_seq + p / kv.page_len];
                rows[j] = (unsigned int) (((size_t) page * kv.n_attn + attn_index) * kv.page_len + p % kv.page_len);
            }
            __syncthreads();
            for (int j = 0; j < m_; ++j) {
                const __half * vp = vbase + (size_t) rows[j] * kv.kv_width;
                float v[NI];
                for (int m = 0; m < NI; ++m) v[m] = __half2float(vp[m]);
                for (int h = 0; h < PK; ++h) {
                    const float w = ws[h * CH + j];
                    for (int m = 0; m < NI; ++m) acc[m][h] += w * v[m];
                }
            }
        }
    }
    for (int m = 0; m < NI; ++m)
        for (int h = 0; h < PK; ++h) part[(((size_t) t * n_chunk + c) * n_head + kvh * PK + h) * hd + i0 + m] = acc[m][h];
}

// The indexer in two stages, for steps given as runs. The pooled, normalized and rotated key of a position block
// depends on the sequence and the block only, so it is formed once per run (k_idx_pool, the arithmetic of
// k_idx_score) and not once per token; k_idx_score_run then forms each token's score from it with the same
// chain of operations as k_idx_score, one thread per (token, block). Results are bitwise those of k_idx_score.
__global__ void k_run_of(const int * start, const int * len, int * run_of) {
    const int r = blockIdx.x;
    for (int j = threadIdx.x; j < len[r]; j += blockDim.x) run_of[start[r] + j] = r;
}

__global__ void k_idx_pool(KvPoolDev kv, int attn_index, const int * slots, const int * pos, const int * start, const int * len, int r, int budget, const float * knorm,
                           int n_rot, float theta_scale, float eps, int nb_max, float * pooled) {
    __shared__ double sh[256];
    __shared__ float xs[256];
    const int b = blockIdx.x, run = blockIdx.y, i = threadIdx.x, dim = blockDim.x;
    const int last = start[run] + len[run] - 1;
    const int n = pos[last] + 1;                                 // positions ascend within a run
    if (n <= budget || b >= n / r) return;
    const int slot = slots[last];
    float v = 0.0f;
    for (int m = 0; m < r; ++m) {
        const int p = b * r + m;
        const int page = kv.table[(size_t) slot * kv.max_pages_per_seq + p / kv.page_len];
        v = __fadd_rn(v, __half2float(((const __half *) kv.idx)[(((size_t) page * kv.n_attn + attn_index) * kv.page_len + p % kv.page_len) * kv.idx_width + i]));
    }
    v = __fmul_rn(v, 1.0f / (float) r);
    const double sum = block_sum((double) v * v, sh);
    const float scale = 1.0f / sqrtf((float) (sum / dim) + eps);
    xs[i] = __fmul_rn(__fmul_rn(v, scale), knorm[i]);
    __syncthreads();
    float out = xs[i];
    const int half = n_rot / 2;
    if (i < n_rot) {
        const int lo = i < half ? i : i - half;
        float x0 = xs[lo], x1 = xs[lo + half];
        rope_pair(x0, x1, lo, theta_scale, b * r);
        out = i < half ? x0 : x1;
    }
    pooled[((size_t) run * nb_max + b) * dim + i] = out;
}

__global__ void k_idx_score_run(const float * iq, const float * pooled, const int * run_of, const int * pos, int r, int budget, int idx_heads, int dim, int nb_max,
                                float * score) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    const int n = pos[t] + 1;
    if (n <= budget || b >= n / r) return;
    const float * q = iq + (size_t) t * idx_heads * dim;
    const float * ps = pooled + ((size_t) run_of[t] * nb_max + b) * dim;
    float sc = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        float dot = 0.0f;
        for (int j = 0; j < dim; ++j) dot = __fadd_rn(dot, __fmul_rn(q[h * dim + j], ps[j]));
        sc = __fadd_rn(sc, fmaxf(dot, 0.0f));
    }
    score[(size_t) t * nb_max + b] = sc;
}

// 0: first kernels; otherwise positions per thread of the tiled score kernel (4 or 8)
static int g_attn_tile = -1;
static int attn_tile() {
    if (g_attn_tile < 0) {
        const char * e = getenv("HOUSHO_ATTN_KERNEL");
        g_attn_tile = !e ? 4 : !strcmp(e, "v1") ? 0 : !strcmp(e, "tiled8") ? 8 : 4;
    }
    return g_attn_tile;
}
void set_attn_kernel(int tile) { g_attn_tile = tile == 8 ? 8 : tile == 4 ? 4 : 0; }

__global__ void k_attn_out_sum(const float * part, int n_chunk, int n_head, int hd, const float * gate, __half * atth) {
    const int head = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    float acc = 0.0f;
    for (int c = 0; c < n_chunk; ++c) acc += part[(((size_t) t * n_chunk + c) * n_head + head) * hd + i];
    const size_t at = ((size_t) t * n_head + head) * hd + i;
    atth[at] = __float2half(acc * sigmoidf(gate[at]));
}

static int idx_bucket() {
    static const int bucket = [] { const char * e = getenv("HOUSHO_IDX_BUCKET"); return e ? std::max(1, atoi(e)) : 1; }();
    return bucket;
}
// Everything in attn_forward's launches that depends on the longest position of the step (the rest depends on the
// number of tokens and runs). attn_forward takes its grid sizes from here, and a captured step is reused only for
// steps with the same values.
// ---- measurement only (attn_stats_enable): what the attention kernels of a call are about to read
static bool g_attn_stats_on = false;
static AttnStats g_attn_stats;
void attn_stats_enable(bool on) { g_attn_stats_on = on; }
bool attn_measuring() { return g_attn_stats_on; }
AttnStats attn_stats_take() { AttnStats r = g_attn_stats; g_attn_stats = AttnStats(); return r; }
// path: 0 every position attended (no indexer), 1 indexer keys pooled once per run, 2 pooled per token
static void attn_stats_collect(const AttnLayerW & w, const AttnWs & a, const KvPoolDev & kv, const int * d_slots, const int * d_pos, int T, int path) {
    cudaDeviceSynchronize();
    std::vector<int> vis((size_t) T * a.max_vis), nvis(T), slots(T), pos(T);
    cudaMemcpy(nvis.data(), a.nvis, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(vis.data(), a.vis, vis.size() * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(slots.data(), d_slots, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(pos.data(), d_pos, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost);
    AttnStats & st = g_attn_stats;
    st.calls++, st.rows += T;
    (path == 0 ? st.calls_dense : path == 1 ? st.calls_pooled_per_run : st.calls_per_token)++;
    const int budget = w.top_k + w.ratio - 1;
    std::vector<char> seen, seen_page;
    for (int t = 0; t < T; ++t) {
        const bool first = t == 0 || slots[t] != slots[t - 1];   // the tokens of a sequence are consecutive in a step
        const bool last = t == T - 1 || slots[t + 1] != slots[t];
        if (first) seen.assign(seen.size(), 0), seen_page.assign(seen_page.size(), 0);
        const int * v = &vis[(size_t) t * a.max_vis];
        const int n = nvis[t];
        st.attended += n;
        if ((int) seen.size() < pos[t] + 1) seen.resize((size_t) pos[t] + 1, 0), seen_page.resize((size_t) pos[t] / kv.page_len + 1, 0);
        for (int j = 0; j < n; ++j) {
            if (!seen[v[j]]) seen[v[j]] = 1, st.distinct++;
            if (!seen_page[v[j] / kv.page_len]) seen_page[v[j] / kv.page_len] = 1, st.distinct_pages++;
        }
        if (!first) {                                            // both lists ascend
            const int * u = v - a.max_vis;
            const int m = nvis[t - 1];
            long common = 0;
            for (int i = 0, j = 0; i < m && j < n;) {
                if (u[i] == v[j]) ++common, ++i, ++j;
                else if (u[i] < v[j]) ++i;
                else ++j;
            }
            st.pairs++, st.pair_common += common, st.pair_attended += n;
        }
        if (path != 0 && pos[t] + 1 > budget) {
            const long nb = (pos[t] + 1) / w.ratio;
            st.idx_rows++, st.idx_blocks += nb;
            if (path == 2 || last) st.idx_pooled += nb;          // the run's keys are pooled as far as its last token reaches
        }
    }
}

AttnShape attn_shape(const AttnLayerW & w, const AttnWs & a, int max_pos) {
    AttnShape sh;
    const int budget = w.top_k + w.ratio - 1;
    sh.dense = max_pos + 1 <= budget;
    sh.nb_now = sh.dense ? 0 : std::min(a.nb_max, ((max_pos + 1) / w.ratio + idx_bucket() - 1) / idx_bucket() * idx_bucket());
    sh.vis_now = std::min(max_pos + 1, a.max_vis);
    sh.vis512 = (sh.vis_now + 511) / 512;
    sh.n_chunk = std::min(a.n_chunk, (sh.vis_now + kAttnChunk - 1) / kAttnChunk);
    return sh;
}

void attn_forward(const AttnLayerW & w, LayerWs & s, AttnWs & a, const KvPoolDev & kv, const int * d_slots, const int * d_pos, float * d_res, int T, int max_pos,
                  const Runs * runs) {
    const AttnShape sh = attn_shape(w, a, max_pos);
    if (T > s.max_tokens || T > a.max_tokens) throw std::runtime_error("attn_forward: more tokens than the workspace holds");
    const int d = w.d, hd = w.head_dim, per_kv = w.n_head / w.n_head_kv;
    const float theta_scale = powf(w.freq_base, -2.0f / (float) w.n_rot);
    mixer(w.mix_attn, w, s, d_res, T);
    q8_forward(w.wq, s.curh, T, a.qfull);
    q8_forward(w.wk, s.curh, T, a.kcur);
    q8_forward(w.wv, s.curh, T, a.vcur);
    k_dot<<<dim3(w.idx_dim, T), 256, 0, hs()>>>(w.idx_k, s.cur, d, a.ik);
    k_attn_prep<<<dim3(w.n_head, T), hd, 0, hs()>>>(0, a.qfull, w.q_norm, d_pos, d_slots, kv, w.attn_index, hd, w.n_rot, theta_scale, w.eps, a.q, a.qgate, nullptr, nullptr);
    k_attn_prep<<<dim3(w.n_head_kv, T), hd, 0, hs()>>>(1, a.kcur, w.k_norm, d_pos, d_slots, kv, w.attn_index, hd, w.n_rot, theta_scale, w.eps, nullptr, nullptr, a.vcur, a.ik);
    // which positions are attended
    const int budget = w.top_k + w.ratio - 1;
    if (max_pos + 1 <= budget) {
        k_vis_all<<<dim3((a.max_vis + 255) / 256, T), 256, 0, hs()>>>(d_pos, a.max_vis, a.vis, a.nvis);
    } else {
        if ((max_pos + 1) / w.ratio > a.nb_max) throw std::runtime_error("attn_forward: sequence longer than the workspace allows");
        k_dot<<<dim3(w.idx_heads * w.idx_dim, T), 256, 0, hs()>>>(w.idx_q, s.cur, d, a.iqraw);
        k_attn_prep<<<dim3(w.idx_heads, T), w.idx_dim, 0, hs()>>>(2, a.iqraw, w.idx_q_norm, d_pos, d_slots, kv, w.attn_index, w.idx_dim, w.n_rot, theta_scale, w.eps, a.iq, nullptr,
                                                         nullptr, nullptr);
        // HOUSHO_IDX_BUCKET=n: the grids of the indexer kernels are rounded up to n position blocks, so that their size
        // changes every n * ratio positions instead of every ratio (a captured step then stays valid that long). The
        // blocks beyond a token's own count return at once, as they do for the shorter sequences of a mixed step.
        const int nb_now = sh.nb_now;
        if (runs && a.pooled && runs->n <= a.max_runs && w.idx_dim <= 256 && attn_tile()) {
            k_run_of<<<runs->n, 256, 0, hs()>>>(runs->start, runs->len, a.run_of);
            k_idx_pool<<<dim3(nb_now, runs->n), w.idx_dim, 0, hs()>>>(kv, w.attn_index, d_slots, d_pos, runs->start, runs->len, w.ratio, budget, w.idx_k_norm, w.n_rot, theta_scale,
                                                           w.eps, a.nb_max, a.pooled);
            k_idx_score_run<<<dim3((nb_now + 127) / 128, T), 128, 0, hs()>>>(a.iq, a.pooled, a.run_of, d_pos, w.ratio, budget, w.idx_heads, w.idx_dim, a.nb_max, a.score);
        } else
        k_idx_score<<<dim3(nb_now, T), w.idx_dim, 0, hs()>>>(a.iq, kv, w.attn_index, d_slots, d_pos, w.ratio, budget, w.idx_heads, w.idx_k_norm, w.n_rot, theta_scale,
                                                                    w.eps, a.nb_max, a.score);
        k_idx_select<<<T, 1024, 0, hs()>>>(a.score, d_pos, w.ratio, budget, w.top_k / w.ratio, a.nb_max, a.max_vis, a.vis, a.nvis);
    }
    if (g_attn_stats_on)
        attn_stats_collect(w, a, kv, d_slots, d_pos, T, max_pos + 1 <= budget ? 0 : runs && a.pooled && runs->n <= a.max_runs && w.idx_dim <= 256 && attn_tile() ? 1 : 2);
    const int tile = per_kv == 12 && hd % 4 == 0 && a.part ? attn_tile() : 0;
    // blocks only as far as the longest context of this step reaches
    const int vis_now = sh.vis_now;
    if (tile == 8)
        k_attn_scores_rt<8><<<dim3((vis_now + 128 * 8 - 1) / (128 * 8), w.n_head_kv, T), 128, (size_t) per_kv * hd * sizeof(float), hs()>>>(
            a.q, kv, w.attn_index, d_slots, a.vis, a.nvis, a.max_vis, hd, w.n_head, 1.0f / sqrtf((float) hd), a.sc);
    else if (tile == 4)
        k_attn_scores_rt<4><<<dim3((vis_now + 128 * 4 - 1) / (128 * 4), w.n_head_kv, T), 128, (size_t) per_kv * hd * sizeof(float), hs()>>>(
            a.q, kv, w.attn_index, d_slots, a.vis, a.nvis, a.max_vis, hd, w.n_head, 1.0f / sqrtf((float) hd), a.sc);
    else
    k_attn_scores<<<dim3((a.max_vis + 255) / 256, w.n_head_kv, T), 256, (size_t) per_kv * hd * sizeof(float), hs()>>>(
        a.q, kv, w.attn_index, d_slots, a.vis, a.nvis, a.max_vis, hd, per_kv, w.n_head, 1.0f / sqrtf((float) hd), a.sc);
    k_attn_softmax<<<dim3(w.n_head, T), 256, 0, hs()>>>(a.sc, a.nvis, a.max_vis);
    if (a.part) {
        // only as many chunks as the longest context of this step needs
        const int n_chunk = sh.n_chunk;
        if (tile) k_attn_out_part_rt<4><<<dim3(w.n_head_kv, n_chunk, T), hd / 4, 0, hs()>>>(a.sc, kv, w.attn_index, d_slots, a.vis, a.nvis, a.max_vis, hd, w.n_head, n_chunk, a.part);
        else
        k_attn_out_part<<<dim3(w.n_head_kv, n_chunk, T), hd, 0, hs()>>>(a.sc, kv, w.attn_index, d_slots, a.vis, a.nvis, a.max_vis, hd, per_kv, w.n_head, n_chunk, a.part);
        k_attn_out_sum<<<dim3(w.n_head, T), hd, 0, hs()>>>(a.part, n_chunk, w.n_head, hd, a.qgate, (__half *) a.atth);
    } else {
        k_attn_out<<<dim3(w.n_head_kv, T), hd, 0, hs()>>>(a.sc, kv, w.attn_index, d_slots, a.vis, a.nvis, a.max_vis, hd, per_kv, w.n_head, a.qgate, (__half *) a.atth);
    }
    q8_forward(w.wo, a.atth, T, s.block);
    k_combine<<<dim3((d + 255) / 256, w.hc, T), 256, 0, hs()>>>(d_res, s.block, s.inject, w.hc, d);
    ffn_part(w, s, d_res, T);
    ck(cudaGetLastError(), "attn_forward");
}

namespace {
} // namespace

RecLayerW rec_upload(const Gguf & g, const QwenConfig & c, int layer) {
    if (!c.is_recurrent[layer]) throw std::runtime_error("rec_upload: not a recurrent layer");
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
    st.stride_conv = (size_t) (w.K - 1) * w.cd() * 4, st.stride_s = (size_t) w.Hv * w.Sd * w.Sd * 4;
    st.conv = dalloc<float>(nc, st.bytes);
    st.s = dalloc<float>(ns, st.bytes);
    ck(cudaMemset(st.conv, 0, nc * 4), "memset");
    ck(cudaMemset(st.s, 0, ns * 4), "memset");
    return st;
}

LayerWs layer_workspace(const QwenConfig & c, const MoeWeights & moe, int max_tokens) {
    LayerWs s;
    s.max_tokens = max_tokens;
    s.run_start = dalloc<int>(max_tokens, s.bytes);
    s.run_len = dalloc<int>(max_tokens, s.bytes);
    const size_t T = max_tokens, hcd = c.hc_dim(), d = c.n_embd, vd = std::max(c.value_dim(), c.n_head * c.head_dim), cd = c.conv_dim();
    s.xn = dalloc<float>(T * hcd, s.bytes);
    s.xnh = dalloc<__half>(T * hcd, s.bytes);
    s.lo = dalloc<float>(T * c.hc_low_rank, s.bytes);
    s.loh = dalloc<__half>(T * c.hc_low_rank, s.bytes);
    s.gate = dalloc<float>(T * hcd, s.bytes);
    s.cur = dalloc<float>(T * d, s.bytes);
    s.curh = dalloc<__half>(T * d, s.bytes);
    s.inject = dalloc<float>(T * c.hc, s.bytes);
    s.qkv = dalloc<float>(T * cd, s.bytes);
    s.z = dalloc<float>(T * vd, s.bytes);
    s.alpha = dalloc<float>(T * c.ssm_rank, s.bytes);
    s.beta = dalloc<float>(T * c.ssm_rank, s.bytes);
    s.o = dalloc<float>(T * vd, s.bytes);
    s.oh = dalloc<__half>(T * vd, s.bytes);
    s.block = dalloc<float>(T * d, s.bytes);
    s.sup = dalloc<float>(T * c.n_ff_shexp, s.bytes);
    s.sgt = dalloc<float>(T * c.n_ff_shexp, s.bytes);
    s.suph = dalloc<__half>(T * c.n_ff_shexp, s.bytes);
    s.sdn = dalloc<float>(T * d, s.bytes);
    s.sg = dalloc<float>(T, s.bytes);
    s.moe_y = dalloc<float>(T * d, s.bytes);
    s.ple_a = dalloc<float>(T * hcd, s.bytes);
    s.ple_b = dalloc<float>(T * hcd, s.bytes);
    s.embh = dalloc<__half>(T * d, s.bytes);
    s.moe = moe_workspace(moe, max_tokens);
    s.bytes += s.moe.bytes;
    return s;
}

// Chunked delta rule for runs: off unless HOUSHO_GDN_CHUNK=<2..32> is set or set_gdn_chunk() is called.
static const int kChunkRuns = 16;
static int g_gdn_chunk = -1;
static int gdn_chunk() {
    if (g_gdn_chunk < 0) {
        const char * e = getenv("HOUSHO_GDN_CHUNK");
        const int v = e ? atoi(e) : 0;
        g_gdn_chunk = v < 2 ? 0 : std::min(v, 32);
    }
    return g_gdn_chunk;
}

static int gdn_direct_min() {
    static const int v = getenv("HOUSHO_GDN_DIRECT") ? atoi(getenv("HOUSHO_GDN_DIRECT")) : 0;
    return v;
}
static bool Sd_check(const RecLayerW & w) { return w.Sd > 128 || w.K > 9; }

void set_gdn_chunk(int c) { g_gdn_chunk = c < 2 ? 0 : std::min(c, 32); }

void rec_forward(const RecLayerW & w, LayerWs & s, RecState & st, const int * d_slots, float * d_res, int T) {
    k_trivial_runs<<<(T + 255) / 256, 256, 0, hs()>>>(s.run_start, s.run_len, T);
    rec_forward(w, s, st, Runs{T, s.run_start, s.run_len, d_slots}, d_res, T);
}

void rec_forward(const RecLayerW & w, LayerWs & s, RecState & st, const Runs & runs, float * d_res, int T) {
    if (Sd_check(w)) throw std::runtime_error("rec_forward: state dimension beyond the kernel limit");
    if (T > s.max_tokens) throw std::runtime_error("rec_forward: more tokens than the workspace holds");
    const int d = w.d, cd = w.cd(), Sd = w.Sd;
    // ---- delta-net
    mixer(w.mix_attn, w, s, d_res, T);
    q8_forward(w.qkv, s.curh, T, s.qkv);
    q8_forward(w.zgate, s.curh, T, s.z);
    k_dot<<<dim3(w.Hv, T), 256, 0, hs()>>>(w.alpha, s.cur, d, s.alpha);
    k_dot<<<dim3(w.Hv, T), 256, 0, hs()>>>(w.beta, s.cur, d, s.beta);
    k_gdn_conv<<<dim3((cd + 255) / 256, runs.n), 256, 0, hs()>>>(s.qkv, st.conv, st.stride_conv, w.conv, runs.start, runs.len, runs.buf, cd, w.K);
    k_l2<<<dim3(2 * w.Hk, T), Sd, 0, hs()>>>(s.qkv, cd, Sd, w.eps);
    if (st.sim) {
        // experiments: rounding of the stored state per buffer; single tokens only
        if (runs.n != T) throw std::runtime_error("rec_forward: state rounding experiments need one token per sequence");
        k_gdn_update<<<dim3(w.Hv, T), Sd, 0, hs()>>>(s.qkv, s.alpha, s.beta, w.dt, w.a, st.s, st.stride_s, st.half ? 1 : 0, st.sim, runs.buf, Sd, w.Hk, w.Hv, s.o);
    } else if (gdn_chunk() > 0 && runs.n <= kChunkRuns && T >= 4 * runs.n) {
        // few long runs (prefill of a few sequences): the chunked form uses threads the token-by-token form leaves idle
        static float * ws = nullptr;      // 2 * C * Sd floats per (run, head); allocated once
        if (!ws) ck(cudaMalloc(&ws, (size_t) kChunkRuns * w.Hv * 2 * 32 * Sd * sizeof(float)), "cudaMalloc gdn chunk workspace");
        k_gdn_update_chunk<<<dim3(w.Hv, runs.n), 512, 0, hs()>>>(s.qkv, s.alpha, s.beta, w.dt, w.a, st.s, st.stride_s, st.half ? 1 : 0, runs.start, runs.len, runs.buf, Sd, w.Hk,
                                                        w.Hv, gdn_chunk(), ws, s.o);
    } else if (gdn_direct_min() > 0 && runs.n == T && T >= gdn_direct_min()) {
        // HOUSHO_GDN_DIRECT=<n>: with n or more sequences, all single tokens, the kernel that reads and writes the state in
        // global memory without a thread-local copy (bit-equal state and output in the micro-benchmark). Default: off.
        k_gdn_update<<<dim3(w.Hv, T), Sd, 0, hs()>>>(s.qkv, s.alpha, s.beta, w.dt, w.a, st.s, st.stride_s, st.half ? 1 : 0, nullptr, runs.buf, Sd, w.Hk, w.Hv, s.o);
    } else {
        k_gdn_update_run<<<dim3(w.Hv, runs.n), Sd, 0, hs()>>>(s.qkv, s.alpha, s.beta, w.dt, w.a, st.s, st.stride_s, st.half ? 1 : 0, runs.start, runs.len, runs.buf, Sd, w.Hk, w.Hv,
                                                     s.o);
    }
    k_gdn_gate<<<dim3(w.Hv, T), Sd, 0, hs()>>>(s.o, s.z, w.norm, Sd, w.Hv, w.eps, (__half *) s.oh);
    q8_forward(w.out, s.oh, T, s.block);
    k_combine<<<dim3((d + 255) / 256, w.hc, T), 256, 0, hs()>>>(d_res, s.block, s.inject, w.hc, d);
    ffn_part(w, s, d_res, T);
    ck(cudaGetLastError(), "rec_forward");
}

// ---- micro-benchmark entry: see layer.h
const char * gdn_update_bench_name(int variant) {
    static const char * names[] = {"run (engine): column copied to thread-local memory", "direct: state read twice from global memory, no local copy"};
    return variant >= 0 && variant < 2 ? names[variant] : nullptr;
}
void gdn_update_bench(int variant, const GdnBenchArgs & a) {
    if (variant == 0)
        k_gdn_update_run<<<dim3(a.Hv, a.n), a.Sd, 0, hs()>>>(a.co, a.alpha, a.beta, a.dt, a.a, a.state, a.stride, a.half, a.run_start, a.run_len, a.run_buf, a.Sd, a.Hk, a.Hv, a.o);
    else if (variant == 1)
        k_gdn_update<<<dim3(a.Hv, a.n), a.Sd, 0, hs()>>>(a.co, a.alpha, a.beta, a.dt, a.a, a.state, a.stride, a.half, nullptr, a.run_buf, a.Sd, a.Hk, a.Hv, a.o);
    else throw std::runtime_error("gdn_update_bench: no such variant");
}
void attn_score_bench(int tile, const AttnScoreBenchArgs & a) {
    const int per_kv = a.n_head / a.n_head_kv;
    const float scale = 1.0f / sqrtf((float) a.hd);
    if (tile && per_kv != 12) throw std::runtime_error("attn_score_bench: the tiled kernels need 12 query heads per key head");
    if (tile == 8)
        k_attn_scores_rt<8><<<dim3((a.vis_now + 128 * 8 - 1) / (128 * 8), a.n_head_kv, a.T), 128, (size_t) per_kv * a.hd * sizeof(float), hs()>>>(
            a.q, a.kv, a.attn_index, a.slots, a.vis, a.nvis, a.max_vis, a.hd, a.n_head, scale, a.sc);
    else if (tile == 4)
        k_attn_scores_rt<4><<<dim3((a.vis_now + 128 * 4 - 1) / (128 * 4), a.n_head_kv, a.T), 128, (size_t) per_kv * a.hd * sizeof(float), hs()>>>(
            a.q, a.kv, a.attn_index, a.slots, a.vis, a.nvis, a.max_vis, a.hd, a.n_head, scale, a.sc);
    else if (tile == 0)
        k_attn_scores<<<dim3((a.max_vis + 255) / 256, a.n_head_kv, a.T), 256, (size_t) per_kv * a.hd * sizeof(float), hs()>>>(
            a.q, a.kv, a.attn_index, a.slots, a.vis, a.nvis, a.max_vis, a.hd, per_kv, a.n_head, scale, a.sc);
    else throw std::runtime_error("attn_score_bench: no such kernel");
}

} // namespace housho::native::cuda
