#include "housho/native/cuda/glimmer_i4.h"

#include <cstdio>
#include <stdexcept>
#include <string>

namespace housho::native::cuda {

namespace {

using bf16 = __nv_bfloat16;

void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// Word index of the 4 k-steps (one uint4) of lane `lane` in block `kb` of slab `rs`.
__host__ __device__ inline size_t vec_index(int rs, int kb, int KB, int lane) { return ((size_t) rs * KB + kb) * 32 + lane; }

// ---- quantiser: one warp per (row, group) -----------------------------------------------------------------------

constexpr int NCAND = 16;

__global__ void k_quant(const bf16 * w, int out, int in, int group, uint32_t * q, __half * scale, uint8_t * zero) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    const int NG = in / group, KB = in / 64;
    const long task = warp;
    if (task >= (long) out * NG) return;
    const int row = (int) (task / NG), grp = (int) (task % NG);
    const int per = group / 32;                    // elements per lane: 4 (group 128) or 2 (group 64)
    float v[4];
    const bf16 * src = w + (size_t) row * in + (size_t) grp * group + lane * per;
    float mn = INFINITY, mx = -INFINITY;
    for (int i = 0; i < per; ++i) {
        v[i] = __bfloat162float(src[i]);
        mn = fminf(mn, v[i]);
        mx = fmaxf(mx, v[i]);
    }
    for (int o = 16; o > 0; o >>= 1) {
        mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, o));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    }
    mn = fminf(mn, 0.f);
    mx = fmaxf(mx, 0.f);

    float best_err = INFINITY, best_s = 1.f;
    int best_z = 0;
    for (int c = 0; c < NCAND; ++c) {
        const float shrink = 1.0f - 0.03f * c;
        const float lo = mn * shrink, hi = mx * shrink;
        float s = (hi - lo) / 15.0f;
        if (!(s > 1e-30f)) s = 1e-30f;
        s = __half2float(__float2half(s));          // the scale is stored as float16
        if (s == 0.f) s = 6e-8f;
        const int z = (int) fminf(fmaxf(rintf(-lo / s), 0.f), 15.f);
        float err = 0.f;
        for (int i = 0; i < per; ++i) {
            const int qq = (int) fminf(fmaxf(rintf(v[i] / s) + z, 0.f), 15.f);
            const float d = v[i] - (float) (qq - z) * s;
            err += d * d;
        }
        for (int o = 16; o > 0; o >>= 1) err += __shfl_xor_sync(0xffffffffu, err, o);
        if (err < best_err) best_err = err, best_s = s, best_z = z;
    }

    const int rs = row >> 4, rr = row & 15, half = rr >> 3, g = rr & 7;
    for (int i = 0; i < per; ++i) {
        const int k = grp * group + lane * per + i;
        const int qq = (int) fminf(fmaxf(rintf(v[i] / best_s) + best_z, 0.f), 15.f);
        const int kb = k >> 6, kr = k & 63, ks = kr >> 4, kk = kr & 15;
        const int hi = kk >> 3, t = (kk & 7) >> 1, e = kk & 1;
        const int l = g * 4 + t, reg = half + 2 * hi;
        atomicOr(&q[vec_index(rs, kb, KB, l) * 4 + ks], (uint32_t) qq << (4 * reg + 16 * e));
    }
    if (lane == 0) {
        const size_t at = ((size_t) rs * NG + grp) * 16 + rr;
        scale[at] = __float2half(best_s);
        zero[at] = (uint8_t) best_z;
    }
}

// ---- dequantiser to bf16 ----------------------------------------------------------------------------------------

__global__ void k_dequant(const uint4 * q, const __half * scale, const uint8_t * zero, int out, int in, int group, bf16 * w) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int KB = in / 64, NG = in / group;
    if (i >= (size_t) (out / 16) * KB * 32) return;
    const int lane = (int) (i % 32), kb = (int) ((i / 32) % KB), rs = (int) (i / 32 / KB);
    const int g = lane >> 2, t = lane & 3;
    const int grp = (kb * 64) / group;
    const uint4 word = q[i];
    const uint32_t ws[4] = {word.x, word.y, word.z, word.w};
    for (int ks = 0; ks < 4; ++ks) {
        for (int reg = 0; reg < 4; ++reg) {
            const int half = reg & 1, hi = reg >> 1;
            const int rr = half * 8 + g;
            const size_t at = ((size_t) rs * NG + grp) * 16 + rr;
            const float s = __half2float(scale[at]);
            const int z = zero[at];
            const int q0 = (ws[ks] >> (4 * reg)) & 15, q1 = (ws[ks] >> (4 * reg + 16)) & 15;
            const int row = rs * 16 + rr, col = kb * 64 + ks * 16 + hi * 8 + 2 * t;
            *(__nv_bfloat162 *) &w[(size_t) row * in + col] = __floats2bfloat162_rn((float) (q0 - z) * s, (float) (q1 - z) * s);
        }
    }
}

// ---- fused GEMM --------------------------------------------------------------------------------------------------

struct Stage {
    uint4 w;
    float s0, s8;          // scale of the rows g and g+8 of the slab
    uint32_t z0, z8;       // bf16 pair (128 + zero) of the rows g and g+8
};

__device__ __forceinline__ uint32_t dq(uint32_t x, int shift, uint32_t zz) {
    // two codes (nibble at `shift` and the one 16 bits above) -> bf16 pair 128+code, minus 128+zero: exact integers
    uint32_t v = ((x >> shift) & 0x000F000Fu) | 0x43004300u;
    __nv_bfloat162 r = __hsub2(*(__nv_bfloat162 *) &v, *(__nv_bfloat162 *) &zz);
    return *(uint32_t *) &r;
}

__device__ __forceinline__ void mma16816(float * c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp_async16(void * smem, const void * gmem) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(a), "l"(gmem));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

constexpr int XS_STRIDE = 72;  // bf16 per staged activation row (64 + 8: no bank conflicts)

// Each warp of a slab takes U consecutive 64-column blocks per iteration; one iteration therefore covers KP*U blocks, and
// the activations of the next iteration are fetched (cp.async) while the current one is computed.
template <int R, int NT, int KP, int U, int DEPTH>
__global__ void __launch_bounds__(32 * R * KP) k_gemm(const uint4 * __restrict__ wq, const __half * __restrict__ scale,
                                                      const uint8_t * __restrict__ zero, const bf16 * __restrict__ x, int in, int n, int out,
                                                      int group, float * __restrict__ y) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    bf16 * xs = (bf16 *) smem_raw;                       // [2][KP*U][NT*8][XS_STRIDE]
    float * red = (float *) smem_raw;                    // reused after the loop: [R][KP-1][NT*4][32]
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int kp = warp % KP, sl = warp / KP;
    const int g = lane >> 2, t = lane & 3;
    const int rs = blockIdx.x * R + sl;
    const int KB = in / 64, NG = in / group, iters = KB / (KP * U);
    constexpr int KQ = KP * U;

    auto fetch = [&](int it, int u) {
        Stage s;
        const int kb = it * KQ + kp * U + u;
        s.w = wq[vec_index(rs, kb, KB, lane)];
        const size_t at = ((size_t) rs * NG + (kb * 64) / group) * 16;
        s.s0 = __half2float(scale[at + g]);
        s.s8 = __half2float(scale[at + g + 8]);
        s.z0 = (0x4300u | zero[at + g]) * 0x00010001u;
        s.z8 = (0x4300u | zero[at + g + 8]) * 0x00010001u;
        return s;
    };

    float tot[NT][4];
    for (int j = 0; j < NT; ++j) tot[j][0] = tot[j][1] = tot[j][2] = tot[j][3] = 0.f;

    // activations of iteration `it` -> buffer `buf`: KQ blocks of 64 columns for the tokens below n (the rows past n are
    // zeroed once, below, and never written)
    const size_t buf_elems = (size_t) KQ * NT * 8 * XS_STRIDE;
    auto stage_x = [&](int it, int buf) {
        for (int idx = tid; idx < KQ * NT * 8 * 8; idx += blockDim.x) {
            const int kq = idx / (NT * 8 * 8), rem = idx % (NT * 8 * 8), tok = rem / 8, c = rem % 8;
            if (tok < n)
                cp_async16(xs + buf * buf_elems + ((size_t) kq * NT * 8 + tok) * XS_STRIDE + c * 8,
                           x + (size_t) tok * in + (size_t) (it * KQ + kq) * 64 + c * 8);
        }
    };
    for (int idx = tid; idx < 2 * KQ * NT * 8 * 8; idx += blockDim.x) {
        const int buf = idx / (KQ * NT * 8 * 8), r = idx % (KQ * NT * 8 * 8), kq = r / (NT * 8 * 8), rem = r % (NT * 8 * 8);
        const int tok = rem / 8, c = rem % 8;
        if (tok >= n) *(uint4 *) (xs + buf * buf_elems + ((size_t) kq * NT * 8 + tok) * XS_STRIDE + c * 8) = make_uint4(0, 0, 0, 0);
    }
    stage_x(0, 0);
    cp_async_commit();

    Stage st[DEPTH][U];
#pragma unroll
    for (int d = 0; d < DEPTH; ++d)
#pragma unroll
        for (int u = 0; u < U; ++u) st[d][u] = fetch(d < iters ? d : 0, u);
    for (int base = 0; base < iters; base += DEPTH) {
#pragma unroll
        for (int d = 0; d < DEPTH; ++d) {
            const int it = base + d;
            if (it >= iters) break;
            if (it + 1 < iters) {
                stage_x(it + 1, (it + 1) & 1);
                cp_async_commit();
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
            const bf16 * xb = xs + (it & 1) * buf_elems;
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const Stage cur = st[d][u];
                float acc[NT][4];
                for (int j = 0; j < NT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
                const uint32_t words[4] = {cur.w.x, cur.w.y, cur.w.z, cur.w.w};
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const uint32_t a0 = dq(words[ks], 0, cur.z0), a1 = dq(words[ks], 4, cur.z8), a2 = dq(words[ks], 8, cur.z0),
                                   a3 = dq(words[ks], 12, cur.z8);
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        const bf16 * xr = xb + ((size_t) (kp * U + u) * NT * 8 + j * 8 + g) * XS_STRIDE + ks * 16 + 2 * t;
                        mma16816(acc[j], a0, a1, a2, a3, *(const uint32_t *) xr, *(const uint32_t *) (xr + 8));
                    }
                }
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    tot[j][0] += acc[j][0] * cur.s0;
                    tot[j][1] += acc[j][1] * cur.s0;
                    tot[j][2] += acc[j][2] * cur.s8;
                    tot[j][3] += acc[j][3] * cur.s8;
                }
            }
            __syncthreads();
            if (it + DEPTH < iters)
#pragma unroll
                for (int u = 0; u < U; ++u) st[d][u] = fetch(it + DEPTH, u);
        }
    }

    // add the KP partial sums of each slab in a fixed order, then write
    if (kp > 0) {
        float * dst = red + (((size_t) sl * (KP - 1) + (kp - 1)) * NT * 4) * 32;
        for (int j = 0; j < NT; ++j)
            for (int i = 0; i < 4; ++i) dst[(j * 4 + i) * 32 + lane] = tot[j][i];
    }
    __syncthreads();
    if (kp == 0) {
        for (int p = 0; p < KP - 1; ++p) {
            const float * src = red + (((size_t) sl * (KP - 1) + p) * NT * 4) * 32;
            for (int j = 0; j < NT; ++j)
                for (int i = 0; i < 4; ++i) tot[j][i] += src[(j * 4 + i) * 32 + lane];
        }
        for (int j = 0; j < NT; ++j) {
            const int tok0 = j * 8 + 2 * t, r0 = rs * 16 + g;
            if (tok0 < n) y[(size_t) tok0 * out + r0] = tot[j][0], y[(size_t) tok0 * out + r0 + 8] = tot[j][2];
            if (tok0 + 1 < n) y[(size_t) (tok0 + 1) * out + r0] = tot[j][1], y[(size_t) (tok0 + 1) * out + r0 + 8] = tot[j][3];
        }
    }
}

template <int R, int NT, int KP, int U, int DEPTH> void launch(const I4Matrix & m, const bf16 * x, int n, float * y, cudaStream_t s) {
    if ((m.in / 64) % (KP * U)) throw std::runtime_error("i4: in is not a multiple of 64 * KP * U");
    const size_t xs_bytes = (size_t) 2 * KP * U * NT * 8 * XS_STRIDE * 2;
    const size_t red_bytes = (size_t) R * (KP - 1) * NT * 4 * 32 * 4;
    const size_t smem = xs_bytes > red_bytes ? xs_bytes : red_bytes;
    static bool configured = false;
    if (!configured) {
        ck(cudaFuncSetAttribute(k_gemm<R, NT, KP, U, DEPTH>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem), "smem attribute");
        configured = true;
    }
    k_gemm<R, NT, KP, U, DEPTH><<<m.out / 16 / R, 32 * R * KP, smem, s>>>((const uint4 *) m.q, m.scale, m.zero, x, m.in, n, m.out, m.group, y);
}

}  // namespace

size_t I4Matrix::bytes() const {
    const size_t groups = (size_t) (out / 16) * (in / group) * 16;
    return (size_t) out * in / 2 + groups * 3;
}

void i4_alloc(I4Matrix & m, int out, int in, int group) {
    if (out % 16 || in % 256 || (group != 64 && group != 128)) throw std::runtime_error("i4: unsupported shape " + std::to_string(out) + "x" + std::to_string(in));
    m.out = out, m.in = in, m.group = group;
    const size_t groups = (size_t) (out / 16) * (in / group) * 16;
    ck(cudaMalloc(&m.q, (size_t) out * in / 2), "i4 alloc");
    ck(cudaMalloc(&m.scale, groups * 2), "i4 alloc");
    ck(cudaMalloc(&m.zero, groups), "i4 alloc");
}

void i4_free(I4Matrix & m) {
    cudaFree(m.q);
    cudaFree(m.scale);
    cudaFree(m.zero);
    m = I4Matrix();
}

void i4_quantize(const I4Matrix & m, const bf16 * w, cudaStream_t s) {
    ck(cudaMemsetAsync(m.q, 0, (size_t) m.out * m.in / 2, s), "memset");
    const long tasks = (long) m.out * (m.in / m.group);
    const long threads = tasks * 32;
    k_quant<<<(unsigned) ((threads + 255) / 256), 256, 0, s>>>(w, m.out, m.in, m.group, m.q, m.scale, m.zero);
    ck(cudaGetLastError(), "i4 quantize");
}

void i4_dequant(const I4Matrix & m, bf16 * w, cudaStream_t s) {
    const size_t words = (size_t) (m.out / 16) * (m.in / 64) * 32;
    k_dequant<<<(unsigned) ((words + 255) / 256), 256, 0, s>>>((const uint4 *) m.q, m.scale, m.zero, m.out, m.in, m.group, w);
    ck(cudaGetLastError(), "i4 dequant");
}

// Configuration per token count, from the sweep in glimmer_i4_check (cold-cache weights, shapes of the model): few tokens are
// latency bound and want more weight bytes in flight per iteration (blocks per warp U), many tokens are limited by the
// activation tiles and registers, so one block per iteration.
void i4_gemm(const I4Matrix & m, const bf16 * x, int n, float * y, cudaStream_t s) {
    if (n < 1 || n > I4_MAX_TOKENS) throw std::runtime_error("i4_gemm: 1..64 tokens");
    // more slabs per block read each activation tile fewer times, fewer blocks stream the weights with less parallelism
    const bool wide = m.out / 16 / 4 >= 216;
    if (n <= 8) wide ? launch<4, 1, 4, 2, 2>(m, x, n, y, s) : launch<2, 1, 4, 2, 2>(m, x, n, y, s);
    else if (n <= 16) wide ? launch<4, 2, 2, 4, 2>(m, x, n, y, s) : launch<2, 2, 2, 4, 2>(m, x, n, y, s);
    else if (n <= 32) launch<2, 4, 4, 1, 2>(m, x, n, y, s);
    else launch<2, 8, 4, 1, 2>(m, x, n, y, s);
    ck(cudaGetLastError(), "i4 gemm");
}

}  // namespace housho::native::cuda
