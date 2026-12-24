// Q4_K products on Tensor Cores (see cuda/q4k_tc.h for the exact arithmetic and the invariance argument).
#include "housho/native/cuda/q4k_tc.h"
#include "housho/native/cuda/stream.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace housho::native::cuda {

namespace {

void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

typedef unsigned long long u64;

constexpr int kStageStride = 68;    // 64-bit words per staged token: 64 used + 4 of padding (136 32-bit words = 8 mod 32: the 8 tokens of a fragment fall into different banks)

// c += a * b: a = 16 x 16 (rows of the weight operand), b = 16 x 8 (columns = tokens), float16; c float32.
__device__ __forceinline__ void mmaf(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, float & c0, float & c1, float & c2, float & c3) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Two codes (bits 0..3 and 8..11 of v) as two float16 values q - 8.
__device__ __forceinline__ uint32_t code2(uint32_t v, const uint32_t * lut) { return lut[(v & 15u) | ((v >> 4) & 0xf0u)]; }

// Scale d and offset e = fl32(fl32(dmin * m) - 8 d) of a super-block (m = the minimum code of sub-block 0).
__device__ __forceinline__ void block_consts(const uint32_t * blk, float & d, float & e) {
    const uint32_t h = blk[0];
    d = __half2float(__ushort_as_half((unsigned short) (h & 0xffff)));
    const float dmin = __half2float(__ushort_as_half((unsigned short) (h >> 16)));
    const float m = (float) (blk[2] & 63u);         // byte 8 = s[4]: minimum code of sub-block 0
    e = __fsub_rn(__fmul_rn(dmin, m), __fmul_rn(8.0f, d));
}

// A warp owns 16 output rows and NB groups of 8 tokens; a block has blockDim.x / 32 warps (consecutive row tiles)
// and one group of NB * 8 tokens. Lane (gid = lane / 4, tid = lane % 4) holds rows gid and gid + 8 of the weight
// operand and token gid of each token group. The 16 operand slots of a 16-column group: slots (2 tid, 2 tid + 1,
// 2 tid + 8, 2 tid + 9) take the columns 4 tid .. 4 tid + 3, so that a lane's codes of a row are one 32-bit word of
// the stored block and its activations one 64-bit word.
// Order of the 16 mma of a super-block: for c = 0..3, h = 0..1: columns 64c + 16h + (0..15) (low nibbles of the
// code words 4h..4h+3 of run c), then columns 64c + 32 + 16h + (0..15) (their high nibbles).
template <int NB, int STAGE> __global__ void q4k_tc(const uint8_t * W, const __half * xh, const float * s0, int T, float * y, int rows, int cols) {
    __shared__ uint32_t lut[256];
    extern __shared__ u64 xs[];     // STAGE: [NB * 8][kStageStride]
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        const uint32_t lo = __half_as_ushort(__float2half((float) ((i & 15) - 8))), hi = __half_as_ushort(__float2half((float) ((i >> 4) - 8)));
        lut[i] = lo | (hi << 16);
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, wpb = blockDim.x >> 5;
    const int gid = lane >> 2, tid = lane & 3;
    const int nb = cols / 256;
    const int row0 = (blockIdx.x * wpb + warp) * 16, tok0 = blockIdx.y * (NB * 8);
    const bool active = row0 < rows;
    const uint32_t * wa = (const uint32_t *) (W + (size_t) (active ? row0 + gid : 0) * nb * 144);
    const uint32_t * wb = (const uint32_t *) (W + (size_t) (active ? row0 + gid + 8 : 0) * nb * 144);
    const u64 * xp[NB];
    const float * sp0[NB], * sp1[NB];
    for (int f = 0; f < NB; ++f) {      // slots beyond T repeat a token; not stored
        const int t = tok0 + f * 8 + gid, t0 = tok0 + f * 8 + 2 * tid, t1 = t0 + 1;
        xp[f] = STAGE ? xs + (f * 8 + gid) * kStageStride + tid : (const u64 *) (xh + (size_t) (t < T ? t : tok0) * cols) + tid;
        sp0[f] = s0 + (size_t) (t0 < T ? t0 : tok0) * nb;
        sp1[f] = s0 + (size_t) (t1 < T ? t1 : tok0) * nb;
    }
    float acc[NB][4];
    for (int f = 0; f < NB; ++f) acc[f][0] = acc[f][1] = acc[f][2] = acc[f][3] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        if (STAGE) {
            for (int i = threadIdx.x; i < NB * 8 * 64; i += blockDim.x) {
                const int tk = i >> 6, t = tok0 + tk;
                xs[tk * kStageStride + (i & 63)] = ((const u64 *) (xh + (size_t) (t < T ? t : tok0) * cols))[b * 64 + (i & 63)];
            }
            __syncthreads();
        }
        if (active) {
            const uint32_t * pa = wa + b * 36, * pb = wb + b * 36;
            uint32_t ua[8], ub[8];
            for (int ch = 0; ch < 8; ++ch) ua[ch] = pa[4 + ch * 4 + tid], ub[ch] = pb[4 + ch * 4 + tid];
            float da, ea, db, eb;
            block_consts(pa, da, ea);
            block_consts(pb, db, eb);
            float part[NB][4];
            for (int f = 0; f < NB; ++f) part[f][0] = part[f][1] = part[f][2] = part[f][3] = 0.0f;
            const int xb = STAGE ? 0 : b * 64;
            for (int ch = 0; ch < 8; ++ch) {
                const int xo = xb + (ch >> 1) * 16 + (ch & 1) * 4;
                const uint32_t va = ua[ch], vb = ub[ch];
                const uint32_t a0 = code2(va, lut), a1 = code2(vb, lut), a2 = code2(va >> 16, lut), a3 = code2(vb >> 16, lut);
                const uint32_t g0 = code2(va >> 4, lut), g1 = code2(vb >> 4, lut), g2 = code2(va >> 20, lut), g3 = code2(vb >> 20, lut);
                for (int f = 0; f < NB; ++f) {
                    const u64 x0 = xp[f][xo], x1 = xp[f][xo + 8];
                    mmaf(a0, a1, a2, a3, (uint32_t) x0, (uint32_t) (x0 >> 32), part[f][0], part[f][1], part[f][2], part[f][3]);
                    mmaf(g0, g1, g2, g3, (uint32_t) x1, (uint32_t) (x1 >> 32), part[f][0], part[f][1], part[f][2], part[f][3]);
                }
            }
            for (int f = 0; f < NB; ++f) {
                const float s_0 = sp0[f][b], s_1 = sp1[f][b];
                acc[f][0] = __fadd_rn(acc[f][0], __fmaf_rn(da, part[f][0], -__fmul_rn(ea, s_0)));
                acc[f][1] = __fadd_rn(acc[f][1], __fmaf_rn(da, part[f][1], -__fmul_rn(ea, s_1)));
                acc[f][2] = __fadd_rn(acc[f][2], __fmaf_rn(db, part[f][2], -__fmul_rn(eb, s_0)));
                acc[f][3] = __fadd_rn(acc[f][3], __fmaf_rn(db, part[f][3], -__fmul_rn(eb, s_1)));
            }
        }
        if (STAGE) __syncthreads();
    }
    if (!active) return;
    for (int f = 0; f < NB; ++f) {
        const int t0 = tok0 + f * 8 + 2 * tid, t1 = t0 + 1;
        if (t0 < T) {
            y[(size_t) t0 * rows + row0 + gid] = acc[f][0];
            y[(size_t) t0 * rows + row0 + gid + 8] = acc[f][2];
        }
        if (t1 < T) {
            y[(size_t) t1 * rows + row0 + gid] = acc[f][1];
            y[(size_t) t1 * rows + row0 + gid + 8] = acc[f][3];
        }
    }
}

// One warp per (token, super-block): the 256 activations rounded to float16, and their sum in float32. Lane j owns
// the elements 8j .. 8j + 7 and adds them in order; the 32 lane sums are added in a fixed tree.
__global__ void q4k_tc_prep_k(const float * x, long n_warps, int cols, __half * xh, float * s0, int nb) {
    const long w = ((long) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (w >= n_warps) return;
    const int lane = threadIdx.x & 31;
    const long t = w / nb;
    const int b = (int) (w % nb);
    const size_t at = (size_t) t * cols + (size_t) b * 256 + lane * 8;
    float s = 0.0f;
    for (int i = 0; i < 8; ++i) {
        const __half h = __float2half_rn(x[at + i]);
        xh[at + i] = h;
        s = __fadd_rn(s, __half2float(h));
    }
    for (int o = 16; o > 0; o >>= 1) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, o));
    if (lane == 0) s0[(size_t) t * nb + b] = s;
}

__global__ void q4k_tc_nonuniform_k(const uint8_t * W, long n_blocks, int * count) {
    const long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_blocks) return;
    const uint8_t * s = W + (size_t) i * 144 + 4;
    bool ok = true;
    const uint32_t m0 = s[4] & 63u;
    for (int j = 0; j < 8; ++j) {
        uint32_t sc, m;
        if (j < 4) sc = s[j] & 63u, m = s[j + 4] & 63u;
        else sc = (s[j + 4] & 15u) | ((uint32_t) (s[j - 4] >> 6) << 4), m = (uint32_t) (s[j + 4] >> 4) | ((uint32_t) (s[j] >> 6) << 4);
        ok = ok && sc == 1u && m == m0;
    }
    if (!ok) atomicAdd(count, 1);
}

__global__ void q4k_tc_max_abs_k(const float * x, size_t n, size_t per_block, float * out) {
    __shared__ float red[256];
    const size_t lo = (size_t) blockIdx.x * per_block, hi = lo + per_block < n ? lo + per_block : n;
    float m = 0.0f;
    for (size_t i = lo + threadIdx.x; i < hi; i += 256) {
        const float v = fabsf(x[i]);
        m = (v > m || v != v) ? v : m;          // a NaN is kept
    }
    red[threadIdx.x] = m;
    __syncthreads();
    for (int w = 128; w > 0; w >>= 1) {
        if ((int) threadIdx.x < w) {
            const float o = red[threadIdx.x + w];
            if (o > red[threadIdx.x] || o != o) red[threadIdx.x] = o;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = red[0];
}

template <int NB, int STAGE> void launch(const Q4KMat & m, const TcIn & in, int T, float * y, int wpb) {
    const dim3 grid((m.rows / 16 + wpb - 1) / wpb, (T + NB * 8 - 1) / (NB * 8));
    const size_t sh = STAGE ? (size_t) NB * 8 * kStageStride * 8 : 0;
    if (STAGE) {
        static bool set = false;        // per instantiation
        if (!set) ck(cudaFuncSetAttribute(q4k_tc<NB, STAGE>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sh), "shared memory size"), set = true;
    }
    q4k_tc<NB, STAGE><<<grid, wpb * 32, sh, hs()>>>(m.blocks, (const __half *) in.xh, in.s0, T, y, m.rows, m.cols);
}

} // namespace

TcIn q4k_tc_in_alloc(int max_tokens, int cols) {
    if (cols % 256) throw std::runtime_error("q4k_tc: row length is not a multiple of 256");
    TcIn in;
    in.max_tokens = max_tokens, in.cols = cols;
    const size_t nx = (size_t) max_tokens * cols * 2, ns = (size_t) max_tokens * (cols / 256) * 4;
    ck(cudaMalloc(&in.xh, nx), "cudaMalloc");
    ck(cudaMalloc(&in.s0, ns), "cudaMalloc");
    in.bytes = nx + ns;
    return in;
}

void q4k_tc_in_free(TcIn & in) {
    if (in.xh) cudaFree(in.xh);
    if (in.s0) cudaFree(in.s0);
    in = TcIn();
}

void q4k_tc_prep(const float * d_x, int T, TcIn & in) {
    if (T < 1) return;
    if (T > in.max_tokens) throw std::logic_error("q4k_tc_prep: more tokens than the buffers hold");
    const int nb = in.cols / 256;
    const long n_warps = (long) T * nb;
    q4k_tc_prep_k<<<(unsigned) ((n_warps + 7) / 8), 256, 0, hs()>>>(d_x, n_warps, in.cols, (__half *) in.xh, in.s0, nb);
    ck(cudaGetLastError(), "q4k_tc_prep launch");
}

TcTiling q4k_tc_default_tiling(const Q4KMat &, int T) {
    TcTiling tl;
    tl.nb = T <= 8 ? 1 : T <= 16 ? 2 : T <= 32 ? 4 : 8;
    tl.wpb = 4, tl.stage = 0;
    return tl;
}

void q4k_tc_matmul_tiled(const Q4KMat & m, const TcIn & in, int T, float * d_y, const TcTiling & tl) {
    if (T < 1) return;
    if (m.rows % 16 || m.cols != in.cols || T > in.max_tokens) throw std::logic_error("q4k_tc_matmul: shape");
    if (tl.wpb < 1 || tl.wpb > 16) throw std::logic_error("q4k_tc_matmul: warps per block");
    const int key = tl.nb * 2 + (tl.stage ? 1 : 0);
    switch (key) {
        case 2: launch<1, 0>(m, in, T, d_y, tl.wpb); break;
        case 4: launch<2, 0>(m, in, T, d_y, tl.wpb); break;
        case 8: launch<4, 0>(m, in, T, d_y, tl.wpb); break;
        case 16: launch<8, 0>(m, in, T, d_y, tl.wpb); break;
        case 32: launch<16, 0>(m, in, T, d_y, tl.wpb); break;
        case 9: launch<4, 1>(m, in, T, d_y, tl.wpb); break;
        case 17: launch<8, 1>(m, in, T, d_y, tl.wpb); break;
        case 33: launch<16, 1>(m, in, T, d_y, tl.wpb); break;
        default: throw std::logic_error("q4k_tc_matmul: tiling not built");
    }
    ck(cudaGetLastError(), "q4k_tc_matmul launch");
}

void q4k_tc_matmul(const Q4KMat & m, const TcIn & in, int T, float * d_y) { q4k_tc_matmul_tiled(m, in, T, d_y, q4k_tc_default_tiling(m, T)); }

long q4k_tc_nonuniform(const Q4KMat & m) {
    int * d_count = nullptr;
    ck(cudaMalloc(&d_count, 4), "cudaMalloc");
    ck(cudaMemsetAsync(d_count, 0, 4, hs()), "memset");
    const long n = (long) m.rows * (m.cols / 256);
    q4k_tc_nonuniform_k<<<(unsigned) ((n + 255) / 256), 256, 0, hs()>>>(m.blocks, n, d_count);
    ck(cudaGetLastError(), "q4k_tc_nonuniform launch");
    ck(cudaStreamSynchronize(hs()), "synchronize");
    int c = 0;
    ck(cudaMemcpy(&c, d_count, 4, cudaMemcpyDeviceToHost), "readback");
    cudaFree(d_count);
    return c;
}

float q4k_tc_max_abs(const float * d_x, size_t n) {
    if (!n) return 0.0f;
    const size_t per_block = 65536, blocks = (n + per_block - 1) / per_block;
    float * d_out = nullptr;
    ck(cudaMalloc(&d_out, blocks * 4), "cudaMalloc");
    q4k_tc_max_abs_k<<<(unsigned) blocks, 256, 0, hs()>>>(d_x, n, per_block, d_out);
    ck(cudaGetLastError(), "q4k_tc_max_abs launch");
    ck(cudaStreamSynchronize(hs()), "synchronize");
    std::vector<float> h(blocks);
    ck(cudaMemcpy(h.data(), d_out, blocks * 4, cudaMemcpyDeviceToHost), "readback");
    cudaFree(d_out);
    float mx = 0.0f;
    for (float v : h) {
        if (v != v) return v;
        mx = std::max(mx, v);
    }
    return mx;
}

} // namespace housho::native::cuda
