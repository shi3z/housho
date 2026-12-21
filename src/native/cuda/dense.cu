#include "housho/native/cuda/dense.h"
#include "housho/native/cuda/stream.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace housho::native::cuda {

namespace {

float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000) << 16, exp = (h >> 10) & 0x1f, man = h & 0x3ff;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) bits = sign;
        else {
            int e = -1;
            uint32_t m2 = man;
            do {
                ++e;
                m2 <<= 1;
            } while (!(m2 & 0x400));
            bits = sign | ((uint32_t) (127 - 15 - e) << 23) | ((m2 & 0x3ff) << 13);
        }
    } else if (exp == 31) bits = sign | 0x7f800000u | (man << 13);
    else bits = sign | ((exp - 15 + 127) << 23) | (man << 13);
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

constexpr int kNB = 4;      // token groups of 8 per block: 32 tokens share one read of the weights

// int8 code -> float16 bits. Exact for every code.
__device__ __forceinline__ uint32_t code_pair(uint32_t w, int shift, const uint16_t * lut) {
    return (uint32_t) lut[(w >> shift) & 255] | ((uint32_t) lut[(w >> (shift + 8)) & 255] << 16);
}

// mma m16n8k16, float16 operands, float32 accumulation. Lane (gid = lane/4, tid = lane%4)
// holds rows gid and gid+8 of A, token gid of B. The k slots are permuted so that a lane's
// four codes of a row are one 32-bit word: slots (2tid, 2tid+1, 2tid+8, 2tid+9) take the
// columns 4tid .. 4tid+3 of the 16-column half block.
//
// One block computes one row tile for up to 32 tokens. Its warps split the columns: warp w
// sums the 32-column blocks [w*ngrp/S, (w+1)*ngrp/S), and the S partial sums are added in
// warp order. The split depends only on the matrix shape, so a token's result does not
// depend on the batch.
__global__ void q8_dense(const Q8Tile * tiles, const __half * xh, int T, float * y, int rows, int cols) {
    __shared__ uint16_t lut[256];
    extern __shared__ float part[]; // [warp][lane][kNB*4]
    for (int i = threadIdx.x; i < 256; i += blockDim.x) lut[i] = __half_as_ushort(__float2half((float) (int8_t) i));
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, split = blockDim.x >> 5;
    const int gid = lane >> 2, tid = lane & 3;
    const int ngrp = cols / 32;
    const int tile = blockIdx.y;
    const int tok0 = blockIdx.x * kNB * 8;
    const uint32_t * xb[kNB];
    for (int nb = 0; nb < kNB; ++nb) {
        const int t = tok0 + nb * 8 + gid;
        xb[nb] = (const uint32_t *) (xh + (size_t) (t < T ? t : tok0) * cols) + 2 * tid; // slots beyond T repeat a token; not stored
    }
    const Q8Tile * tp = tiles + (size_t) tile * ngrp;
    float acc[kNB][4];
    for (int nb = 0; nb < kNB; ++nb) acc[nb][0] = acc[nb][1] = acc[nb][2] = acc[nb][3] = 0.0f;
    const int g_end = (int) ((long) (warp + 1) * ngrp / split);
    for (int grp = (int) ((long) warp * ngrp / split); grp < g_end; ++grp) {
        const uint32_t * wp = (const uint32_t *) tp[grp].w;
        const uint32_t wa0 = wp[gid * 8 + tid], wa1 = wp[gid * 8 + 4 + tid];
        const uint32_t wb0 = wp[(gid + 8) * 8 + tid], wb1 = wp[(gid + 8) * 8 + 4 + tid];
        const float s0 = __half2float(__ushort_as_half(tp[grp].s[gid])), s1 = __half2float(__ushort_as_half(tp[grp].s[gid + 8]));
        const uint32_t a0 = code_pair(wa0, 0, lut), a1 = code_pair(wb0, 0, lut), a2 = code_pair(wa0, 16, lut), a3 = code_pair(wb0, 16, lut);
        const uint32_t e0 = code_pair(wa1, 0, lut), e1 = code_pair(wb1, 0, lut), e2 = code_pair(wa1, 16, lut), e3 = code_pair(wb1, 16, lut);
        for (int nb = 0; nb < kNB; ++nb) {
            const uint32_t * xw = xb[nb] + grp * 16;
            float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            uint32_t b0 = xw[0], b1 = xw[1];
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            b0 = xw[8], b1 = xw[9];
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                         : "r"(e0), "r"(e1), "r"(e2), "r"(e3), "r"(b0), "r"(b1));
            acc[nb][0] += s0 * c0;
            acc[nb][1] += s0 * c1;
            acc[nb][2] += s1 * c2;
            acc[nb][3] += s1 * c3;
        }
    }
    float * mine = part + ((size_t) warp * 32 + lane) * (kNB * 4);
    for (int nb = 0; nb < kNB; ++nb)
        for (int i = 0; i < 4; ++i) mine[nb * 4 + i] = acc[nb][i];
    __syncthreads();
    if (warp != 0) return;
    for (int w2 = 1; w2 < split; ++w2) {
        const float * other = part + ((size_t) w2 * 32 + lane) * (kNB * 4);
        for (int nb = 0; nb < kNB; ++nb)
            for (int i = 0; i < 4; ++i) acc[nb][i] += other[nb * 4 + i];
    }
    const int ra = tile * 16 + gid, rb = ra + 8;
    for (int nb = 0; nb < kNB; ++nb) {
        const int n0 = tok0 + nb * 8 + 2 * tid, n1 = n0 + 1;
        if (n0 < T) {
            y[(size_t) n0 * rows + ra] = acc[nb][0];
            y[(size_t) n0 * rows + rb] = acc[nb][2];
        }
        if (n1 < T) {
            y[(size_t) n1 * rows + ra] = acc[nb][1];
            y[(size_t) n1 * rows + rb] = acc[nb][3];
        }
    }
}

// The same kernel with the number of token groups per block as a template parameter: a block of q8_dense computes
// 4 groups of 8 tokens whatever T is, so a step with T <= 8 does four times the products it stores. Each token's
// sums are formed in the same order as in q8_dense (the groups are independent), so stored results are bit-equal.
// Used only with HOUSHO_Q8_NB=auto.
template <int kNB> __global__ void q8_dense_nb(const Q8Tile * tiles, const __half * xh, int T, float * y, int rows, int cols) {
    __shared__ uint16_t lut[256];
    extern __shared__ float part[]; // [warp][lane][kNB*4]
    for (int i = threadIdx.x; i < 256; i += blockDim.x) lut[i] = __half_as_ushort(__float2half((float) (int8_t) i));
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, split = blockDim.x >> 5;
    const int gid = lane >> 2, tid = lane & 3;
    const int ngrp = cols / 32;
    const int tile = blockIdx.y;
    const int tok0 = blockIdx.x * kNB * 8;
    const uint32_t * xb[kNB];
    for (int nb = 0; nb < kNB; ++nb) {
        const int t = tok0 + nb * 8 + gid;
        xb[nb] = (const uint32_t *) (xh + (size_t) (t < T ? t : tok0) * cols) + 2 * tid; // slots beyond T repeat a token; not stored
    }
    const Q8Tile * tp = tiles + (size_t) tile * ngrp;
    float acc[kNB][4];
    for (int nb = 0; nb < kNB; ++nb) acc[nb][0] = acc[nb][1] = acc[nb][2] = acc[nb][3] = 0.0f;
    const int g_end = (int) ((long) (warp + 1) * ngrp / split);
    for (int grp = (int) ((long) warp * ngrp / split); grp < g_end; ++grp) {
        const uint32_t * wp = (const uint32_t *) tp[grp].w;
        const uint32_t wa0 = wp[gid * 8 + tid], wa1 = wp[gid * 8 + 4 + tid];
        const uint32_t wb0 = wp[(gid + 8) * 8 + tid], wb1 = wp[(gid + 8) * 8 + 4 + tid];
        const float s0 = __half2float(__ushort_as_half(tp[grp].s[gid])), s1 = __half2float(__ushort_as_half(tp[grp].s[gid + 8]));
        const uint32_t a0 = code_pair(wa0, 0, lut), a1 = code_pair(wb0, 0, lut), a2 = code_pair(wa0, 16, lut), a3 = code_pair(wb0, 16, lut);
        const uint32_t e0 = code_pair(wa1, 0, lut), e1 = code_pair(wb1, 0, lut), e2 = code_pair(wa1, 16, lut), e3 = code_pair(wb1, 16, lut);
        for (int nb = 0; nb < kNB; ++nb) {
            const uint32_t * xw = xb[nb] + grp * 16;
            float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            uint32_t b0 = xw[0], b1 = xw[1];
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            b0 = xw[8], b1 = xw[9];
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                         : "r"(e0), "r"(e1), "r"(e2), "r"(e3), "r"(b0), "r"(b1));
            acc[nb][0] += s0 * c0;
            acc[nb][1] += s0 * c1;
            acc[nb][2] += s1 * c2;
            acc[nb][3] += s1 * c3;
        }
    }
    float * mine = part + ((size_t) warp * 32 + lane) * (kNB * 4);
    for (int nb = 0; nb < kNB; ++nb)
        for (int i = 0; i < 4; ++i) mine[nb * 4 + i] = acc[nb][i];
    __syncthreads();
    if (warp != 0) return;
    for (int w2 = 1; w2 < split; ++w2) {
        const float * other = part + ((size_t) w2 * 32 + lane) * (kNB * 4);
        for (int nb = 0; nb < kNB; ++nb)
            for (int i = 0; i < 4; ++i) acc[nb][i] += other[nb * 4 + i];
    }
    const int ra = tile * 16 + gid, rb = ra + 8;
    for (int nb = 0; nb < kNB; ++nb) {
        const int n0 = tok0 + nb * 8 + 2 * tid, n1 = n0 + 1;
        if (n0 < T) {
            y[(size_t) n0 * rows + ra] = acc[nb][0];
            y[(size_t) n0 * rows + rb] = acc[nb][2];
        }
        if (n1 < T) {
            y[(size_t) n1 * rows + ra] = acc[nb][1];
            y[(size_t) n1 * rows + rb] = acc[nb][3];
        }
    }
}

// The Q6_K variant: scales per 16 columns, i.e. one per mma. One block per (token group
// of 32, 4 row tiles); each warp runs the whole column loop of one tile (the output matrix
// has 15,520 row tiles, so there is no shortage of warps).
constexpr int kTileQ6 = 640;
__global__ void q6_dense(const uint8_t * tiles, const __half * xh, int T, float * y, int rows, int cols) {
    __shared__ uint16_t lut[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) lut[i] = __half_as_ushort(__float2half((float) (int8_t) i));
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int gid = lane >> 2, tid = lane & 3;
    const int ngrp = cols / 32, ntile = rows / 16;
    const int tile = blockIdx.y * (blockDim.x >> 5) + warp;
    if (tile >= ntile) return;
    const int tok0 = blockIdx.x * kNB * 8;
    const uint32_t * xb[kNB];
    for (int nb = 0; nb < kNB; ++nb) {
        const int t = tok0 + nb * 8 + gid;
        xb[nb] = (const uint32_t *) (xh + (size_t) (t < T ? t : tok0) * cols) + 2 * tid;
    }
    const uint8_t * tp = tiles + (size_t) tile * ngrp * kTileQ6;
    float acc[kNB][4];
    for (int nb = 0; nb < kNB; ++nb) acc[nb][0] = acc[nb][1] = acc[nb][2] = acc[nb][3] = 0.0f;
    for (int grp = 0; grp < ngrp; ++grp, tp += kTileQ6) {
        const uint32_t * wp = (const uint32_t *) tp;
        const float * sc = (const float *) (tp + 512); // [row][2]
        const uint32_t wa0 = wp[gid * 8 + tid], wa1 = wp[gid * 8 + 4 + tid];
        const uint32_t wb0 = wp[(gid + 8) * 8 + tid], wb1 = wp[(gid + 8) * 8 + 4 + tid];
        const float sa0 = sc[gid * 2], sa1 = sc[gid * 2 + 1], sb0 = sc[(gid + 8) * 2], sb1 = sc[(gid + 8) * 2 + 1];
        const uint32_t a0 = code_pair(wa0, 0, lut), a1 = code_pair(wb0, 0, lut), a2 = code_pair(wa0, 16, lut), a3 = code_pair(wb0, 16, lut);
        const uint32_t e0 = code_pair(wa1, 0, lut), e1 = code_pair(wb1, 0, lut), e2 = code_pair(wa1, 16, lut), e3 = code_pair(wb1, 16, lut);
        for (int nb = 0; nb < kNB; ++nb) {
            const uint32_t * xw = xb[nb] + grp * 16;
            float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            uint32_t b0 = xw[0], b1 = xw[1];
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            acc[nb][0] += sa0 * c0;
            acc[nb][1] += sa0 * c1;
            acc[nb][2] += sb0 * c2;
            acc[nb][3] += sb0 * c3;
            c0 = c1 = c2 = c3 = 0;
            b0 = xw[8], b1 = xw[9];
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                         : "r"(e0), "r"(e1), "r"(e2), "r"(e3), "r"(b0), "r"(b1));
            acc[nb][0] += sa1 * c0;
            acc[nb][1] += sa1 * c1;
            acc[nb][2] += sb1 * c2;
            acc[nb][3] += sb1 * c3;
        }
    }
    const int ra = tile * 16 + gid, rb = ra + 8;
    for (int nb = 0; nb < kNB; ++nb) {
        const int n0 = tok0 + nb * 8 + 2 * tid, n1 = n0 + 1;
        if (n0 < T) {
            y[(size_t) n0 * rows + ra] = acc[nb][0];
            y[(size_t) n0 * rows + rb] = acc[nb][2];
        }
        if (n1 < T) {
            y[(size_t) n1 * rows + ra] = acc[nb][1];
            y[(size_t) n1 * rows + rb] = acc[nb][3];
        }
    }
}

} // namespace

Q8Mat q8_upload(const GTensor & t) {
    if (t.type != GType::Q8_0) throw std::runtime_error(t.name + ": not Q8_0");
    Q8Mat m;
    m.cols = (int) t.dim(0);
    m.rows = (int) t.dim(1);
    if (m.cols % 32 || m.rows % 16) throw std::runtime_error(t.name + ": shape not a multiple of the tile");
    const int ngrp = m.cols / 32, ntile = m.rows / 16;
    // Q8_0 block: float16 scale, 32 int8 codes; blocks run along a row
    const uint8_t * src = (const uint8_t *) t.data;
    std::vector<Q8Tile> tiles((size_t) ntile * ngrp);
#pragma omp parallel for
    for (int tl = 0; tl < ntile; ++tl)
        for (int gr = 0; gr < ngrp; ++gr) {
            Q8Tile & tt = tiles[(size_t) tl * ngrp + gr];
            for (int r = 0; r < 16; ++r) {
                const uint8_t * blk = src + ((size_t) (tl * 16 + r) * ngrp + gr) * 34;
                memcpy(&tt.s[r], blk, 2);
                memcpy(&tt.w[r * 32], blk + 2, 32);
            }
        }
    m.bytes = tiles.size() * sizeof(Q8Tile);
    if (cudaMalloc(&m.tiles, m.bytes) != cudaSuccess) throw std::runtime_error("cudaMalloc");
    if (cudaMemcpy(m.tiles, tiles.data(), m.bytes, cudaMemcpyHostToDevice) != cudaSuccess) throw std::runtime_error("upload " + t.name);
    return m;
}

Q6Mat q6_upload(const GTensor & t) {
    if (t.type != GType::Q6_K) throw std::runtime_error(t.name + ": not Q6_K");
    Q6Mat m;
    m.cols = (int) t.dim(0);
    m.rows = (int) t.dim(1);
    if (m.cols % 256 || m.rows % 16) throw std::runtime_error(t.name + ": shape not a multiple of the block and the tile");
    const int ngrp = m.cols / 32, ntile = m.rows / 16, nblk = m.cols / 256;
    std::vector<uint8_t> tiles((size_t) ntile * ngrp * kTileQ6);
#pragma omp parallel for
    for (int row = 0; row < m.rows; ++row) {
        int8_t q[256];
        float sc[16];
        for (int b = 0; b < nblk; ++b) {
            // block_q6_K: ql[128], qh[64], int8 scales[16], float16 d
            const uint8_t * blk = t.data + ((size_t) row * nblk + b) * 210;
            const uint8_t *ql = blk, *qh = blk + 128;
            const int8_t * s8 = (const int8_t *) (blk + 192);
            uint16_t dh;
            memcpy(&dh, blk + 208, 2);
            const float d = f16_to_f32(dh);
            for (int j = 0; j < 16; ++j) sc[j] = d * (float) s8[j];
            for (int n = 0; n < 256; n += 128, ql += 64, qh += 32)
                for (int l = 0; l < 32; ++l) {
                    q[n + l] = (int8_t) (((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
                    q[n + l + 32] = (int8_t) (((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
                    q[n + l + 64] = (int8_t) (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
                    q[n + l + 96] = (int8_t) (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
                }
            for (int g8 = 0; g8 < 8; ++g8) {
                uint8_t * tt = &tiles[((size_t) (row / 16) * ngrp + b * 8 + g8) * kTileQ6];
                memcpy(tt + (row % 16) * 32, q + g8 * 32, 32);
                memcpy(tt + 512 + (row % 16) * 8, sc + g8 * 2, 8);
            }
        }
    }
    m.bytes = tiles.size();
    if (cudaMalloc(&m.tiles, m.bytes) != cudaSuccess) throw std::runtime_error("cudaMalloc");
    if (cudaMemcpy(m.tiles, tiles.data(), m.bytes, cudaMemcpyHostToDevice) != cudaSuccess) throw std::runtime_error("upload " + t.name);
    return m;
}

void q6_forward(const Q6Mat & m, const void * d_xh, int T, float * d_y) {
    const dim3 grid((T + kNB * 8 - 1) / (kNB * 8), (m.rows / 16 + 3) / 4);
    q6_dense<<<grid, 4 * 32, 0, hs()>>>(m.tiles, (const __half *) d_xh, T, d_y, m.rows, m.cols);
}

void q8_forward(const Q8Mat & m, const void * d_xh, int T, float * d_y) {
    // warps per row tile: enough to keep the per-warp column loop short, fixed by the shape
    static const int env = getenv("HOUSHO_Q8_SPLIT") ? atoi(getenv("HOUSHO_Q8_SPLIT")) : 0;
    const int ngrp = m.cols / 32;
    int split = env ? env : 8; // measured: 4-8 best on the A100 for 2560- and 6144-column matrices
    if (split > 16) split = 16;
    if (split > ngrp) split = ngrp;
    // HOUSHO_Q8_NB=auto: no more token groups per block than T needs (1 for T <= 8, 2 for <= 16, 3 for <= 24).
    // Default (unset): four, as before.
    static const bool nb_auto = getenv("HOUSHO_Q8_NB") && !strcmp(getenv("HOUSHO_Q8_NB"), "auto");
    if (nb_auto && T <= 24) {
        const int nb = (T + 7) / 8;
        const dim3 g1(1, m.rows / 16);
        const size_t sh = (size_t) split * 32 * nb * 4 * sizeof(float);
        if (nb == 1) q8_dense_nb<1><<<g1, split * 32, sh, hs()>>>(m.tiles, (const __half *) d_xh, T, d_y, m.rows, m.cols);
        else if (nb == 2) q8_dense_nb<2><<<g1, split * 32, sh, hs()>>>(m.tiles, (const __half *) d_xh, T, d_y, m.rows, m.cols);
        else q8_dense_nb<3><<<g1, split * 32, sh, hs()>>>(m.tiles, (const __half *) d_xh, T, d_y, m.rows, m.cols);
        return;
    }
    const dim3 grid((T + kNB * 8 - 1) / (kNB * 8), m.rows / 16);
    q8_dense<<<grid, split * 32, (size_t) split * 32 * kNB * 4 * sizeof(float), hs()>>>(m.tiles, (const __half *) d_xh, T, d_y, m.rows, m.cols);
}

} // namespace housho::native::cuda
