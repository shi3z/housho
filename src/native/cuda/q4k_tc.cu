// Q4_K products on Tensor Cores (see cuda/q4k_tc.h for the exact arithmetic and the invariance argument).
#include "housho/native/cuda/q4k_tc.h"
#include "housho/native/cuda/stream.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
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

// ---- the int8 low term (precision study, HOUSHO_MUSE_TC_SPLIT_FORM=lo8; see q4k_tc.h)
// c += a * b: a = 16 x 32 (rows of the weight operand), b = 32 x 8 (columns = tokens), signed 8-bit; c int32: exact.
__device__ __forceinline__ void mmai(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, int & c0, int & c1, int & c2, int & c3) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// Four codes (the low nibbles of the four bytes of v) as four signed bytes q - 8: q ^ 8 is q - 8 for q >= 8 and
// q + 8 for q < 8, where the high nibble has to become 0xf.
__device__ __forceinline__ uint32_t code4s(uint32_t v) {
    const uint32_t t = (v & 0x0f0f0f0fu) ^ 0x08080808u;
    return t | ((t & 0x08080808u) * 0x1eu);
}
// The low term of a block: sigma * (d * P - e * N), P = sum of (q - 8) * n (exact), N = sum of n (exact).
__device__ __forceinline__ float lo8_term(float d, float e, int p, float sigma, float nsum) {
    return __fmul_rn(sigma, __fmaf_rn(d, (float) p, -__fmul_rn(e, nsum)));
}

// Two codes (bits 0..3 and 8..11 of v) as two float16 values q - 8.
__device__ __forceinline__ uint32_t code2(uint32_t v, const uint32_t * lut) { return lut[(v & 15u) | ((v >> 4) & 0xf0u)]; }

// The same two values without a table: the bit pattern of the float16 number 1024 + q is 0x6400 + q (its last
// place is 1), and (1024 + q) - 1032 = q - 8 is exact; the two halves of a register are added at once.
__device__ __forceinline__ uint32_t code2a(uint32_t v) {
    uint32_t r;
    const uint32_t t = (v & 0xfu) | ((v << 8) & 0xf0000u) | 0x64006400u, k = 0xe408e408u;     // k: -1032, twice
    asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(t), "r"(k));
    return r;
}

// A warp owns 16 output rows and NB groups of 8 tokens. Lane (gid = lane / 4, tid = lane % 4) holds rows gid and
// gid + 8 of the weight operand and token gid of each token group. The 16 operand slots of a 16-column group: slots
// (2 tid, 2 tid + 1, 2 tid + 8, 2 tid + 9) take the columns 4 tid .. 4 tid + 3, so that a lane's codes of a row are
// one 32-bit word of the stored block and its activations one 64-bit word.
// Order of the 16 mma of a super-block: for c = 0..3, h = 0..1: columns 64c + 16h + (0..15) (low nibbles of the
// code words 4h..4h+3 of run c), then columns 64c + 32 + 16h + (0..15) (their high nibbles).
//
// The columns are cut into S segments of super-blocks, segment s = blocks [s nb / S, (s + 1) nb / S); S is fixed by
// the matrix shape (q4k_tc_segments). A segment's sum starts at 0 and adds its blocks in order; the result is
// 0 + segment 0 + segment 1 + ... in order. Two forms of a block of the grid, same arithmetic:
//   split = 0   blockDim.x / 32 warps = consecutive row tiles; a warp runs through all segments
//   split = 1   blockDim.x / 32 = S x row tiles; a warp computes one segment of a row tile, the S segment sums meet
//               in shared memory and the first warp of the row tile adds them (more warps reading the matrix at
//               once: for few tokens, where the read of the weights is what takes the time)
// STAGE (split = 0, 8 warps): the block copies the 256 activations of its NB * 8 tokens to shared memory before the
// mma of a super-block; STAGE = 2 reads the next super-block's activations into registers before computing the
// current one. PF: a warp holds the code words of PF super-blocks ahead in registers (the reads are in flight while
// it computes).
template <int NB, int STAGE, int PF> __global__ void q4k_tc(const uint8_t * W, const __half * xh, const float * s0, int T, float * y, int rows, int cols, int S, int split, int dbg, const uint32_t * RP) {
    __shared__ uint32_t lut[256];
    extern __shared__ u64 dyn[];    // STAGE: [NB * 8][kStageStride] activations; split: float [warp][lane][NB * 4]
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        const uint32_t lo = __half_as_ushort(__float2half((float) ((i & 15) - 8))), hi = __half_as_ushort(__float2half((float) ((i >> 4) - 8)));
        lut[i] = lo | (hi << 16);
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, wpb = blockDim.x >> 5;
    const int gid = lane >> 2, tid = lane & 3;
    const int nb = cols / 256;
    const int tile = split ? blockIdx.x * (wpb / S) + warp / S : blockIdx.x * wpb + warp;
    const int row0 = tile * 16, tok0 = blockIdx.y * (NB * 8);
    const int s_lo = split ? warp % S : 0, s_hi = split ? s_lo + 1 : S;
    const bool active = row0 < rows;
    const uint32_t * wa = (const uint32_t *) (W + (size_t) (active ? row0 + gid : 0) * nb * 144);
    const uint32_t * wb = (const uint32_t *) (W + (size_t) (active ? row0 + gid + 8 : 0) * nb * 144);
    const u64 * xp[NB];
    for (int f = 0; f < NB; ++f) {      // slots beyond T repeat a token; not stored
        const int t = tok0 + f * 8 + gid;
        xp[f] = STAGE ? dyn + (f * 8 + gid) * kStageStride + tid : (const u64 *) (xh + (size_t) (t < T ? t : tok0) * cols) + tid;
    }
    const int ts0 = tok0 + 2 * tid;     // the lane's first result token
    // a lane's 20 words of a super-block: 8 code words of each of its two rows, and the header words of both
    // RP != null: the repacked layout (q4k_tc_repack): per (row tile, super-block) 544 words; a load of the warp is
    // 32 consecutive words. r[16..19] are then the float32 bits of d and e of the two rows.
    const uint32_t * rp = RP ? RP + (size_t) (active ? tile : 0) * nb * 544 : nullptr;
    auto load_block = [&](int b, uint32_t * r) {
        if (rp) {
            const uint32_t * p = rp + (size_t) b * 544;
            for (int ch = 0; ch < 8; ++ch) r[ch] = p[ch * 64 + lane], r[8 + ch] = p[ch * 64 + 32 + lane];
            r[16] = p[512 + gid], r[17] = p[528 + gid], r[18] = p[520 + gid], r[19] = p[536 + gid];
            return;
        }
        const uint32_t * pa = wa + b * 36, * pb = wb + b * 36;
        for (int ch = 0; ch < 8; ++ch) r[ch] = pa[4 + ch * 4 + tid], r[8 + ch] = pb[4 + ch * 4 + tid];
        r[16] = pa[0], r[17] = pa[2], r[18] = pb[0], r[19] = pb[2];
    };
    // the staged activations of a super-block: thread i owns the words i, i + 256, ... of [NB * 8][64]
    constexpr int kSW = NB * 2;
    const u64 * stg_src[kSW > 0 ? kSW : 1];
    if (STAGE)
        for (int j = 0; j < kSW; ++j) {
            const int i = threadIdx.x + j * 256, t = tok0 + (i >> 6);
            stg_src[j] = (const u64 *) (xh + (size_t) (t < T ? t : tok0) * cols) + (i & 63);
        }
    auto stage_store = [&](const u64 * v) {
        for (int j = 0; j < kSW; ++j) {
            const int i = threadIdx.x + j * 256;
            dyn[(i >> 6) * kStageStride + (i & 63)] = v[j];
        }
    };
    const int b_first = (int) ((long) s_lo * nb / S), b_last = (int) ((long) s_hi * nb / S);
    uint32_t pre[PF + 1][20];
    if (active)
        for (int i = 0; i < PF; ++i)
            if (b_first + i < b_last) load_block(b_first + i, pre[i + 1]);
    u64 stg[kSW > 0 ? kSW : 1];
    if (STAGE == 2) {
        for (int j = 0; j < kSW; ++j) stg[j] = stg_src[j][b_first * 64];
        stage_store(stg);
        __syncthreads();
    }
    float acc[NB][4];
    int b = b_first;
    for (int sg = s_lo; sg < s_hi; ++sg) {
        const int b_end = (int) ((long) (sg + 1) * nb / S);
        for (int f = 0; f < NB; ++f) acc[f][0] = acc[f][1] = acc[f][2] = acc[f][3] = 0.0f;
        for (; b < b_end; ++b) {
            if (STAGE == 1 && !((dbg & 1) && b > b_first)) {
                for (int j = 0; j < kSW; ++j) stg[j] = stg_src[j][b * 64];
                stage_store(stg);
                __syncthreads();
            }
            if (STAGE == 2 && b + 1 < b_last && !(dbg & 1))
                for (int j = 0; j < kSW; ++j) stg[j] = stg_src[j][(b + 1) * 64];
            if (active) {
                if (PF == 0) load_block(b, pre[0]);
                else {
                    for (int i = 0; i < 20; ++i) pre[0][i] = pre[1][i];
                    for (int k = 1; k < PF; ++k)
                        for (int i = 0; i < 20; ++i) pre[k][i] = pre[k + 1][i];
                    if (b + PF < b_last && !(dbg & 2)) load_block(b + PF, pre[PF]);
                }
                const uint32_t * cur = pre[0];
                float da, ea, db, eb;
                if (rp) da = __uint_as_float(cur[16]), ea = __uint_as_float(cur[17]), db = __uint_as_float(cur[18]), eb = __uint_as_float(cur[19]);
                else {
                    da = __half2float(__ushort_as_half((unsigned short) (cur[16] & 0xffff)));
                    ea = __fsub_rn(__fmul_rn(__half2float(__ushort_as_half((unsigned short) (cur[16] >> 16))), (float) (cur[17] & 63u)), __fmul_rn(8.0f, da));
                    db = __half2float(__ushort_as_half((unsigned short) (cur[18] & 0xffff)));
                    eb = __fsub_rn(__fmul_rn(__half2float(__ushort_as_half((unsigned short) (cur[18] >> 16))), (float) (cur[19] & 63u)), __fmul_rn(8.0f, db));
                }
                float part[NB][4];
                for (int f = 0; f < NB; ++f) part[f][0] = part[f][1] = part[f][2] = part[f][3] = 0.0f;
                const int xb = STAGE || (dbg & 1) ? 0 : b * 64;
                for (int ch = 0; ch < 8; ++ch) {
                    const int xo = xb + (ch >> 1) * 16 + (ch & 1) * 4;
                    const uint32_t va = cur[ch], vb = cur[8 + ch];
                    const uint32_t a0 = code2(va, lut), a1 = code2(vb, lut), a2 = code2(va >> 16, lut), a3 = code2(vb >> 16, lut);
                    const uint32_t g0 = code2(va >> 4, lut), g1 = code2(vb >> 4, lut), g2 = code2(va >> 20, lut), g3 = code2(vb >> 20, lut);
                    // per (row, token) the order is: low nibbles, then high nibbles; the token groups are independent
                    for (int f = 0; f < NB; ++f) {
                        const u64 x0 = xp[f][xo];
                        mmaf(a0, a1, a2, a3, (uint32_t) x0, (uint32_t) (x0 >> 32), part[f][0], part[f][1], part[f][2], part[f][3]);
                    }
                    for (int f = 0; f < NB; ++f) {
                        const u64 x1 = xp[f][xo + 8];
                        mmaf(g0, g1, g2, g3, (uint32_t) x1, (uint32_t) (x1 >> 32), part[f][0], part[f][1], part[f][2], part[f][3]);
                    }
                }
                for (int f = 0; f < NB; ++f) {
                    const int t0 = ts0 + f * 8, t1 = t0 + 1;
                    const float s_0 = s0[(t0 < T ? t0 : tok0) * nb + b], s_1 = s0[(t1 < T ? t1 : tok0) * nb + b];
                    acc[f][0] = __fadd_rn(acc[f][0], __fmaf_rn(da, part[f][0], -__fmul_rn(ea, s_0)));
                    acc[f][1] = __fadd_rn(acc[f][1], __fmaf_rn(da, part[f][1], -__fmul_rn(ea, s_1)));
                    acc[f][2] = __fadd_rn(acc[f][2], __fmaf_rn(db, part[f][2], -__fmul_rn(eb, s_0)));
                    acc[f][3] = __fadd_rn(acc[f][3], __fmaf_rn(db, part[f][3], -__fmul_rn(eb, s_1)));
                }
            }
            if (STAGE) __syncthreads();
            if (STAGE == 2 && b + 1 < b_last && !(dbg & 1)) {
                stage_store(stg);
                __syncthreads();
            }
        }
        // split = 0: the running sum of the segments is kept in y itself (0 + g_0 = g_0: a segment sum is never -0)
        if (!split && active) {
            for (int f = 0; f < NB; ++f) {
                const int t0 = tok0 + f * 8 + 2 * tid, t1 = t0 + 1;
                if (t0 < T) {
                    float * ya = y + (size_t) t0 * rows + row0 + gid;
                    ya[0] = sg ? __fadd_rn(ya[0], acc[f][0]) : acc[f][0];
                    ya[8] = sg ? __fadd_rn(ya[8], acc[f][2]) : acc[f][2];
                }
                if (t1 < T) {
                    float * yb = y + (size_t) t1 * rows + row0 + gid;
                    yb[0] = sg ? __fadd_rn(yb[0], acc[f][1]) : acc[f][1];
                    yb[8] = sg ? __fadd_rn(yb[8], acc[f][3]) : acc[f][3];
                }
            }
        }
    }
    if (!split) return;
    float * red = (float *) dyn;
    float * mine = red + ((size_t) warp * 32 + lane) * (NB * 4);
    for (int f = 0; f < NB; ++f)
        for (int i = 0; i < 4; ++i) mine[f * 4 + i] = acc[f][i];
    __syncthreads();
    if (warp % S || !active) return;
    for (int f = 0; f < NB; ++f) {
        float tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int sg = 0; sg < S; ++sg) {
            const float * o = red + ((size_t) (warp + sg) * 32 + lane) * (NB * 4) + f * 4;
            for (int i = 0; i < 4; ++i) tot[i] = __fadd_rn(tot[i], o[i]);
        }
        const int t0 = tok0 + f * 8 + 2 * tid, t1 = t0 + 1;
        if (t0 < T) {
            y[(size_t) t0 * rows + row0 + gid] = tot[0];
            y[(size_t) t0 * rows + row0 + gid + 8] = tot[2];
        }
        if (t1 < T) {
            y[(size_t) t1 * rows + row0 + gid] = tot[1];
            y[(size_t) t1 * rows + row0 + gid + 8] = tot[3];
        }
    }
}

// ---- few tokens, many readers: the block terms u_b of one row tile computed by P warps, added in ascending order
// A block = one row tile (16 rows) and NB * 8 tokens; warp w computes the terms u_b of the super-blocks
// [w nb / P, (w + 1) nb / P) and leaves them in shared memory; then warp 0 forms (((0 + u_0) + u_1) + ...) over all
// super-blocks in ascending order. The terms and the order of the additions are those of q4k_tc with one segment:
// the same bits. P times as many warps read the matrix at once, and the chain of dependent mma is P times shorter.
// LO = 1: with the int8 low term of every block (xl: int8 [T][cols], sn: float32 [T][nb][2] = sigma, N).
template <int NB, int X, int LO = 0> __global__ void q4k_tc_terms(const uint8_t * W, const __half * xh, const float * s0, int T, float * y, int rows, int cols, const int8_t * xl = nullptr,
                                                                 const float * sn = nullptr) {
    __shared__ uint32_t lut[(X & 1) ? 1 : 256];
    extern __shared__ float terms[];    // [nb][lane][NB * 4]
    if (!(X & 1)) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) {
            const uint32_t lo = __half_as_ushort(__float2half((float) ((i & 15) - 8))), hi = __half_as_ushort(__float2half((float) ((i >> 4) - 8)));
            lut[i] = lo | (hi << 16);
        }
        __syncthreads();
    }
    auto cv = [&](uint32_t v) -> uint32_t { return (X & 1) ? code2a(v) : code2(v, lut); };
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, P = blockDim.x >> 5;
    const int gid = lane >> 2, tid = lane & 3;
    const int nb = cols / 256;
    const int row0 = blockIdx.x * 16, tok0 = blockIdx.y * (NB * 8);
    const uint32_t * wa = (const uint32_t *) (W + (size_t) (row0 + gid) * nb * 144);
    const uint32_t * wb = (const uint32_t *) (W + (size_t) (row0 + gid + 8) * nb * 144);
    const u64 * xp[NB];
    for (int f = 0; f < NB; ++f) {
        const int t = tok0 + f * 8 + gid;
        xp[f] = (const u64 *) (xh + (size_t) (t < T ? t : tok0) * cols) + tid;
    }
    const uint32_t * xlp[NB];
    if (LO)
        for (int f = 0; f < NB; ++f) {
            const int t = tok0 + f * 8 + gid;
            xlp[f] = (const uint32_t *) (xl + (size_t) (t < T ? t : tok0) * cols) + tid;
        }
    const int ts0 = tok0 + 2 * tid;
    const uint32_t * const rp = (const uint32_t *) W + (size_t) blockIdx.x * nb * 544;     // (X & 2): W is the tile layout
    auto load_block = [&](int b, uint32_t * r) {
        if (X & 2) {
            const uint32_t * t = rp + (size_t) b * 544;
            for (int ch = 0; ch < 8; ++ch) r[ch] = t[ch * 64 + lane], r[8 + ch] = t[ch * 64 + 32 + lane];
            r[16] = t[512 + gid], r[17] = t[528 + gid], r[18] = t[520 + gid], r[19] = t[536 + gid];
            return;
        }
        const uint32_t * pa = wa + b * 36, * pb = wb + b * 36;
        for (int ch = 0; ch < 8; ++ch) r[ch] = pa[4 + ch * 4 + tid], r[8 + ch] = pb[4 + ch * 4 + tid];
        r[16] = pa[0], r[17] = pa[2], r[18] = pb[0], r[19] = pb[2];
    };
    const int b_first = (int) ((long) warp * nb / P), b_last = (int) ((long) (warp + 1) * nb / P);
    uint32_t cur[20], nxt[20];
    if (b_first < b_last) load_block(b_first, nxt);
    for (int b = b_first; b < b_last; ++b) {
        for (int i = 0; i < 20; ++i) cur[i] = nxt[i];
        if (b + 1 < b_last) load_block(b + 1, nxt);
        float da, ea, db, eb;
        if (X & 2) da = __uint_as_float(cur[16]), ea = __uint_as_float(cur[17]), db = __uint_as_float(cur[18]), eb = __uint_as_float(cur[19]);
        else {
            da = __half2float(__ushort_as_half((unsigned short) (cur[16] & 0xffff)));
            ea = __fsub_rn(__fmul_rn(__half2float(__ushort_as_half((unsigned short) (cur[16] >> 16))), (float) (cur[17] & 63u)), __fmul_rn(8.0f, da));
            db = __half2float(__ushort_as_half((unsigned short) (cur[18] & 0xffff)));
            eb = __fsub_rn(__fmul_rn(__half2float(__ushort_as_half((unsigned short) (cur[18] >> 16))), (float) (cur[19] & 63u)), __fmul_rn(8.0f, db));
        }
        float part[NB][4];
        int ip[NB][4];
        for (int f = 0; f < NB; ++f) part[f][0] = part[f][1] = part[f][2] = part[f][3] = 0.0f, ip[f][0] = ip[f][1] = ip[f][2] = ip[f][3] = 0;
        for (int ch = 0; ch < 8; ++ch) {
            const int xo = b * 64 + (ch >> 1) * 16 + (ch & 1) * 4;
            const uint32_t va = cur[ch], vb = cur[8 + ch];
            const uint32_t a0 = cv(va), a1 = cv(vb), a2 = cv(va >> 16), a3 = cv(vb >> 16);
            const uint32_t g0 = cv(va >> 4), g1 = cv(vb >> 4), g2 = cv(va >> 20), g3 = cv(vb >> 20);
            for (int f = 0; f < NB; ++f) {
                const u64 x0 = xp[f][xo];
                mmaf(a0, a1, a2, a3, (uint32_t) x0, (uint32_t) (x0 >> 32), part[f][0], part[f][1], part[f][2], part[f][3]);
            }
            for (int f = 0; f < NB; ++f) {
                const u64 x1 = xp[f][xo + 8];
                mmaf(g0, g1, g2, g3, (uint32_t) x1, (uint32_t) (x1 >> 32), part[f][0], part[f][1], part[f][2], part[f][3]);
            }
            if (LO) {       // the same 32 + 32 columns in one instruction: low nibbles = columns 0..15, high nibbles = 16..31 of the operand
                const uint32_t i0 = code4s(va), i1 = code4s(vb), i2 = code4s(va >> 4), i3 = code4s(vb >> 4);
                for (int f = 0; f < NB; ++f) mmai(i0, i1, i2, i3, xlp[f][xo], xlp[f][xo + 8], ip[f][0], ip[f][1], ip[f][2], ip[f][3]);
            }
        }
        float * u = terms + ((size_t) b * 32 + lane) * (NB * 4);
        for (int f = 0; f < NB; ++f) {
            const int t0 = ts0 + f * 8, t1 = t0 + 1;
            const float s_0 = s0[(t0 < T ? t0 : tok0) * nb + b], s_1 = s0[(t1 < T ? t1 : tok0) * nb + b];
            u[f * 4 + 0] = __fmaf_rn(da, part[f][0], -__fmul_rn(ea, s_0));
            u[f * 4 + 1] = __fmaf_rn(da, part[f][1], -__fmul_rn(ea, s_1));
            u[f * 4 + 2] = __fmaf_rn(db, part[f][2], -__fmul_rn(eb, s_0));
            u[f * 4 + 3] = __fmaf_rn(db, part[f][3], -__fmul_rn(eb, s_1));
            if (LO) {
                const float * n0 = sn + ((size_t) (t0 < T ? t0 : tok0) * nb + b) * 2, * n1 = sn + ((size_t) (t1 < T ? t1 : tok0) * nb + b) * 2;
                u[f * 4 + 0] = __fadd_rn(u[f * 4 + 0], lo8_term(da, ea, ip[f][0], n0[0], n0[1]));
                u[f * 4 + 1] = __fadd_rn(u[f * 4 + 1], lo8_term(da, ea, ip[f][1], n1[0], n1[1]));
                u[f * 4 + 2] = __fadd_rn(u[f * 4 + 2], lo8_term(db, eb, ip[f][2], n0[0], n0[1]));
                u[f * 4 + 3] = __fadd_rn(u[f * 4 + 3], lo8_term(db, eb, ip[f][3], n1[0], n1[1]));
            }
        }
    }
    __syncthreads();
    if (warp) return;
    for (int f = 0; f < NB; ++f) {
        float tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int b = 0; b < nb; ++b) {
            const float * u = terms + ((size_t) b * 32 + lane) * (NB * 4) + f * 4;
            for (int i = 0; i < 4; ++i) tot[i] = __fadd_rn(tot[i], u[i]);
        }
        const int t0 = ts0 + f * 8, t1 = t0 + 1;
        if (t0 < T) {
            y[(size_t) t0 * rows + row0 + gid] = tot[0];
            y[(size_t) t0 * rows + row0 + gid + 8] = tot[2];
        }
        if (t1 < T) {
            y[(size_t) t1 * rows + row0 + gid] = tot[1];
            y[(size_t) t1 * rows + row0 + gid + 8] = tot[3];
        }
    }
}

// ---- the large tiling: both operands of a super-block in shared memory, fetched asynchronously
__device__ __forceinline__ void cp_async16(void * dst_shared, const void * src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst_shared)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async4(void * dst_shared, const void * src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst_shared)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async8(void * dst_shared, const void * src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"((uint32_t) __cvta_generic_to_shared(dst_shared)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait_all_but_last() { asm volatile("cp.async.wait_group 1;\n" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }

// A block = WB warps = WB * 16 consecutive output rows, and NB * 8 tokens. Per super-block the block holds in shared
// memory, in two buffers used in turn: the stored 144 bytes of each of its rows, the 256 activations of each of its
// tokens and their block sum. The copies of super-block b + 1 (cp.async) are under way while b is computed. Each
// warp computes its 16 rows for all tokens: the same instructions per (row, token) as q4k_tc.
// order = 1: the grid's first index is the token group, so that the blocks of the same rows (all token groups) run
// side by side and read their rows once from memory, then from the cache. dbg (timing experiments, wrong results):
// bit 0 no copies of activations, bit 1 no copies of rows, after the first two super-blocks.
// X (variants): bit 0 the codes become float16 by arithmetic (code2a; same values); bit 4 two barriers per
// super-block instead of one. Timing experiments with wrong
// results: bit 1 no conversion of the codes, bit 2 one activation load per run of 8 mma, bit 3 no copies at all after
// the first two super-blocks.
// R: row tiles per warp (1 or 2): with 2 a warp owns 32 rows, and an activation load serves two mma.
// LO = 1: with the int8 low term of every block (xl: int8 [T][cols], sn: float32 [T][nb][2] = sigma, N): a buffer
// also holds the 256 low bytes of each token (kLoStride words per token) and its (sigma, N).
constexpr int kLoStride = 72;       // 32-bit words per staged token: 64 used + 8 of padding (8 mod 32, as kStageStride)
template <int NB, int WB, int X, int R, int LO = 0> __global__ void q4k_tc_big(const uint8_t * W, const __half * xh, const float * s0, int T, float * y, int rows, int cols, int S, int order, int dbg,
                                                                          const int8_t * xl = nullptr, const float * sn = nullptr) {
    constexpr int NT = NB * 8, NR = WB * 16 * R;
    constexpr bool kTile = (X & 32) != 0;      // W is the tile layout (q4k_tc_repack): 2,176 consecutive bytes per (row tile, super-block)
    constexpr int kXs = NT * kStageStride * 8, kWs = kTile ? NR / 16 * 2176 : NR * 144, kSs = NT * 4;      // bytes of one buffer
    constexpr int kLs = LO ? NT * kLoStride * 4 : 0, kNs = LO ? NT * 8 : 0;
    __shared__ uint32_t lut[(X & 3) ? 1 : 256];
    extern __shared__ __align__(16) unsigned char dynb[];      // 2 x (activations, rows, sums)
    unsigned char * const dyn = dynb;
    if (!(X & 3))
        for (int i = threadIdx.x; i < 256; i += WB * 32) {
            const uint32_t lo = __half_as_ushort(__float2half((float) ((i & 15) - 8))), hi = __half_as_ushort(__float2half((float) ((i >> 4) - 8)));
            lut[i] = lo | (hi << 16);
        }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int gid = lane >> 2, tid = lane & 3;
    const int nb = cols / 256;
    const int rowb = (order ? blockIdx.y : blockIdx.x) * NR, row0 = rowb + warp * 16 * R, tok0 = (order ? blockIdx.x : blockIdx.y) * NT;
    auto cv = [&](uint32_t v) -> uint32_t { return (X & 2) ? v : (X & 1) ? code2a(v) : code2(v, lut); };
    // the copies: consecutive threads take consecutive 16-byte units of a row (144 bytes) and of a token (512 bytes),
    // so that a warp's copy instruction covers few, long pieces (measured: pieces of 16 bytes per thread pair cost a
    // third of the speed); one thread per token copies the block sum
    const float * const f_s = s0 + (size_t) (tok0 + (int) threadIdx.x < T ? tok0 + threadIdx.x : tok0) * nb;
    auto fetch = [&](int b, int buf) {
        if ((X & 8) && b > 1) return;
        unsigned char * base = dyn + (size_t) buf * (kXs + kWs + kSs + kLs + kNs);
        if (!dbg) {
            if (kTile) {
#pragma unroll 1
                for (int k = 0; k < (NR / 16 * 136 + WB * 32 - 1) / (WB * 32); ++k) {
                    const int j = threadIdx.x + k * (WB * 32);
                    if (j >= NR / 16 * 136) break;
                    const int tl = j / 136, u = j - tl * 136, tile = rowb / 16 + tl;
                    cp_async16(base + kXs + tl * 2176 + u * 16, W + ((size_t) (tile * 16 < rows ? tile : 0) * nb + b) * 2176 + u * 16);
                }
            } else
            for (int j = threadIdx.x; j < NR * 9; j += WB * 32) {
                const int r = j / 9, u = j - r * 9, row = rowb + r;
                cp_async16(base + kXs + r * 144 + u * 16, W + ((size_t) (row < rows ? row : 0) * nb + b) * 144 + u * 16);
            }
#pragma unroll 1
            for (int k = 0; k < (NT * 32 + WB * 32 - 1) / (WB * 32); ++k) {
                const int it = threadIdx.x + k * (WB * 32);
                if (it >= NT * 32) break;
                const int tk = it >> 5, u = it & 31, t = tok0 + tk;
                cp_async16(base + tk * (kStageStride * 8) + u * 16, (const unsigned char *) (xh + (size_t) (t < T ? t : tok0) * cols) + (size_t) b * 512 + u * 16);
            }
            if (threadIdx.x < NT) cp_async4(base + kXs + kWs + threadIdx.x * 4, f_s + b);
            if (LO) {
#pragma unroll 1
                for (int k = 0; k < (NT * 16 + WB * 32 - 1) / (WB * 32); ++k) {
                    const int it = threadIdx.x + k * (WB * 32);
                    if (it >= NT * 16) break;
                    const int tk = it >> 4, u = it & 15, t = tok0 + tk;
                    cp_async16(base + kXs + kWs + kSs + tk * (kLoStride * 4) + u * 16, (const unsigned char *) (xl + (size_t) (t < T ? t : tok0) * cols) + (size_t) b * 256 + u * 16);
                }
                if (threadIdx.x < NT) cp_async8(base + kXs + kWs + kSs + kLs + threadIdx.x * 8, sn + ((size_t) (tok0 + (int) threadIdx.x < T ? tok0 + threadIdx.x : tok0) * nb + b) * 2);
            }
            cp_async_commit();
            return;
        }
        for (int it = threadIdx.x; it < NT * 32 + NR * 9 + NT; it += WB * 32) {
            if (dbg && b > 1 && ((it < NT * 32) ? (dbg & 1) : it < NT * 32 + NR * 9 ? (dbg & 2) : 0)) continue;
            if (it < NT * 32) {
                const int tk = it >> 5, u = it & 31, t = tok0 + tk;
                cp_async16(base + tk * (kStageStride * 8) + u * 16, (const unsigned char *) (xh + (size_t) (t < T ? t : tok0) * cols) + (size_t) b * 512 + u * 16);
            } else if (it < NT * 32 + NR * 9) {
                const int j = it - NT * 32, r = j / 9, u = j - r * 9, row = rowb + r;
                cp_async16(base + kXs + r * 144 + u * 16, W + ((size_t) (row < rows ? row : 0) * nb + b) * 144 + u * 16);
            } else {
                const int tk = it - NT * 32 - NR * 9, t = tok0 + tk;
                cp_async4(base + kXs + kWs + tk * 4, s0 + (size_t) (t < T ? t : tok0) * nb + b);
            }
        }
        cp_async_commit();
    };
    fetch(0, 0);
    float acc[R][NB][4];
    int b = 0;
    for (int sg = 0; sg < S; ++sg) {
        const int b_end = (int) ((long) (sg + 1) * nb / S);
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int f = 0; f < NB; ++f) acc[r][f][0] = acc[r][f][1] = acc[r][f][2] = acc[r][f][3] = 0.0f;
        for (; b < b_end; ++b) {
            // this thread's copies of super-block b are there; after the barrier everyone's are, and everyone has left
            // super-block b - 1, whose buffer takes the copies of b + 1 while b is computed
            if (X & 16) {       // two barriers per super-block (fewer registers in the build: for 20 warps)
                if (b + 1 < nb) {
                    fetch(b + 1, (b + 1) & 1);
                    cp_async_wait_all_but_last();
                } else cp_async_wait_all();
                __syncthreads();
            } else {
                cp_async_wait_all();
                __syncthreads();
                if (b + 1 < nb) fetch(b + 1, (b + 1) & 1);
            }
            if (row0 < rows) {
            const unsigned char * base = dyn + (size_t) (b & 1) * (kXs + kWs + kSs + kLs + kNs);
            const u64 * xs = (const u64 *) base;
            const float * ss = (const float *) (base + kXs + kWs);
            const uint32_t * pa[R];
            float da[R], ea[R], db[R], eb[R], part[R][NB][4];
            int ip[LO ? R : 1][LO ? NB : 1][4];
            if (LO) {
#pragma unroll
                for (int r = 0; r < R; ++r)
#pragma unroll
                    for (int f = 0; f < NB; ++f) ip[r][f][0] = ip[r][f][1] = ip[r][f][2] = ip[r][f][3] = 0;
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (kTile) {
                    pa[r] = (const uint32_t *) (base + kXs) + (warp * R + r) * 544;
                    da[r] = __uint_as_float(pa[r][512 + gid]), ea[r] = __uint_as_float(pa[r][528 + gid]);
                    db[r] = __uint_as_float(pa[r][520 + gid]), eb[r] = __uint_as_float(pa[r][536 + gid]);
#pragma unroll
                    for (int f = 0; f < NB; ++f) part[r][f][0] = part[r][f][1] = part[r][f][2] = part[r][f][3] = 0.0f;
                    continue;
                }
                pa[r] = (const uint32_t *) (base + kXs) + ((warp * R + r) * 16 + gid) * 36;
                const uint32_t * pb = pa[r] + 8 * 36;
                da[r] = __half2float(__ushort_as_half((unsigned short) (pa[r][0] & 0xffff)));
                ea[r] = __fsub_rn(__fmul_rn(__half2float(__ushort_as_half((unsigned short) (pa[r][0] >> 16))), (float) (pa[r][2] & 63u)), __fmul_rn(8.0f, da[r]));
                db[r] = __half2float(__ushort_as_half((unsigned short) (pb[0] & 0xffff)));
                eb[r] = __fsub_rn(__fmul_rn(__half2float(__ushort_as_half((unsigned short) (pb[0] >> 16))), (float) (pb[2] & 63u)), __fmul_rn(8.0f, db[r]));
#pragma unroll
                for (int f = 0; f < NB; ++f) part[r][f][0] = part[r][f][1] = part[r][f][2] = part[r][f][3] = 0.0f;
            }
#pragma unroll 1
            for (int ch = 0; ch < 8; ++ch) {
                const int xo = (ch >> 1) * 16 + (ch & 1) * 4 + tid;
                uint32_t a[R][4], g[R][4];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t va = kTile ? pa[r][ch * 64 + lane] : pa[r][4 + ch * 4 + tid], vb = kTile ? pa[r][ch * 64 + 32 + lane] : pa[r][8 * 36 + 4 + ch * 4 + tid];
                    a[r][0] = cv(va), a[r][1] = cv(vb), a[r][2] = cv(va >> 16), a[r][3] = cv(vb >> 16);
                    g[r][0] = cv(va >> 4), g[r][1] = cv(vb >> 4), g[r][2] = cv(va >> 20), g[r][3] = cv(vb >> 20);
                }
#pragma unroll
                for (int f = 0; f < NB; ++f) {
                    const u64 x0 = xs[(((X & 4) ? 0 : f) * 8 + gid) * kStageStride + xo];
#pragma unroll
                    for (int r = 0; r < R; ++r) mmaf(a[r][0], a[r][1], a[r][2], a[r][3], (uint32_t) x0, (uint32_t) (x0 >> 32), part[r][f][0], part[r][f][1], part[r][f][2], part[r][f][3]);
                }
#pragma unroll
                for (int f = 0; f < NB; ++f) {
                    const u64 x1 = xs[(((X & 4) ? 0 : f) * 8 + gid) * kStageStride + xo + 8];
#pragma unroll
                    for (int r = 0; r < R; ++r) mmaf(g[r][0], g[r][1], g[r][2], g[r][3], (uint32_t) x1, (uint32_t) (x1 >> 32), part[r][f][0], part[r][f][1], part[r][f][2], part[r][f][3]);
                }
                if (LO) {
                    const uint32_t * xls = (const uint32_t *) (base + kXs + kWs + kSs);
                    uint32_t ai[R][4];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint32_t va = kTile ? pa[r][ch * 64 + lane] : pa[r][4 + ch * 4 + tid], vb = kTile ? pa[r][ch * 64 + 32 + lane] : pa[r][8 * 36 + 4 + ch * 4 + tid];
                        ai[r][0] = code4s(va), ai[r][1] = code4s(vb), ai[r][2] = code4s(va >> 4), ai[r][3] = code4s(vb >> 4);
                    }
#pragma unroll
                    for (int f = 0; f < NB; ++f) {
                        const uint32_t l0 = xls[(f * 8 + gid) * kLoStride + xo], l1 = xls[(f * 8 + gid) * kLoStride + xo + 8];
#pragma unroll
                        for (int r = 0; r < R; ++r) mmai(ai[r][0], ai[r][1], ai[r][2], ai[r][3], l0, l1, ip[r][f][0], ip[r][f][1], ip[r][f][2], ip[r][f][3]);
                    }
                }
            }
#pragma unroll
            for (int f = 0; f < NB; ++f) {
                const float s_0 = ss[f * 8 + 2 * tid], s_1 = ss[f * 8 + 2 * tid + 1];
                if (LO) {       // the block term of q4k_tc_terms<.., 1>: (hi term + low term), then the running sum
                    const float * ns = (const float *) (base + kXs + kWs + kSs + kLs) + (f * 8 + 2 * tid) * 2;
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        acc[r][f][0] = __fadd_rn(acc[r][f][0], __fadd_rn(__fmaf_rn(da[r], part[r][f][0], -__fmul_rn(ea[r], s_0)), lo8_term(da[r], ea[r], ip[r][f][0], ns[0], ns[1])));
                        acc[r][f][1] = __fadd_rn(acc[r][f][1], __fadd_rn(__fmaf_rn(da[r], part[r][f][1], -__fmul_rn(ea[r], s_1)), lo8_term(da[r], ea[r], ip[r][f][1], ns[2], ns[3])));
                        acc[r][f][2] = __fadd_rn(acc[r][f][2], __fadd_rn(__fmaf_rn(db[r], part[r][f][2], -__fmul_rn(eb[r], s_0)), lo8_term(db[r], eb[r], ip[r][f][2], ns[0], ns[1])));
                        acc[r][f][3] = __fadd_rn(acc[r][f][3], __fadd_rn(__fmaf_rn(db[r], part[r][f][3], -__fmul_rn(eb[r], s_1)), lo8_term(db[r], eb[r], ip[r][f][3], ns[2], ns[3])));
                    }
                    continue;
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    acc[r][f][0] = __fadd_rn(acc[r][f][0], __fmaf_rn(da[r], part[r][f][0], -__fmul_rn(ea[r], s_0)));
                    acc[r][f][1] = __fadd_rn(acc[r][f][1], __fmaf_rn(da[r], part[r][f][1], -__fmul_rn(ea[r], s_1)));
                    acc[r][f][2] = __fadd_rn(acc[r][f][2], __fmaf_rn(db[r], part[r][f][2], -__fmul_rn(eb[r], s_0)));
                    acc[r][f][3] = __fadd_rn(acc[r][f][3], __fmaf_rn(db[r], part[r][f][3], -__fmul_rn(eb[r], s_1)));
                }
            }
            }
            if (X & 16) __syncthreads();
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r * 16 >= rows) continue;
#pragma unroll
            for (int f = 0; f < NB; ++f) {
                const int t0 = tok0 + f * 8 + 2 * tid, t1 = t0 + 1;
                if (t0 < T) {
                    float * ya = y + (size_t) t0 * rows + row0 + r * 16 + gid;
                    ya[0] = sg ? __fadd_rn(ya[0], acc[r][f][0]) : acc[r][f][0];
                    ya[8] = sg ? __fadd_rn(ya[8], acc[r][f][2]) : acc[r][f][2];
                }
                if (t1 < T) {
                    float * yb = y + (size_t) t1 * rows + row0 + r * 16 + gid;
                    yb[0] = sg ? __fadd_rn(yb[0], acc[r][f][1]) : acc[r][f][1];
                    yb[8] = sg ? __fadd_rn(yb[8], acc[r][f][3]) : acc[r][f][3];
                }
            }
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

// The low part of a split representation: as q4k_tc_prep_k on (x - float(hi)) * 4096 (exact difference, exact scaling).
__global__ void q4k_tc_prep_lo_k(const float * x, const __half * hi, long n_warps, int cols, __half * xh, float * s0, int nb) {
    const long w = ((long) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (w >= n_warps) return;
    const int lane = threadIdx.x & 31;
    const long t = w / nb;
    const int b = (int) (w % nb);
    const size_t at = (size_t) t * cols + (size_t) b * 256 + lane * 8;
    float s = 0.0f;
    for (int i = 0; i < 8; ++i) {
        const __half h = __float2half_rn(__fmul_rn(__fsub_rn(x[at + i], __half2float(hi[at + i])), kTcSplitScale));
        xh[at + i] = h;
        s = __fadd_rn(s, __half2float(h));
    }
    for (int o = 16; o > 0; o >>= 1) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, o));
    if (lane == 0) s0[(size_t) t * nb + b] = s;
}

// The int8 low term of a split representation: per (token, super-block) lo = x - float(hi) (exact),
// sigma = fl(max|lo| / 127), n = rint(lo / sigma) in [-127, 127], N = sum of n. One warp per (token, super-block).
__global__ void q4k_tc_prep_lo8_k(const float * x, const __half * hi, long n_warps, int cols, int8_t * xl, float * sn, int nb) {
    const long w = ((long) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (w >= n_warps) return;
    const int lane = threadIdx.x & 31;
    const long t = w / nb;
    const int b = (int) (w % nb);
    const size_t at = (size_t) t * cols + (size_t) b * 256 + lane * 8;
    float lo[8], m = 0.0f;
    for (int i = 0; i < 8; ++i) {
        lo[i] = __fsub_rn(x[at + i], __half2float(hi[at + i]));
        m = fmaxf(m, fabsf(lo[i]));
    }
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float sigma = __fdiv_rn(m, 127.0f);
    int sum = 0;
    for (int i = 0; i < 8; ++i) {
        int n = sigma > 0.0f ? __float2int_rn(__fdiv_rn(lo[i], sigma)) : 0;
        n = n > 127 ? 127 : n < -127 ? -127 : n;
        xl[at + i] = (int8_t) n;
        sum += n;
    }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) sn[((size_t) t * nb + b) * 2] = sigma, sn[((size_t) t * nb + b) * 2 + 1] = (float) sum;
}

// The repacked layout: word i of (row tile, super-block). Words 0..511: [ch][half][gid][tid] = code word 4 + 4 ch + tid
// of row 8 half + gid; 512..527: float32 d of the 16 rows; 528..543: float32 e of the 16 rows.
__global__ void q4k_tc_repack_k(const uint8_t * W, long n_words, int nb, uint32_t * out) {
    const long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_words) return;
    const int w = (int) (i % 544);
    const long tb = i / 544;
    const long tile = tb / nb;
    const int b = (int) (tb % nb);
    if (w < 512) {
        const int ch = w >> 6, row = ((w >> 5) & 1) * 8 + ((w >> 2) & 7), tid = w & 3;
        out[i] = ((const uint32_t *) (W + ((size_t) (tile * 16 + row) * nb + b) * 144))[4 + ch * 4 + tid];
    } else {
        const int row = (w - 512) & 15;
        const uint32_t * blk = (const uint32_t *) (W + ((size_t) (tile * 16 + row) * nb + b) * 144);
        const float d = __half2float(__ushort_as_half((unsigned short) (blk[0] & 0xffff)));
        const float e = __fsub_rn(__fmul_rn(__half2float(__ushort_as_half((unsigned short) (blk[0] >> 16))), (float) (blk[2] & 63u)), __fmul_rn(8.0f, d));
        out[i] = __float_as_uint(w < 528 ? d : e);
    }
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

template <int NB, int STAGE, int PF> void launch(const Q4KMat & m, const TcIn & in, int T, float * y, const TcTiling & tl, int S) {
    const int tiles = m.rows / 16;
    int wpb = tl.wpb;
    if (STAGE) wpb = 8;                         // the staging loops are written for 256 threads
    if (tl.split) wpb = S * std::max(1, std::min(wpb / S, 32 / S));
    if (wpb > 32) throw std::logic_error("q4k_tc_matmul: more than 32 warps per block");
    const int tiles_per_block = tl.split ? wpb / S : wpb;
    const dim3 grid((tiles + tiles_per_block - 1) / tiles_per_block, (T + NB * 8 - 1) / (NB * 8));
    const size_t sh = STAGE ? (size_t) NB * 8 * kStageStride * 8 : tl.split ? (size_t) wpb * 32 * NB * 4 * sizeof(float) : 0;
    static size_t set = 0;                      // per instantiation
    if (sh > set) ck(cudaFuncSetAttribute(q4k_tc<NB, STAGE, PF>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sh), "shared memory size"), set = sh;
    q4k_tc<NB, STAGE, PF><<<grid, wpb * 32, sh, hs()>>>(m.blocks, (const __half *) in.xh, in.s0, T, y, m.rows, m.cols, S, tl.split ? 1 : 0, tl.dbg, tl.repacked);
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
    if (in.xl) cudaFree(in.xl);
    if (in.sn) cudaFree(in.sn);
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

void q4k_tc_prep_lo(const float * d_x, const TcIn & hi, int T, TcIn & lo) {
    if (T < 1) return;
    if (T > lo.max_tokens || hi.cols != lo.cols) throw std::logic_error("q4k_tc_prep_lo: buffers");
    const int nb = lo.cols / 256;
    const long n_warps = (long) T * nb;
    q4k_tc_prep_lo_k<<<(unsigned) ((n_warps + 7) / 8), 256, 0, hs()>>>(d_x, (const __half *) hi.xh, n_warps, lo.cols, (__half *) lo.xh, lo.s0, nb);
    ck(cudaGetLastError(), "q4k_tc_prep_lo launch");
}

template <int NB, int WB, int X = 0, int R = 1, int LO = 0> void launch_big(const Q4KMat & m, const TcIn & in, int T, float * y, int S, int order, int dbg, const uint32_t * rp = nullptr) {
    const unsigned gr = (m.rows + WB * 16 * R - 1) / (WB * 16 * R), gt = (T + NB * 8 - 1) / (NB * 8);
    const dim3 grid(order ? gt : gr, order ? gr : gt);
    const size_t sh = 2 * ((size_t) NB * 8 * kStageStride * 8 + (size_t) WB * R * ((X & 32) ? 2176 : 16 * 144) + (size_t) NB * 8 * 4 + (LO ? (size_t) NB * 8 * (kLoStride * 4 + 8) : 0));
    if (((X & 32) != 0) != (rp != nullptr)) throw std::logic_error("q4k_tc_matmul: layout");
    static bool set = false;
    if (!set) ck(cudaFuncSetAttribute(q4k_tc_big<NB, WB, X, R, LO>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sh), "shared memory size"), set = true;
    q4k_tc_big<NB, WB, X, R, LO><<<grid, WB * 32, sh, hs()>>>(rp ? (const uint8_t *) rp : m.blocks, (const __half *) in.xh, in.s0, T, y, m.rows, m.cols, S, order, dbg, LO ? in.xl : nullptr,
                                                         LO ? in.sn : nullptr);
}

template <int NB, int X, int LO = 0> void launch_terms(const Q4KMat & m, const TcIn & in, int T, float * y, int P, const uint32_t * rp = nullptr) {
    if (((X & 2) != 0) != (rp != nullptr)) throw std::logic_error("q4k_tc_matmul: layout");
    const int nb = m.cols / 256;
    P = std::max(1, std::min(P, std::min(nb, 32)));
    const dim3 grid(m.rows / 16, (T + NB * 8 - 1) / (NB * 8));
    const size_t sh = (size_t) nb * 32 * NB * 4 * sizeof(float);
    static size_t set = 0;
    if (sh > set) ck(cudaFuncSetAttribute(q4k_tc_terms<NB, X, LO>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sh), "shared memory size"), set = sh;
    q4k_tc_terms<NB, X, LO><<<grid, P * 32, sh, hs()>>>(rp ? (const uint8_t *) rp : m.blocks, (const __half *) in.xh, in.s0, T, y, m.rows, m.cols, LO ? in.xl : nullptr, LO ? in.sn : nullptr);
}

int q4k_tc_segments_split(int cols) {
    const int nb = cols / 256;
    return std::max(1, (nb + 6) / 13);
}

// One segment: the plain ascending sum over the super-blocks (the arithmetic of the tag muse-tc-fused-v1).
// HOUSHO_MUSE_TC_SEGMENTS=1 (experimental, read once per process): the shape-fixed segments of
// q4k_tc_segments_split, another summation order, hence other bits; it is never chosen per step.
int q4k_tc_segments(int cols) {
    static const bool split = getenv("HOUSHO_MUSE_TC_SEGMENTS") && atoi(getenv("HOUSHO_MUSE_TC_SEGMENTS"));
    return split ? q4k_tc_segments_split(cols) : 1;
}

// The tiling of a launch: a choice of speed only (every tiling gives the same bits). Rules from the microbenchmark
// (tests/muse_gemm_bench.cu, results/muse-tc): few tokens: one token group per warp, the matrix read once; a matrix
// with few rows: one warp per column segment so that more warps read it; many tokens and enough blocks to fill the
// device: activations staged in shared memory, 64 or 128 tokens per pass.
// The tiling of a product: a function of the matrix shape and the number of tokens only. Every tiling of the family
// gives the same bits per (row, token), so this choice is free; the switches below exist for measurements.
//   HOUSHO_MUSE_TC_BIG=0     without the large tiling (stage 3)
//   HOUSHO_MUSE_TC_TERMS=0   without the block-term tiling for few tokens
//   HOUSHO_MUSE_TC_ORDER=1   large tiling with the token groups as the grid's first index (measured: no gain)
TcTiling q4k_tc_default_tiling(const Q4KMat & m, int T) {
    TcTiling tl;
    const int tiles = m.rows / 16, nb = m.cols / 256, S = q4k_tc_segments(m.cols);
    const bool few_rows = tiles < 1024 && S > 1;
    auto staged_blocks = [&](int n) { return (long) ((tiles + 7) / 8) * ((T + n * 8 - 1) / (n * 8)); };
    auto flag = [](const char * name, int def) { const char * e = getenv(name); return e && *e ? atoi(e) : def; };
    static const int big = flag("HOUSHO_MUSE_TC_BIG", 1), terms = flag("HOUSHO_MUSE_TC_TERMS", 1), order = flag("HOUSHO_MUSE_TC_ORDER", 0);
    static const int arith = flag("HOUSHO_MUSE_TC_ARITH", 1);      // codes to float16 by arithmetic (1) or by table (0): same values
    tl.repacked = m.tiles;      // the tile layout where the matrix has it
    if (big && T > 16 && S == 1) {
        // The large tiling. A block occupies an SM (about 140 KB of shared memory), so the blocks run in waves of
        // 108; the time of a wave is that of a block. Estimated time = waves x rows x tokens of a block / rate, with
        // the rates measured at many tokens (TFLOPS; tile layout, codes by arithmetic). Taken if the device is at
        // least a third full in its last wave or the wave is not the only one.
        static const struct { int nb, w; double rate; } cand[4] = {{8, 16, 138.0}, {8, 12, 129.0}, {8, 8, 113.0}, {4, 8, 93.0}};
        double best = 0;
        for (const auto & c : cand) {
            const long blocks = (long) ((tiles + c.w - 1) / c.w) * ((T + c.nb * 8 - 1) / (c.nb * 8));
            if (blocks < 36 || (blocks < 54 && nb < 32)) continue;     // (short rows and half the device idle: block terms are faster)
            const double t = (double) ((blocks + 107) / 108) * c.w * c.nb / c.rate;
            if (best == 0 || t < best) best = t, tl.nb = c.nb, tl.wpb = c.w;
        }
        if (best > 0) {
            tl.stage = 3, tl.order = order, tl.var = arith || m.tiles;
            return tl;
        }
    }
    if (terms && S == 1 && (T <= 128 || tiles <= 64)) {
        // Few tokens, or too few rows for the large tiling: P warps per (row tile, token group), each a range of
        // super-blocks (block terms, added in ascending order by one warp). P as measured on the five shapes of a
        // layer: up to 8 tokens about 6 super-blocks per warp, at least 4 warps; up to 16 tokens 6 warps; 13 where
        // that leaves fewer than 512 warps; beyond 16 tokens about 1,200 warps in all.
        const int nt = T <= 8 ? 1 : 2;
        const long units = (long) tiles * ((T + nt * 8 - 1) / (nt * 8));
        long want = T <= 8 ? std::max(4L, (long) (nb + 3) / 6) : T <= 16 ? 6 : (1200 + units - 1) / units;
        if (T <= 16 && units * want < 512) want = 13;
        tl.nb = nt, tl.split = 2, tl.wpb = (int) std::max(1L, std::min((long) std::min(nb, 13), want)), tl.var = arith || m.tiles;
        return tl;
    }
    if (T <= 8) tl.nb = 1, tl.pf = 2, tl.split = few_rows, tl.wpb = few_rows ? 8 : 4;
    else if (T <= 16) tl.nb = 2, tl.pf = 1, tl.split = few_rows, tl.wpb = few_rows ? 8 : 4;
    else if (T <= 32) {
        tl.nb = 4;
        if (staged_blocks(4) >= 108) tl.stage = 2, tl.wpb = 8, tl.pf = 1;
        else tl.pf = 2, tl.split = few_rows, tl.wpb = few_rows ? 8 : 4;
    } else if (T >= 128 && staged_blocks(16) >= 108) tl.nb = 16, tl.stage = 2, tl.wpb = 8, tl.pf = 1;
    else if (staged_blocks(8) >= 108) tl.nb = 8, tl.stage = 2, tl.wpb = 8, tl.pf = 1;
    else tl.nb = 8, tl.pf = 1, tl.split = few_rows, tl.wpb = few_rows ? 8 : 4;
    return tl;
}

void q4k_tc_matmul_tiled(const Q4KMat & m, const TcIn & in, int T, float * d_y, const TcTiling & tl, int segments) {
    if (T < 1) return;
    if (m.rows % 16 || m.cols != in.cols || T > in.max_tokens) throw std::logic_error("q4k_tc_matmul: shape");
    const int S = segments > 0 ? segments : q4k_tc_segments(m.cols);
    if (!m.blocks && !tl.repacked) throw std::logic_error("q4k_tc_matmul: the matrix has only the tile layout");
    if (tl.wpb < 1 || S > m.cols / 256 || (tl.split && tl.stage) || (tl.split && S > 32)) throw std::logic_error("q4k_tc_matmul: tiling");
    if (tl.split == 2) {            // block terms by wpb warps per row tile (one segment only)
        if (S != 1 || tl.stage) throw std::logic_error("q4k_tc_matmul: tiling");
        switch (tl.nb + (tl.var ? 10 : 0) + (tl.repacked ? 20 : 0)) {
            case 1: launch_terms<1, 0>(m, in, T, d_y, tl.wpb); break;
            case 2: launch_terms<2, 0>(m, in, T, d_y, tl.wpb); break;
            case 11: launch_terms<1, 1>(m, in, T, d_y, tl.wpb); break;
            case 12: launch_terms<2, 1>(m, in, T, d_y, tl.wpb); break;
            case 31: launch_terms<1, 3>(m, in, T, d_y, tl.wpb, tl.repacked); break;
            case 32: launch_terms<2, 3>(m, in, T, d_y, tl.wpb, tl.repacked); break;
            default: throw std::logic_error("q4k_tc_matmul: tiling not built");
        }
        ck(cudaGetLastError(), "q4k_tc_matmul launch");
        return;
    }
    if (tl.stage == 3) {            // the large tiling: wpb = 8, 12 or 16
        if (tl.split) throw std::logic_error("q4k_tc_matmul: tiling");
        if (tl.repacked) {      // the tile layout, codes by arithmetic
            if (tl.rt != 1 || (tl.var != 1 && tl.var != 17)) throw std::logic_error("q4k_tc_matmul: tiling not built");
            switch (tl.nb * 100 + tl.wpb + (tl.var == 17 ? 10000 : 0)) {
                case 10816: launch_big<8, 16, 49>(m, in, T, d_y, S, tl.order, tl.dbg, tl.repacked); break;
                case 10820: launch_big<8, 20, 49>(m, in, T, d_y, S, tl.order, tl.dbg, tl.repacked); break;
                case 820: launch_big<8, 20, 33>(m, in, T, d_y, S, tl.order, tl.dbg, tl.repacked); break;
                case 818: launch_big<8, 18, 33>(m, in, T, d_y, S, tl.order, tl.dbg, tl.repacked); break;
                case 408: launch_big<4, 8, 33>(m, in, T, d_y, S, tl.order, tl.dbg, tl.repacked); break;
                case 808: launch_big<8, 8, 33>(m, in, T, d_y, S, tl.order, tl.dbg, tl.repacked); break;
                case 812: launch_big<8, 12, 33>(m, in, T, d_y, S, tl.order, tl.dbg, tl.repacked); break;
                case 816: launch_big<8, 16, 33>(m, in, T, d_y, S, tl.order, tl.dbg, tl.repacked); break;
                default: throw std::logic_error("q4k_tc_matmul: tiling not built");
            }
            ck(cudaGetLastError(), "q4k_tc_matmul launch");
            return;
        }
        if (tl.rt == 2) {       // two row tiles per warp
            switch (tl.var * 10000 + tl.nb * 100 + tl.wpb) {
                case 808: launch_big<8, 8, 0, 2>(m, in, T, d_y, S, tl.order, tl.dbg); break;
                case 10808: launch_big<8, 8, 1, 2>(m, in, T, d_y, S, tl.order, tl.dbg); break;
                case 10810: launch_big<8, 10, 1, 2>(m, in, T, d_y, S, tl.order, tl.dbg); break;
                case 10408: launch_big<4, 8, 1, 2>(m, in, T, d_y, S, tl.order, tl.dbg); break;
                default: throw std::logic_error("q4k_tc_matmul: tiling not built");
            }
            ck(cudaGetLastError(), "q4k_tc_matmul launch");
            return;
        }
        switch (tl.var * 10000 + tl.nb * 100 + tl.wpb) {
            case 10820: launch_big<8, 20, 17>(m, in, T, d_y, S, tl.order, tl.dbg); break;
            case 170816: launch_big<8, 16, 17>(m, in, T, d_y, S, tl.order, tl.dbg); break;
            case 10408: launch_big<4, 8, 1>(m, in, T, d_y, S, tl.order, tl.dbg); break;
            case 10416: launch_big<4, 16, 1>(m, in, T, d_y, S, tl.order, tl.dbg); break;
            case 10808: launch_big<8, 8, 1>(m, in, T, d_y, S, tl.order, tl.dbg); break;
            case 10812: launch_big<8, 12, 1>(m, in, T, d_y, S, tl.order, tl.dbg); break;
            case 10816: launch_big<8, 16, 1>(m, in, T, d_y, S, tl.order, tl.dbg); break;
            case 20816: launch_big<8, 16, 2>(m, in, T, d_y, S, tl.order, tl.dbg); break;
            case 40816: launch_big<8, 16, 4>(m, in, T, d_y, S, tl.order, tl.dbg); break;
            case 80816: launch_big<8, 16, 8>(m, in, T, d_y, S, tl.order, tl.dbg); break;
            case 90816: launch_big<8, 16, 9>(m, in, T, d_y, S, tl.order, tl.dbg); break;
            case 140816: launch_big<8, 16, 14>(m, in, T, d_y, S, tl.order, tl.dbg); break;
            case 140808: launch_big<8, 8, 14>(m, in, T, d_y, S, tl.order, tl.dbg); break;
            case 408: launch_big<4, 8>(m, in, T, d_y, S, tl.order, tl.dbg); break;
            case 416: launch_big<4, 16>(m, in, T, d_y, S, tl.order, tl.dbg); break;
            case 808: launch_big<8, 8>(m, in, T, d_y, S, tl.order, tl.dbg); break;
            case 812: launch_big<8, 12>(m, in, T, d_y, S, tl.order, tl.dbg); break;
            case 816: launch_big<8, 16>(m, in, T, d_y, S, tl.order, tl.dbg); break;
            default: throw std::logic_error("q4k_tc_matmul: tiling not built");
        }
        ck(cudaGetLastError(), "q4k_tc_matmul launch");
        return;
    }
    const int key = tl.nb * 100 + tl.stage * 10 + tl.pf;
    switch (key) {
#define TC_CASE(NB, ST, PF) case NB * 100 + ST * 10 + PF: launch<NB, ST, PF>(m, in, T, d_y, tl, S); break;
        TC_CASE(1, 0, 0) TC_CASE(1, 0, 1) TC_CASE(1, 0, 2) TC_CASE(1, 0, 4)
        TC_CASE(2, 0, 1) TC_CASE(2, 0, 2)
        TC_CASE(4, 0, 1) TC_CASE(4, 0, 2)
        TC_CASE(8, 0, 0) TC_CASE(8, 0, 1)
        TC_CASE(16, 0, 1)
        TC_CASE(4, 1, 1) TC_CASE(8, 1, 1)
        TC_CASE(4, 2, 1) TC_CASE(8, 2, 1) TC_CASE(16, 2, 1)
#undef TC_CASE
        default: throw std::logic_error("q4k_tc_matmul: tiling not built");
    }
    ck(cudaGetLastError(), "q4k_tc_matmul launch");
}

void q4k_tc_matmul(const Q4KMat & m, const TcIn & in, int T, float * d_y) { q4k_tc_matmul_tiled(m, in, T, d_y, q4k_tc_default_tiling(m, T), 0); }

void q4k_tc_in_alloc_lo8(TcIn & in) {
    if (in.xl) return;
    const size_t nx = (size_t) in.max_tokens * in.cols, ns = (size_t) in.max_tokens * (in.cols / 256) * 8;
    ck(cudaMalloc(&in.xl, nx), "cudaMalloc");
    ck(cudaMalloc(&in.sn, ns), "cudaMalloc");
    in.bytes += nx + ns;
}

void q4k_tc_prep_lo8(const float * d_x, int T, TcIn & in) {
    if (T < 1) return;
    if (T > in.max_tokens || !in.xl) throw std::logic_error("q4k_tc_prep_lo8: buffers");
    const int nb = in.cols / 256;
    const long n_warps = (long) T * nb;
    q4k_tc_prep_lo8_k<<<(unsigned) ((n_warps + 7) / 8), 256, 0, hs()>>>(d_x, (const __half *) in.xh, n_warps, in.cols, in.xl, in.sn, nb);
    ck(cudaGetLastError(), "q4k_tc_prep_lo8 launch");
}

// The tiling is a choice of speed only here too: the two kernels compute the same block terms and add them in the
// same order. The large tiling takes 12 warps where the float16 product takes 16 (the low bytes need the room).
void q4k_tc_matmul_lo8(const Q4KMat & m, const TcIn & in, int T, float * d_y, int force) {
    if (T < 1) return;
    if (m.rows % 16 || m.cols != in.cols || T > in.max_tokens || !in.xl) throw std::logic_error("q4k_tc_matmul_lo8: shape or buffers");
    if (!m.tiles) throw std::logic_error("q4k_tc_matmul_lo8: the matrix needs the tile layout");
    if (q4k_tc_segments(m.cols) != 1) throw std::logic_error("q4k_tc_matmul_lo8: one segment only");
    const TcTiling tl = q4k_tc_default_tiling(m, T);
    const int nb = m.cols / 256;
    if (force != 1 && (tl.stage == 3 || force == 2)) {
        const int w = tl.stage == 3 ? std::min(tl.wpb, 12) : 8, n = tl.stage == 3 ? tl.nb : 8;
        switch (n * 100 + w) {
            case 812: launch_big<8, 12, 33, 1, 1>(m, in, T, d_y, 1, 0, 0, m.tiles); break;
            case 808: launch_big<8, 8, 33, 1, 1>(m, in, T, d_y, 1, 0, 0, m.tiles); break;
            case 408: launch_big<4, 8, 33, 1, 1>(m, in, T, d_y, 1, 0, 0, m.tiles); break;
            default: throw std::logic_error("q4k_tc_matmul_lo8: tiling not built");
        }
    } else {
        const int nt = T <= 8 ? 1 : 2, P = tl.split == 2 ? tl.wpb : std::min(nb, 13);
        if (nt == 1) launch_terms<1, 3, 1>(m, in, T, d_y, P, m.tiles);
        else launch_terms<2, 3, 1>(m, in, T, d_y, P, m.tiles);
    }
    ck(cudaGetLastError(), "q4k_tc_matmul_lo8 launch");
}

uint32_t * q4k_tc_repack(const Q4KMat & m, size_t * bytes) {
    const long n = (long) (m.rows / 16) * (m.cols / 256) * 544;
    uint32_t * out = nullptr;
    ck(cudaMalloc(&out, (size_t) n * 4), "cudaMalloc");
    q4k_tc_repack_k<<<(unsigned) ((n + 255) / 256), 256, 0, hs()>>>(m.blocks, n, m.cols / 256, out);
    ck(cudaGetLastError(), "q4k_tc_repack launch");
    if (bytes) *bytes = (size_t) n * 4;
    return out;
}

void q4k_tc_to_tiles(Q4KMat & m, bool keep_stored) {
    if (m.tiles || !m.blocks) return;
    if (m.rows % 16) throw std::logic_error("q4k_tc_to_tiles: rows");
    m.tiles = q4k_tc_repack(m, &m.tile_bytes);
    m.bytes = (keep_stored ? m.bytes : 0) + m.tile_bytes;      // bytes on the device
    if (keep_stored) return;
    ck(cudaStreamSynchronize(hs()), "synchronize");
    cudaFree(m.blocks);
    m.blocks = nullptr;
}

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
    static float * d_out = nullptr;     // diagnostics only: one buffer, kept
    static size_t cap = 0;
    if (blocks > cap) {
        if (d_out) cudaFree(d_out);
        ck(cudaMalloc(&d_out, blocks * 4), "cudaMalloc");
        cap = blocks;
    }
    q4k_tc_max_abs_k<<<(unsigned) blocks, 256, 0, hs()>>>(d_x, n, per_block, d_out);
    ck(cudaGetLastError(), "q4k_tc_max_abs launch");
    ck(cudaStreamSynchronize(hs()), "synchronize");
    std::vector<float> h(blocks);
    ck(cudaMemcpy(h.data(), d_out, blocks * 4, cudaMemcpyDeviceToHost), "readback");
    float mx = 0.0f;
    for (float v : h) {
        if (v != v) return v;
        mx = std::max(mx, v);
    }
    return mx;
}

} // namespace housho::native::cuda
