// Q4_K products on Tensor Cores: the kernel family "tc" (the scalar family is cuda/q4k.h; the two families agree
// within a tolerance, not bit for bit).
//
// Precondition (checked by q4k_tc_nonuniform, true for every block of the Muse Glimmer file): a super-block of 256
// weights has ONE scale and ONE minimum, w = d * q - dmin * m with the 4-bit code q, i.e. all 8 sub-block scale
// codes are 1 and the 8 minimum codes are equal.
//
// What is computed, exactly. For an output row o and a token t, with xh = the activation rounded to float16:
//   block b (256 columns):  p_b = sum over the block of (q - 8) * xh    by 16 chained mma.sync m16n8k16 instructions
//                                 (float16 operands, float32 accumulator, started at 0), in a fixed order of the
//                                 16-column groups and with a fixed assignment of columns to operand slots; the codes
//                                 q - 8 in -8..7 are exact in float16, so the weights carry no rounding at all
//                           s_b = sum of the block's 256 xh in float32, fixed order (q4k_tc_prep)
//                           e_b = fl32(fl32(dmin * m) - 8 * d)
//   segment s               the blocks [s nb / S, (s + 1) nb / S) of the nb blocks of a row, S = q4k_tc_segments(cols):
//                           g_s = (((0 + u_b) + u_b+1) + ...) with u_b = fl32(d_b * p_b - fl32(e_b * s_b)) (one fused
//                           multiply-add), blocks in ascending order, float32
//   result                  y = (((0 + g_0) + g_1) + ...), segments in ascending order, float32
// Row o always sits in row o % 16 of the weight operand. Nothing above depends on T, on the token's index in the
// batch, or on the tile shape a launch uses: the tiling parameters only choose which warp computes which
// (row, token) pairs. The one property of the hardware this relies on is that an element of an mma result depends
// only on its own operand row, operand column and accumulator, not on its slot in the fragment nor on the other
// elements; tests/muse_gemm_bench.cu checks it on real tensors (a token alone, in batches of every size, at other
// indexes, and across all tilings).
//
// Numerical difference to the scalar family: only the rounding of the activations to float16 (relative 2^-11 per
// activation at most; a value above 65504 in magnitude would become infinite) and the order of the float32 sums.
#pragma once

#include "housho/native/cuda/q4k.h"

namespace housho::native::cuda {

// Activations prepared for the tc kernels: float16 copy and per-block sums. Device buffers.
struct TcIn {
    void * xh = nullptr;        // float16 [max_tokens][cols]
    float * s0 = nullptr;       // float32 [max_tokens][cols / 256]
    int8_t * xl = nullptr;      // int8 low term [max_tokens][cols] (q4k_tc_in_alloc_lo8; precision study)
    float * sn = nullptr;       // its (sigma, N) per super-block: float32 [max_tokens][cols / 256][2]
    int max_tokens = 0, cols = 0;
    size_t bytes = 0;
};
TcIn q4k_tc_in_alloc(int max_tokens, int cols);
void q4k_tc_in_free(TcIn & in);

// in = prepared form of d_x (float32 [T][cols]). Launch only. A row's prepared form depends on that row only.
void q4k_tc_prep(const float * d_x, int T, TcIn & in);
// The low part of a split representation (precision study, HOUSHO_MUSE_TC_SPLIT): lo = prepared form of
// (x - xh) * 4096, where xh is the float16 value in `hi` (the difference is exact in float32). Then
// W x = q4k_tc_matmul(hi) + q4k_tc_matmul(lo) / 4096 with a float16 rounding of the low part only (relative 2^-23 of x).
void q4k_tc_prep_lo(const float * d_x, const TcIn & hi, int T, TcIn & lo);
constexpr float kTcSplitScale = 4096.0f;

// The int8 low term (precision study, HOUSHO_MUSE_TC_SPLIT_FORM=lo8; default off). Per (token, super-block b):
//   lo = x - xh (exact in float32), sigma_b = fl32(max|lo| / 127), n = rint(lo / sigma_b) in -127..127 (int8),
//   N_b = sum of n (exact)
// and per (row, token, block), in the SAME launch as the float16 term (the matrix is read once):
//   P_b = sum of (q - 8) * n     by 8 mma.sync m16n8k32 instructions on signed bytes, int32 accumulator: exact
//   v_b = fl32(sigma_b * fl32(d_b * P_b - fl32(e_b * N_b)))
//   the block term is fl32(u_b + v_b) instead of u_b; the sum over the blocks is unchanged (one segment).
// One integer instruction covers the 32 columns of two float16 instructions. The low term is carried with 7 bits
// of the block's largest residual (not with the 11 bits of the float16 low term): the result is NOT bit-identical
// to the two-float16 split; it is its own arithmetic, independent of T, of the token's index and of the tiling.
void q4k_tc_in_alloc_lo8(TcIn & in);
void q4k_tc_prep_lo8(const float * d_x, int T, TcIn & in);      // after q4k_tc_prep(d_x, T, in)
// force: 0 = the default choice, 1 = the block-term tiling, 2 = the large tiling (tests of the tiling independence)
void q4k_tc_matmul_lo8(const Q4KMat & m, const TcIn & in, int T, float * d_y, int force = 0);

// y[t] = W x[t] for t < T. d_y: float32 [T][rows]. rows must be a multiple of 16. Launch only.
void q4k_tc_matmul(const Q4KMat & m, const TcIn & in, int T, float * d_y);

// Number of column segments S of the sum (part of the arithmetic): 1 by default, i.e. the plain ascending sum over
// the super-blocks. With HOUSHO_MUSE_TC_SEGMENTS=1 (experimental switch, fixed for the process) it is
// q4k_tc_segments_split(cols), a function of the row length only: a different summation order (other bits than
// the default), still independent of T, of the token's index and of the tiling.
int q4k_tc_segments(int cols);
int q4k_tc_segments_split(int cols);

// Tiling of a launch (results are bit-identical for every valid tiling; for benchmarks and tests):
//   nb     token groups of 8 per warp: 1, 2, 4, 8 or 16
//   wpb    warps per block
//   stage  0: activations read from global memory; 1, 2: each block (8 warps) copies its tokens' 256 columns of a
//          super-block to shared memory (2: the next super-block's are read while the current one is computed)
//   split  0: a warp owns 16 output rows and runs through all column segments; 1: a warp owns one segment of them;
//          2: wpb warps per row tile compute the block terms u_b of a range of super-blocks each, one warp adds
//          them in ascending order (same bits as split 0 with one segment)
//   stage 3: the large tiling: a block of wpb (8, 12, 16) warps holds its rows and activations of a super-block in
//          shared memory (cp.async, two buffers)
//   pf     super-blocks whose code words a warp reads ahead
// Only some combinations are built (q4k_tc.cu).
struct TcTiling {
    int nb = 0, wpb = 4, stage = 0, split = 0, pf = 1;
    const uint32_t * repacked = nullptr;    // the matrix in the layout of q4k_tc_repack: read instead of the stored blocks
    int order = 0;  // stage 3: 1 = the blocks of the same rows (all token groups) are neighbours in the grid; same bits
    int rt = 1;     // stage 3: row tiles per warp (1 or 2)
    int var = 0;    // stage 3: 1 = codes to float16 by arithmetic, not by table (same bits); 2, 4, 8 and sums: timing experiments with WRONG results
    int dbg = 0;    // timing experiments with WRONG results: 1 = the activations of the first super-block for all, 2 = the code words of the first super-blocks for all
};
TcTiling q4k_tc_default_tiling(const Q4KMat & m, int T);
// segments: 0 = q4k_tc_segments(cols); another value is another arithmetic (benchmarks only).
void q4k_tc_matmul_tiled(const Q4KMat & m, const TcIn & in, int T, float * d_y, const TcTiling & tl, int segments = 0);

// Experimental layout for the tc kernels (benchmark only; same bits as the stored blocks): the code words of the 16
// rows of a row tile interleaved so that a warp's load is 32 consecutive words, and d and e of each (row, block) as
// float32: 544 words per (row tile, super-block) = 4.25 bits per weight (the stored Q4_K blocks: 4.5). Launch only;
// the caller frees with cudaFree.
uint32_t * q4k_tc_repack(const Q4KMat & m, size_t * bytes);
// Gives the matrix the tile layout (m.tiles; the default tilings then read it). keep_stored = false frees the stored
// blocks (4.25 instead of 4.5 bits per weight on the device); the scalar family cannot run on such a matrix.
void q4k_tc_to_tiles(Q4KMat & m, bool keep_stored);

// Number of super-blocks that are not of the short form (synchronizes; for load time).
long q4k_tc_nonuniform(const Q4KMat & m);

// max |x| over n float32 values (synchronizes; diagnostics of the float16 range).
float q4k_tc_max_abs(const float * d_x, size_t n);

} // namespace housho::native::cuda
