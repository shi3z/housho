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
//   result                  y = (((0 + u_0) + u_1) + ...) with u_b = fl32(d_b * p_b - fl32(e_b * s_b)) (one fused
//                               multiply-add), blocks in ascending order, float32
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
    int max_tokens = 0, cols = 0;
    size_t bytes = 0;
};
TcIn q4k_tc_in_alloc(int max_tokens, int cols);
void q4k_tc_in_free(TcIn & in);

// in = prepared form of d_x (float32 [T][cols]). Launch only. A row's prepared form depends on that row only.
void q4k_tc_prep(const float * d_x, int T, TcIn & in);

// y[t] = W x[t] for t < T. d_y: float32 [T][rows]. rows must be a multiple of 16. Launch only.
void q4k_tc_matmul(const Q4KMat & m, const TcIn & in, int T, float * d_y);

// Tiling of a launch (results are bit-identical for every valid tiling; for benchmarks and tests):
//   nb     token groups of 8 per warp: 1, 2, 4, 8 or 16
//   wpb    warps per block, each warp owns 16 output rows
//   stage  0: activations read from global memory; 1: each block copies its tokens' 256 columns to shared memory
struct TcTiling {
    int nb = 0, wpb = 4, stage = 0;
};
TcTiling q4k_tc_default_tiling(const Q4KMat & m, int T);
void q4k_tc_matmul_tiled(const Q4KMat & m, const TcIn & in, int T, float * d_y, const TcTiling & tl);

// Number of super-blocks that are not of the short form (synchronizes; for load time).
long q4k_tc_nonuniform(const Q4KMat & m);

// max |x| over n float32 values (synchronizes; diagnostics of the float16 range).
float q4k_tc_max_abs(const float * d_x, size_t n);

} // namespace housho::native::cuda
