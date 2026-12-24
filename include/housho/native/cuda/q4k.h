// Products and row decoding with Q4_K weights on the GPU (the only matrix encoding of Muse Glimmer).
//
// Layout on the GPU: the bytes of the file, unchanged (144-byte super-blocks of 256 weights, row after row; see
// housho/native/q4k.h for the format and the fixed decode arithmetic). 4.5 bits per weight.
//
// Conventions, as for the Q8_0 kernels of dense.h: activations in are float16 [T][cols] (the engine's activation
// buffers), results are float32 [T][rows], sums are accumulated in float32. A float32-input entry exists as well.
//
// What the product computes, exactly: with w = the float32 weight the CPU decoder yields and x the activation
// converted to float32,
//   thread sums   a lane of a warp owns 8 fixed columns of every super-block (4 of an even sub-block, 4 of the
//                 next odd one) and a warp owns a fixed range of super-blocks; a thread adds its products in column
//                 order with fused multiply-adds: s = fma(w, x, s)
//   result        the thread sums added in thread order
// The assignment of columns to threads depends on the matrix shape only, never on T or on a token's index in the
// batch: a token's result is bit-identical whatever else is in the step (tests/muse_q4k_check.cu checks it).
// No Tensor Cores yet; this version is for correctness.
#pragma once

#include "housho/native/gguf.h"

#include <cstddef>
#include <cstdint>

namespace housho::native::cuda {

struct Q4KMat {
    uint8_t * blocks = nullptr;     // device: [rows][cols / 256] x 144 bytes
    int rows = 0, cols = 0;         // rows = n_out, cols = n_in (GGUF shape [cols, rows])
    size_t bytes = 0;               // bytes held on the device
    // optional (q4k_tc_to_tiles): the same codes and scales in the tile layout of the Tensor-Core kernels,
    // [rows / 16][cols / 256] x 2,176 bytes; `blocks` may then be null
    uint32_t * tiles = nullptr;
    size_t tile_bytes = 0;
    size_t row_bytes() const { return (size_t) cols / 256 * 144; }
};

// Uploads the tensor as stored. cols must be a multiple of 256 and rows a multiple of 4. Throws std::runtime_error.
Q4KMat q4k_upload(const GTensor & t);
void q4k_free(Q4KMat & m);

// y[t] = W x[t] for t < T (any T >= 1). d_xh: device float16 [T][cols]; d_y: device float32 [T][rows]. Launch only
// (on the engine's compute stream).
//   T <= 8   one launch reads the matrix once for all tokens (1, 2, 4 or 8 token slots per block)
//   T > 8    tiles of 4 rows x 8 tokens: the matrix is read ceil(T / 8) times
// Both forms give the same bits for a token.
void q4k_matmul(const Q4KMat & m, const void * d_xh, int T, float * d_y);
// The same with float32 activations [T][cols].
void q4k_matmul_f32(const Q4KMat & m, const float * d_x, int T, float * d_y);

// Embedding rows: d_out[t] = row d_ids[t] of the matrix decoded to float32 [T][cols], bit-equal to the CPU decoder.
// Ids must be in [0, rows).
void q4k_embed(const Q4KMat & m, const int32_t * d_ids, int T, float * d_out);
// The same for rows that were gathered on the host and uploaded as stored: d_raw is [T][cols / 256 * 144] bytes.
void q4k_decode_rows(const uint8_t * d_raw, int T, int cols, float * d_out);

// The whole matrix as float16 [rows][cols] (each weight: the float32 value rounded to nearest even). Building block
// for a later GEMM path; 16 bits per weight.
void q4k_expand_fp16(const Q4KMat & m, void * d_out_h);

} // namespace housho::native::cuda
