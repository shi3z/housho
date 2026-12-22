// INT4 weights for the Glimmer engine (phase 3 of docs/glimmer-port.md).
//
// A weight matrix W[out][in] (row-major, bf16 when quantised) is stored as
//   q      4-bit codes, asymmetric: w ~ (code - zero) * scale, codes 0..15
//   scale  float16, one per (row, group of `group` columns)
//   zero   uint8 (0..15), same shape
// The codes are stored in the register order of the A operand of mma.sync.m16n8k16 (bf16): slabs of 16 rows, blocks of 64
// columns, one 32-bit word per lane and 16-column step, so a warp reads 512 contiguous bytes for 64 columns of 16 rows
// and needs no shuffling. Requirements: out % 16 == 0, in % 256 == 0, group 64 or 128.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace housho::native::cuda {

constexpr int I4_MAX_TOKENS = 64;     // the fused kernel takes 1..64 tokens

struct I4Matrix {
    uint32_t * q = nullptr;
    __half * scale = nullptr;         // [out/16][in/group][16]
    uint8_t * zero = nullptr;         // same shape
    int out = 0, in = 0, group = 128;
    size_t bytes() const;
};

// All throw std::runtime_error on a CUDA error or unsupported shape.
void i4_alloc(I4Matrix & m, int out, int in, int group);
void i4_free(I4Matrix & m);
// Quantise w (device, [out][in] bf16): per (row, group) the clip range with the least squared error among 16 candidates.
void i4_quantize(const I4Matrix & m, const __nv_bfloat16 * w, cudaStream_t s);
// Write the dequantised matrix, bf16 [out][in] row-major (the value rounded to bf16).
void i4_dequant(const I4Matrix & m, __nv_bfloat16 * w, cudaStream_t s);
// y[n][out] (float32) = x[n][in] (bf16) * W^T, 1 <= n <= I4_MAX_TOKENS. The codes are turned into exact integers (code - zero)
// for the tensor cores and the scale is applied to the float32 accumulators, so only the activation is rounded.
void i4_gemm(const I4Matrix & m, const __nv_bfloat16 * x, int n, float * y, cudaStream_t s);

}  // namespace housho::native::cuda
