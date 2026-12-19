// Dense products with Q8_0 weights (delta-net projections, attention projections, mixers,
// shared expert): y[t] = W x[t] for all tokens of a step in one launch.
//
// Layout (lossless re-arrangement of Q8_0): tiles of 16 rows x 32 columns, 512 int8 codes
// row-major followed by the 16 float16 block scales of the file, 544 bytes, 8.5 bits per
// weight as in the file. The int8 code is exact in float16, so the Tensor Core product
// sums code * activation in float32 and the scale multiplies the float32 partial sum of
// each 32-column block: weights are not rounded, activations are rounded to float16.
#pragma once

#include "housho/native/gguf.h"

#include <cstddef>
#include <cstdint>

namespace housho::native::cuda {

struct Q8Tile {
    int8_t w[512];
    uint16_t s[16]; // float16 bits
};

struct Q8Mat {
    Q8Tile * tiles = nullptr; // [rows/16][cols/32]
    int rows = 0, cols = 0;
    size_t bytes = 0;
};

// Q6_K weights (the output projection) in the same tile form: the 6-bit code minus 32 as
// int8 (exact in float16), and one float32 scale per row and 16 columns (float16 block
// scale x int8 sub-block scale, the product the format's decoder forms). 640 bytes per
// tile, 10 bits per weight instead of 6.56: 0.74 GiB for the output matrix.
struct Q6Mat {
    uint8_t * tiles = nullptr; // [rows/16][cols/32] x 640 bytes
    int rows = 0, cols = 0;
    size_t bytes = 0;
};
Q6Mat q6_upload(const GTensor & t);
void q6_forward(const Q6Mat & m, const void * d_xh, int T, float * d_y);

// Rows [first_row, first_row + rows) of a Q8_0 tensor of shape [cols, rows_total].
Q8Mat q8_upload(const GTensor & t);
// d_xh: device float16 [T][cols]; d_y: device float32 [T][rows]. Launch only.
void q8_forward(const Q8Mat & m, const void * d_xh, int T, float * d_y);

} // namespace housho::native::cuda
