// HOUSHO's own weight layout for 4-bit weights ("N4").
//
// The checkpoint stores most weights in three GGUF encodings (IQ4_NL, IQ4_XS, IQ3_S) whose
// blocks interleave scales, high bits, signs and codes. All three decode to
//     value = scale(group of 32 values) * table[code],  code in 0..15
// with a 16-entry integer table: the non-linear table for the IQ4 encodings, and the odd
// numbers -15..15 for IQ3_S (its grid entries are odd magnitudes 1..15 with a sign bit).
// N4 stores exactly that, separated into planes a kernel can stream:
//     codes   rows x cols nibbles, row-major, low nibble first
//     scales  one float32 per 32 values, row-major
//     table   16 x int8
// The conversion is a re-arrangement, not a re-quantization: decoding N4 gives the same
// float32 values, bit for bit, as decoding the GGUF block. IQ3_S grows from 3.44 to
// 5 bits per weight in this form (4 code bits + 1 for the scale plane); the IQ4 encodings
// go from 4.25-4.5 to 5. A 16-bit scale plane (4.5 bits per weight) is lossless for
// IQ4_NL only and is left as an option of the GPU loader.
#pragma once

#include "housho/native/gguf.h"

#include <cstdint>
#include <vector>

namespace housho::native {

struct N4Tensor {
    uint64_t n = 0;               // number of values, a multiple of 32
    int8_t table[16] = {};
    std::vector<uint8_t> codes;   // n/2 bytes
    std::vector<float> scales;    // n/32
    // The same scales in the factored form of the file, for compact GPU layouts:
    //     scales[g] == float16(d[g * 32 / d_span]) * (float) mult[g]      (bit for bit)
    // IQ4_NL: d per 32 values, mult empty (1). IQ4_XS / IQ3_S: d per 256 values and a
    // small integer per 32 values (-32..31, resp. the odd numbers 1..31).
    int d_span = 32;
    std::vector<uint16_t> d;      // float16 bits, n/d_span
    std::vector<int8_t> mult;     // n/32, or empty

    void decode(uint64_t first, uint64_t count, float * out) const; // multiples of 32
    size_t bytes() const { return codes.size() + scales.size() * sizeof(float) + sizeof(table); }
};

// The 512-entry grid of IQ3_S: each entry is four magnitudes (odd numbers 1..15), one per byte.
const uint32_t * iq3s_grid();
// The 16 values of the IQ4_NL / IQ4_XS codes.
const int8_t * iq4nl_values();

bool n4_supported(GType t);
// Converts values [first, first+count) of a tensor (block aligned for its encoding).
N4Tensor to_n4(const GTensor & t, uint64_t first, uint64_t count);

} // namespace housho::native
