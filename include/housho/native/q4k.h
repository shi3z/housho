// Q4_K ("block_q4_K") decoding. Header only, no dependency.
//
// A super-block holds 256 weights in 144 bytes:
//   bytes 0..1     d      float16, scale of the sub-block scales
//   bytes 2..3     dmin   float16, scale of the sub-block minima
//   bytes 4..15    eight 6-bit scales sc_j and eight 6-bit minima m_j, one pair per sub-block of 32 weights:
//                    j < 4:  sc_j = s[j] & 63                          m_j = s[j + 4] & 63
//                    j >= 4: sc_j = (s[j + 4] & 15) | (s[j - 4] >> 6) << 4
//                            m_j  = (s[j + 4] >> 4) | (s[j] >> 6) << 4
//   bytes 16..143  256 codes of 4 bits. Byte l of the c-th run of 32 bytes (c = 0..3) holds weight 64c + l in its
//                  low nibble and weight 64c + 32 + l in its high nibble.
// Weight i of sub-block j:  w = (d * sc_j) * q_i - (dmin * m_j)
//
// The arithmetic is fixed so that every decoder of the engine (CPU, GPU) yields the same float32 bits:
//   a = fl32(d * sc_j), b = fl32(dmin * m_j)   (d, dmin as float32, sc_j, m_j exact)
//   w = fl32(fl32(a * q) - b)                  no fused multiply-add
// A tensor of GGUF shape [n_in, n_out] is n_out rows of n_in weights, row after row; n_in must be a multiple of 256.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace housho::native {

constexpr int kQ4KBlock = 256;      // weights per super-block
constexpr int kQ4KBytes = 144;      // bytes per super-block

inline float q4k_f16(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1f, man = h & 0x3ff, bits;
    if (exp == 0) {
        if (man == 0) bits = sign;
        else {
            exp = 1;
            while (!(man & 0x400)) man <<= 1, exp--;
            bits = sign | ((exp + 112) << 23) | ((man & 0x3ff) << 13);
        }
    } else if (exp == 31) bits = sign | 0x7f800000u | (man << 13);
    else bits = sign | ((exp + 112) << 23) | (man << 13);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// The 6-bit scale and minimum of sub-block j (0..7) from the 12 packed bytes.
inline void q4k_scale_min(const uint8_t * s, int j, uint8_t * sc, uint8_t * m) {
    if (j < 4) {
        *sc = s[j] & 63;
        *m = s[j + 4] & 63;
    } else {
        *sc = (uint8_t) ((s[j + 4] & 15) | ((s[j - 4] >> 6) << 4));
        *m = (uint8_t) ((s[j + 4] >> 4) | ((s[j] >> 6) << 4));
    }
}

// The 4-bit code of weight i (0..255) of a super-block.
inline int q4k_code(const uint8_t * blk, int i) {
    const uint8_t b = blk[16 + (i >> 6) * 32 + (i & 31)];
    return (i & 32) ? b >> 4 : b & 15;
}

// One weight from its parts, with the fixed arithmetic above. The product a * q has at most 28 significant bits:
// formed in double it is exact, and the conversion rounds once (a compiler cannot contract it into the subtraction).
inline float q4k_weight(float a, float b, int q) {
    const float p = (float) ((double) a * (double) q);
    return p - b;
}

// One super-block (144 bytes) -> 256 float32.
inline void q4k_dequant_block(const uint8_t * blk, float * out) {
    uint16_t dh, mh;
    std::memcpy(&dh, blk, 2);
    std::memcpy(&mh, blk + 2, 2);
    const float d = q4k_f16(dh), dmin = q4k_f16(mh);
    for (int j = 0; j < 8; ++j) {
        uint8_t sc, m;
        q4k_scale_min(blk + 4, j, &sc, &m);
        const float a = d * (float) sc, b = dmin * (float) m;
        const uint8_t * q = blk + 16 + (j >> 1) * 32;
        if (j & 1)
            for (int l = 0; l < 32; ++l) out[j * 32 + l] = q4k_weight(a, b, q[l] >> 4);
        else
            for (int l = 0; l < 32; ++l) out[j * 32 + l] = q4k_weight(a, b, q[l] & 15);
    }
}

// n weights (a multiple of 256) from consecutive super-blocks: one row of a matrix, or any whole number of blocks.
inline void q4k_dequant_row(const uint8_t * src, size_t n, float * out) {
    for (size_t b = 0; b < n / kQ4KBlock; ++b) q4k_dequant_block(src + b * kQ4KBytes, out + b * kQ4KBlock);
}

} // namespace housho::native
