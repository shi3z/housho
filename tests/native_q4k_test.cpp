// Q4_K decoder (include/housho/native/q4k.h) against hand-computed values. No model, no GPU.
// The block is packed here by a writer that follows the format description independently of the decoder.
#include "housho/native/q4k.h"

#include <cstdio>
#include <cstring>

using namespace housho::native;

static int fail = 0;
static void expect(const char * what, int i, float got, float want) {
    if (std::memcmp(&got, &want, 4) != 0) {
        std::printf("FAIL %s weight %d: got %.9g, want %.9g\n", what, i, (double) got, (double) want);
        ++fail;
    }
}

// sc[8], m[8] in 0..63, q[256] in 0..15, d and dmin as float16 bits
static void pack(uint16_t d, uint16_t dmin, const int * sc, const int * m, const int * q, uint8_t * blk) {
    std::memset(blk, 0, 144);
    std::memcpy(blk, &d, 2);
    std::memcpy(blk + 2, &dmin, 2);
    uint8_t * s = blk + 4;
    for (int j = 0; j < 4; ++j) {
        s[j] = (uint8_t) (sc[j] | ((sc[j + 4] >> 4) << 6));          // low 6 bits: scale j; top 2 bits: high bits of scale j + 4
        s[j + 4] = (uint8_t) (m[j] | ((m[j + 4] >> 4) << 6));        // the same for the minima
        s[j + 8] = (uint8_t) ((sc[j + 4] & 15) | ((m[j + 4] & 15) << 4));
    }
    for (int i = 0; i < 256; ++i) {
        uint8_t & b = blk[16 + (i / 64) * 32 + i % 32];
        b |= (uint8_t) ((i % 64) < 32 ? q[i] : q[i] << 4);
    }
}

int main() {
    // float16: 0.5 = 0x3800, 0.25 = 0x3400, -0.125 = 0xb000, 1/3 rounded = 0x3555, 0.1 rounded = 0x2e66
    if (q4k_f16(0x3800) != 0.5f || q4k_f16(0x3400) != 0.25f || q4k_f16(0xb000) != -0.125f || q4k_f16(0x0001) != 5.9604644775390625e-8f ||
        q4k_f16(0x3555) != 0.333251953125f || q4k_f16(0x0000) != 0.0f) {
        std::printf("FAIL float16 conversion\n");
        ++fail;
    }
    int sc[8], m[8], q[256];
    for (int j = 0; j < 8; ++j) sc[j] = 7 * j + 5, m[j] = 63 - 8 * j;       // 5..54 and 63..7: both halves use their high bits
    for (int i = 0; i < 256; ++i) q[i] = (i * 7 + 3) % 16;
    uint8_t blk[2 * 144];
    float w[512];

    // 1. d = 0.5, dmin = 0.25: every value is a multiple of 1/4 below 2^10, exact in float32
    pack(0x3800, 0x3400, sc, m, q, blk);
    q4k_dequant_block(blk, w);
    // by hand: w = 0.5 * sc_j * q - 0.25 * m_j
    expect("hand", 0, w[0], -8.25f);        // j 0: sc 5,  m 63, q 3:   7.5 - 15.75
    expect("hand", 40, w[40], 52.25f);      // j 1: sc 12, m 55, q 11:  66 - 13.75
    expect("hand", 100, w[100], 185.25f);   // j 3: sc 26, m 39, q 15:  195 - 9.75
    expect("hand", 160, w[160], 54.25f);    // j 5: sc 40, m 23, q 3:   60 - 5.75
    expect("hand", 255, w[255], 322.25f);   // j 7: sc 54, m 7,  q 12:  324 - 1.75
    for (int i = 0; i < 256; ++i) {
        const int j = i / 32;
        expect("formula", i, w[i], 0.5f * (float) (sc[j] * q[i]) - 0.25f * (float) m[j]);
        if (q4k_code(blk, i) != q[i]) {
            std::printf("FAIL code %d\n", i);
            ++fail;
        }
    }
    for (int j = 0; j < 8; ++j) {
        uint8_t a, b;
        q4k_scale_min(blk + 4, j, &a, &b);
        if (a != sc[j] || b != m[j]) {
            std::printf("FAIL scale/min %d: %d %d\n", j, a, b);
            ++fail;
        }
    }

    // 2. negative dmin, extreme 6-bit values, two blocks through the row decoder
    int sc2[8] = {63, 0, 1, 32, 31, 16, 15, 63}, m2[8] = {0, 63, 32, 1, 63, 15, 16, 48};
    pack(0x3800, 0xb000, sc2, m2, q, blk + 144);   // d 0.5, dmin -0.125
    q4k_dequant_row(blk, 512, w);
    expect("row", 0, w[0], -8.25f);
    expect("row", 256, w[256], 94.5f);              // j 0: 0.5 * 63 * 3 + 0.125 * 0
    expect("row", 256 + 32, w[256 + 32], 7.875f);   // j 1: scale 0: 0 + 0.125 * 63
    expect("row", 511, w[511], 384.0f);             // j 7: 0.5 * 63 * 12 + 0.125 * 48 = 378 + 6
    for (int i = 0; i < 256; ++i) {
        const int j = i / 32;
        expect("formula2", i, w[256 + i], 0.5f * (float) (sc2[j] * q[i]) + 0.125f * (float) m2[j]);
    }

    // 3. the fixed arithmetic with scales that are not exact: w = fl32(fl32(fl32(d*sc) * q) - fl32(dmin*m))
    pack(0x3555, 0x2e66, sc, m, q, blk);
    q4k_dequant_block(blk, w);
    const float d = 0.333251953125f, dmin = q4k_f16(0x2e66);
    for (int i = 0; i < 256; ++i) {
        const int j = i / 32;
        volatile float a = d * (float) sc[j], b = dmin * (float) m[j];
        volatile float p = a * (float) q[i];        // volatile: rounded to float32 before the subtraction
        expect("rounding", i, w[i], p - b);
    }
    std::printf(fail ? "q4k: %d FAILURES\n" : "q4k: all checks passed\n", fail);
    return fail ? 1 : 0;
}
