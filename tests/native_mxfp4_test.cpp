// Unit test of the MXFP4 (GGUF tensor type 39) decoder of the native GGUF reader. No model
// and no reference library needed: every value is compared with the definition of the
// format, computed here independently of the decoder.
//
// MXFP4 (OCP Microscaling Formats v1.0): a block of 32 elements is one scale byte e (E8M0,
// value 2^(e - 127)) followed by 16 bytes of 4-bit E2M1 codes. A code is sign (bit 3) and
// magnitude index m (bits 0..2) with magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6. In the GGUF
// layout (ggml-common.h, block_mxfp4; ggml-quants.c, dequantize_row_mxfp4) byte j holds
// element j in its low nibble and element j + 16 in its high nibble. The reference decoder
// does not treat e = 255 as NaN, and neither does this one.
#include "housho/native/gguf.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

using namespace housho::native;

static float expected(uint8_t e, uint8_t code) {
    static const double mag[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const double v = std::ldexp(mag[code & 7], (int) e - 127);
    return (float) (code & 8 ? -v : v);
}

int main() {
    int fail = 0;
    // 256 scale bytes x 4 code arrangements = 1024 blocks, every code in both nibble positions
    const int n_blocks = 256 * 4;
    std::vector<uint8_t> raw((size_t) n_blocks * 17);
    std::vector<float> want((size_t) n_blocks * 32);
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t e = (uint8_t) (b / 4);
        const int variant = b % 4;
        uint8_t * p = &raw[(size_t) b * 17];
        p[0] = e;
        for (int j = 0; j < 16; ++j) {
            const uint8_t lo = (uint8_t) ((j * (variant + 1) + variant) & 0xf);
            const uint8_t hi = (uint8_t) ((15 - j + 5 * variant) & 0xf);
            p[1 + j] = (uint8_t) (lo | (hi << 4));
            want[(size_t) b * 32 + j] = expected(e, lo);
            want[(size_t) b * 32 + j + 16] = expected(e, hi);
        }
    }
    GTensor t;
    t.name = "test";
    t.type = GType::MXFP4;
    t.dims = {32, (uint64_t) n_blocks};
    t.data = raw.data();
    t.nbytes = raw.size();

    if (!can_dequantize(GType::MXFP4)) { printf("FAIL: MXFP4 is not reported as decodable\n"); fail++; }
    if (std::string(gtype_name(GType::MXFP4)) != "MXFP4") { printf("FAIL: type name\n"); fail++; }

    std::vector<float> got = to_f32(t);
    long bad = 0;
    for (size_t i = 0; i < got.size(); ++i)
        if (memcmp(&got[i], &want[i], 4) != 0 && !(got[i] == 0 && want[i] == 0)) {
            if (bad++ < 5) printf("  element %zu (scale byte %zu): got %.9g, want %.9g\n", i, i / 128, got[i], want[i]);
        }
    printf("whole tensor: %zu elements, %ld differ from the format definition\n", got.size(), bad);
    fail += bad != 0;

    // a range that starts inside the tensor
    std::vector<float> part(96);
    dequantize(t, 32 * 517, 96, part.data());
    bad = 0;
    for (int i = 0; i < 96; ++i) bad += memcmp(&part[i], &want[(size_t) 32 * 517 + i], 4) != 0 && !(part[i] == 0 && want[(size_t) 32 * 517 + i] == 0);
    printf("range of 3 blocks at block 517: %ld differ\n", bad);
    fail += bad != 0;

    // ranges that are not whole blocks are refused
    bool threw = false;
    try {
        dequantize(t, 16, 32, part.data());
    } catch (const std::runtime_error &) {
        threw = true;
    }
    printf("range off the block grid: %s\n", threw ? "refused" : "accepted (wrong)");
    fail += !threw;

    // spot values written out by hand: e = 127 -> scale 1; e = 128 -> 2; e = 120 -> 1/128
    struct { uint8_t e, code; float v; } spot[] = {{127, 7, 6.0f}, {127, 9, -0.5f}, {128, 3, 3.0f}, {120, 12, -2.0f / 128}, {127, 8, 0.0f}, {1, 1, 0x1p-127f}};
    for (auto & s : spot)
        if (expected(s.e, s.code) != s.v) { printf("FAIL: the test's own formula is wrong for e=%d code=%d\n", s.e, s.code); fail++; }

    printf("%s\n", fail ? "MXFP4 TEST FAILED" : "MXFP4 TEST PASSED");
    return fail ? 1 : 0;
}
