#include "housho/native/layout.h"

#include <cstring>
#include <stdexcept>

namespace housho::native {

namespace {
#include "quant_tables.inc"

float half(const uint8_t * p) {
    uint16_t h;
    memcpy(&h, p, 2);
    GTensor t{"", GType::F16, {1}, (const uint8_t *) &h, 2};
    float f;
    dequantize(t, 0, 1, &f);
    return f;
}
inline void put(std::vector<uint8_t> & codes, uint64_t i, unsigned c) { codes[i / 2] |= (uint8_t) (c << (4 * (i & 1))); }
} // namespace

const uint32_t * iq3s_grid() { return kIq3sGrid; }
const int8_t * iq4nl_values() { return kIq4nlValues; }

bool n4_supported(GType t) { return t == GType::IQ4_NL || t == GType::IQ4_XS || t == GType::IQ3_S; }

void N4Tensor::decode(uint64_t first, uint64_t count, float * out) const {
    for (uint64_t i = 0; i < count; ++i) {
        const uint64_t j = first + i;
        const unsigned c = (codes[j / 2] >> (4 * (j & 1))) & 0xf;
        out[i] = scales[j / 32] * (float) table[c];
    }
}

N4Tensor to_n4(const GTensor & t, uint64_t first, uint64_t count) {
    N4Tensor o;
    o.n = count;
    o.codes.assign(count / 2, 0);
    o.scales.resize(count / 32);
    if (t.type == GType::IQ4_NL) {
        if (first % 32 || count % 32) throw std::runtime_error("n4: range must be whole blocks");
        memcpy(o.table, kIq4nlValues, 16);
        const uint8_t * p = t.data + first / 32 * 18;
        o.d_span = 32;
        o.d.resize(count / 32);
        for (uint64_t b = 0; b < count / 32; ++b, p += 18) {
            o.scales[b] = half(p);
            memcpy(&o.d[b], p, 2);
            for (int j = 0; j < 16; ++j) {
                put(o.codes, b * 32 + j, p[2 + j] & 0xf);
                put(o.codes, b * 32 + j + 16, p[2 + j] >> 4);
            }
        }
    } else if (t.type == GType::IQ4_XS) {
        if (first % 256 || count % 256) throw std::runtime_error("n4: range must be whole blocks");
        memcpy(o.table, kIq4nlValues, 16);
        const uint8_t * p = t.data + first / 256 * 136;
        o.d_span = 256;
        o.d.resize(count / 256);
        o.mult.resize(count / 32);
        for (uint64_t b = 0; b < count / 256; ++b, p += 136) {
            const float d = half(p);
            memcpy(&o.d[b], p, 2);
            uint16_t sh;
            memcpy(&sh, p + 2, 2);
            const uint8_t * sl = p + 4;
            const uint8_t * qs = p + 8;
            for (int ib = 0; ib < 8; ++ib, qs += 16) {
                const int ls = ((sl[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((sh >> 2 * ib) & 3) << 4);
                o.scales[b * 8 + ib] = d * (float) (ls - 32);
                o.mult[b * 8 + ib] = (int8_t) (ls - 32);
                for (int j = 0; j < 16; ++j) {
                    put(o.codes, b * 256 + ib * 32 + j, qs[j] & 0xf);
                    put(o.codes, b * 256 + ib * 32 + j + 16, qs[j] >> 4);
                }
            }
        }
    } else if (t.type == GType::IQ3_S) {
        if (first % 256 || count % 256) throw std::runtime_error("n4: range must be whole blocks");
        // code c -> 2c - 15: the odd numbers -15 .. 15
        for (int c = 0; c < 16; ++c) o.table[c] = (int8_t) (2 * c - 15);
        const uint8_t * p = t.data + first / 256 * 110;
        o.d_span = 256;
        o.d.resize(count / 256);
        o.mult.resize(count / 32);
        for (uint64_t b = 0; b < count / 256; ++b, p += 110) {
            const float d = half(p);
            memcpy(&o.d[b], p, 2);
            const uint8_t * qs = p + 2;
            const uint8_t * qh = p + 66;
            const uint8_t * signs = p + 74;
            const uint8_t * scales = p + 106;
            uint64_t at = b * 256;
            for (int ib = 0; ib < 8; ++ib, qs += 8, signs += 4) {
                const int nib = ib % 2 ? scales[ib / 2] >> 4 : scales[ib / 2] & 0xf;
                o.scales[b * 8 + ib] = d * (float) (1 + 2 * nib);
                o.mult[b * 8 + ib] = (int8_t) (1 + 2 * nib);
                for (int l = 0; l < 4; ++l) {
                    uint8_t g[8];
                    memcpy(g, &kIq3sGrid[qs[2 * l + 0] | ((qh[ib] << (8 - 2 * l)) & 256)], 4);
                    memcpy(g + 4, &kIq3sGrid[qs[2 * l + 1] | ((qh[ib] << (7 - 2 * l)) & 256)], 4);
                    for (int j = 0; j < 8; ++j, ++at) {
                        if (!(g[j] & 1) || g[j] > 15) throw std::runtime_error("n4: IQ3_S grid value is not an odd number up to 15");
                        const int val = signs[l] & kSignMask[j] ? -(int) g[j] : (int) g[j];
                        put(o.codes, at, (unsigned) ((val + 15) / 2));
                    }
                }
            }
        }
    } else {
        throw std::runtime_error("n4: encoding has no 4-bit form");
    }
    return o;
}

} // namespace housho::native
