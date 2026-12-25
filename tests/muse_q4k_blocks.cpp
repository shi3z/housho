// Structure of the Q4_K super-blocks of a file (CPU only, memory-mapped): are the eight sub-block scales and minima
// of a super-block equal, i.e. is a super-block one asymmetric 4-bit group of 256 weights with one scale and one
// zero point?  Decides whether a decoder with one (scale, offset) pair per 256 weights is exact for the file.
//   muse_q4k_blocks model.gguf [--all | tensor ...]        (default: a few tensors of the Muse file)
#include "housho/native/gguf.h"
#include "housho/native/q4k.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace housho::native;

struct Stats {
    uint64_t blocks = 0;
    uint64_t sc_equal = 0, m_equal = 0, both_equal = 0;   // all eight equal
    uint64_t distinct_pairs[9] = {};                      // super-blocks by number of distinct (sc, m) pairs
    uint64_t sc_hist[64] = {}, m_hist[64] = {};           // over sub-blocks
    uint64_t d_neg = 0, dmin_neg = 0, d_zero = 0, dmin_zero = 0;
    uint64_t codes_used[17] = {};                         // super-blocks by number of distinct 4-bit codes
    uint64_t code_hist[16] = {};
    uint64_t zp_integer = 0, zp_hist[64] = {};            // both_equal blocks: zero point z = dmin*m / (d*sc) integral (w = d*sc*(q - z))
    uint64_t zp_other = 0;
    uint64_t f16_exact = 0, weights = 0;                  // decoded weights that are exact in float16
    double ratio_min = 1e300, ratio_max = -1e300;         // dmin*m / (d*sc)
    void add(const Stats & o) {
        blocks += o.blocks, sc_equal += o.sc_equal, m_equal += o.m_equal, both_equal += o.both_equal;
        for (int i = 0; i < 9; ++i) distinct_pairs[i] += o.distinct_pairs[i];
        for (int i = 0; i < 64; ++i) sc_hist[i] += o.sc_hist[i], m_hist[i] += o.m_hist[i], zp_hist[i] += o.zp_hist[i];
        d_neg += o.d_neg, dmin_neg += o.dmin_neg, d_zero += o.d_zero, dmin_zero += o.dmin_zero;
        for (int i = 0; i < 17; ++i) codes_used[i] += o.codes_used[i];
        for (int i = 0; i < 16; ++i) code_hist[i] += o.code_hist[i];
        zp_integer += o.zp_integer, zp_other += o.zp_other, f16_exact += o.f16_exact, weights += o.weights;
        if (o.ratio_min < ratio_min) ratio_min = o.ratio_min;
        if (o.ratio_max > ratio_max) ratio_max = o.ratio_max;
    }
};

static bool f16_exact(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffff) == 0) return true;
    const int e = (int) ((u >> 23) & 255) - 127;
    if (e > 15) return false;
    if (e >= -14) return (u & 0x1fff) == 0;                       // normal: 10 mantissa bits
    if (e < -24) return false;
    const int drop = 13 + (-14 - e);                              // subnormal float16
    return drop >= 24 ? false : (((u & 0x7fffff) | 0x800000) & ((1u << drop) - 1)) == 0;
}

static Stats scan(const GTensor & t, bool codes) {
    Stats s;
    const uint64_t nblk = t.nbytes / 144;
    std::vector<Stats> part;
#pragma omp parallel
    {
        Stats l;
        float w[256];
#pragma omp for schedule(static) nowait
        for (uint64_t b = 0; b < nblk; ++b) {
            const uint8_t * blk = t.data + b * 144;
            uint16_t dh, mh;
            std::memcpy(&dh, blk, 2);
            std::memcpy(&mh, blk + 2, 2);
            const float d = q4k_f16(dh), dmin = q4k_f16(mh);
            uint8_t sc[8], m[8];
            for (int j = 0; j < 8; ++j) q4k_scale_min(blk + 4, j, &sc[j], &m[j]);
            bool se = true, me = true;
            int distinct = 0;
            for (int j = 0; j < 8; ++j) {
                se &= sc[j] == sc[0], me &= m[j] == m[0];
                ++l.sc_hist[sc[j]], ++l.m_hist[m[j]];
                bool seen = false;
                for (int i = 0; i < j; ++i) seen |= sc[i] == sc[j] && m[i] == m[j];
                distinct += !seen;
            }
            ++l.blocks, l.sc_equal += se, l.m_equal += me, l.both_equal += se && me, ++l.distinct_pairs[distinct];
            l.d_neg += d < 0, l.dmin_neg += dmin < 0, l.d_zero += d == 0, l.dmin_zero += dmin == 0;
            if (se && me && d != 0 && sc[0] != 0) {
                const double z = ((double) dmin * m[0]) / ((double) d * sc[0]);
                if (z < l.ratio_min) l.ratio_min = z;
                if (z > l.ratio_max) l.ratio_max = z;
                const double r = std::nearbyint(z);
                if (std::fabs(z - r) <= 1e-6 * std::fmax(1.0, std::fabs(z)) && r >= 0 && r < 64) ++l.zp_integer, ++l.zp_hist[(int) r];
                else ++l.zp_other;
            }
            if (codes) {
                unsigned used = 0;
                for (int i = 0; i < 128; ++i) {
                    const uint8_t by = blk[16 + i];
                    used |= 1u << (by & 15), used |= 1u << (by >> 4);
                    ++l.code_hist[by & 15], ++l.code_hist[by >> 4];
                }
                ++l.codes_used[__builtin_popcount(used)];
                q4k_dequant_block(blk, w);
                for (int i = 0; i < 256; ++i) l.f16_exact += f16_exact(w[i]);
                l.weights += 256;
            }
        }
#pragma omp critical
        s.add(l);
    }
    return s;
}

static void print(const char * name, const Stats & s, bool codes) {
    std::printf("\n%s: %llu super-blocks\n", name, (unsigned long long) s.blocks);
    std::printf("  eight scales equal %llu (%.4f%%), eight minima equal %llu (%.4f%%), both %llu (%.4f%%)\n", (unsigned long long) s.sc_equal, 100.0 * s.sc_equal / s.blocks,
                (unsigned long long) s.m_equal, 100.0 * s.m_equal / s.blocks, (unsigned long long) s.both_equal, 100.0 * s.both_equal / s.blocks);
    std::printf("  super-blocks by distinct (scale, min) pairs:");
    for (int i = 1; i <= 8; ++i) std::printf(" %d:%llu", i, (unsigned long long) s.distinct_pairs[i]);
    std::printf("\n  d < 0: %llu, d = 0: %llu, dmin < 0: %llu, dmin = 0: %llu\n", (unsigned long long) s.d_neg, (unsigned long long) s.d_zero, (unsigned long long) s.dmin_neg,
                (unsigned long long) s.dmin_zero);
    std::printf("  6-bit scale values used:");
    for (int i = 0; i < 64; ++i)
        if (s.sc_hist[i]) std::printf(" %d:%llu", i, (unsigned long long) s.sc_hist[i]);
    std::printf("\n  6-bit min values used:");
    for (int i = 0; i < 64; ++i)
        if (s.m_hist[i]) std::printf(" %d:%llu", i, (unsigned long long) s.m_hist[i]);
    std::printf("\n  uniform blocks, zero point z = dmin*m/(d*sc) (w = d*sc*(q - z)): integral in %llu, not integral in %llu; range %.6f .. %.6f\n   ",
                (unsigned long long) s.zp_integer, (unsigned long long) s.zp_other, s.ratio_min, s.ratio_max);
    for (int i = 0; i < 64; ++i)
        if (s.zp_hist[i]) std::printf(" z=%d:%llu", i, (unsigned long long) s.zp_hist[i]);
    std::printf("\n");
    if (codes) {
        std::printf("  super-blocks by number of distinct 4-bit codes:");
        for (int i = 1; i <= 16; ++i)
            if (s.codes_used[i]) std::printf(" %d:%llu", i, (unsigned long long) s.codes_used[i]);
        std::printf("\n  code histogram (%%):");
        for (int i = 0; i < 16; ++i) std::printf(" %.2f", 100.0 * s.code_hist[i] / (double) s.weights);
        std::printf("\n  decoded float32 weights exact in float16: %llu of %llu (%.4f%%)\n", (unsigned long long) s.f16_exact, (unsigned long long) s.weights,
                    100.0 * s.f16_exact / s.weights);
    }
}

int main(int argc, char ** argv) {
    if (argc < 2) return 2;
    try {
        Gguf g(argv[1]);
        std::vector<std::string> names;
        bool all = false;
        for (int i = 2; i < argc; ++i) {
            if (!std::strcmp(argv[i], "--all")) all = true;
            else names.push_back(argv[i]);
        }
        if (all) {
            for (const GTensor & t : g.tensors())
                if (t.type == GType::Q4_K) names.push_back(t.name);
        } else if (names.empty())
            names = {"blk.0.attn_k.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight", "blk.25.attn_q.weight", "blk.51.attn_output.weight"};
        Stats total;
        for (const std::string & n : names) {
            const GTensor & t = g.get(n);
            if (t.type != GType::Q4_K) {
                std::printf("%s: %s, skipped\n", n.c_str(), gtype_name(t.type));
                continue;
            }
            const Stats s = scan(t, true);
            if (!all) print(n.c_str(), s, true);
            total.add(s);
        }
        print(all ? "ALL Q4_K tensors" : "TOTAL of the tensors above", total, true);
        std::printf("\nRESULT blocks %llu uniform %llu nonuniform %llu integral_zero_point %llu\n", (unsigned long long) total.blocks, (unsigned long long) total.both_equal,
                    (unsigned long long) (total.blocks - total.both_equal), (unsigned long long) total.zp_integer);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "muse_q4k_blocks: %s\n", e.what());
        return 1;
    }
}
