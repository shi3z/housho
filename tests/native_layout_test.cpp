// Lossless check of the N4 weight layout: for tensors of every 4-bit encoding in the
// checkpoint, the values decoded from N4 must be bitwise equal to the values decoded from
// the GGUF blocks. Native code only.
//   native_layout_test model.gguf [values per tensor, default 8388608] [tensors per encoding, default 3]
#include "housho/native/layout.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>

using namespace housho::native;

int main(int argc, char ** argv) {
    if (argc < 2) return 2;
    const uint64_t lim = argc > 2 ? strtoull(argv[2], nullptr, 10) : (8u << 20);
    const int per = argc > 3 ? atoi(argv[3]) : 3;
    Gguf g(argv[1]);
    std::map<GType, int> seen;
    std::map<GType, std::pair<double, double>> size; // gguf bytes, n4 bytes over the whole file
    int bad = 0;
    for (auto & t : g.tensors()) {
        if (!n4_supported(t.type)) continue;
        size[t.type].first += (double) t.nbytes;
        size[t.type].second += (double) t.elements() / 2 + (double) t.elements() / 32 * 4;
        if (t.name == "per_layer_token_embd.weight" && seen[t.type] > 0) continue;
        if (seen[t.type]++ >= per) continue;
        const uint64_t n = std::min<uint64_t>(t.elements(), lim) / 256 * 256;
        const uint64_t first = (t.elements() - n) / 2 / 256 * 256; // from the middle
        std::vector<float> a(n), b(n);
        dequantize(t, first, n, a.data());
        const N4Tensor n4 = to_n4(t, first, n);
        n4.decode(0, n, b.data());
        const bool same = memcmp(a.data(), b.data(), n * sizeof(float)) == 0;
        bad += !same;
        printf("%s %-7s %-34s %9llu values from %llu: %s\n", same ? "ok  " : "DIFF", gtype_name(t.type), t.name.c_str(), (unsigned long long) n,
               (unsigned long long) first, same ? "bitwise equal" : "values differ");
    }
    printf("\nwhole checkpoint, by encoding (per-layer token embedding table included):\n");
    for (auto & [ty, s] : size)
        printf("  %-7s GGUF %7.3f GiB -> N4 %7.3f GiB (%+.3f)\n", gtype_name(ty), s.first / 1073741824.0, s.second / 1073741824.0, (s.second - s.first) / 1073741824.0);
    printf("%s\n", bad == 0 ? "N4 LAYOUT LOSSLESS ON ALL TENSORS CHECKED" : "N4 LAYOUT MISMATCH");
    return bad != 0;
}
