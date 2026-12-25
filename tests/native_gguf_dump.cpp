// Prints the configuration, the weight bytes by encoding and, for every encoding the
// file uses, a decoded slice of one tensor as text. scripts/check_dequant.py decodes the
// same slices with the gguf Python package and compares.
//   native_gguf_dump model.gguf [elements-per-slice]
#include "housho/native/muse.h"
#include "housho/native/qwen38.h"

#include <cstdio>
#include <cstdlib>
#include <map>

using namespace housho::native;

int main(int argc, char ** argv) {
    if (argc < 2) return 2;
    const uint64_t n = argc > 2 ? strtoull(argv[2], nullptr, 10) : 4096;
    Gguf g(argv[1]);
    if (g.str("general.architecture") == "muse-glimmer") fprintf(stderr, "%s\n", MuseConfig::from(g).describe().c_str());
    else fprintf(stderr, "%s\n", QwenConfig::from(g).describe().c_str());
    size_t total = 0;
    for (auto & [t, b] : g.bytes_by_type()) {
        fprintf(stderr, "  %-7s %8.3f GiB%s\n", gtype_name(t), b / 1073741824.0, can_dequantize(t) ? "" : "  (no decoder)");
        total += b;
    }
    fprintf(stderr, "  total   %8.3f GiB in %zu tensors\n", total / 1073741824.0, g.tensors().size());
    std::map<GType, int> seen;
    for (auto & t : g.tensors()) {
        if (!can_dequantize(t.type) || seen[t.type]++ >= 2) continue;
        const uint64_t count = std::min<uint64_t>(t.elements(), n) / 256 * 256;
        if (count == 0) continue;
        // a slice from the middle of the tensor, block aligned
        const uint64_t first = (t.elements() / 2) / 256 * 256;
        const uint64_t cnt = std::min(count, t.elements() - first);
        std::vector<float> v(cnt);
        dequantize(t, first, cnt, v.data());
        printf("%s %s %llu %llu", t.name.c_str(), gtype_name(t.type), (unsigned long long) first, (unsigned long long) cnt);
        for (float x : v) printf(" %.9g", x);
        printf("\n");
    }
    return 0;
}
