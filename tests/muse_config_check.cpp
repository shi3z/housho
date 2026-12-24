// Muse Glimmer GGUF: parsed configuration, tensor inventory, and validation of every tensor against the
// configuration. CPU only (memory-mapped, reads the header only).
//   muse_config_check model.gguf
#include "housho/native/muse.h"

#include <cstdio>
#include <exception>
#include <map>

using namespace housho::native;

int main(int argc, char ** argv) {
    if (argc < 2) return 2;
    try {
        Gguf g(argv[1]);
        std::printf("general.architecture: %s\ngeneral.name: %s\n", g.str("general.architecture").c_str(), g.str("general.name").c_str());
        const MuseConfig c = MuseConfig::from(g);
        std::printf("%s\n", c.describe().c_str());
        // inventory: tensors by (name without the block index, type, shape)
        struct Row { int n = 0; size_t bytes = 0; uint64_t elements = 0; };
        std::map<std::string, Row> inv;
        std::map<std::string, Row> by_type;
        size_t total = 0;
        for (const GTensor & t : g.tensors()) {
            std::string n = t.name;
            if (n.rfind("blk.", 0) == 0) n = "blk.N" + n.substr(n.find('.', 4));
            std::string key = n + " " + gtype_name(t.type) + " [";
            for (size_t i = 0; i < t.dims.size(); ++i) key += (i ? ", " : "") + std::to_string(t.dims[i]);
            key += "]";
            Row & r = inv[key];
            ++r.n, r.bytes += t.nbytes, r.elements += t.elements();
            Row & bt = by_type[gtype_name(t.type)];
            ++bt.n, bt.bytes += t.nbytes, bt.elements += t.elements();
            total += t.nbytes;
        }
        std::printf("\n%zu tensors, %.3f GiB of tensor data\n", g.tensors().size(), total / 1073741824.0);
        for (const auto & kv : by_type)
            std::printf("  %-5s %4d tensors %14llu elements %10.3f MiB (%.4f bits per element)\n", kv.first.c_str(), kv.second.n,
                        (unsigned long long) kv.second.elements, kv.second.bytes / 1048576.0, 8.0 * kv.second.bytes / kv.second.elements);
        std::printf("\n%5s  %12s  %s\n", "count", "MiB each", "tensor type [n_in, n_out]");
        for (const auto & kv : inv) std::printf("%5d  %12.3f  %s\n", kv.second.n, kv.second.bytes / 1048576.0 / kv.second.n, kv.first.c_str());
        c.validate(g);
        std::printf("\nvalidation: all %zu expected tensors present with the expected type, shape and byte size; no other tensor\n", c.expected_tensors().size());
        std::printf("Q4_K decodable by the native reader: %s\n", can_dequantize(GType::Q4_K) ? "yes" : "NO");
        return can_dequantize(GType::Q4_K) ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "muse_config_check: %s\n", e.what());
        return 1;
    }
}
