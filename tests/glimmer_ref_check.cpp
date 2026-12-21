// Compares the CPU reference of the Glimmer forward pass with values dumped from the official transformers
// implementation (scripts/glimmer_ref_dump.py). The official run is bfloat16 at every operation, the reference here is
// float32 with bfloat16 weights, so differences of bfloat16 rounding size are expected; what must hold is that they
// stay at that size and that the predicted tokens agree.
//   glimmer_ref_check <checkpoint dir> <reference dir>
#include "housho/native/glimmer.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <vector>

using namespace housho::native;
using C = GlimmerConfig;

namespace {

template <class T> std::vector<T> read_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path);
    const size_t bytes = (size_t) f.tellg();
    std::vector<T> v(bytes / sizeof(T));
    f.seekg(0);
    f.read((char *) v.data(), (std::streamsize) bytes);
    return v;
}

struct Diff {
    double rel = 0, maxabs = 0;
};

Diff compare(const std::vector<float> & a, const std::vector<float> & ref) {
    if (a.size() != ref.size()) throw std::runtime_error("size mismatch");
    double num = 0, den = 0, mx = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - ref[i];
        num += d * d;
        den += (double) ref[i] * ref[i];
        mx = std::max(mx, std::fabs(d));
    }
    return {std::sqrt(num / std::max(den, 1e-30)), mx};
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <checkpoint dir> <reference dir>\n", argv[0]);
        return 2;
    }
    try {
        const std::string ref = argv[2];
        const std::vector<int> cap = {0, 3, 4, 25, 50};
        const auto tok32 = read_file<int32_t>(ref + "/tokens.i32");
        std::vector<int> tokens(tok32.begin(), tok32.end());
        const int n = (int) tokens.size();

        SafeTensors st(argv[1]);
        GlimmerRef model(st);
        std::vector<float> embed, logits;
        std::map<int, std::vector<float>> layers;
        const auto t0 = std::chrono::steady_clock::now();
        model.forward(tokens, cap, &embed, &layers, &logits);
        printf("%d tokens, %.1f s\n", n, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

        int bad = 0;
        auto report = [&](const char * name, const std::vector<float> & mine, const std::vector<float> & want, double limit) {
            const Diff d = compare(mine, want);
            const bool ok = d.rel <= limit;
            printf("%-8s rel L2 %.4f  max abs %.4f  %s\n", name, d.rel, d.maxabs, ok ? "ok" : "FAIL");
            bad += !ok;
        };
        report("embed", embed, read_file<float>(ref + "/embed.f32"), 0.01);
        for (int l : cap) report(("layer" + std::to_string(l)).c_str(), layers[l], read_file<float>(ref + "/layer" + std::to_string(l) + ".f32"), 0.05);
        const auto want = read_file<float>(ref + "/logits.f32");
        report("logits", logits, want, 0.05);

        int agree = 0, near_tie = 0;
        for (int t = 0; t < n; ++t) {
            const float * a = &logits[(size_t) t * C::vocab];
            const float * b = &want[(size_t) t * C::vocab];
            int ia = 0, ib = 0;
            for (int i = 1; i < C::vocab; ++i) {
                if (a[i] > a[ia]) ia = i;
                if (b[i] > b[ib]) ib = i;
            }
            if (ia == ib) ++agree;
            else if (std::fabs(b[ib] - b[ia]) < 0.25f) ++near_tie;   // the official top-2 are within bfloat16 noise
        }
        printf("top-1 agrees at %d of %d positions (%d more differ only inside a 0.25 logit tie)\n", agree, n, near_tie);
        bad += (agree + near_tie < n);
        printf(bad ? "FAIL\n" : "OK\n");
        return bad ? 1 : 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
