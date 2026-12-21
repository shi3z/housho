// Checks that a Muse Glimmer 1.5 30B safetensors checkpoint holds every text tensor the engine needs, with the
// expected shape and dtype, and that the values are finite. No GPU needed.
//   glimmer_inventory <checkpoint dir or file>
#include "housho/native/safetensors.h"

#include <cmath>
#include <cstdio>
#include <string>

using namespace housho::native;

namespace {

constexpr int64_t H = 6656, FF = 19968, NL = 52, NH = 32, NKV = 2, HD = 128, V = 202048;

int failures = 0;

void expect(const SafeTensors & st, const std::string & name, std::vector<int64_t> shape) {
    if (!st.has(name)) {
        printf("MISSING  %s\n", name.c_str());
        ++failures;
        return;
    }
    const StTensor & t = st.get(name);
    if (t.shape != shape || t.dtype != StDtype::BF16) {
        printf("WRONG    %s: %s [", name.c_str(), st_dtype_name(t.dtype));
        for (size_t i = 0; i < t.shape.size(); ++i) printf("%s%lld", i ? "," : "", (long long) t.shape[i]);
        printf("], expected BF16 [");
        for (size_t i = 0; i < shape.size(); ++i) printf("%s%lld", i ? "," : "", (long long) shape[i]);
        printf("]\n");
        ++failures;
    }
}

// Count non-finite values and report the largest magnitude, over the whole tensor.
void scan(const SafeTensors & st, const std::string & name, double * maxabs, long * bad) {
    const StTensor & t = st.get(name);
    const uint16_t * p = (const uint16_t *) t.data;
    const int64_t n = t.numel();
    double m = 0;
    long b = 0;
#pragma omp parallel for reduction(max : m) reduction(+ : b)
    for (int64_t i = 0; i < n; ++i) {
        const float f = bf16_to_f32(p[i]);
        if (!std::isfinite(f)) ++b;
        else if (std::fabs(f) > m) m = std::fabs(f);
    }
    *maxabs = m;
    *bad = b;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <checkpoint dir or file>\n", argv[0]);
        return 2;
    }
    try {
        SafeTensors st(argv[1]);
        printf("%zu tensors, %.2f GB\n", st.all().size(), st.total_bytes() / 1e9);

        const std::string L = "model.language_model.";
        expect(st, L + "embed_tokens.weight", {V, H});
        expect(st, L + "norm.weight", {H});
        expect(st, "lm_head.weight", {V, H});
        for (int i = 0; i < NL; ++i) {
            const std::string p = L + "layers." + std::to_string(i) + ".";
            for (const char * n : {"input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"})
                expect(st, p + n + ".weight", {H});
            expect(st, p + "self_attn.q_proj.weight", {NH * HD, H});
            expect(st, p + "self_attn.k_proj.weight", {NKV * HD, H});
            expect(st, p + "self_attn.v_proj.weight", {NKV * HD, H});
            expect(st, p + "self_attn.o_proj.weight", {H, NH * HD});
            expect(st, p + "self_attn.gate_proj.weight", {NH * HD, H});
            expect(st, p + "mlp.gate_proj.weight", {FF, H});
            expect(st, p + "mlp.up_proj.weight", {FF, H});
            expect(st, p + "mlp.down_proj.weight", {H, FF});
        }
        if (failures) {
            printf("%d tensors missing or wrong\n", failures);
            return 1;
        }

        size_t text_bytes = 0;
        long bad_total = 0;
        double top = 0;
        std::string top_name;
        for (const auto & kv : st.all()) {
            if (kv.first.rfind(L, 0) != 0 && kv.first != "lm_head.weight") continue;
            text_bytes += kv.second.bytes;
            double m;
            long b;
            scan(st, kv.first, &m, &b);
            bad_total += b;
            if (m > top) top = m, top_name = kv.first;
            if (b) printf("NON-FINITE %s: %ld values\n", kv.first.c_str(), b);
        }
        printf("text tensors: %.2f GB, non-finite values: %ld, largest |w| %.4g (%s)\n", text_bytes / 1e9, bad_total, top, top_name.c_str());
        printf(bad_total ? "FAIL\n" : "OK\n");
        return bad_total ? 1 : 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
