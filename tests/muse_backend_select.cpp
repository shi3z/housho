// Backend selection by general.architecture (gpu_model.h), without touching the GPU: prints the traits the engine
// adapter sizes itself by and, for a muse-glimmer file, checks that make_gpu_model() refuses with "not implemented
// yet" after validating the file (no CUDA call is made on that path). A qwen4exp model is not constructed here.
//   CUDA_VISIBLE_DEVICES= muse_backend_select model.gguf [...]
#include "housho/native/cuda/gpu_model.h"

#include <cstdio>
#include <cstring>
#include <exception>

using namespace housho::native;
using namespace housho::native::cuda;

int main(int argc, char ** argv) {
    if (argc < 2) return 2;
    int fail = 0;
    for (int i = 1; i < argc; ++i) {
        try {
            Gguf g(argv[i]);
            const GpuModelTraits t = gpu_model_traits(g);
            std::printf("%s\n  architecture %s, has_state %d, implemented %d, kv_bytes_per_position %zu, eog names %zu, eog ids", argv[i], t.architecture.c_str(), (int) t.has_state,
                        (int) t.implemented, t.kv_bytes_per_position, t.eog_tokens.size());
            for (int32_t id : t.eog_ids) std::printf(" %d", id);
            std::printf("\n");
            if (t.implemented) continue;
            try {
                EngineOptions o;
                make_gpu_model(g, o);
                std::printf("  FAIL: make_gpu_model returned a model\n");
                ++fail;
            } catch (const std::exception & e) {
                const bool ok = std::strstr(e.what(), "not implemented yet") != nullptr;
                std::printf("  make_gpu_model: %s  [%s]\n", e.what(), ok ? "as expected" : "FAIL: unexpected error");
                fail += !ok;
            }
        } catch (const std::exception & e) {
            std::printf("%s\n  FAIL: %s\n", argv[i], e.what());
            ++fail;
        }
    }
    return fail ? 1 : 0;
}
