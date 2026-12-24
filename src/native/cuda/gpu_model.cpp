// Model selection by `general.architecture`.
#include "housho/native/cuda/gpu_model.h"

#include "housho/native/cuda/model.h"
#include "housho/native/cuda/muse_model.h"

#include <stdexcept>

namespace housho::native::cuda {

GpuModelTraits gpu_model_traits(const Gguf & g) {
    GpuModelTraits t;
    t.architecture = g.str("general.architecture");
    if (t.architecture == "qwen4exp") {
        t.has_state = true;
        t.implemented = true;
        t.kv_bytes_per_position = 12 * 2304;     // 12 attention layers x (K + V + indexer) rows of float16: 27 KiB
        t.eog_tokens = {"<|im_end|>", "<|endoftext|>"};
        return t;
    }
    if (t.architecture == "muse-glimmer") {
        const MuseConfig c = MuseConfig::from(g);
        t.has_state = false;
        t.implemented = false;                   // set with the forward pass
        t.kv_bytes_per_position = c.kv_bytes_per_position();
        if (c.eos >= 0) t.eog_ids.push_back(c.eos);
        if (c.eot >= 0) t.eog_ids.push_back(c.eot);
        return t;
    }
    throw std::runtime_error("housho: no native GPU model for architecture '" + t.architecture + "' (known: qwen4exp, muse-glimmer)");
}

std::unique_ptr<GpuModel> make_gpu_model(const Gguf & g, const EngineOptions & o) {
    const std::string arch = g.str("general.architecture");
    if (arch == "qwen4exp") return std::unique_ptr<GpuModel>(new QwenGpu(g, o));
    if (arch == "muse-glimmer") return std::unique_ptr<GpuModel>(new MuseGpu(g, o));   // throws "not implemented yet" for now
    throw std::runtime_error("housho: no native GPU model for architecture '" + arch + "' (known: qwen4exp, muse-glimmer)");
}

} // namespace housho::native::cuda
