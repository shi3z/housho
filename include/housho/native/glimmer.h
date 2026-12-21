// Muse Glimmer 1.5 30B: model constants and the CPU reference of the forward pass.
// The math follows the model's own implementation (transformers modeling_muse_glimmer.py); see docs/glimmer-port.md.
#pragma once

#include "housho/native/safetensors.h"

#include <map>
#include <vector>

namespace housho::native {

struct GlimmerConfig {
    static constexpr int n_layer = 52;
    static constexpr int hidden = 6656;
    static constexpr int ffn = 19968;
    static constexpr int n_head = 32;
    static constexpr int n_kv = 2;
    static constexpr int head_dim = 128;
    static constexpr int vocab = 202048;
    static constexpr int window = 2048;
    static constexpr float rope_theta = 500000.0f;
    static constexpr float rms_eps = 1e-5f;
    static constexpr float post_eps = 1e-8f;
    static constexpr float qk_scale = 3.87f;
    static constexpr float logit_mult = 0.19611613513818404f;
    static constexpr float softcap = 20.0f;
    // layers 3, 7, 11, ... are full attention without RoPE; the others slide over `window` positions with RoPE
    static bool is_full(int layer) { return layer % 4 == 3; }
};

// float32 reference. Weights stay bfloat16 in the mapped checkpoint and are widened row by row.
class GlimmerRef {
public:
    explicit GlimmerRef(const SafeTensors & st) : st_(st) {}

    // Runs the tokens as one sequence from position 0 (no cache). Outputs:
    //   embed   [n][hidden]  normalised embeddings (the input of layer 0)
    //   layers  residual stream after the layers listed in `capture` (key = layer index), [n][hidden] each
    //   logits  [n][vocab]   after logit scale and softcap (every position)
    void forward(const std::vector<int> & tokens, const std::vector<int> & capture, std::vector<float> * embed,
                 std::map<int, std::vector<float>> * layers, std::vector<float> * logits) const;

private:
    const SafeTensors & st_;
};

}  // namespace housho::native
