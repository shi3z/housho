// Muse Glimmer 1.5 30B on one GPU: BF16 weights, batched steps over several sequences, KV cache per sequence.
// Phase 2 of docs/glimmer-port.md: correctness first, then speed.
#pragma once

#include "housho/native/glimmer.h"

#include <memory>
#include <vector>

namespace housho::native::cuda {

struct GlimmerItem {
    int  token;
    int  pos;          // position in its sequence; the items of one sequence run in increasing order, without gaps
    int  seq;          // sequence slot, 0 <= seq < Options::n_seq
    bool want_logits;
};

class GlimmerGpu {
public:
    struct Options {
        int device     = 0;
        int n_seq      = 8;        // sequence slots
        int ctx_max    = 8192;     // positions a sequence may reach (the 13 full-attention layers keep all of them)
        int max_tokens = 512;      // most items in one step (also the slack of the sliding-window ring)
        bool int4      = false;    // quantise the projections to INT4 at load time (glimmer_i4.h); embeddings stay bf16
        int  group     = 128;      // INT4 group size, 64 or 128
        bool lm_head_int4 = true;  // with int4: also the output projection
    };

    GlimmerGpu(const SafeTensors & st, const Options & opt);
    ~GlimmerGpu();
    GlimmerGpu(const GlimmerGpu &) = delete;
    GlimmerGpu & operator=(const GlimmerGpu &) = delete;

    // One forward pass. Throws on a CUDA error or a malformed batch.
    void step(const std::vector<GlimmerItem> & items);

    // Results of the last step, for the items that asked for logits, in item order.
    int n_wanted() const;
    const std::vector<float> & logits() const;     // [n_wanted][vocab], after logit scale and softcap
    const std::vector<int> & argmax() const;       // [n_wanted]

    // Test hooks: keep the residual stream after the listed layers (and the embedding) on the host for each step.
    void capture(const std::vector<int> & layers);
    const std::vector<float> & captured_embed() const;
    const std::vector<float> & captured_layer(int layer) const;

    size_t device_bytes() const;                   // weights, caches and buffers allocated on the GPU
    double last_step_ms() const;                   // GPU time of the last step (events), without the host copies

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace housho::native::cuda
