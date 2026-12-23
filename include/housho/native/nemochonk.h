// NemoChonk (architecture "nemochonk", Mistral NemoChonk-Nano-95B-A7B-Preview), model
// specific code of HOUSHO's native engine: configuration, inference state of one sequence
// and the CPU reference implementation that optimized paths are to be compared with.
// Nothing here depends on llama.cpp or ggml. Every formula was read from the upstream
// reference (src/models/nemochonk.cpp and its helpers); docs/nemochonk-architecture.md
// lists them with their sources.
//
// Layer plan (n_layer blocks, residual of `hc` parallel streams of width n_embd):
//   read (weighted sum of the streams, RMS norm) -> token mixer -> write (stream mix + update)
//       token mixer = "GDP": gated delta net with three rank-1 updates per token (recurrent)
//                   = "MQA": multi-query attention over the positions an indexer selects
//   read -> feed forward -> write                       (absent on some recurrent layers)
//       feed forward = dense squared-ReLU FFN
//                    = latent MoE (experts work in a narrow latent space) + shared expert
// and a final read in place of an output norm.
#pragma once

#include "housho/native/context.h"
#include "housho/native/gguf.h"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace housho::native {

struct NemoConfig {
    int n_layer = 0, n_embd = 0, n_vocab = 0;
    int n_head = 0, head_dim = 0;            // attention layers: n_head query heads, one key/value head
    float eps_rms = 1e-5f;                   // RMS norms
    float eps_norm = 1e-6f;                  // layer norms of the indexer
    int n_expert = 0, n_expert_used = 0, moe_latent = 0;
    float expert_scale = 1.0f;
    bool expert_norm = false;
    bool router_bias_on_logits = false;      // "logit": selection bias is added to the logits, "score": to the sigmoid
    float relu_clamp = 16.0f;                // constant in the upstream loader, not a metadata key
    int ssm_conv = 0, ssm_state = 0, ssm_groups = 0, ssm_inner = 0;
    int ssm_steps = 3;                       // rank-1 updates per token; constant in the upstream loader
    float ssm_decay_min = 0.0f;              // < 0: lower clamp of the log decay
    int hc = 0;                              // residual streams
    int idx_heads = 0, idx_dim = 0, idx_top_k = 0;
    std::vector<int> n_ff;                   // per layer, 0 = no dense FFN
    std::vector<int> n_ff_exp;               // per layer, 0 = no MoE
    std::vector<uint8_t> is_recurrent;       // per layer

    int q_dim() const { return ssm_state * ssm_groups; }              // query (and one key) of the delta net
    int value_head() const { return ssm_inner / ssm_groups; }         // value width per group
    int conv_dim() const { return q_dim() + ssm_steps * (q_dim() + ssm_inner); }
    bool has_ffn(int il) const { return n_ff[il] > 0 || n_ff_exp[il] > 0; }

    // Reads and validates the metadata. Throws std::runtime_error for everything the upstream
    // loader rejects, and for features of the format that this implementation does not have
    // (MTP layers, Hadamard-folded weights, weight scale tensors).
    static NemoConfig from(const Gguf & g);
    std::string describe() const;

    // Per-sequence memory of the model, in elements (multiply by the element size).
    size_t state_elements_reference() const; // recurrent state as the reference allocates it (state_size^2 per group)
    size_t state_elements_effective() const; // rows that can become non-zero (value_head x state_size per group)
    size_t conv_elements() const;            // convolution windows
    size_t kv_elements_per_position() const; // attention K + V + indexer key, all attention layers
};

// Inference state that belongs to one sequence. Positional rows (attention K/V, indexer
// keys) live in shared pages reached through `ctx`; a fork shares them. Recurrent state
// (delta-net state, convolution windows) is copied by a fork.
struct NemoState {
    int pos = 0;                              // next position
    struct Layer {
        // recurrent layers only
        std::vector<float> conv;              // (ssm_conv-1) x conv_dim, oldest first
        std::vector<float> s;                 // ssm_groups x value_head x ssm_state, s[g][j][i]: row j (value) x column i (key)
    };
    std::vector<Layer> layers;
    Context ctx;                              // page table over the pool of the model

    NemoState() = default;
    NemoState(NemoState &&) = default;
    NemoState & operator=(NemoState &&) = default;

    NemoState fork() const;                   // independent copy that shares all context pages

    size_t recurrent_bytes() const;
    size_t bytes() const;                     // recurrent state plus all pages referred to
};

// What the model did for the last evaluated token.
struct NemoTrace {
    std::vector<std::vector<int>> attended;   // per layer (attention layers), positions, ascending
    std::vector<std::vector<float>> scores;   // per layer, indexer score of every position when a selection was made
    std::vector<std::vector<int>> experts;    // per layer, chosen experts, best first
    std::vector<float> router_margin;         // per layer, selection score of the last chosen expert minus the best one left out
    std::vector<std::vector<float>> hidden;   // per layer, the streams after the layer: element i of stream s at [i*hc + s]
    // Teacher forcing: when set, the streams after layer i are replaced by teacher[i] once
    // recorded in `hidden`, so that a difference does not carry into later layers.
    const std::vector<std::vector<float>> * teacher = nullptr;
    // Teacher forcing of the recurrent state, in the layouts of the reference graph: per layer,
    // "new_state" [state, state, groups] and "conv_input" [conv, channels] (time first) of this
    // position. When given for a layer, its state and convolution window are replaced after
    // the layer has been evaluated.
    const std::vector<std::vector<float>> * teacher_state = nullptr;
    const std::vector<std::vector<float>> * teacher_conv = nullptr;
    int debug_layer = -1;                     // intermediates of this layer go to `debug`
    std::map<std::string, std::vector<float>> debug;
};

class NemoRef {
  public:
    explicit NemoRef(const std::string & gguf_path);
    ~NemoRef();

    const NemoConfig & config() const { return cfg_; }
    const Gguf & gguf() const { return gguf_; }
    NemoState new_state() const;
    PagePool & pool() const { return *pool_; }

    // Evaluates one token at state.pos and advances the state. Writes n_vocab logits when
    // `logits` is not null (the output projection is skipped otherwise).
    void step(NemoState & st, int32_t token, float * logits, NemoTrace * trace = nullptr) const;

    // Evaluates `tokens` in order, starting at state.pos. `want[i]` tells whether the logits
    // after token i are needed (null: all). Returns the wanted logits one after the other,
    // n_vocab each.
    std::vector<float> eval(NemoState & st, const std::vector<int32_t> & tokens, const std::vector<uint8_t> * want = nullptr) const;

    // For comparisons only: round activations before products with quantized weights the way
    // the llama.cpp CPU backend does (8-bit blocks of 32 for Q8_0 and MXFP4 weights, bfloat16
    // for BF16 weights). Off: activations stay float32.
    bool backend_rounding = false;

    // Round cached keys, values and indexer keys to float16 when stored, as the reference
    // does with its default cache type. Off: float32 cache.
    bool f16_cache = false;

    // Number of positions the indexer selects; 0 = the value of the model (config().idx_top_k).
    // For tests of the selection path on short sequences.
    int top_k_override = 0;

    // For sensitivity tests only: the token embedding is multiplied by 1 + input_perturbation.
    // Shows how far a change in the last bits of the input moves the output (see
    // docs/nemochonk-architecture.md, "Comparison floor").
    float input_perturbation = 0.0f;

    int n_threads = 8;                        // threads of the large matrix products (capped by OpenMP)

  private:
    struct Weights;
    Gguf gguf_;
    NemoConfig cfg_;
    std::unique_ptr<Weights> w_;
    std::unique_ptr<PagePool> pool_;
    std::vector<int> attn_index_;             // layer -> index among the attention layers, -1 otherwise
};

} // namespace housho::native
