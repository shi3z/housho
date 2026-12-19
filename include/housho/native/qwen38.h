// Qwen3.8 Flash Next (architecture "qwen4exp"), model-specific code of HOUSHO's native
// engine. This header holds the configuration, the weights, the inference state of one
// sequence and the scalar reference implementation ("golden") that every optimized path
// is compared with. Nothing here depends on llama.cpp or ggml.
//
// Layer plan (n_layer blocks, wide residual of `hc` parallel streams):
//   [PLE n-gram embedding on listed layers]
//   hyper-connection mix -> token mixer -> hyper-connection combine
//       token mixer = gated delta net (recurrent)  on 3 of 4 layers
//                   = block-sparse attention (QSA) on every 4th layer
//   hyper-connection mix -> MoE + shared expert -> hyper-connection combine
// and a final hyper-connection mix in place of an output norm.
#pragma once

#include "housho/native/context.h"
#include "housho/native/gguf.h"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace housho::native {

struct QwenConfig {
    int n_layer = 0, n_embd = 0, n_vocab = 0;
    int n_head = 0, n_head_kv = 0, head_dim = 0;
    int n_rot = 0;
    int rope_sections[4] = {0, 0, 0, 0};
    float rope_freq_base = 10000.0f;
    float eps = 1e-6f;
    int n_expert = 0, n_expert_used = 0, n_ff_exp = 0, n_ff_shexp = 0;
    int ssm_conv = 0, ssm_state = 0, ssm_groups = 0, ssm_rank = 0; // head_k_dim = head_v_dim = ssm_state
    int hc = 0, hc_low_rank = 0;
    int idx_heads = 0, idx_dim = 0, idx_top_k = 0;
    std::vector<int> compress_ratio; // per layer, 0 on recurrent layers
    std::vector<uint8_t> is_recurrent, is_ple;
    int ple_ngram = 0, ple_heads_per_ngram = 0, ple_conv = 0, ple_dim = 0;
    uint64_t ple_eos = 0;
    std::vector<uint64_t> ple_mult, ple_offsets, ple_vocab;

    int key_dim() const { return ssm_state * ssm_groups; }
    int value_dim() const { return ssm_state * ssm_rank; }
    int conv_dim() const { return 2 * key_dim() + value_dim(); }
    int hc_dim() const { return hc * n_embd; }
    int ple_heads() const { return (ple_ngram - 1) * ple_heads_per_ngram; }

    static QwenConfig from(const Gguf & g);
    std::string describe() const;
};

// Inference state that belongs to one sequence: everything an Agent Control Block has to
// hold for the model. Two kinds of state with different rules:
//   * positional rows (attention K/V, indexer keys) are in shared physical pages reached
//     through the sequence's page table `ctx`; a fork shares them and copies nothing;
//   * recurrent state (delta-net state, convolution windows, PLE token window) summarizes
//     the whole past, cannot be shared once sequences diverge and is copied by a fork.
struct QwenState {
    int pos = 0;                              // next position
    std::vector<int32_t> ple_tokens;          // last ngram-1 tokens (PLE hash window)
    struct Layer {
        // recurrent layers
        std::vector<float> conv;              // (ssm_conv-1) x conv_dim, oldest first
        std::vector<float> s;                 // ssm_rank x ssm_state x ssm_state
        // PLE layers
        std::vector<float> ple_conv;          // (ple_conv-1)*ngram x hc_dim, oldest first
    };
    std::vector<Layer> layers;
    Context ctx;                              // page table over the pool of the engine

    QwenState() = default;
    QwenState(QwenState &&) = default;
    QwenState & operator=(QwenState &&) = default;

    // A complete, independent copy that shares all context pages. The copy is built before
    // it is returned: there is no state in which it exists without its recurrent state.
    QwenState fork() const;

    size_t recurrent_bytes() const;
    size_t bytes() const;                     // recurrent state plus all pages referred to
};

// What the sparse attention chose for the last evaluated token, per attention layer.
struct QwenTrace {
    std::vector<std::vector<int>> attended;   // positions, ascending
    std::vector<std::vector<float>> scores;   // per attention layer, indexer score of each complete block
    std::vector<std::vector<int>> experts;    // per layer, chosen experts in order of weight
    std::vector<float> router_margin;         // per layer, router logit of the last chosen expert minus the best one left out
    std::vector<std::vector<float>> hidden;   // per layer, the wide residual after the layer
    // Teacher forcing: when set, the residual after layer i is replaced by teacher[i] once
    // it has been recorded in `hidden`, so that differences do not carry into later layers.
    const std::vector<std::vector<float>> * teacher = nullptr;
    int debug_layer = -1;                     // intermediates of this layer go to `debug`
    std::map<std::string, std::vector<float>> debug;
};

// Number format an intermediate value is rounded to. The reference computes in float32
// (products accumulated in float64); a format other than F32 rounds one kind of value and
// leaves everything else alone, which is how the sensitivity of each operation is measured.
enum class Fmt { F32, BF16, F16, I8 }; // I8: 8-bit codes in blocks of 32 with one scale each

struct Precision {
    Fmt router_in = Fmt::F32;    // input of the expert router
    Fmt expert_in = Fmt::F32;    // inputs of the expert and shared-expert products
    Fmt gdn_proj_in = Fmt::F32;  // input of the delta-net projections (qkv, gate, alpha, beta)
    Fmt gdn_state = Fmt::F32;    // stored recurrent state
    Fmt kv_cache = Fmt::F32;     // stored attention keys and values
    Fmt indexer = Fmt::F32;      // stored indexer keys and the indexer query
    Fmt norm_out = Fmt::F32;     // output of the grouped RMS norm of the stream mixers
    Fmt out_proj_in = Fmt::F32;  // input of the output projection
};

enum class TailFill {
    WholeBlocks,   // indexer_top_k positions in whole blocks plus the incomplete tail
    LowestFirst,   // also r-1-tail positions of the next best block, lowest positions first
};

class QwenRef {
  public:
    explicit QwenRef(const std::string & gguf_path);
    ~QwenRef();

    const QwenConfig & config() const { return cfg_; }
    QwenState new_state() const;
    PagePool & pool() const { return *pool_; }

    // Evaluates one token at state.pos, advances the state, writes n_vocab logits.
    void step(QwenState & st, int32_t token, float * logits, QwenTrace * trace = nullptr) const;

    // For comparisons only: round activations before products with quantized weights the
    // way the llama.cpp CPU backend does. Process-wide.
    static void emulate_backend_rounding(bool on);

    TailFill tail_fill = TailFill::WholeBlocks;

    // Round cached keys, values and indexer keys to float16 when they are stored, as a
    // half-precision cache does. For comparisons with such a cache; off by default.
    bool f16_cache = false;

    Precision precision;

  private:
    struct Weights;
    Gguf gguf_;
    QwenConfig cfg_;
    std::unique_ptr<Weights> w_;
    std::unique_ptr<PagePool> pool_;
    std::vector<int> attn_index_; // layer -> index among the attention layers, -1 otherwise
};

} // namespace housho::native
