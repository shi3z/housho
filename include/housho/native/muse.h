// Muse Glimmer 1.5 (GGUF architecture `muse-glimmer`): configuration and tensor inventory, read from the file.
// No forward pass here: this header only fixes what the file says and checks that every tensor has the type and
// shape the configuration implies.
#pragma once

#include "housho/native/gguf.h"

#include <string>
#include <vector>

namespace housho::native {

struct MuseTensorSpec {
    std::string name;
    GType type = GType::F32;
    std::vector<uint64_t> dims;     // GGUF order: [n_in, n_out] for a matrix (n_out rows of n_in weights)
};

struct MuseConfig {
    // muse-glimmer.*
    int n_layer = 0;                // block_count
    int n_embd = 0;                 // embedding_length
    int n_ff = 0;                   // feed_forward_length
    int n_head = 0;                 // attention.head_count (query heads)
    int n_head_kv = 0;              // attention.head_count_kv
    int key_length = 0;             // attention.key_length (per head)
    int value_length = 0;           // attention.value_length
    int n_rot = 0;                  // rope.dimension_count
    float rope_freq_base = 0;       // rope.freq_base
    float rope_freq_base_swa = 0;   // rope.freq_base_swa (layers with a sliding window)
    float eps = 0;                  // attention.layer_norm_rms_epsilon
    int sliding_window = 0;         // attention.sliding_window
    std::vector<char> sliding;      // attention.sliding_window_pattern, one per layer: 1 = sliding window, 0 = full attention
    float logit_scale = 0;          // logit_scale
    float final_logit_softcapping = 0;
    int n_vocab = 0;                // vocab_size
    int n_ctx_train = 0;            // context_length
    // tokenizer.ggml.* and general.sampling.* (not interpreted here)
    int bos = -1, eos = -1, eot = -1, pad = -1;
    bool add_bos = false, add_eos = false;
    std::string tokenizer_model, tokenizer_pre;
    float sampling_temp = 1.0f, sampling_top_p = 1.0f;
    int sampling_top_k = 0;
    uint32_t file_type = 0;

    int q_dim() const { return n_head * key_length; }       // rows of attn_q, attn_gate; columns of attn_output
    int kv_dim() const { return n_head_kv * key_length; }   // rows of attn_k and attn_v
    int n_full() const;                                     // layers with full attention
    // float16 K and V rows of one position over all layers (what a page pool is sized by)
    size_t kv_bytes_per_position() const { return (size_t) n_layer * 2 * kv_dim() * 2; }
    // HOUSHO_MUSE_KV_LO=<layers> (default off; "all", "0-39", "0-15+20-39"): per layer, 1 if its K / V rows are kept
    // as two float16 terms (a second plane of the page pool; cuda/muse_model.h). Throws on a malformed value.
    std::vector<char> kv_lo_layers() const;
    // HOUSHO_MUSE_KV_I16=<layers> (default off; same syntax): per layer, 1 if its K / V rows are stored as 16-bit
    // fixed point, an int16 per value and a float16 scale per (position, K/V head) in the pool's index plane
    // (2 * n_head_kv more float16 per layer and position): same bytes per value as float16, about 15 bits relative
    // to the largest value of the head instead of 11 bits relative to each value.
    std::vector<char> kv_i16_layers() const;
    // HOUSHO_MUSE_KV_LO8 (default off): layers whose K / V rows are float16 plus an int8 residual with a float16
    // scale per (position, K/V head): 1.5 times the bytes of a float16 row (two such layers share one extra plane)
    std::vector<char> kv_lo8_layers() const;
    // bytes of one position in the page pool with these planes (what sizes the pool; without the ring's trimming)
    size_t kv_pool_bytes_per_position() const;

    // Reads every key; throws std::runtime_error when the architecture is not muse-glimmer, a key is missing or
    // values contradict each other.
    static MuseConfig from(const Gguf & g);
    // The tensors the configuration implies: token_embd, output, output_norm, and per block 8 matrices + 6 norm vectors.
    std::vector<MuseTensorSpec> expected_tensors() const;
    // Every expected tensor present with that type and shape and a byte size that matches, and no other tensor in
    // the file. Throws std::runtime_error listing every mismatch.
    void validate(const Gguf & g) const;
    std::string describe() const;
};

} // namespace housho::native
