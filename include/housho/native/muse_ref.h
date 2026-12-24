// Muse Glimmer 1.5 (text): CPU reference of the forward pass, straight from the GGUF.
//
// This is the in-tree numerical reference for the CUDA engine (as QwenRef is for the old model): plain, readable,
// multi-threaded, no cleverness. Written from the model description (forward pass of the official engine); nothing is
// taken from another runtime.
//
//   x[t]   = rms(token_embd[id[t]], eps)                               no gain, no sqrt(d) scale
//   for l in 0 .. n_layer-1:
//       h   = rms(x, eps) * attn_norm[l]
//       q   = attn_q[l] h  (32 heads x 128)     k = attn_k[l] h  (2 x 128)     v = attn_v[l] h  (2 x 128)
//       q   = rms(q, eps) * attn_q_norm[l]      per head over its 128 dims (the gain is the constant 3.87)
//       k   = rms(k, eps) * attn_k_norm[l]      (the gain is the constant 1)
//       if sliding[l]:  q, k = rope(q, pos), rope(k, pos)              layers without a window have no position signal
//       a[head] = softmax_s(q[head] . k_s[head / 16] / sqrt(128)) . v_s[head / 16]
//                 over s <= pos, and pos - s < window in a sliding layer
//       a   = a * sigmoid(attn_gate[l] h)                              per element (4096), from the same h
//       x   = x + rms(attn_output[l] a, 1e-8) * post_attention_norm[l]
//       h   = rms(x, eps) * ffn_norm[l]
//       f   = ffn_down[l] (silu(ffn_gate[l] h) * (ffn_up[l] h))
//       x   = x + rms(f, 1e-8) * post_ffw_norm[l]
//   y      = rms(x, eps) * output_norm
//   logits = cap * tanh((output y) * logit_scale / cap)
// with rms(x, e) = x / sqrt(mean(x^2) + e).
//
// Arithmetic: weights are the float32 values of housho/native/q4k.h; activations are float32; every sum (products,
// norms, attention) is accumulated in float64 and rounded to float32 once. The RoPE angle pos * base^(-2i/128) and its
// sine and cosine are formed in float64. K and V rows are kept in float32 (kv_f16 = false) or rounded to float16 as
// the GPU engine stores them (kv_f16 = true).
//
// A sequence carries K (after norm and rotation) and V rows of every layer and position and nothing else.
#pragma once

#include "housho/native/muse.h"

#include <cstdint>
#include <string>
#include <vector>

namespace housho::native {

// eps of the two norms on the branch outputs (post_attention_norm, post_ffw_norm). Not in the GGUF metadata: the
// official implementations hard-code it ("post_norm_eps" of the model configuration).
constexpr float kMusePostNormEps = 1e-8f;

struct MuseRefOptions {
    int threads = 8;
    bool kv_f16 = false;    // K and V rows rounded to float16 when stored (what the GPU engine keeps)
    // Diagnosis only (precision studies; all off by default). One factor at a time:
    bool k_f16 = false, v_f16 = false;  // only the K rows / only the V rows rounded to float16
    int f16_layers = 0;                 // which layers the three switches above apply to: 0 all, 1 the global layers
                                        // (no window), 2 the sliding-window layers
    bool act_f16 = false;               // every activation row rounded to float16 before it enters a weight matrix
    std::string dump_dir;               // not empty: forward() appends, per layer, the rows of the call to
                                        // <dir>/L<layer>.<name>.f32 with name = k, v (float32, before the rounding),
                                        // att (gated attention output), xa, xf (residual after the attention /
                                        // feed-forward branch): the files of cuda/muse_layer.h (MuseDiag)
};

struct MuseSeq {
    int n = 0;                              // positions held
    std::vector<std::vector<float>> k, v;   // [layer][position * kv_dim]
};

struct MuseTrace {
    std::vector<std::vector<float>> hidden; // [layer][n_embd]: residual after each layer, last token of the call
};

class MuseRef {
  public:
    explicit MuseRef(const Gguf & g, MuseRefOptions o = {});
    const MuseConfig & config() const { return c_; }
    MuseSeq new_seq() const;

    // Evaluates T tokens appended to the sequence (positions seq.n .. seq.n + T - 1) in one call (the same
    // computation as feeding them one at a time; equal up to the order of the float64 sums). y: [T][n_embd], the normalised residual that enters the output projection.
    void forward(MuseSeq & seq, const int32_t * tokens, int T, std::vector<float> & y, MuseTrace * trace = nullptr) const;
    // logits[t] = cap * tanh((output y[t]) * logit_scale / cap); out: [T][n_vocab]
    void logits(const float * y, int T, float * out) const;

    // out[t][r] = sum_i W[r][i] x[t][i]  (W: a Q4_K tensor of GGUF shape [n_in, n_out]; x: [T][n_in]; out: [T][n_out])
    void matmul(const GTensor & w, const float * x, int T, float * out) const;

  private:
    const Gguf & g_;
    MuseConfig c_;
    MuseRefOptions o_;
};

} // namespace housho::native
