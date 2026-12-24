// Muse Glimmer on the GPU: the weights of one block, the step workspace and the launches of one block and of the
// output head. See housho/native/muse_ref.h for the formulas; this is the same computation with these differences:
//   * products with the Q4_K matrices are q4k_matmul_f32 (float32 activations, float32 sums; see cuda/q4k.h)
//   * K and V rows are stored as float16 in the page pool and every attention read, the row's own position
//     included, goes through the pool; scores, softmax and the weighted sum of V are float32
//   * norms, the rotation angles, SiLU, the gate's sigmoid and the logit cap are evaluated in float64 per element and
//     rounded to float32 once
// First version: correctness. No Tensor Cores, no fused projections, one attention block per (token, query head).
//
// Every kernel computes a token's values from that token's own row, its sequence's K/V rows and the weights only, in
// an order of operations that does not depend on the number of tokens in the step or on the token's index in it.
#pragma once

#include "housho/native/cuda/kv.h"
#include "housho/native/cuda/q4k.h"
#include "housho/native/muse.h"

#include <string>
#include <vector>

namespace housho::native::cuda {

struct MuseLayerW {
    Q4KMat q, k, v, gate, o, ffn_gate, ffn_up, ffn_down;
    float * attn_norm = nullptr, * post_attn_norm = nullptr, * ffn_norm = nullptr, * post_ffw_norm = nullptr;   // device [n_embd]
    float * q_norm = nullptr, * k_norm = nullptr;                                                              // device [key_length]
    bool sliding = false;       // window + rotary positions; false: full causal attention, no position signal
    int index = 0;              // layer index = plane of the layer's K/V rows in a page
    size_t bytes = 0;
};

struct MuseHeadW {
    Q4KMat out;                 // output.weight
    float * out_norm = nullptr; // device [n_embd]
    size_t bytes = 0;
};

// Buffers of a step of at most max_tokens tokens. A fixed size: nothing here grows with the context length.
struct MuseWs {
    int max_tokens = 0;
    float * h = nullptr;        // [T][n_embd]   normalised input of a branch
    float * q = nullptr;        // [T][q_dim]
    float * k = nullptr;        // [T][kv_dim]   before norm and rotation
    float * v = nullptr;        // [T][kv_dim]
    float * gate = nullptr;     // [T][q_dim]
    float * att = nullptr;      // [T][q_dim]    gated attention output
    float * br = nullptr;       // [T][n_embd]   branch output before its norm
    float * fg = nullptr;       // [T][n_ff]
    float * fu = nullptr;       // [T][n_ff]
    double * inv_freq = nullptr;    // [key_length / 2] rotation frequencies base^(-2i/n), float64
    size_t bytes = 0;
};

// Diagnosis only (precision studies; never set by the engine's own paths). With a MuseDiag, muse_layer_forward
// reads intermediate rows back to the host after the kernels that made them (synchronous: slow) and
//   * counts, per layer, what the float16 cast of the K rows (after norm and rotation) and of the V rows does to
//     their float32 values: elements beyond the float16 range, in its subnormal range, rounded to zero;
//   * with dump: appends the rows of the step, in step order, to <dir>/L<layer>.<name>.f32:
//       k, v  [T][kv_dim]   float32 K (after norm and rotation) and V as formed, before any cast
//       att   [T][q_dim]    gated attention output (the input of attn_output)
//       xa    [T][n_embd]   residual after the attention branch
//       xf    [T][n_embd]   residual after the feed-forward branch (the layer's output)
// The values the engine computes are not changed by it.
struct MuseDiagCount {
    long elements = 0, overflow = 0, subnormal = 0, to_zero = 0, not_finite = 0;
    float max_abs = 0;
};
struct MuseDiag {
    bool dump = false;
    std::string dir;
    std::vector<MuseDiagCount> k, v;    // [layer]
    std::vector<float> host;            // scratch
};

MuseLayerW muse_layer_upload(const Gguf & g, const MuseConfig & c, int layer);
MuseHeadW muse_head_upload(const Gguf & g, const MuseConfig & c);
MuseWs muse_workspace(const MuseConfig & c, int max_tokens);

// x[t] = rms(emb[t], eps) (no gain). emb, x: device [T][n_embd].
void muse_embed_norm(const MuseConfig & c, const float * d_emb, int T, float * d_x);
// One block on T tokens: d_x [T][n_embd] is updated in place; the K/V rows of the tokens' positions are written to the
// pool (the pages must be writable: KvManager::append) and read back from it. d_slots, d_pos: device [T].
// The pool's rows are float16 (kv.kv_width == kv_dim). Diagnosis only: a pool made with kv_width == 2 * kv_dim holds
// float32 rows in the same layout (twice the bytes per row); K and V are then stored and read without a cast.
void muse_layer_forward(const MuseLayerW & w, const MuseConfig & c, MuseWs & s, const KvPoolDev & kv, const int * d_slots, const int * d_pos, float * d_x, int T,
                        MuseDiag * diag = nullptr);
// logits[t] = cap * tanh((output (rms(x[t]) * output_norm)) * logit_scale / cap). d_x: [T][n_embd] (not changed),
// d_y: [T][n_embd] scratch, d_logits: [T][n_vocab].
void muse_head_forward(const MuseHeadW & w, const MuseConfig & c, const float * d_x, int T, float * d_y, float * d_logits);

} // namespace housho::native::cuda
