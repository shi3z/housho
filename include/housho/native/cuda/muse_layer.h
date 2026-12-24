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

MuseLayerW muse_layer_upload(const Gguf & g, const MuseConfig & c, int layer);
MuseHeadW muse_head_upload(const Gguf & g, const MuseConfig & c);
MuseWs muse_workspace(const MuseConfig & c, int max_tokens);

// x[t] = rms(emb[t], eps) (no gain). emb, x: device [T][n_embd].
void muse_embed_norm(const MuseConfig & c, const float * d_emb, int T, float * d_x);
// One block on T tokens: d_x [T][n_embd] is updated in place; the K/V rows of the tokens' positions are written to the
// pool (the pages must be writable: KvManager::append) and read back from it. d_slots, d_pos: device [T].
// plane: the plane of the pool's pages that holds this layer's rows (< 0: the layer index, a pool with one plane per
// layer). With two pools (cuda/muse_model.h) the caller passes the pool of the layer's kind and the layer's plane in it;
// the arithmetic does not depend on where the rows are stored.
void muse_layer_forward(const MuseLayerW & w, const MuseConfig & c, MuseWs & s, const KvPoolDev & kv, const int * d_slots, const int * d_pos, float * d_x, int T, int plane = -1);
// Debug: how many page-table entries the T tokens would read are not a page of the pool (-1: a page the sequence does
// not hold, e.g. trimmed). window > 0: token at position p reads the pages of positions max(0, p - window + 1) .. p;
// 0: 0 .. p. Synchronizes the compute stream. 0 is the only acceptable result.
long muse_kv_table_check(const KvPoolDev & kv, int n_pages, const int * d_slots, const int * d_pos, int T, int window);
// logits[t] = cap * tanh((output (rms(x[t]) * output_norm)) * logit_scale / cap). d_x: [T][n_embd] (not changed),
// d_y: [T][n_embd] scratch, d_logits: [T][n_vocab].
void muse_head_forward(const MuseHeadW & w, const MuseConfig & c, const float * d_x, int T, float * d_y, float * d_logits);

} // namespace housho::native::cuda
