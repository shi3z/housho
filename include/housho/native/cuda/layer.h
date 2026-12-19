// One recurrent (gated delta-net) layer of Qwen3.8 Flash Next on the GPU: hyper-connection
// mixers, delta-net with its per-sequence recurrent state, expert block, shared expert.
// The residual, all intermediates and the recurrent state stay on the GPU.
//
// Precision plan (see docs/precision-sensitivity.md): products with quantized weights use
// exact weights, float16 activations and float32 accumulation on Tensor Cores; products
// with float32 weights (router, alpha/beta, injection, shared-expert gate), all norms and
// the recurrent state are float32 with float64 accumulation where a long sum is formed.
// Every per-token result is independent of the other tokens of the batch.
#pragma once

#include "housho/native/cuda/dense.h"
#include "housho/native/cuda/kv.h"
#include "housho/native/cuda/moe.h"
#include "housho/native/qwen38.h"

namespace housho::native::cuda {

struct MixerW {
    float * norm = nullptr;   // [hc*d]
    Q8Mat down, up;           // low x hc*d, hc*d x low
    float * inject = nullptr; // [hc][hc*d], absent in the output mixer
};

struct RecLayerW {
    int d = 0, hc = 0, low = 0, Sd = 0, Hk = 0, Hv = 0, K = 0, nfs = 0;
    float eps = 0;
    MixerW mix_attn, mix_ffn;
    Q8Mat qkv, zgate, out;
    float *alpha = nullptr, *beta = nullptr; // [Hv][d]
    float *conv = nullptr;                   // [conv_dim][K]
    float *dt = nullptr, *a = nullptr;       // [Hv]
    float *norm = nullptr;                   // [Sd]
    MoeWeights moe;
    Q8Mat sh_up, sh_gate, sh_down;
    float * sh_gate_inp = nullptr;           // [d]
    size_t bytes = 0;
    int kd() const { return Sd * Hk; }
    int vd() const { return Sd * Hv; }
    int cd() const { return 2 * kd() + vd(); }
    int hcd() const { return hc * d; }
};

// Recurrent state of one layer for n_slots sequences. Never shared between sequences.
struct RecState {
    int n_slots = 0;
    float * conv = nullptr; // [slot][K-1][conv_dim], oldest first
    float * s = nullptr;    // [slot][Hv][i][j]: element (i, j) of the reference's s[i + j*Sd]
    size_t bytes = 0;
};

struct LayerWs {
    int max_tokens = 0;
    float *xn = nullptr, *lo = nullptr, *gate = nullptr, *cur = nullptr, *inject = nullptr;
    void *xnh = nullptr, *loh = nullptr, *curh = nullptr;
    float *qkv = nullptr, *z = nullptr, *alpha = nullptr, *beta = nullptr, *o = nullptr, *block = nullptr;
    void * oh = nullptr;
    float *sup = nullptr, *sgt = nullptr, *sdn = nullptr, *sg = nullptr, *moe_y = nullptr;
    void * suph = nullptr;
    float *ple_a = nullptr, *ple_b = nullptr; // [T][hc*d]
    void * embh = nullptr;                    // float16 [T][d]
    MoeWorkspace moe;
    size_t bytes = 0;
};

// A block-sparse attention layer. Its positional rows live in the KvManager's pages.
struct AttnLayerW {
    int d = 0, hc = 0, low = 0, nfs = 0;
    int n_head = 0, n_head_kv = 0, head_dim = 0, n_rot = 0, ratio = 0, top_k = 0, idx_heads = 0, idx_dim = 0;
    int attn_index = 0; // which attention layer of the model this is (page plane)
    float eps = 0, freq_base = 0;
    MixerW mix_attn, mix_ffn;
    Q8Mat wq, wk, wv, wo;
    float *q_norm = nullptr, *k_norm = nullptr;        // [head_dim]
    float *idx_k = nullptr, *idx_q = nullptr;          // [idx_dim][d], [idx_heads*idx_dim][d], decoded BF16
    float *idx_k_norm = nullptr, *idx_q_norm = nullptr; // [idx_dim]
    MoeWeights moe;
    Q8Mat sh_up, sh_gate, sh_down;
    float * sh_gate_inp = nullptr;
    size_t bytes = 0;
    int hcd() const { return hc * d; }
    int max_visible() const { return top_k + ratio; }
};

struct AttnWs {
    int max_tokens = 0, max_vis = 0, nb_max = 0;
    float *iqraw = nullptr, *iq = nullptr; // indexer query heads [T][idx_heads][idx_dim]
    float * score = nullptr;              // [T][nb_max] indexer score of each complete block
    float *qfull = nullptr, *kcur = nullptr, *vcur = nullptr, *ik = nullptr, *q = nullptr, *qgate = nullptr;
    float * sc = nullptr;  // [T][n_head][max_vis] scores, then attention weights
    int * vis = nullptr;   // [T][max_vis] attended positions, ascending
    int * nvis = nullptr;  // [T]
    void * atth = nullptr; // float16 [T][n_head*head_dim]
    size_t bytes = 0;
};

AttnLayerW attn_upload(const Gguf & g, const QwenConfig & c, int layer);
AttnWs attn_workspace(const AttnLayerW & w, int max_tokens, int max_positions);
// d_pos: device int [T], the position of each token in its sequence. The caller has
// appended that position to the slot (KvManager::append) before the call. max_pos: the
// largest of the positions (block selection runs only when some token needs it).
void attn_forward(const AttnLayerW & w, LayerWs & ws, AttnWs & aw, const KvPoolDev & kv, const int * d_slots, const int * d_pos, float * d_res, int T, int max_pos);
// Workspace shared by both layer types, sized from the model.
LayerWs layer_workspace(const QwenConfig & c, const MoeWeights & moe, int max_tokens);

// Per-layer embedding (PLE) of the layer that has one: a hashed n-gram embedding gated by
// the residual plus a dilated causal convolution over the sequence's recent tokens. The
// 26.8 GiB hash table stays in host memory (the mapped file); the host gathers the 16 rows
// a token needs (ple_gather) and uploads 2,560 values per token. Everything else is on the
// GPU, including the per-sequence convolution history, which is recurrent state.
struct PleW {
    Q8Mat key, value;
    float *norm_key = nullptr, *norm_query = nullptr, *norm_conv = nullptr; // [hc*d]
    float * conv = nullptr;                                                 // [hc*d][K]
    int K = 0, dil = 0, hist = 0;
    size_t bytes = 0;
};
struct PleState {
    int n_slots = 0;
    float * hist = nullptr; // [slot][hist][hc*d], oldest first
    size_t bytes = 0;
};
PleW ple_upload(const Gguf & g, const QwenConfig & c, int layer);
PleState ple_state(const QwenConfig & c, const PleW & w, int n_slots); // zeroed
// Host side: the embedding rows of one token. window: the sequence's previous tokens, most
// recent last (at least ngram-1 of them when the sequence is that long); pos: the token's position.
void ple_gather(const Gguf & g, const QwenConfig & c, const int32_t * window, int have, int32_t token, int pos, float * emb);
// d_emb: device float32 [T][d] from ple_gather. Updates the residual in place.
void ple_forward(const PleW & w, const QwenConfig & c, LayerWs & ws, PleState & st, const int * d_slots, const float * d_emb, float * d_res, int T);

RecLayerW rec_upload(const Gguf & g, const QwenConfig & c, int layer);
RecState rec_state(const RecLayerW & w, int n_slots); // zeroed
// d_res: device float32 [T][hc*d], updated in place. d_slots: device int [T], the state
// slot of each token; slots of one call must be distinct. Launches only.
void rec_forward(const RecLayerW & w, LayerWs & ws, RecState & st, const int * d_slots, float * d_res, int T);

} // namespace housho::native::cuda
