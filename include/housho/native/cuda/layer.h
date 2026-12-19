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
    MoeWorkspace moe;
    size_t bytes = 0;
};

RecLayerW rec_upload(const Gguf & g, const QwenConfig & c, int layer);
RecState rec_state(const RecLayerW & w, int n_slots); // zeroed
LayerWs layer_workspace(const RecLayerW & w, int max_tokens);
// d_res: device float32 [T][hc*d], updated in place. d_slots: device int [T], the state
// slot of each token; slots of one call must be distinct. Launches only.
void rec_forward(const RecLayerW & w, LayerWs & ws, RecState & st, const int * d_slots, float * d_res, int T);

} // namespace housho::native::cuda
