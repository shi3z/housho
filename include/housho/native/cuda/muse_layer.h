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
#include "housho/native/cuda/q4k_tc.h"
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
    // Kernel family of the products with the Q4_K matrices (muse_gemm_family()); with kMuseGemmTc the prepared
    // forms of the three kinds of product inputs
    int gemm = 0;
    TcIn tc_d, tc_q, tc_ff;     // inputs of width n_embd, q_dim, n_ff
    // Precision study (HOUSHO_MUSE_TC_SPLIT, default off): low parts of a split representation and a second output
    TcIn tc_d_lo, tc_q_lo, tc_ff_lo;
    float * y2 = nullptr;       // [T][n_ff]
    bool h_ready = false;       // h already holds the next layer's normalised input (fused norms; see muse_layer_forward)
    size_t bytes = 0;
};

// The kernel family of every product with a Q4_K matrix, chosen once per process by HOUSHO_MUSE_GEMM:
//   tc (default)       q4k_tc_matmul: Tensor Cores, activations rounded to float16 (cuda/q4k_tc.h)
//   scalar             q4k_matmul_f32: float32 products (cuda/q4k.h)
// Within a family a token's result does not depend on the other tokens of the step; the two families differ from
// each other within rounding. The choice is never made per step, so a sequence sees one family for its whole life.
// Throws std::runtime_error for another value.
constexpr int kMuseGemmScalar = 0, kMuseGemmTc = 1;
int muse_gemm_family();
// Precision study, default off: HOUSHO_MUSE_TC_SPLIT=<spec> computes the chosen Tensor-Core products with a split
// representation of their input activations (two float16 parts, two products, q4k_tc_prep_lo): float32-grade input
// precision at twice the product's cost. spec: comma list of class[@layers], class in q, k, v, gate, o, fgate, fup,
// fdown, head, or h1 (= q,k,v,gate), h2 (= fgate,fup), all; layers = ranges a-b joined by '+' (default: every layer);
// a leading '-' removes. Example: all@0-39   h1,o   all,-fdown
enum { kSplitQ = 0, kSplitK, kSplitV, kSplitGate, kSplitO, kSplitFGate, kSplitFUp, kSplitFDown, kSplitHead, kSplitN };
bool muse_tc_split(int cls, int layer);
bool muse_tc_split_any();
const char * muse_gemm_name(int family);

// Time of a step by component (HOUSHO_MUSE_PROFILE=1 or muse_prof_enable): events recorded on the compute stream
// between the launches, no synchronisation added. muse_prof_step_end() is called after the step's readback.
enum MuseProf {
    kProfEmbed, kProfNorm, kProfPrep, kProfQ, kProfKV, kProfGate, kProfQkPrep, kProfAttn, kProfO, kProfFfnGate, kProfFfnUp, kProfSilu, kProfFfnDown, kProfHead, kProfArgmax,
    // window (local) layers apart from the full-context (global) ones; K norm + K/V write apart from the Q norm
    kProfAttnLocal, kProfQPrepLocal, kProfKPrep, kProfKPrepLocal,
    kMuseProfN
};
void muse_prof_enable(bool on);
bool muse_prof_on();
void muse_prof_mark(int component);     // the launches since the previous mark belong to component (-1: start of the step)
void muse_prof_step_end();
void muse_prof_reset();
const double * muse_prof_ms();          // [kMuseProfN] accumulated milliseconds
long muse_prof_steps();
const char * muse_prof_name(int component);
// HOUSHO_MUSE_TC_STATS=1 (tc family): largest |x| seen at the inputs of the products, by kind of input; a value
// above 65504 cannot be represented in float16. [5]: attention input, gated attention output, feed-forward input,
// SwiGLU product, head input. Costs a synchronisation per product input.
const float * muse_tc_stats();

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
    // ---- precision study (docs/muse-precision-study.md); all off by default
    std::vector<char> layers;           // dump: not empty -> only the layers l with layers[l] != 0
    int row0 = 0;                       // position of row 0 of the step in the prompt (set by the tool before every step)
    // Reverse injection: at the entry of a layer l with inject[l] != 0 the residual rows are replaced by the rows
    // row0 .. row0 + T of <inject_dir>/L<l-1>.xf.f32 (float32 [positions][n_embd], e.g. the exact pass).
    std::string inject_dir;
    std::vector<char> inject;
    // Linear probe: in the layers with lin_layers[l] != 0 and at the positions lin_rows (ascending), for each of the 8
    // products: the input rows (L<l>.in_<h1|att|h2|ff>.f32), the engine's output rows (L<l>.<name>.tc.f32) and the
    // scalar family's output on the same input rows (L<l>.<name>.sc.f32). Needs HOUSHO_MUSE_GEMM=tc and
    // HOUSHO_MUSE_TC_LAYOUT=both.
    std::vector<int> lin_rows;
    std::vector<char> lin_layers;
    float * lin_in = nullptr, * lin_out = nullptr;     // device scratch, allocated on first use
};

MuseLayerW muse_layer_upload(const Gguf & g, const MuseConfig & c, int layer);
MuseHeadW muse_head_upload(const Gguf & g, const MuseConfig & c);
MuseWs muse_workspace(const MuseConfig & c, int max_tokens);

// x[t] = rms(emb[t], eps) (no gain). emb, x: device [T][n_embd].
void muse_embed_norm(const MuseConfig & c, const float * d_emb, int T, float * d_x);
// One block on T tokens: d_x [T][n_embd] is updated in place; the K/V rows of the tokens' positions are written to the
// pool (the pages must be writable: KvManager::append) and read back from it. d_slots, d_pos: device [T].
// next: the layer that will be run on the result directly after this one, or null. With HOUSHO_MUSE_NORM=fused its
// first norm is computed here together with this layer's last one (one launch; the same operations in the same
// order, bit-identical results), and the next call must then be for that layer on the same rows.
// The pool's rows are float16 (kv.kv_width == kv_dim). Diagnosis only: a pool made with kv_width == 2 * kv_dim holds
// float32 rows in the same layout (twice the bytes per row); K and V are then stored and read without a cast
// (always with the reference attention kernel, whatever HOUSHO_MUSE_ATTN says). diag: see MuseDiag (disables the fused norm).
// plane: the plane of the pool's pages that holds this layer's rows (< 0: the layer index, a pool with one plane per
// layer). With two pools (cuda/muse_model.h) the caller passes the pool of the layer's kind and the layer's plane in it;
// the arithmetic does not depend on where the rows are stored.
void muse_layer_forward(const MuseLayerW & w, const MuseConfig & c, MuseWs & s, const KvPoolDev & kv, const int * d_slots, const int * d_pos, float * d_x, int T,
                        const MuseLayerW * next = nullptr, MuseDiag * diag = nullptr, int plane = -1, int plane_lo = -1, int kv_fmt = 0, const KvPoolDev * kv_lo = nullptr);
// kv_lo (with kv_fmt 2 / 3 in a global layer and HOUSHO_MUSE_KV_LO8_RECENT = the sliding window): plane_lo is a plane of
// THIS pool (the ring of the sliding layers), so the residuals exist for the most recent window only.
//      // kv_fmt: 0 float16 rows (+ plane_lo: second float16 plane), 1 int16 rows, 2 / 3 int8 residuals in the K / V half of plane_lo
// kv_i16 (HOUSHO_MUSE_KV_I16, default off): the layer's K / V rows are stored as int16 with a float16 scale per
// (position, K/V head) in the pool's index plane (kv.idx_width = 2 * n_head_kv), read by muse_attn_tc.
// plane_lo >= 0 (HOUSHO_MUSE_KV_LO, default off; cuda/muse_model.h): the layer's K / V rows are stored as two float16
// terms, hi in `plane` and lo = float16(x - hi) in `plane_lo` of the same pool, and the layer's attention is the
// Tensor-Core kernel with both terms in its products (muse_attn_tc; same bits as its float32-row form).
// Debug: how many page-table entries the T tokens would read are not a page of the pool (-1: a page the sequence does
// not hold, e.g. trimmed). window > 0: token at position p reads the pages of positions max(0, p - window + 1) .. p;
// 0: 0 .. p. Synchronizes the compute stream. 0 is the only acceptable result.
long muse_kv_table_check(const KvPoolDev & kv, int n_pages, const int * d_slots, const int * d_pos, int T, int window, long * read_pages_max = nullptr, long * held_pages_max = nullptr);
// logits[t] = cap * tanh((output (rms(x[t]) * output_norm)) * logit_scale / cap). d_x: [T][n_embd] (not changed),
// d_y: [T][n_embd] scratch, d_logits: [T][n_vocab].
void muse_head_forward(const MuseHeadW & w, const MuseConfig & c, MuseWs & s, const float * d_x, int T, float * d_y, float * d_logits);

} // namespace housho::native::cuda
