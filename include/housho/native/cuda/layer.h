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
// State of one recurrent layer for a number of state buffers. Buffer b starts at
// (char *) conv + b * stride, resp. (char *) s + b * stride: the model driver lays all
// layers of one buffer out contiguously (stride = bytes of a whole buffer), so that a
// fork, an eviction to host memory or a reload is one copy.
struct RecState {
    int n_slots = 0;
    float * conv = nullptr; // [K-1][conv_dim] per buffer, oldest first, float32
    void * s = nullptr;     // [Hv][i][j] per buffer: element (i, j) of the reference's s[i + j*Sd]
    size_t stride_conv = 0, stride_s = 0;
    bool half = false;      // s stored as float16 (updated in float32, rounded when stored)
    // Experiments only: per buffer, a rounding applied to the stored state while the buffer
    // stays float32 (0 none, 1 float16, 2 bfloat16, 3 int8 with one scale per 128 values,
    // 4 int8 with one scale per 16 values, 5 float32 with the last mantissa bit cleared: a
    // control for how much any perturbation is amplified). Null in normal operation.
    const int * sim = nullptr;
    size_t bytes = 0;
};

// The tokens of one step, grouped into runs: consecutive tokens of one sequence (a prompt
// being evaluated), or a single token (decoding). Recurrent kernels walk a run in order
// with the same per-token arithmetic as for single tokens, so evaluating a prompt in
// runs of any length gives bitwise the result of feeding it token by token.
struct Runs {
    int n = 0;
    const int * start = nullptr; // [n] first token of the run in the step
    const int * len = nullptr;   // [n]
    const int * buf = nullptr;   // [n] state buffer of the run's sequence
};

struct LayerWs {
    int max_tokens = 0;
    int *run_start = nullptr, *run_len = nullptr; // scratch for calls without runs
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
    float * part = nullptr; // [T][chunks][n_head][head_dim] partial value sums (null: serial kernel)
    int n_chunk = 0;
    int max_tokens = 0, max_vis = 0, nb_max = 0;
    float *iqraw = nullptr, *iq = nullptr; // indexer query heads [T][idx_heads][idx_dim]
    float * score = nullptr;              // [T][nb_max] indexer score of each complete block
    float * pooled = nullptr;             // [max_runs][nb_max][idx_dim] pooled indexer keys of the runs of a step
    int * run_of = nullptr;               // [T] run of each token
    int max_runs = 0;
    float *qfull = nullptr, *kcur = nullptr, *vcur = nullptr, *ik = nullptr, *q = nullptr, *qgate = nullptr;
    float * sc = nullptr;  // [T][n_head][max_vis] scores, then attention weights
    int * vis = nullptr;   // [T][max_vis] attended positions, ascending
    int * nvis = nullptr;  // [T]
    void * atth = nullptr; // float16 [T][n_head*head_dim]
    size_t bytes = 0;
};

AttnLayerW attn_upload(const Gguf & g, const QwenConfig & c, int layer);
AttnWs attn_workspace(const AttnLayerW & w, int max_tokens, int max_positions);
// What attn_forward's launches take from the longest position of a step (see layer.cu).
struct AttnShape {
    int dense = 0, nb_now = 0, vis_now = 0, vis512 = 0, n_chunk = 0;
};
AttnShape attn_shape(const AttnLayerW & w, const AttnWs & a, int max_pos);
// d_pos: device int [T], the position of each token in its sequence. The caller has
// appended that position to the slot (KvManager::append) before the call. max_pos: the
// largest of the positions (block selection runs only when some token needs it).
// runs: the step's runs when known (the indexer then pools keys once per run); null is always valid.
void attn_forward(const AttnLayerW & w, LayerWs & ws, AttnWs & aw, const KvPoolDev & kv, const int * d_slots, const int * d_pos, float * d_res, int T, int max_pos,
                  const Runs * runs = nullptr);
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
    float * hist = nullptr; // [hist][hc*d] per buffer, oldest first
    size_t stride = 0;
    size_t bytes = 0;
};
PleW ple_upload(const Gguf & g, const QwenConfig & c, int layer);
PleState ple_state(const QwenConfig & c, const PleW & w, int n_slots); // zeroed
// Host side: the embedding rows of one token. window: the sequence's previous tokens, most
// recent last (at least ngram-1 of them when the sequence is that long); pos: the token's position.
// The table rows of one token (ple_heads() of them).
void ple_rows(const QwenConfig & c, const int32_t * window, int have, int32_t token, int pos, uint64_t * rows);
void ple_gather(const Gguf & g, const QwenConfig & c, const int32_t * window, int have, int32_t token, int pos, float * emb);
// d_emb: device float32 [T][d] from ple_gather. Updates the residual in place.
void ple_forward(const PleW & w, const QwenConfig & c, LayerWs & ws, PleState & st, const int * d_slots, const float * d_emb, float * d_res, int T);
void ple_forward(const PleW & w, const QwenConfig & c, LayerWs & ws, PleState & st, const Runs & runs, const float * d_emb, float * d_res, int T);

RecLayerW rec_upload(const Gguf & g, const QwenConfig & c, int layer);
RecState rec_state(const RecLayerW & w, int n_slots); // zeroed
// d_res: device float32 [T][hc*d], updated in place. d_slots: device int [T], the state
// slot of each token; slots of one call must be distinct. Launches only.
// Tokens per chunk of the chunked delta rule for runs (2..32); 0 = token by token (the default).
void set_gdn_chunk(int c);

// Micro-benchmark entry (tests/native_cuda_kernel_bench.cu): the recurrent state update of one layer alone, for
// n single-token runs. Variant 0 is the kernel the engine uses for decoding (k_gdn_update_run); the others are
// candidates under measurement and are not called by the engine. All variants keep the stored precision.
struct GdnBenchArgs {
    const float * co, * alpha, * beta, * dt, * a;
    void * state;            // n buffers of `stride` bytes
    size_t stride;
    int half;                // float16 storage
    const int * run_start, * run_len, * run_buf;   // run_len must be 1 for every run
    int n, Sd, Hk, Hv;
    float * o;
};
const char * gdn_update_bench_name(int variant);   // null past the last variant
void gdn_update_bench(int variant, const GdnBenchArgs & a);
// Micro-benchmark entry (tests/attn_score_bench.cu): the attention score kernel of one layer alone, launched with the
// grid, block and shared memory attn_forward uses. tile: 0 = first kernel, 4 = register-tiled (engine default), 8.
// vis_now: attended positions of the longest row of the step (AttnShape::vis_now). Not called by the engine.
struct AttnScoreBenchArgs {
    const float * q;         // [T][n_head][hd]
    KvPoolDev kv;            // k, table, n_attn, page_len, kv_width (= n_head_kv * hd), max_pages_per_seq
    int attn_index;
    const int * slots, * vis, * nvis;   // [T], [T][max_vis], [T]
    int T, max_vis, vis_now, hd, n_head, n_head_kv;
    float * sc;              // [T][n_head][max_vis]
};
void attn_score_bench(int tile, const AttnScoreBenchArgs & a);
// Attention score / weighted-sum kernels: 0 = first version, 4 or 8 = register-tiled (same results), default 4.
void set_attn_kernel(int tile);
// Measurement of what the attention layers of a step read (off by default; when on, every attention layer waits for the
// stream and reads the lists of attended positions back, so step times are then not to be used, and steps are not run
// as cached graphs). Sums over the attn_forward calls since the last take. Nothing the kernels compute depends on it.
struct AttnStats {
    long calls = 0, rows = 0;
    long attended = 0;        // sum over rows of the attended positions (K rows read by the scores, V rows by the weighted sum)
    long distinct = 0;        // per call: different (sequence, position) rows among them, summed over calls
    long distinct_pages = 0;  // per call: different (sequence, page of 64 positions), summed over calls
    long pairs = 0;           // consecutive rows of one sequence in a call
    long pair_common = 0;     // positions the later row of a pair shares with the earlier one
    long pair_attended = 0;   // attended positions of the later rows of the pairs
    long idx_rows = 0;        // rows that went through the indexer (context beyond the budget)
    long idx_blocks = 0;      // (row, position block) scores formed
    long idx_pooled = 0;      // position blocks whose indexer keys were read and pooled (per run, or per row on the per-token path)
    long calls_pooled_per_run = 0, calls_per_token = 0, calls_dense = 0;   // which indexer path a call took
};
void attn_stats_enable(bool on);
AttnStats attn_stats_take();
void rec_forward(const RecLayerW & w, LayerWs & ws, RecState & st, const int * d_slots, float * d_res, int T);
void rec_forward(const RecLayerW & w, LayerWs & ws, RecState & st, const Runs & runs, float * d_res, int T);

} // namespace housho::native::cuda
