// Muse Glimmer on the GPU: the attention kernels (scores, softmax, weighted sum of V, gate) of one layer.
//
// Two implementations of the same arithmetic:
//   ref    k_attn in muse_layer.cu: one block per (row, query head), every query head reads its K/V rows itself
//   fast   muse_attn.cu: one block per (row, set of query heads of one K/V head); a page of K and of V is brought
//          into shared memory once per pass and used by all heads of the block
// Both compute, for a row at position p of its sequence and a query head h (K/V head g = h / per_kv), over the
// positions s = lo .. p (lo = 0, or p - window + 1 for a window layer):
//   score(s) = fl32(fl32(sum_j q[h][j] * K[s][g][j], j ascending, fused multiply-add from 0) * scale)
//   m        = max_s score(s)
//   w(s)     = expf(score(s) - m)
//   acc[i]   = sum_s w(s) * V[s][g][i], s ascending, fused multiply-add from 0;  total = sum_s w(s), s ascending
//   out[h][i] = fl32(fl64(acc[i] / total) * sigmoid64(gate[h][i]))
// Every operation and its order is that of the ref kernel, so the fast kernel's results are bit-identical to the ref
// kernel's (checked by tests/muse_attn_bench.cu on synthetic data and by tests/muse_cuda_check.cpp on the model),
// and a row's result depends on that row's inputs only: not on the other rows of the step, not on the shape
// (heads per block, heads per thread) the launch picks for the step size.
// Workspace: shared memory of the blocks (one page of K and V) and, for the split form, a score workspace of a fixed
// size; a step whose scores do not fit it runs the streaming form. Nothing grows with the context or the rows.
#pragma once

#include <cstddef>

namespace housho::native::cuda {

struct MuseAttnArgs {
    const void * K = nullptr, * V = nullptr;    // page pool, float16 [page][attn layer][row][kv_width]
    const int * table = nullptr;                // [slot][max_pages]
    const int * slots = nullptr, * pos = nullptr;   // device [T]: slot and position of every row
    int max_pages = 0, n_attn = 0, page_len = 0, kv_width = 0, layer = 0;
    int n_head = 0, hd = 0, per_kv = 0;         // query heads, values per head, query heads per K/V head
    int window = 0;                             // > 0: attend iff 0 <= pos - s < window; 0: every s <= pos
    float scale = 0;                            // 1 / sqrt(hd)
    // >= 0 (HOUSHO_MUSE_KV_LO, default off; muse_attn_tc only): the plane of the same pool that holds the low
    // float16 term of this layer's K / V rows (value = hi + lo, lo = float16(x - hi)): both terms enter the products.
    int layer_lo = -1;
    // != null (HOUSHO_MUSE_KV_I16, default off; muse_attn_tc only): K / V hold int16 values and idx the float16 scales
    // [page][attn layer][row][idx_width], K heads first, then V heads; a value is n * scale in float32, split into two
    // float16 terms for the products (as the float32-row form).
    const void * idx = nullptr;
    int idx_width = 0;
    // >= 0 (HOUSHO_MUSE_KV_LO8, default off; muse_attn_tc only; needs layer_lo and idx): the low term is an int8
    // residual n with the scales in idx (as above): lo = float16(n * scale). The plane layer_lo holds the residuals
    // of two layers: lo8 = 0 in its K array, lo8 = 1 in its V array; per row K heads first, then V heads.
    int lo8 = -1;
    // > 0 (HOUSHO_MUSE_KV_LO8_RECENT, STUDY ONLY; with lo8): the residual of position s enters the row of position p
    // only if p - s < lo8_recent (older positions: the float16 row alone). The residuals are still all stored.
    int lo8_recent = 0;
    // != null (with lo8 and lo8_recent > 0): the plane layer_lo is in ANOTHER pool (the ring of the sliding layers,
    // which holds the most recent window): its arrays, page table [slot][lo_max_pages] and planes per page. A page of
    // it is read only if it holds a position s with p - s < lo8_recent.
    const void * lo_K = nullptr, * lo_V = nullptr;
    const int * lo_table = nullptr;
    int lo_max_pages = 0, lo_n_attn = 0;
};

// HOUSHO_MUSE_ATTN, read once per process: fast (default; the ref arithmetic, bit-identical to ref), ref or flash
// (EXPERIMENTAL: another summation order, see muse_attn.cu; bit-identical within itself across batch and chunking). Throws std::runtime_error for another value.
// tc (EXPERIMENTAL, never the default): Tensor Cores, online softmax by page, see src/native/cuda/muse_attn_spa.h and
// docs/muse-shared-prefix-attention.md; other bits than ref / fast / flash, a row's bits depend on the row only.
constexpr int kMuseAttnRef = 0, kMuseAttnFast = 1, kMuseAttnFlash = 2, kMuseAttnTc = 3;
int muse_attn_mode();
const char * muse_attn_name(int mode);

// q, gate, out: device [T][n_head][hd] float32. Launched on the compute stream (hs()); no synchronisation.
void muse_attn_ref(const MuseAttnArgs & a, const float * q, const float * gate, float * out, int T);
// How the fast kernel is launched; every field is a performance choice only (results are the same bits).
//   split   1: scores of the step kept in the score workspace: one kernel computes them (and the maxima) with the
//              chunks of a row's context in parallel, a second one the weights and sums; 0: the streaming kernel
//              (both passes in one block, scores computed twice, no workspace); -1: split when the scores fit
//              (HOUSHO_MUSE_ATTN_SPLIT=0|1 overrides; the workspace is HOUSHO_MUSE_ATTN_WS_MB MiB, default 272)
//   b1, t1  query heads per block / per thread of the streaming kernel or of the score kernel (0: chosen)
//   b2, t2  the same for the sum kernel (0: chosen)
//   cp      pages per block of the score kernel (0: chosen)
//   max_pos the largest position of the step's rows (-1: as given to muse_attn_step; unknown: streaming)
//   only    benchmarks: 1 = only the score kernel, 2 = only the sum kernel (the scores of the last launch)
struct MuseAttnPlan {
    int split = -1, b1 = 0, t1 = 0, b2 = 0, t2 = 0, cp = 0, max_pos = -1, only = 0;
    int family = -1;    // 0: the ref arithmetic; 1: flash (split = its parallel form, b1/t1 its shape); 2: tc (split = its
                        // parallel form, b1 = warps per block, cp = 1 + cp.async); -1: by HOUSHO_MUSE_ATTN
};
// Needs hd == 128 and page_len == 64 (throws std::logic_error otherwise).
void muse_attn_fast(const MuseAttnArgs & a, const float * q, const float * gate, float * out, int T, const MuseAttnPlan & plan = MuseAttnPlan());
// The largest position of the rows of the step being computed (MuseGpu::decode calls this before the layers).
void muse_attn_step(int max_pos);
int muse_attn_step_max_pos();       // as given to muse_attn_step (-1: unknown)
// HOUSHO_MUSE_ATTN_WS_MB=auto: the score workspace is sized for `rows` rows attending over `positions` positions
// (the model calls this once with its decode width and context limit). Without "auto" this has no effect.
void muse_attn_ws_auto(int rows, int n_head, long positions);
// Bytes of the score workspace (0 until a step used it).
size_t muse_attn_ws_bytes();
// The shapes muse_attn_fast accepts: pairs (heads per block, heads per thread), terminated by {0, 0}.
const int (* muse_attn_shapes())[2];

} // namespace housho::native::cuda
