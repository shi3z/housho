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
// Workspace: shared memory of the blocks only (one page of K and V); nothing grows with the context or the rows.
#pragma once

namespace housho::native::cuda {

struct MuseAttnArgs {
    const void * K = nullptr, * V = nullptr;    // page pool, float16 [page][attn layer][row][kv_width]
    const int * table = nullptr;                // [slot][max_pages]
    const int * slots = nullptr, * pos = nullptr;   // device [T]: slot and position of every row
    int max_pages = 0, n_attn = 0, page_len = 0, kv_width = 0, layer = 0;
    int n_head = 0, hd = 0, per_kv = 0;         // query heads, values per head, query heads per K/V head
    int window = 0;                             // > 0: attend iff 0 <= pos - s < window; 0: every s <= pos
    float scale = 0;                            // 1 / sqrt(hd)
};

// HOUSHO_MUSE_ATTN, read once per process: ref (default) or fast. Throws std::runtime_error for another value.
constexpr int kMuseAttnRef = 0, kMuseAttnFast = 1;
int muse_attn_mode();
const char * muse_attn_name(int mode);

// q, gate, out: device [T][n_head][hd] float32. Launched on the compute stream (hs()); no synchronisation.
void muse_attn_ref(const MuseAttnArgs & a, const float * q, const float * gate, float * out, int T);
// heads_per_block, heads_per_thread: 0 = chosen from T (or HOUSHO_MUSE_ATTN_SHAPE=B,T); a performance choice only.
// Needs hd == 128 and page_len == 64 (throws std::logic_error otherwise).
void muse_attn_fast(const MuseAttnArgs & a, const float * q, const float * gate, float * out, int T, int heads_per_block = 0, int heads_per_thread = 0);
// The shapes muse_attn_fast accepts: pairs (heads per block, heads per thread), terminated by {0, 0}.
const int (* muse_attn_shapes())[2];

} // namespace housho::native::cuda
