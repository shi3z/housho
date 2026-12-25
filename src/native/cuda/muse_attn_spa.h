// Muse Glimmer on the GPU: shared-prefix attention (EXPERIMENTAL, microbenchmark only; nothing in the engine calls
// this). Rows that reference the same physical K/V pages are served by one block that brings a page of K and of V
// into shared memory ONCE for all of them. See docs/muse-shared-prefix-attention.md.
//
// Unit of work: an item = up to 16 rows x a range of pages (global layers only: window 0). The host builds the
// items from the page tables (muse_spa_plan): for every 512-position segment (8 pages, boundaries at ABSOLUTE
// multiples of 512) the rows whose 8 page ids are equal and who attend the whole segment form groups; everything
// else is an item of one row. The arithmetic of a row never involves another row and its order is fixed by the
// row's own positions, so a row's result does not depend on the grouping (checked by tests/muse_attn_spa_bench.cu).
//
// Families:
//   kSpaSg  the arithmetic of ref / fast (exact maximum first, sums in position order): BIT-IDENTICAL to the default
//           kernel. Scores per segment item into a workspace; sums over a group's common prefix, the chains handed
//           to the rows' own blocks through a carry record (the same operations in the same order).
//   kSpaFg  the arithmetic of the existing flash family (online softmax by page, segments merged): bit-identical to
//           HOUSHO_MUSE_ATTN=flash, other bits than the default.
//   kSpaTc  Tensor Cores (mma m16n8k16, float16 operands, float32 accumulation): one warp carries the 16 query
//           heads of one K/V head of one row; scores = Q x K^T and sums = W x V by pages, online softmax by page,
//           segments merged as in flash. lo = 1: q and the weights are split into two float16 terms (hi + lo), two
//           products each. Other bits than every other family; within the family a row's bits depend on the row only.
//           serial = 1: a block walks the segments of its item and folds them into the carry record in order (no
//           partial workspace; the same fold, same bits).
#pragma once

#include "housho/native/cuda/muse_attn.h"

#include <cstddef>
#include <vector>

namespace housho::native::cuda {

constexpr int kSpaSg = 0, kSpaFg = 1, kSpaTc = 2;
constexpr int kSpaMaxRows = 16;

struct SpaItem {
    int n = 0;          // rows
    int pa = 0, pb = -1; // pages, inclusive (pa > pb: none)
    int plim = 0;       // last position to load (a group: the end of pb; one row: the row's position)
    int flags = 0;      // 1: start from the carry record; 2: end by writing the carry record (else: the output)
    int pad[3] = {0, 0, 0};
    int rows[kSpaMaxRows] = {0};
};

struct SpaPlan {
    int gcap = 0;
    std::vector<SpaItem> seg_group, seg_single;     // one segment each
    std::vector<SpaItem> run_group, run_single;     // a group's common prefix (carry out); then every row's rest
    double host_s = 0;                              // time of muse_spa_plan
    long pos_unique = 0;                            // distinct (page, position) pairs the step attends
    long pos_rows = 0;                              // attended positions summed over the rows
    long pos_loaded_seg = 0, pos_loaded_run = 0;    // positions brought in by the segment items / the run items (per K/V head and block)
};
// table: host copy [slot][max_pages]; slots, pos: host [T]. gcap: rows per group item (the kernels are built for
// 2, 4, 8: a scalar block of 8 rows has 1,024 threads, and a tensor-core block of 16 warps would need more registers
// than an SM has).
void muse_spa_plan(const int * table, int max_pages, const int * slots, const int * pos, int T, int gcap, SpaPlan & plan);

struct SpaDev {
    SpaItem * seg_group = nullptr, * seg_single = nullptr, * run_group = nullptr, * run_single = nullptr;
    int n_seg_group = 0, n_seg_single = 0, n_run_group = 0, n_run_single = 0, gcap = 0;
    size_t item_cap = 0;
    float * S = nullptr, * mx = nullptr, * P = nullptr, * C = nullptr;   // scores, segment maxima, partials, carry
    void * qh = nullptr, * ql = nullptr;                                 // q as float16 hi / lo
    size_t S_floats = 0, P_floats = 0;
    int rows_cap = 0, sp_cap = 0, n_seg = 0;
};
// Workspaces for T rows up to position max_pos (allocated once at their caps; returns false if a cap is exceeded:
// then family sg (S) or the parallel forms of fg / tc (P) cannot run that step).
void muse_spa_ws_alloc(SpaDev & d, int rows_cap, size_t S_bytes, size_t P_bytes);
void muse_spa_upload(SpaDev & d, const SpaPlan & plan);     // items to the device (synchronous copies)
// Tests: every workspace a step of T rows up to max_pos can read is filled with NaN (0xff), so that a result cannot
// come from an earlier launch.
void muse_spa_poison(const SpaDev & d, int T, int max_pos);
bool muse_spa_fits(const SpaDev & d, int family, int serial, int T, int max_pos, int n_head);

struct SpaRun {
    int family = kSpaSg;
    int hpb_g = 16, hpb_s = 16;     // scalar families: query heads per block of group items / of single-row items (4, 8, 16)
    int nw_s = 1;                   // tc: warps of a single-row block (1: K read straight from the pool; 2, 4: more warps load)
    int lo = 0, serial = 0;         // tc
    int async = 0;                  // tc: the next page is loaded with cp.async while the current one is computed
};
// q, gate, out as muse_attn_fast. Returns the number of kernel launches. Launched on hs(), no synchronisation.
int muse_attn_spa(const MuseAttnArgs & a, const float * q, const float * gate, float * out, int T, int max_pos, const SpaDev & d, const SpaRun & r);

// The engine's tensor-core attention (HOUSHO_MUSE_ATTN=tc, EXPERIMENTAL, never the default): the tc family with two
// float16 terms, one row per block, no grouping; global and window layers, decode and prompt rows alike. A row's result
// is a function of the row's own inputs (its q, gate, position, window and the K/V it attends): not of the other rows
// of the step, of the chunking, or of the form. Other bits than ref / fast / flash.
//   form   1: one block per (row, K/V head, segment) + a merge (partials in a workspace of HOUSHO_MUSE_ATTN_TC_WS_MB
//             MiB, default 272); 0: one block per (row, K/V head) folds its segments in order (no workspace);
//             -1: parallel when the partials fit (HOUSHO_MUSE_ATTN_TC_FORM overrides)
//   nw     warps per block (1: K read straight from the pool; 2, 4: more warps load the page); 0: chosen
//   async  1: the next page is loaded with cp.async while the current one is computed; -1: chosen
void muse_attn_tc(const MuseAttnArgs & a, const float * q, const float * gate, float * out, int T, int max_pos, int form = -1, int nw = 0, int async = -1);
size_t muse_attn_tc_ws_bytes();
// DIAGNOSIS ONLY (also HOUSHO_MUSE_ATTN_TC_DIAG): other arithmetic of muse_attn_tc, slow; never a product setting.
// Bits: 1 = the pool holds float32 K / V rows (a.kv_width counts float32 values; both float16 terms of every value
// enter the products), 2 = q and weights as three float16 terms, 4 = weights scaled by 2^14 before the split,
// 8 = scores as float32 fma chains. Combinations built: 0, 1, 2, 4, 6, 7, 8, 14, 15.
void muse_attn_tc_diag(int mask);

} // namespace housho::native::cuda
