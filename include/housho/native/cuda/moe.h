// GPU expert block (router, top-k, cross-agent grouping, expert products, weighted sum) of
// one layer of Qwen3.8 Flash Next. Model-specific, no general graph. Everything from the
// router input to the block output stays on the GPU; no value is read back by the host.
//
// Precision plan of this version (measured in docs/precision-sensitivity.md):
//   router            float32 weights and input, float64 accumulation, fixed summation order
//                     (32 segment sums added in order)
//   expert selection  on the float32 logits, ties to the lower expert index
//   expert products   weights exact (integer table value in float16, float32 scale),
//                     activations rounded to float16, float32 accumulation on Tensor Cores
// Every per-token result is computed by a code path that does not depend on which other
// tokens are in the batch, so results are bitwise independent of batch composition
// (checked by tests/native_cuda_moe_check).
#pragma once

#include "housho/native/gguf.h"

#include <cstddef>
#include <cstdint>

namespace housho::native::cuda {

// Expert weights on the GPU: lossless re-arrangements of the 4-bit encodings of the file.
// A tile is 16 rows x 32 columns of 4-bit codes, row-major, low nibble first (256 bytes),
// so that one warp step of the Tensor Core kernel is one contiguous read.
//   kind 0 (IQ4_NL)          tile = codes + 16 float16 scales                  288 bytes, 4.5 bits/weight
//   kind 1 (IQ3_S, IQ4_XS)   8 tiles of (codes + 16 int8 multipliers), then the
//                            16 float16 scales of the 256-column block        2208 bytes, 4.3125 bits/weight
//   kind 3 (IQ3_S, default) the fields of the file, not expanded: per tile 32 words of grid
//                            indexes (low 8 bits), 32 x 16 sign bits, 8 x 16 high index bits,
//                            16 scale nibbles (216 bytes); 8 tiles, then the 16 float16
//                            scales of the 256-column block     1760 bytes, 3.4375 bits/weight
//                            (the size of the file). The kernel looks the grid up and applies
//                            the signs in registers. HOUSHO_IQ3S_EXPAND=1 selects kind 1.
//   kind 2 (Q8_0)            tile = 512 int8 codes + 16 float16 scales          544 bytes, 8.5 bits/weight
// The float32 scale used by the kernel is float16 * multiplier, the same product the
// decoder of the file format forms.
struct ExpertGroup {
    int expert, first_pair, count; // count <= 8 (or 16, see set_moe_group) pairs of one expert
};

struct ExpertMat {
    uint8_t * tiles = nullptr; // [expert][rows/16][cols/32 or cols/256]
    uint32_t * lut = nullptr;  // 256: code byte -> two float16 table values (kinds 0, 1)
    uint64_t * grid = nullptr; // 512: IQ3_S grid index -> four float16 magnitudes (kind 3)
    int rows = 0, cols = 0, kind = 0;
    size_t bytes = 0;
};

struct MoeWeights {
    int d = 0, nf = 0, ne = 0, k = 0;
    float * router_t = nullptr; // [d][ne], transposed so that expert threads read coalesced
    ExpertMat up, gate, down;
    size_t bytes = 0;
};

// Measurement of how the (token, expert) pairs of a step fall on experts (off by default; costs a readback).
// bytes_*: expert weight bytes read by the products of a step: grouped (as executed: once per group of up to 8
// tokens of an expert), once (each expert used read a single time: the floor), per_pair (no grouping at all).
struct MoeStats {
    long calls = 0, tokens = 0, pairs = 0, groups = 0, distinct = 0;
    double max_share = 0, bytes_grouped = 0, bytes_once = 0, bytes_per_pair = 0;
};
void moe_stats_enable(bool on);
void set_moe_group(int n);   // 8 (default) or 16 tokens of one expert per block
MoeStats moe_stats_take();

struct MoeWorkspace {
    int max_tokens = 0, max_groups = 0;
    void * xh = nullptr;         // float16 [T][d]
    float * logits = nullptr;    // [T][ne]
    double * router_part = nullptr; // [segments][T][ne] partial sums of the router
    int * sel_e = nullptr;       // [T][k] experts in order of weight
    float * sel_w = nullptr;     // [T][k] normalized weights
    float * margin = nullptr;    // [T] logit gap between the last chosen expert and the first left out
    int * pair_token = nullptr;  // [P] token of each pair, pairs sorted by (expert, token)
    int * pair_of = nullptr;     // [T][k] pair index of each selection
    int * ident = nullptr;       // [P] 0..P-1
    ExpertGroup * groups = nullptr;
    int * n_groups = nullptr;
    float * up = nullptr;        // [P][nf]
    float * gate = nullptr;      // [P][nf]
    void * hh = nullptr;         // float16 [P][nf]
    float * dn = nullptr;        // [P][d]
    size_t bytes = 0;
};

MoeWeights moe_upload(const Gguf & g, int layer);
MoeWorkspace moe_workspace(const MoeWeights & w, int max_tokens);
// d_x, d_y: device float32 [T][d]. y is the weighted sum of the chosen experts (the shared
// expert is not part of this block yet). Asynchronous: launches only.
void moe_forward(const MoeWeights & w, MoeWorkspace & ws, const float * d_x, int T, float * d_y);

} // namespace housho::native::cuda
