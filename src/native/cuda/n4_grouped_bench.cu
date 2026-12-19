// Cross-agent grouped expert product, first measured version.
//
// One layer's expert matrix for all experts (N4 layout) stays on the GPU. A decode step of
// T tokens, each routed to k experts, gives T*k (token, expert) pairs. They are grouped by
// expert and ONE kernel launch computes all of them: the weights of an expert are read
// once for all tokens routed to it, and nothing is launched or synchronized per expert.
//
//   grouped_v1  float32, one thread per output row, weights decoded in registers,
//               up to 4 tokens of the same expert per block
// The pair assignment here is uniform random (k distinct experts per token). The real
// distribution over experts has to be measured on the model and is not assumed to be
// uniform anywhere else.
//
//   native_cuda_n4_grouped_bench model.gguf [tensor]
#include "housho/native/layout.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace housho::native;

#define CK(x)                                                                                     \
    do {                                                                                          \
        cudaError_t e_ = (x);                                                                     \
        if (e_ != cudaSuccess) {                                                                  \
            fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
            exit(1);                                                                              \
        }                                                                                         \
    } while (0)

constexpr int GMAX = 4;    // tokens of one expert handled by one block
constexpr int RB = 128;    // rows per block

struct Group {
    int expert, first_pair, count;
};

__global__ void n4_grouped_v1(const uint8_t * codes, const float * scales, const float * table, const float * x, const Group * groups, const int * pair_token,
                              float * y, int rows, int cols) {
    extern __shared__ float sm[];
    float * tab = sm;        // 16
    float * xs = sm + 16;    // count x cols
    const Group g = groups[blockIdx.x];
    for (int i = threadIdx.x; i < 16; i += blockDim.x) tab[i] = table[i];
    for (int j = 0; j < g.count; ++j) {
        const float * src = x + (size_t) pair_token[g.first_pair + j] * cols;
        for (int i = threadIdx.x; i < cols; i += blockDim.x) xs[j * cols + i] = src[i];
    }
    __syncthreads();
    const int r = blockIdx.y * RB + threadIdx.x;
    if (r >= rows) return;
    const size_t row = (size_t) g.expert * rows + r;
    const uint64_t * rc = (const uint64_t *) (codes + row * (cols / 2));
    const float * rs = scales + row * (cols / 32);
    float acc[GMAX] = {0, 0, 0, 0};
    for (int grp = 0; grp < cols / 32; ++grp) {
        const float s = rs[grp];
        const float * xg = xs + grp * 32;
        for (int half = 0; half < 2; ++half) {
            uint64_t c = rc[grp * 2 + half];
            for (int i = 0; i < 16; ++i, c >>= 4) {
                const float w = s * tab[c & 0xf];
                for (int j = 0; j < g.count; ++j) acc[j] += w * xg[j * cols + half * 16 + i];
            }
        }
    }
    for (int j = 0; j < g.count; ++j) y[(size_t) (g.first_pair + j) * rows + r] = acc[j];
}

// grouped_v2: Tensor Cores (mma.sync m16n8k16, float16 operands, float32 accumulation).
//   A (16 x 16)  = 16 weight rows x 16 columns, decoded straight from the N4 code plane
//                  into the fragment registers. The operand is table[code], a small
//                  integer, which float16 holds exactly; the float32 scale of each group
//                  of 32 columns is applied to the float32 partial sum afterwards.
//                  So the weights are not rounded at all; only activations become float16.
//   B (16 x 8)   = the same 16 columns of up to 8 tokens routed to this expert (shared memory)
//   C (16 x 8)   = float32 partial sums
// One warp owns 16 output rows and walks along the columns; no shared memory for weights.
constexpr int GMAX2 = 8;
constexpr int WARPS = 8;

__global__ void n4_grouped_v2(const uint8_t * codes, const float * scales, const float * table, const float * x, const Group * groups, const int * pair_token,
                              float * y, int rows, int cols) {
    extern __shared__ uint32_t smu[];
    uint32_t * lut = smu;                       // 256: code byte -> two float16 table values
    __half * xs = (__half *) (smu + 256);       // GMAX2 x cols
    const Group g = groups[blockIdx.x];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        const __half lo = __float2half(table[i & 0xf]), hi = __float2half(table[i >> 4]);
        lut[i] = (uint32_t) __half_as_ushort(lo) | ((uint32_t) __half_as_ushort(hi) << 16);
    }
    for (int j = 0; j < GMAX2; ++j) {
        const float * src = j < g.count ? x + (size_t) pair_token[g.first_pair + j] * cols : nullptr;
        for (int i = threadIdx.x; i < cols; i += blockDim.x) xs[j * cols + i] = src ? __float2half(src[i]) : __float2half(0.0f);
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int gid = lane >> 2, tid = lane & 3;
    const int row0 = (blockIdx.y * WARPS + warp) * 16;
    if (row0 >= rows) return;
    const int ra = row0 + gid, rb = row0 + gid + 8;
    const size_t rowa = (size_t) g.expert * rows + ra, rowb = (size_t) g.expert * rows + rb;
    const uint8_t * ca = codes + rowa * (cols / 2);
    const uint8_t * cb = codes + rowb * (cols / 2);
    const float * sa = scales + rowa * (cols / 32);
    const float * sb = scales + rowb * (cols / 32);
    const uint32_t * xb = (const uint32_t *) (xs + (size_t) gid * cols); // token gid, two float16 per word
    float t0 = 0, t1 = 0, t2 = 0, t3 = 0;
    for (int grp = 0; grp < cols / 32; ++grp) {
        float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        for (int kt = 0; kt < 2; ++kt) {
            const int byte0 = grp * 16 + kt * 8;
            const uint32_t a0 = lut[ca[byte0 + tid]], a1 = lut[cb[byte0 + tid]];
            const uint32_t a2 = lut[ca[byte0 + tid + 4]], a3 = lut[cb[byte0 + tid + 4]];
            const int k0 = grp * 32 + kt * 16;
            const uint32_t b0 = xb[(k0 >> 1) + tid], b1 = xb[(k0 >> 1) + tid + 4];
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        const float s0 = sa[grp], s1 = sb[grp];
        t0 += s0 * c0;
        t1 += s0 * c1;
        t2 += s1 * c2;
        t3 += s1 * c3;
    }
    // C fragment: (c0, c1) are row ra, tokens 2*tid and 2*tid+1; (c2, c3) the same for row rb
    const int n0 = 2 * tid, n1 = 2 * tid + 1;
    if (n0 < g.count) {
        y[(size_t) (g.first_pair + n0) * rows + ra] = t0;
        y[(size_t) (g.first_pair + n0) * rows + rb] = t2;
    }
    if (n1 < g.count) {
        y[(size_t) (g.first_pair + n1) * rows + ra] = t1;
        y[(size_t) (g.first_pair + n1) * rows + rb] = t3;
    }
}

// v3: same arithmetic as v2 on a tiled weight layout (lossless permutation of N4).
// A tile holds 16 rows x 32 columns: 256 code bytes row-major, then the 16 float32 scales,
// 320 contiguous bytes. Lane l of a warp reads word l and word 32+l, so one warp step is
// one contiguous 320-byte read instead of 16 separate row streams. The k slots of the two
// mma instructions are permuted so that each lane's four code bytes are one 32-bit word.
// One block handles `tpb` row tiles of one group, so x is staged once per block.
struct Tile {
    uint32_t w[64];
    float s[16];
};

__global__ void n4_grouped_v3(const Tile * tiles, const float * table, const float * x, const Group * groups, const int * pair_token, float * y, int rows,
                              int cols, int tpb) {
    extern __shared__ uint32_t smu[];
    uint32_t * lut = smu;
    __half * xs = (__half *) (smu + 256);
    const Group g = groups[blockIdx.x];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        const __half lo = __float2half(table[i & 0xf]), hi = __float2half(table[i >> 4]);
        lut[i] = (uint32_t) __half_as_ushort(lo) | ((uint32_t) __half_as_ushort(hi) << 16);
    }
    // columns of tokens beyond g.count are left unset: an output column depends only on its own token
    for (int j = 0; j < g.count; ++j) {
        const float * src = x + (size_t) pair_token[g.first_pair + j] * cols;
        for (int i = threadIdx.x; i < cols; i += blockDim.x) xs[j * cols + i] = __float2half(src[i]);
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int gid = lane >> 2, tid = lane & 3;
    const int ngrp = cols / 32, ntile = rows / 16;
    const int tile_end = min((int) (blockIdx.y + 1) * tpb, ntile);
    const uint32_t * xb = (const uint32_t *) (xs + (size_t) gid * cols) + 4 * tid;
    const int n0 = 2 * tid, n1 = 2 * tid + 1;
    for (int tile = blockIdx.y * tpb + warp; tile < tile_end; tile += blockDim.x / 32) {
        const Tile * tp = tiles + ((size_t) g.expert * ntile + tile) * ngrp;
        float t0 = 0, t1 = 0, t2 = 0, t3 = 0;
        for (int grp = 0; grp < ngrp; ++grp) {
            const uint32_t wa = tp[grp].w[lane], wb = tp[grp].w[32 + lane];
            const float s0 = tp[grp].s[gid], s1 = tp[grp].s[8 + gid];
            const uint32_t * xw = xb + grp * 16;
            float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            uint32_t a0 = lut[wa & 255], a1 = lut[wb & 255], a2 = lut[(wa >> 8) & 255], a3 = lut[(wb >> 8) & 255];
            uint32_t b0 = xw[0], b1 = xw[1];
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            a0 = lut[(wa >> 16) & 255], a1 = lut[(wb >> 16) & 255], a2 = lut[wa >> 24], a3 = lut[wb >> 24];
            b0 = xw[2], b1 = xw[3];
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            t0 += s0 * c0;
            t1 += s0 * c1;
            t2 += s1 * c2;
            t3 += s1 * c3;
        }
        const int ra = tile * 16 + gid, rb = ra + 8;
        if (n0 < g.count) {
            y[(size_t) (g.first_pair + n0) * rows + ra] = t0;
            y[(size_t) (g.first_pair + n0) * rows + rb] = t2;
        }
        if (n1 < g.count) {
            y[(size_t) (g.first_pair + n1) * rows + ra] = t1;
            y[(size_t) (g.first_pair + n1) * rows + rb] = t3;
        }
    }
}

// v4: v3 with the activations read from a float16 copy in global memory (written once per
// step for all groups) instead of being staged into shared memory by every block. Shared
// memory per block drops from 42 KiB to 1 KiB, which was limiting v3 to 3 blocks per SM.
__global__ void n4_grouped_v4(const Tile * tiles, const float * table, const __half * xh, const Group * groups, const int * pair_token, float * y, int rows,
                              int cols, int tpb) {
    extern __shared__ uint32_t smu[];
    uint32_t * lut = smu;
    const Group g = groups[blockIdx.x];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        const __half lo = __float2half(table[i & 0xf]), hi = __float2half(table[i >> 4]);
        lut[i] = (uint32_t) __half_as_ushort(lo) | ((uint32_t) __half_as_ushort(hi) << 16);
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int gid = lane >> 2, tid = lane & 3;
    const int ngrp = cols / 32, ntile = rows / 16;
    const int tile_end = min((int) (blockIdx.y + 1) * tpb, ntile);
    const uint32_t * xb = (const uint32_t *) (xh + (size_t) pair_token[g.first_pair + (gid < g.count ? gid : 0)] * cols) + 4 * tid;
    const int n0 = 2 * tid, n1 = 2 * tid + 1;
    for (int tile = blockIdx.y * tpb + warp; tile < tile_end; tile += blockDim.x / 32) {
        const Tile * tp = tiles + ((size_t) g.expert * ntile + tile) * ngrp;
        float t0 = 0, t1 = 0, t2 = 0, t3 = 0;
        for (int grp = 0; grp < ngrp; ++grp) {
            const uint32_t wa = tp[grp].w[lane], wb = tp[grp].w[32 + lane];
            const float s0 = tp[grp].s[gid], s1 = tp[grp].s[8 + gid];
            const uint32_t * xw = xb + grp * 16;
            float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            uint32_t a0 = lut[wa & 255], a1 = lut[wb & 255], a2 = lut[(wa >> 8) & 255], a3 = lut[(wb >> 8) & 255];
            uint32_t b0 = xw[0], b1 = xw[1];
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            a0 = lut[(wa >> 16) & 255], a1 = lut[(wb >> 16) & 255], a2 = lut[wa >> 24], a3 = lut[wb >> 24];
            b0 = xw[2], b1 = xw[3];
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            t0 += s0 * c0;
            t1 += s0 * c1;
            t2 += s1 * c2;
            t3 += s1 * c3;
        }
        const int ra = tile * 16 + gid, rb = ra + 8;
        if (n0 < g.count) {
            y[(size_t) (g.first_pair + n0) * rows + ra] = t0;
            y[(size_t) (g.first_pair + n0) * rows + rb] = t2;
        }
        if (n1 < g.count) {
            y[(size_t) (g.first_pair + n1) * rows + ra] = t1;
            y[(size_t) (g.first_pair + n1) * rows + rb] = t3;
        }
    }
}

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char ** argv) {
    if (argc < 2) return 2;
    const std::string tname = argc > 2 ? argv[2] : "blk.0.ffn_up_exps.weight";
    Gguf g(argv[1]);
    const GTensor & t = g.get(tname);
    const int cols = (int) t.dim(0), rows = (int) t.dim(1), n_expert = (int) t.dim(2), k_used = 10;
    double t0 = now();
    const N4Tensor n4 = to_n4(t, 0, t.elements());
    printf("%s: %d experts of %d x %d (%s), N4 %.1f MiB on the GPU, converted in %.1f s\n", tname.c_str(), n_expert, rows, cols, gtype_name(t.type),
           n4.bytes() / 1048576.0, now() - t0);

    uint8_t * d_codes;
    float *d_scales, *d_table, *d_x, *d_y;
    Group * d_groups;
    int * d_pt;
    const int Tmax = 128, Pmax = Tmax * k_used;
    float tab[16];
    for (int i = 0; i < 16; ++i) tab[i] = n4.table[i];
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) Tmax * cols);
    for (auto & v : x) v = nd(rng);
    CK(cudaMalloc(&d_codes, n4.codes.size()));
    CK(cudaMalloc(&d_scales, n4.scales.size() * 4));
    CK(cudaMalloc(&d_table, 64));
    CK(cudaMalloc(&d_x, x.size() * 4));
    CK(cudaMalloc(&d_y, (size_t) Pmax * rows * 4));
    CK(cudaMalloc(&d_groups, Pmax * sizeof(Group)));
    CK(cudaMalloc(&d_pt, Pmax * 4));
    CK(cudaMemcpy(d_codes, n4.codes.data(), n4.codes.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_scales, n4.scales.data(), n4.scales.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_table, tab, 64, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    Tile * d_tiles;
    {
        const int ngrp = cols / 32, ntile = rows / 16;
        std::vector<Tile> tiles((size_t) n_expert * ntile * ngrp);
        for (int e = 0; e < n_expert; ++e)
            for (int tl = 0; tl < ntile; ++tl)
                for (int gr = 0; gr < ngrp; ++gr) {
                    Tile & tt = tiles[((size_t) e * ntile + tl) * ngrp + gr];
                    for (int r = 0; r < 16; ++r) {
                        const size_t row = (size_t) e * rows + tl * 16 + r;
                        memcpy(&tt.w[r * 4], &n4.codes[row * (cols / 2) + gr * 16], 16);
                        tt.s[r] = n4.scales[row * (cols / 32) + gr];
                    }
                }
        CK(cudaMalloc(&d_tiles, tiles.size() * sizeof(Tile)));
        CK(cudaMemcpy(d_tiles, tiles.data(), tiles.size() * sizeof(Tile), cudaMemcpyHostToDevice));
    }
    const int v3_warps = getenv("V3_WARPS") ? atoi(getenv("V3_WARPS")) : 8;
    const int v3_tpb = getenv("V3_TPB") ? atoi(getenv("V3_TPB")) : rows / 16;
    const int v4_warps = getenv("V4_WARPS") ? atoi(getenv("V4_WARPS")) : 4;
    const int v4_tpb = getenv("V4_TPB") ? atoi(getenv("V4_TPB")) : 4;
    __half * d_xh;
    {
        std::vector<__half> xh(x.size());
        for (size_t i = 0; i < x.size(); ++i) xh[i] = __float2half(x[i]);
        CK(cudaMalloc(&d_xh, xh.size() * 2));
        CK(cudaMemcpy(d_xh, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice));
    }
    printf("v4: %d warps per block, %d row tiles per block\n", v4_warps, v4_tpb);
    printf("v3: %d warps per block, %d row tiles per block\n", v3_warps, v3_tpb);

    printf("\n%6s %6s %8s %8s | %10s %12s %14s | %s\n", "tokens", "pairs", "experts", "blocks", "ms/launch", "us/pair", "GB/s weights", "max rel.err (8 pairs, vs CPU float64)");
    for (int T : {1, 2, 4, 8, 16, 32, 64, 128}) {
        // routing: k distinct experts per token, uniform
        std::vector<std::pair<int, int>> pairs; // expert, token
        for (int tk = 0; tk < T; ++tk) {
            std::vector<int> ex(n_expert);
            for (int i = 0; i < n_expert; ++i) ex[i] = i;
            std::shuffle(ex.begin(), ex.end(), rng);
            for (int i = 0; i < k_used; ++i) pairs.push_back({ex[i], tk});
        }
        std::sort(pairs.begin(), pairs.end());
        for (int ver = 1; ver <= 4; ++ver) {
            const int cap = ver == 1 ? GMAX : GMAX2;
            std::vector<Group> groups;
            std::vector<int> pt(pairs.size());
            int distinct = 0;
            for (size_t i = 0; i < pairs.size(); ++i) {
                pt[i] = pairs[i].second;
                const bool new_expert = i == 0 || pairs[i].first != pairs[i - 1].first;
                distinct += new_expert;
                if (new_expert || groups.back().count == cap) groups.push_back({pairs[i].first, (int) i, 0});
                groups.back().count++;
            }
            CK(cudaMemcpy(d_groups, groups.data(), groups.size() * sizeof(Group), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_pt, pt.data(), pt.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemset(d_y, 0, pairs.size() * (size_t) rows * 4));
            const dim3 grid((unsigned) groups.size(), ver == 1 ? (rows + RB - 1) / RB : ver == 2 ? (rows + WARPS * 16 - 1) / (WARPS * 16) : (rows / 16 + (ver == 3 ? v3_tpb : v4_tpb) - 1) / (ver == 3 ? v3_tpb : v4_tpb));
            const size_t smem = ver == 1 ? (16 + (size_t) GMAX * cols) * sizeof(float) : 256 * 4 + (size_t) GMAX2 * cols * 2;
            auto run = [&] {
                if (ver == 1) n4_grouped_v1<<<grid, RB, smem>>>(d_codes, d_scales, d_table, d_x, d_groups, d_pt, d_y, rows, cols);
                else if (ver == 2) n4_grouped_v2<<<grid, WARPS * 32, smem>>>(d_codes, d_scales, d_table, d_x, d_groups, d_pt, d_y, rows, cols);
                else if (ver == 3) n4_grouped_v3<<<grid, v3_warps * 32, smem>>>(d_tiles, d_table, d_x, d_groups, d_pt, d_y, rows, cols, v3_tpb);
                else n4_grouped_v4<<<grid, v4_warps * 32, 1024>>>(d_tiles, d_table, d_xh, d_groups, d_pt, d_y, rows, cols, v4_tpb);
            };
            for (int i = 0; i < 5; ++i) run();
            CK(cudaGetLastError());
            CK(cudaDeviceSynchronize());
            const int iters = 50;
            t0 = now();
            for (int i = 0; i < iters; ++i) run();
            CK(cudaDeviceSynchronize());
            const double ms = (now() - t0) / iters * 1e3;
            std::vector<float> y(pairs.size() * (size_t) rows);
            CK(cudaMemcpy(y.data(), d_y, y.size() * 4, cudaMemcpyDeviceToHost));
            double worst = 0;
            std::vector<float> w((size_t) rows * cols);
            for (int s = 0; s < 8; ++s) {
                const size_t pi = (pairs.size() - 1) * s / 7;
                n4.decode((uint64_t) pairs[pi].first * rows * cols, (uint64_t) rows * cols, w.data());
                double ymax = 0, e = 0;
                for (int r = 0; r < rows; ++r) {
                    double a = 0;
                    for (int i = 0; i < cols; ++i) a += (double) w[(size_t) r * cols + i] * x[(size_t) pairs[pi].second * cols + i];
                    ymax = std::max(ymax, std::fabs(a));
                    e = std::max(e, std::fabs(a - y[pi * rows + r]));
                }
                worst = std::max(worst, e / ymax);
            }
            const double wbytes = (double) groups.size() * rows * (cols / 2 + cols / 32 * 4);
            printf("v%d %4d %6zu %8d %8u | %10.3f %12.2f %14.1f | %.2e\n", ver, T, pairs.size(), distinct, grid.x * grid.y, ms, ms * 1e3 / pairs.size(),
                   wbytes / (ms * 1e-3) / 1e9, worst);
        }
    }
    return 0;
}
