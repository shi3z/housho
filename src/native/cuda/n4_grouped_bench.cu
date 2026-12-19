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

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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
        std::vector<Group> groups;
        std::vector<int> pt(pairs.size());
        int distinct = 0;
        for (size_t i = 0; i < pairs.size(); ++i) {
            pt[i] = pairs[i].second;
            const bool new_expert = i == 0 || pairs[i].first != pairs[i - 1].first;
            distinct += new_expert;
            if (new_expert || groups.back().count == GMAX) groups.push_back({pairs[i].first, (int) i, 0});
            groups.back().count++;
        }
        CK(cudaMemcpy(d_groups, groups.data(), groups.size() * sizeof(Group), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_pt, pt.data(), pt.size() * 4, cudaMemcpyHostToDevice));
        const dim3 grid((unsigned) groups.size(), (rows + RB - 1) / RB);
        const size_t smem = (16 + (size_t) GMAX * cols) * sizeof(float);
        auto run = [&] { n4_grouped_v1<<<grid, RB, smem>>>(d_codes, d_scales, d_table, d_x, d_groups, d_pt, d_y, rows, cols); };
        for (int i = 0; i < 5; ++i) run();
        CK(cudaDeviceSynchronize());
        const int iters = 50;
        t0 = now();
        for (int i = 0; i < iters; ++i) run();
        CK(cudaDeviceSynchronize());
        const double ms = (now() - t0) / iters * 1e3;
        // correctness on 8 pairs spread over the list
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
        printf("%6d %6zu %8d %8u | %10.3f %12.2f %14.1f | %.2e\n", T, pairs.size(), distinct, grid.x * grid.y, ms, ms * 1e3 / pairs.size(), wbytes / (ms * 1e-3) / 1e9, worst);
    }
    return 0;
}
