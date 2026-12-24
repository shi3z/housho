// Microbenchmark and check of the Muse attention kernels (cuda/muse_attn.h) on synthetic K/V pages of the model's
// shapes: 32 query heads of 128 values, 2 K/V heads, pages of 64 positions, float16 rows.
//   decode    D rows, one per sequence, each at position ctx - 1 of its own context
//   prefill   R consecutive rows of one sequence, the last at position ctx - 1 (each row sees the positions up to
//             its own)
// For every case: the ref kernel and every shape (heads per block, heads per thread) of the fast kernel. Printed:
// microseconds per row (= per row and layer), the K/V bytes a row needs once (2 K/V heads x (K + V) x 256 B per
// position attended) per second, and whether every output bit equals the ref kernel's.
// Then: a row alone against the same row among others and as the last row of a prefill chunk (fast kernel, shape
// chosen by the launch).   GPU: run it through a slot script.
//   muse_attn_bench [--quick]
#include "housho/native/cuda/muse_attn.h"
#include "housho/native/cuda/stream.h"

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
#include <unistd.h>
#include <vector>

using namespace housho::native::cuda;

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
#define CK(x)                                                        \
    do {                                                             \
        cudaError_t e_ = (x);                                        \
        if (e_ != cudaSuccess) {                                     \
            fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); \
            exit(1);                                                 \
        }                                                            \
    } while (0)

static std::string smi() {
    std::string s;
    FILE * p = popen("nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader 2>/dev/null", "r");
    if (!p) return "?";
    char buf[128];
    if (fgets(buf, sizeof buf, p)) s = buf;
    pclose(p);
    while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) s.pop_back();
    return s;
}
static void cool_wait(int above, int limit, int max_s) {
    if (atoi(smi().c_str()) <= above) return;
    const double t0 = now();
    while (atoi(smi().c_str()) > limit && now() - t0 < max_s) sleep(5);
    printf("  [gpu %s after waiting %.0f s for <= %d C]\n", smi().c_str(), now() - t0, limit);
}

// float16 values in (-1.73, 1.73) (RMS 1) from a hash of the element index
__global__ void k_fill(__half * x, size_t n, unsigned seed) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned long long z = i * 0x9E3779B97F4A7C15ull + seed;
    z ^= z >> 31, z *= 0xBF58476D1CE4E5B9ull, z ^= z >> 29, z *= 0x94D049BB133111EBull, z ^= z >> 32;
    x[i] = __float2half_rn(((float) (z & 0xffffff) / 16777216.0f - 0.5f) * 3.4641f);
}

constexpr int H = 32, HD = 128, HKV = 2, PL = 64, KW = HKV * HD, NSEQ = 64, PPS = 1000, MAXT = 1024;

struct Bench {
    __half * K = nullptr, * V = nullptr;
    int * table = nullptr, * slots = nullptr, * pos = nullptr;
    float * q = nullptr, * gate = nullptr, * out = nullptr;
    std::vector<float> h_ref, h_out;
    MuseAttnArgs args(int window) const {
        MuseAttnArgs a;
        a.K = K, a.V = V, a.table = table, a.slots = slots, a.pos = pos;
        a.max_pages = PPS, a.n_attn = 1, a.page_len = PL, a.kv_width = KW, a.layer = 0;
        a.n_head = H, a.hd = HD, a.per_kv = H / HKV, a.window = window, a.scale = (float) (1.0 / std::sqrt((double) HD));
        return a;
    }
    void rows(const std::vector<int> & s, const std::vector<int> & p) {
        CK(cudaMemcpy(slots, s.data(), s.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(pos, p.data(), p.size() * 4, cudaMemcpyHostToDevice));
    }
    // shape {0, 0}: ref; {-1, -1}: fast as the launch chooses. Returns the best time of a launch in seconds.
    double run(int T, int window, int hpb, int hpt, std::vector<float> & host, double budget = 0.15) {
        const MuseAttnArgs a = args(window);
        double best = 1e30, total = 0;
        for (int rep = 0; rep < 6; ++rep) {
            CK(cudaMemset(out, 0xff, (size_t) T * H * HD * 4));
            CK(cudaDeviceSynchronize());
            const double t0 = now();
            if (hpb == 0) muse_attn_ref(a, q, gate, out, T);
            else if (hpb < 0) muse_attn_fast(a, q, gate, out, T);
            else muse_attn_fast(a, q, gate, out, T, hpb, hpt);
            CK(cudaDeviceSynchronize());
            const double dt = now() - t0;
            best = std::min(best, dt), total += dt;
            if (rep >= 1 && total > budget) break;
            if (dt > 1.0) break;
        }
        host.resize((size_t) T * H * HD);
        CK(cudaMemcpy(host.data(), out, host.size() * 4, cudaMemcpyDeviceToHost));
        return best;
    }
};

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const bool quick = argc > 1 && std::string(argv[1]) == "--quick";
    Bench b;
    const size_t n_kv = (size_t) NSEQ * PPS * PL * KW;
    printf("muse_attn_bench: %d sequences x %d pages of %d positions, K and V %.2f GiB each; gpu %s\n", NSEQ, PPS, PL, n_kv * 2 / 1073741824.0, smi().c_str());
    CK(cudaMalloc(&b.K, n_kv * 2));
    CK(cudaMalloc(&b.V, n_kv * 2));
    CK(cudaMalloc(&b.table, (size_t) NSEQ * PPS * 4));
    CK(cudaMalloc(&b.slots, MAXT * 4));
    CK(cudaMalloc(&b.pos, MAXT * 4));
    CK(cudaMalloc(&b.q, (size_t) MAXT * H * HD * 4));
    CK(cudaMalloc(&b.gate, (size_t) MAXT * H * HD * 4));
    CK(cudaMalloc(&b.out, (size_t) MAXT * H * HD * 4));
    k_fill<<<(unsigned) ((n_kv + 255) / 256), 256>>>(b.K, n_kv, 1u);
    k_fill<<<(unsigned) ((n_kv + 255) / 256), 256>>>(b.V, n_kv, 2u);
    {
        // the pages of a sequence are spread over the pool, as after interleaved appends of the sequences
        std::vector<int> tab((size_t) NSEQ * PPS);
        for (int s = 0; s < NSEQ; ++s)
            for (int i = 0; i < PPS; ++i) tab[(size_t) s * PPS + i] = i * NSEQ + (s * 37 + i * 11) % NSEQ;
        // (s * 37 + i * 11) mod 64 is a bijection of s for every i: every page belongs to one sequence
        CK(cudaMemcpy(b.table, tab.data(), tab.size() * 4, cudaMemcpyHostToDevice));
        std::mt19937 rng(7);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> x((size_t) MAXT * H * HD);
        for (float & v : x) v = nd(rng) * 3.0f;     // scores of standard deviation 3: a softmax with a few large weights
        CK(cudaMemcpy(b.q, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        for (float & v : x) v = nd(rng);
        CK(cudaMemcpy(b.gate, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    }
    CK(cudaDeviceSynchronize());
    const int (* shapes)[2] = muse_attn_shapes();
    int n_shapes = 0;
    while (shapes[n_shapes][0]) ++n_shapes;
    int fail = 0;

    struct Case {
        bool prefill;
        int ctx, rows, window;
    };
    std::vector<Case> cases;
    const std::vector<int> ctxs = quick ? std::vector<int>{1000, 8000} : std::vector<int>{1000, 2048, 8000, 32000, 64000};
    for (int ctx : ctxs)
        for (int r : {1, 8, 32, 64}) cases.push_back({false, ctx, r, 0});
    for (int r : {1, 64}) cases.push_back({false, 8000, r, 2048});
    for (int ctx : ctxs)
        for (int r : {64, 256, 1024}) cases.push_back({true, std::max(ctx, r), r, 0});
    cases.push_back({true, 8000, 1024, 2048});

    printf("\ntime per row and layer in microseconds; shapes B/T = query heads per block / per thread; '=' every bit equal to ref, 'X' not\n");
    printf("%-8s %6s %5s %5s | %9s |", "mode", "ctx", "rows", "win", "ref");
    for (int i = 0; i < n_shapes; ++i) printf(" %5d/%-2d", shapes[i][0], shapes[i][1]);
    printf(" | best      us   x ref   GB/s(once)  gpu\n");
    for (const Case & c : cases) {
        cool_wait(76, 68, 150);
        std::vector<int> s((size_t) c.rows), p((size_t) c.rows);
        double positions = 0;       // attended positions, all rows
        for (int i = 0; i < c.rows; ++i) {
            s[(size_t) i] = c.prefill ? 0 : i;
            p[(size_t) i] = c.prefill ? c.ctx - c.rows + i : c.ctx - 1;
            const int lo = c.window > 0 ? std::max(0, p[(size_t) i] - c.window + 1) : 0;
            positions += p[(size_t) i] - lo + 1;
        }
        b.rows(s, p);
        const double t_ref = b.run(c.rows, c.window, 0, 0, b.h_ref);
        printf("%-8s %6d %5d %5d | %9.2f |", c.prefill ? "prefill" : "decode", c.ctx, c.rows, c.window, t_ref * 1e6 / c.rows);
        double best = 1e30;
        int best_i = -1;
        for (int i = 0; i < n_shapes; ++i) {
            // large cases: only the shapes with at least 4 heads per thread or 16 per block (the others are for few rows)
            if (c.rows > 64 && shapes[i][0] < 16 && shapes[i][1] < 4) {
                printf(" %8s", "-");
                continue;
            }
            const double t = b.run(c.rows, c.window, shapes[i][0], shapes[i][1], b.h_out);
            const bool same = memcmp(b.h_out.data(), b.h_ref.data(), b.h_out.size() * 4) == 0;
            fail += !same;
            printf(" %7.2f%s", t * 1e6 / c.rows, same ? "=" : "X");
            if (t < best) best = t, best_i = i;
        }
        const double t_auto = b.run(c.rows, c.window, -1, -1, b.h_out);
        const bool same = memcmp(b.h_out.data(), b.h_ref.data(), b.h_out.size() * 4) == 0;
        fail += !same;
        printf(" | %2d/%-2d %7.2f %6.1fx %8.1f  auto %7.2f%s  [%s]\n", shapes[best_i][0], shapes[best_i][1], best * 1e6 / c.rows, t_ref / best, positions * HKV * 2 * HD * 2 / best / 1e9,
               t_auto * 1e6 / c.rows, same ? "=" : "X", smi().c_str());
    }

    // a row alone, among other rows, and as the last row of chunks of several sizes: the fast kernel as launched by default
    printf("\nrow invariance of the fast kernel (shape chosen by the launch from the number of rows):\n");
    for (int window : {0, 2048}) {
        const int ctx = 8000;
        std::vector<float> alone, o;
        b.rows({5}, {ctx - 1});
        b.run(1, window, -1, -1, alone);
        for (int D : {2, 8, 32, 64}) {
            // sequence 5 at index D - 1 beside D - 1 other sequences at other positions
            std::vector<int> s, p;
            for (int i = 0; i < D - 1; ++i) s.push_back(i + 6), p.push_back(ctx - 1 - 97 * i);
            s.push_back(5), p.push_back(ctx - 1);
            b.rows(s, p);
            b.run(D, window, -1, -1, o);
            const bool same = memcmp(o.data() + (size_t) (D - 1) * H * HD, alone.data(), (size_t) H * HD * 4) == 0;
            fail += !same;
            printf("  window %4d: the row of a sequence alone vs as one of %2d decode rows: %s\n", window, D, same ? "bit-identical" : "DIFFERENT");
        }
        for (int R : {3, 64, 333, 1024}) {
            // the same q as the row alone must be at the last row: the bench's q is per row index, so the row alone is
            // recomputed at index R - 1 by a chunk of R rows of which only the last matters
            std::vector<int> s((size_t) R, 5), p((size_t) R);
            for (int i = 0; i < R; ++i) p[(size_t) i] = ctx - R + i;
            b.rows(s, p);
            b.run(R, window, -1, -1, o);
            // reference for row R - 1: one row at index 0 uses q[0]; so compare against a chunk whose other rows are
            // elsewhere: sequences 6.. at index 0 .. R - 2 (R <= 64) or the ref kernel on the same chunk
            std::vector<float> r;
            b.run(R, window, 0, 0, r);
            const bool same = memcmp(o.data(), r.data(), o.size() * 4) == 0;
            fail += !same;
            printf("  window %4d: a prefill chunk of %4d rows, fast vs ref, all rows: %s\n", window, R, same ? "bit-identical" : "DIFFERENT");
        }
    }
    printf("\nMUSE_ATTN_BENCH %s  [gpu %s]\n", fail ? "FAILED (outputs differ from ref)" : "DONE (every fast output bit-identical to ref)", smi().c_str());
    return fail ? 1 : 0;
}
