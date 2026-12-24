// Microbenchmark and check of the Muse attention kernels (cuda/muse_attn.h) on synthetic K/V pages of the model's
// shapes: 32 query heads of 128 values, 2 K/V heads, pages of 64 positions, float16 rows.
//   decode    D rows, one per sequence, each at position ctx - 1 of its own context
//   prefill   R consecutive rows of one sequence, the last at position ctx - 1 (each row sees the positions up to
//             its own)
// For every case: the ref kernel; the fast kernel's streaming form in several shapes (heads per block, heads per
// thread); the two kernels of its split form (scores, sums) separately in several shapes. Printed: microseconds per
// row (= per row and layer), the K/V bytes a row needs once (2 K/V heads x (K + V) x 256 B per position attended)
// per second, and whether every output bit equals the ref kernel's.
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

__global__ void k_empty(int * x) {
    if (x && threadIdx.x == 1000000) *x = 0;
}
// Reads the K and V rows a row attends to once, 16 bytes per load, into shared memory: one block of 256 threads per
// (row, K/V head). The time of the K/V read alone, without any arithmetic.
__global__ void k_kv_read(const __half * K, const __half * V, const int * table, const int * slots, const int * pos, int max_pages, int window, int kv_width, float * sink) {
    __shared__ uint4 buf[2][1024];
    const int t = blockIdx.y, kvh = blockIdx.x, p = pos[t], lo = window > 0 ? max(0, p - window + 1) : 0;
    const int * tab = table + (size_t) slots[t] * max_pages;
    unsigned acc = 0;
    for (int pg = lo / 64; pg <= p / 64; ++pg) {
        const int s0 = pg * 64, j0 = max(lo, s0) - s0, j1 = min(p, s0 + 63) - s0, n = (j1 - j0 + 1) * 16;
        const size_t base = ((size_t) tab[pg] * 64 + j0) * kv_width + (size_t) kvh * 128;
        for (int u = threadIdx.x; u < n; u += 256) {
            const uint4 a = *(const uint4 *) (K + base + (size_t) (u / 16) * kv_width + u % 16 * 8), b = *(const uint4 *) (V + base + (size_t) (u / 16) * kv_width + u % 16 * 8);
            buf[0][u] = a, buf[1][u] = b;
            acc += a.x ^ b.w;
        }
    }
    if (threadIdx.x == 0) sink[t * 2 + kvh] = (float) acc;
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
    // ref (plan == nullptr) or fast with the plan. Returns the best time of a launch in seconds.
    double run(int T, int window, const MuseAttnPlan * plan, std::vector<float> & host, double budget = 0.12) {
        const MuseAttnArgs a = args(window);
        double best = 1e30, total = 0;
        for (int rep = 0; rep < 6; ++rep) {
            if (!plan || plan->only != 1) CK(cudaMemset(out, 0xff, (size_t) T * H * HD * 4));
            CK(cudaDeviceSynchronize());
            const double t0 = now();
            if (!plan) muse_attn_ref(a, q, gate, out, T);
            else muse_attn_fast(a, q, gate, out, T, *plan);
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
    setenv("HOUSHO_MUSE_ATTN_WS_MB", "2048", 0);    // more cases can be timed with the split kernels than the default 256 MiB allows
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

    // variants: streaming shapes; score kernel shapes (heads per block / per thread @ pages per block); sum kernel shapes
    const int st[][2] = {{1, 1}, {2, 1}, {4, 1}, {4, 2}, {8, 4}, {16, 4}, {16, 8}};
    const int sc[][3] = {{2, 1, 1}, {4, 2, 1}, {8, 4, 1}, {16, 8, 1}, {16, 8, 4}, {16, 16, 4}};
    const int su[][2] = {{1, 1}, {2, 1}, {4, 1}, {4, 2}, {8, 2}, {8, 4}, {16, 4}, {16, 8}};
    const int fl[][2] = {{2, 1}, {4, 2}, {8, 4}, {16, 8}};
    const size_t ws_default = (size_t) 256 << 20;
    printf("\ntime per row and layer in microseconds; B/T = query heads per block / per thread, @P = pages per block of the score kernel\n"
           "'=' every output bit equal to ref, 'X' not; '-' not run (shape meant for few rows, or the scores do not fit this run's %s MiB workspace)\n"
           "'fits' = the scores fit the default 256 MiB workspace (otherwise the model uses the streaming kernel)\n", getenv("HOUSHO_MUSE_ATTN_WS_MB"));
    printf("%-8s %6s %5s %5s | %9s | streaming", "mode", "ctx", "rows", "win", "ref");
    for (auto & x : st) printf(" %5d/%-2d", x[0], x[1]);
    printf(" | scores");
    for (auto & x : sc) printf(" %3d/%-2d@%d", x[0], x[1], x[2]);
    printf(" | sums");
    for (auto & x : su) printf(" %5d/%-2d", x[0], x[1]);
    printf(" | flash (serial form)");
    for (auto & x : fl) printf(" %3d/%-2d", x[0], x[1]);
    printf(" | best streaming, best scores + sums, x ref, GB/s(once) | as launched by default | gpu\n");
    for (const Case & c : cases) {
        cool_wait(76, 68, 120);
        std::vector<int> s((size_t) c.rows), p((size_t) c.rows);
        double positions = 0;       // attended positions, all rows
        int max_pos = 0;
        for (int i = 0; i < c.rows; ++i) {
            s[(size_t) i] = c.prefill ? 0 : i;
            p[(size_t) i] = c.prefill ? c.ctx - c.rows + i : c.ctx - 1;
            const int lo = c.window > 0 ? std::max(0, p[(size_t) i] - c.window + 1) : 0;
            positions += p[(size_t) i] - lo + 1;
            max_pos = std::max(max_pos, p[(size_t) i]);
        }
        b.rows(s, p);
        const int pages = c.window > 0 ? std::min(max_pos / PL + 1, (c.window + PL - 2) / PL + 1) : max_pos / PL + 1;
        const size_t need = (size_t) c.rows * H * pages * PL * 4;
        const bool fits = need <= ((size_t) atoi(getenv("HOUSHO_MUSE_ATTN_WS_MB")) << 20);
        const double t_ref = b.run(c.rows, c.window, nullptr, b.h_ref);
        printf("%-8s %6d %5d %5d | %9.2f | streaming", c.prefill ? "prefill" : "decode", c.ctx, c.rows, c.window, t_ref * 1e6 / c.rows);
        auto same = [&] {
            const bool eq = memcmp(b.h_out.data(), b.h_ref.data(), b.h_out.size() * 4) == 0;
            fail += !eq;
            return eq ? "=" : "X";
        };
        double best_st = 1e30, best_sc = 1e30, best_su = 1e30;
        for (auto & x : st) {
            if (c.rows > 64 && x[0] < 8) {
                printf(" %8s", "-");
                continue;
            }
            MuseAttnPlan pl;
            pl.family = 0, pl.split = 0, pl.b1 = x[0], pl.t1 = x[1];
            const double t = b.run(c.rows, c.window, &pl, b.h_out);
            printf(" %7.2f%s", t * 1e6 / c.rows, same());
            best_st = std::min(best_st, t);
        }
        printf(" | scores");
        for (auto & x : sc) {
            if (!fits || (c.rows > 64 && x[0] < 8)) {
                printf(" %8s", "-");
                continue;
            }
            MuseAttnPlan pl;
            pl.family = 0, pl.split = 1, pl.b1 = x[0], pl.t1 = x[1], pl.cp = x[2], pl.max_pos = max_pos, pl.only = 1;
            const double t = b.run(c.rows, c.window, &pl, b.h_out);
            printf(" %8.2f", t * 1e6 / c.rows);
            best_sc = std::min(best_sc, t);
        }
        printf(" | sums");
        for (auto & x : su) {
            if (!fits || (c.rows > 64 && x[0] < 8)) {
                printf(" %8s", "-");
                continue;
            }
            MuseAttnPlan pl;
            pl.family = 0, pl.split = 1, pl.b2 = x[0], pl.t2 = x[1], pl.cp = 4, pl.max_pos = max_pos, pl.only = 2;   // the scores of the last score launch (4 pages per block)
            const double t = b.run(c.rows, c.window, &pl, b.h_out);
            printf(" %7.2f%s", t * 1e6 / c.rows, same());
            best_su = std::min(best_su, t);
        }
        // flash family: serial form in several shapes, then as launched by default; difference from ref
        printf(" | flash");
        double best_fl = 1e30, dmax = 0;
        for (auto & x : fl) {
            if (c.rows > 64 && x[0] < 8) {
                printf(" %8s", "-");
                continue;
            }
            MuseAttnPlan pf;
            pf.family = 1, pf.split = 0, pf.b1 = x[0], pf.t1 = x[1];
            const double t = b.run(c.rows, c.window, &pf, b.h_out);
            printf(" %8.2f", t * 1e6 / c.rows);
            best_fl = std::min(best_fl, t);
        }
        {
            MuseAttnPlan pf;
            pf.family = 1, pf.max_pos = max_pos;
            const double t = b.run(c.rows, c.window, &pf, b.h_out);
            for (size_t i = 0; i < b.h_out.size(); ++i) dmax = std::max(dmax, (double) std::fabs(b.h_out[i] - b.h_ref[i]));
            printf(" default %8.2f  max|d| vs ref %.2e", t * 1e6 / c.rows, dmax);
            best_fl = std::min(best_fl, t);
        }
        MuseAttnPlan pl;
        pl.family = 0, pl.max_pos = max_pos;
        const double t_auto = b.run(c.rows, c.window, &pl, b.h_out);
        const double best = fits ? std::min(best_st, best_sc + best_su) : best_st;
        printf(" | %7.2f %7.2f %6.1fx %7.1f | %7.2f%s %s | [%s]\n", best_st * 1e6 / c.rows, fits ? (best_sc + best_su) * 1e6 / c.rows : 0.0, t_ref / best,
               positions * HKV * 2 * HD * 2 / best / 1e9, t_auto * 1e6 / c.rows, same(), need <= ws_default ? "fits" : "does not fit", smi().c_str());
    }

    {
        // components that are not arithmetic: a kernel launch, and the K/V read alone
        CK(cudaDeviceSynchronize());
        const double t0 = now();
        for (int i = 0; i < 4000; ++i) k_empty<<<1, 32, 0, hs()>>>(nullptr);
        const double t1 = now();
        CK(cudaDeviceSynchronize());
        const double t2 = now();
        printf("\nlaunch of an empty kernel: %.2f us of host time per launch, %.2f us per launch until all 4,000 have run\n", (t1 - t0) * 1e6 / 4000, (t2 - t0) * 1e6 / 4000);
        printf("K/V read alone (every K and V row a row attends to, once, into shared memory; distinct pages per sequence): microseconds per row and layer, GB/s\n");
        for (int ctx : {2048, 8000, 32000, 64000})
            for (int D : {1, 8, 32, 64}) {
                std::vector<int> s, p;
                for (int i = 0; i < D; ++i) s.push_back(i), p.push_back(ctx - 1);
                b.rows(s, p);
                double best = 1e30;
                for (int rep = 0; rep < 3; ++rep) {
                    CK(cudaDeviceSynchronize());
                    const double a0 = now();
                    k_kv_read<<<dim3(HKV, (unsigned) D), 256, 0, hs()>>>(b.K, b.V, b.table, b.slots, b.pos, PPS, 0, KW, b.out);
                    CK(cudaDeviceSynchronize());
                    best = std::min(best, now() - a0);
                }
                printf("  ctx %5d rows %2d: %9.2f us  %7.1f GB/s%s", ctx, D, best * 1e6 / D, (double) D * ctx * 1024 / best / 1e9, D == 64 ? "\n" : " |");
            }
    }

    // a row alone, among other rows, and as the last row of chunks of several sizes: the fast kernel as launched by
    // default, with the score workspace (split) and without (streaming). The row keeps its q and gate (row index 0's).
    printf("\nrow invariance of the fast kernel (shapes chosen by the launch from the number of rows):\n");
    const size_t rb = (size_t) H * HD * 4;
    for (int cfg = 0; cfg < 4; ++cfg)
        for (int window : {0, 2048}) {
            // fast: split, streaming; flash: parallel form, serial form. "base": ref for fast; for flash its serial
            // form in the shape 16/8 (so the default launch is compared with another form and shape)
            const int family = cfg / 2, split = 1 - cfg % 2;
            const char * name = cfg == 0 ? "fast split" : cfg == 1 ? "fast streaming" : cfg == 2 ? "flash parallel" : "flash serial";
            const int ctx = 8000;
            std::vector<float> alone, o, r, sq((size_t) H * HD), sg((size_t) H * HD);
            MuseAttnPlan pl, base;
            pl.family = family, pl.split = split, pl.max_pos = ctx - 1;
            base.family = 1, base.split = 0, base.b1 = 16, base.t1 = 8;
            b.rows({5}, {ctx - 1});
            b.run(1, window, &pl, alone);
            for (int kind = 0; kind < 2; ++kind)
                for (int n : kind == 0 ? std::vector<int>{2, 8, 32, 64} : std::vector<int>{3, 64, 333, 1024}) {
                    // kind 0: sequence 5 at index n - 1 beside n - 1 other sequences at other positions
                    // kind 1: the last row of a chunk of n rows of sequence 5
                    std::vector<int> s, p;
                    for (int i = 0; i < n - 1; ++i) s.push_back(kind == 0 ? i + 6 : 5), p.push_back(kind == 0 ? ctx - 1 - 97 * i : ctx - n + i);
                    s.push_back(5), p.push_back(ctx - 1);
                    b.rows(s, p);
                    CK(cudaMemcpy(sq.data(), b.q + (size_t) (n - 1) * H * HD, rb, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(sg.data(), b.gate + (size_t) (n - 1) * H * HD, rb, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(b.q + (size_t) (n - 1) * H * HD, b.q, rb, cudaMemcpyDeviceToDevice));
                    CK(cudaMemcpy(b.gate + (size_t) (n - 1) * H * HD, b.gate, rb, cudaMemcpyDeviceToDevice));
                    b.run(n, window, &pl, o, 0);
                    b.run(n, window, family ? &base : nullptr, r, 0);
                    CK(cudaMemcpy(b.q + (size_t) (n - 1) * H * HD, sq.data(), rb, cudaMemcpyHostToDevice));
                    CK(cudaMemcpy(b.gate + (size_t) (n - 1) * H * HD, sg.data(), rb, cudaMemcpyHostToDevice));
                    const bool same = memcmp(o.data() + (size_t) (n - 1) * H * HD, alone.data(), rb) == 0, all = memcmp(o.data(), r.data(), o.size() * 4) == 0;
                    fail += !same + !all;
                    printf("  %-14s window %4d: the row alone vs %s %4d %s: %s; all rows vs %s: %s\n", name, window, kind == 0 ? "as one of" : "as the last row of a prefill chunk of", n,
                           kind == 0 ? "decode rows" : "rows", same ? "bit-identical" : "DIFFERENT", family ? "the flash serial form 16/8" : "ref", all ? "bit-identical" : "DIFFERENT");
                }
        }
    printf("\nMUSE_ATTN_BENCH %s  [gpu %s]\n", fail ? "FAILED (an identity does not hold)" : "DONE (every fast output bit-identical to ref; flash bit-identical within itself)", smi().c_str());
    return fail ? 1 : 0;
}
