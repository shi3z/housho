// Microbenchmark and check of the linear-layer kernel families on real tensors of the Muse GGUF.
//   scalar    q4k_matmul_f32 (cuda/q4k.h): float32 products, the validated family
//   cublas    yardstick only: weights expanded to float16 once (not timed), cublasGemmEx on float16 operands
//   tc        q4k_tc_matmul_tiled (cuda/q4k_tc.h): codes decoded on the fly into mma.sync; every tiling
// For T in {1 .. 1024}: best time of a call, effective TFLOPS (2 * n_in * n_out * T / time), GB/s of weight bytes
// (tc and scalar: stored Q4_K bytes x passes over the matrix; cublas: the float16 matrix once).
// Checks: error against a float64 reference (activations as given, and activations rounded to float16), bit identity
// of a token's result across T, across indexes in the batch and across tilings. Exit status 1 on a tc failure.
//   muse_gemm_bench model.gguf [--dispatch] [tensor ...]     --dispatch: tc only as q4k_tc_matmul chooses its tiling
#include "housho/native/cuda/q4k.h"
#include "housho/native/cuda/q4k_tc.h"
#include "housho/native/q4k.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

using namespace housho::native;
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

static int g_fail = 0;
static bool g_probe = false;    // --probe: timing experiments on two tilings
static bool g_stream = false;   // --stream: only the read-pattern test
static bool g_quick = false;    // --dispatch: only scalar, cublas and the production dispatch of tc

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
static int temperature() { return atoi(smi().c_str()); }
static void cool_wait(int limit, int max_s) {
    const double t0 = now();
    while (temperature() > limit && now() - t0 < max_s) sleep(5);
    printf("  [gpu %s after waiting %.0f s for <= %d C]\n", smi().c_str(), now() - t0, limit);
}

// float32 -> float16 bits, round to nearest even
static uint16_t f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000;
    x &= 0x7fffffff;
    if (x >= 0x7f800000) return (uint16_t) (sign | 0x7c00 | (x > 0x7f800000 ? 0x200 : 0));
    if (x >= 0x477ff000) return (uint16_t) (sign | 0x7c00);
    if (x < 0x33000001) return (uint16_t) sign;
    const int e = (int) (x >> 23) - 127;
    const uint32_t m = (x & 0x7fffff) | 0x800000;
    if (e < -14) {
        const int shift = 13 + (-14 - e);
        uint32_t h = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1))) ++h;
        return (uint16_t) (sign | h);
    }
    uint32_t h = ((uint32_t) (e + 15) << 10) | ((m >> 13) & 0x3ff);
    const uint32_t rem = m & 0x1fff;
    if (rem > 0x1000 || (rem == 0x1000 && (h & 1))) ++h;
    return (uint16_t) (sign | h);
}

// activation of token r, column c: depends on (r, c) only. Roughly normal, unit variance.
static float act(uint32_t r, uint32_t c) {
    uint64_t z = ((uint64_t) r << 32 | c) + 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z ^= z >> 31;
    double s = 0;
    for (int i = 0; i < 4; ++i) s += (double) ((z >> (16 * i)) & 0xffff) / 65536.0 - 0.5;
    return (float) (s * 1.7320508);
}

static const int kTmax = 1024;
static const int kTs[] = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024};

struct Variant {
    int kind;       // 0 scalar, 1 cublas, 2 tc
    TcTiling tl;
    std::string name;
    int segs = 0;   // tc: column segments of the sum; 0 = the family's (q4k_tc_segments)
    int t_min = 1, t_max = 1024;
};

static void bench_matrix(const Gguf & g, const std::string & name, cublasHandle_t cb) {
    const GTensor & t = g.get(name);
    Q4KMat m = q4k_upload(t);
    CK(cudaDeviceSynchronize());
    const int rows = m.rows, cols = m.cols;
    const long bad_blocks = q4k_tc_nonuniform(m);
    printf("\n==== %s: Q4_K [%d -> %d], %.1f MB as stored; blocks not of the one-scale form: %ld\n", name.c_str(), cols, rows, m.bytes / 1e6, bad_blocks);
    if (bad_blocks) {
        printf("  FAIL tc kernels do not apply\n");
        ++g_fail;
        q4k_free(m);
        return;
    }
    std::vector<float> W((size_t) rows * cols);
#pragma omp parallel for
    for (int r = 0; r < rows; ++r) q4k_dequant_row(t.data + (size_t) r * m.row_bytes(), cols, &W[(size_t) r * cols]);
    std::vector<float> X((size_t) kTmax * cols);
#pragma omp parallel for
    for (int r = 0; r < kTmax; ++r)
        for (int c = 0; c < cols; ++c) X[(size_t) r * cols + c] = act(r, c);
    // float64 references for some tokens: activations as given (f) and rounded to float16 (h)
    const std::vector<int> ref_tok = {0, 1, 5, 31, 64, 255, 700, 1023};
    std::vector<int> ref_index(kTmax, -1);
    for (size_t i = 0; i < ref_tok.size(); ++i) ref_index[ref_tok[i]] = (int) i;
    std::vector<double> Rh(ref_tok.size() * (size_t) rows), Rf(Rh.size()), rms_f(ref_tok.size());
    for (size_t i = 0; i < ref_tok.size(); ++i) {
        std::vector<double> xh(cols), xf(cols);
        for (int c = 0; c < cols; ++c) {
            xf[c] = (double) X[(size_t) ref_tok[i] * cols + c];
            xh[c] = (double) q4k_f16(f32_to_f16(X[(size_t) ref_tok[i] * cols + c]));
        }
        double sf = 0;
#pragma omp parallel for reduction(+ : sf)
        for (int o = 0; o < rows; ++o) {
            const float * w = &W[(size_t) o * cols];
            double a = 0, b = 0;
            for (int c = 0; c < cols; ++c) a += (double) w[c] * xh[c], b += (double) w[c] * xf[c];
            Rh[i * rows + o] = a, Rf[i * rows + o] = b;
            sf += b * b;
        }
        rms_f[i] = std::sqrt(sf / rows);
    }
    std::vector<float>().swap(W);

    float *d_x, *d_xb, *d_y;
    void *d_wh, *d_yh;
    CK(cudaMalloc(&d_x, X.size() * 4));
    CK(cudaMalloc(&d_xb, X.size() * 4));
    CK(cudaMalloc(&d_y, (size_t) kTmax * rows * 4));
    CK(cudaMalloc(&d_yh, (size_t) kTmax * rows * 2));
    CK(cudaMalloc(&d_wh, (size_t) rows * cols * 2));
    CK(cudaMemcpy(d_x, X.data(), X.size() * 4, cudaMemcpyHostToDevice));
    q4k_expand_fp16(m, d_wh);
    TcIn in = q4k_tc_in_alloc(kTmax, cols), inb = q4k_tc_in_alloc(kTmax, cols);
    q4k_tc_prep(d_x, kTmax, in);
    CK(cudaDeviceSynchronize());
    // which result type cuBLAS accepts for float16 operands
    int cb_c32 = 1;
    {
        const float one = 1.0f, zero = 0.0f;
        cublasStatus_t st = cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, rows, 1, cols, &one, d_wh, CUDA_R_16F, cols, in.xh, CUDA_R_16F, cols, &zero, d_y, CUDA_R_32F, rows,
                                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) cb_c32 = 0;
        CK(cudaDeviceSynchronize());
        printf("  cublasGemmEx float16 x float16, compute 32F: result type %s\n", cb_c32 ? "float32" : "float16 (float32 result refused)");
    }
    // one call; x: device float32 [T][cols], pin: its prepared form
    auto call = [&](const Variant & v, const float * x, const TcIn & pin, int T) {
        if (v.kind == 0) q4k_matmul_f32(m, x, T, d_y);
        else if (v.kind == 2 && v.tl.nb == 0) {      // the production dispatch, on the stored blocks or the tile layout
            Q4KMat mt = m;
            if (v.tl.repacked) mt.tiles = const_cast<uint32_t *>(v.tl.repacked), mt.blocks = nullptr;
            q4k_tc_matmul(mt, pin, T, d_y);
        }
        else if (v.kind == 2) q4k_tc_matmul_tiled(m, pin, T, d_y, v.tl, v.segs);
        else {
            const float one = 1.0f, zero = 0.0f;
            cublasStatus_t st = cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, rows, T, cols, &one, d_wh, CUDA_R_16F, cols, pin.xh, CUDA_R_16F, cols, &zero, cb_c32 ? (void *) d_y : d_yh,
                                             cb_c32 ? CUDA_R_32F : CUDA_R_16F, rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (st != CUBLAS_STATUS_SUCCESS) {
                fprintf(stderr, "cublasGemmEx failed: %d\n", (int) st);
                exit(1);
            }
        }
    };
    auto fetch = [&](const Variant & v, int T) {
        std::vector<float> y((size_t) T * rows);
        if (v.kind == 1 && !cb_c32) {
            std::vector<uint16_t> h(y.size());
            CK(cudaMemcpy(h.data(), d_yh, h.size() * 2, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < h.size(); ++i) y[i] = q4k_f16(h[i]);
        } else CK(cudaMemcpy(y.data(), d_y, y.size() * 4, cudaMemcpyDeviceToHost));
        return y;
    };
    // the first T tokens; best time of a call
    auto run_prefix = [&](const Variant & v, int T, double * ms) {
        CK(cudaMemset(d_y, 0xff, (size_t) T * rows * 4));
        call(v, d_x, in, T);                // warm-up, and the result that is checked
        CK(cudaDeviceSynchronize());
        std::vector<float> y = fetch(v, T);
        if (ms) {
            double best = 1e30, spent = 0;
            for (int i = 0; i < 40 && (i < 3 || spent < 0.12); ++i) {
                const double t0 = now();
                call(v, d_x, in, T);
                CK(cudaDeviceSynchronize());
                const double dt = now() - t0;
                best = std::min(best, dt), spent += dt;
            }
            *ms = best * 1e3;
        }
        return y;
    };
    // a batch whose i-th token is activation row idx[i]
    auto run_idx = [&](const Variant & v, const std::vector<int> & idx) {
        const int T = (int) idx.size();
        std::vector<float> b((size_t) T * cols);
        for (int i = 0; i < T; ++i) memcpy(&b[(size_t) i * cols], &X[(size_t) idx[i] * cols], (size_t) cols * 4);
        CK(cudaMemcpy(d_xb, b.data(), b.size() * 4, cudaMemcpyHostToDevice));
        q4k_tc_prep(d_xb, T, inb);
        CK(cudaMemset(d_y, 0xff, (size_t) T * rows * 4));
        call(v, d_xb, inb, T);
        CK(cudaDeviceSynchronize());
        return fetch(v, T);
    };
    struct Err {
        double max_f = 0, rms_f = 0, max_h = 0, rms_h = 0;
        long n = 0, nonfinite = 0;
    };
    auto errors = [&](const std::vector<float> & y, int T) {
        Err e;
        double sf = 0, sh = 0, sr = 0;
        for (int r = 0; r < T; ++r) {
            if (ref_index[r] < 0) continue;
            const size_t i = ref_index[r];
            for (int o = 0; o < rows; ++o) {
                const float v = y[(size_t) r * rows + o];
                if (!std::isfinite(v)) { ++e.nonfinite; continue; }
                const double ef = (double) v - Rf[i * rows + o], eh = (double) v - Rh[i * rows + o];
                e.max_f = std::max(e.max_f, std::fabs(ef) / rms_f[i]), e.max_h = std::max(e.max_h, std::fabs(eh) / rms_f[i]);
                sf += ef * ef, sh += eh * eh, sr += Rf[i * rows + o] * Rf[i * rows + o];
                ++e.n;
            }
        }
        e.rms_f = std::sqrt(sf / sr), e.rms_h = std::sqrt(sh / sr);
        return e;
    };

    // the experimental repacked layout
    size_t rp_bytes = 0;
    CK(cudaDeviceSynchronize());
    const double t_rp = now();
    uint32_t * d_rp = q4k_tc_repack(m, &rp_bytes);
    CK(cudaDeviceSynchronize());
    printf("  repacked layout (rp): %.1f MB (stored blocks %.1f MB), built on the GPU in %.2f ms\n", rp_bytes / 1e6, m.bytes / 1e6, (now() - t_rp) * 1e3);
    const int S0 = q4k_tc_segments(cols);
    printf("  column segments of the tc sum for this row length: %d (of %d super-blocks)\n", S0, cols / 256);
    std::vector<Variant> vars;
    vars.push_back({0, {}, "scalar"});
    vars.push_back({1, {}, "cublas16"});
    // name: d = activations from global memory, s1 / s2 = staged, sp = one warp per column segment; nb token groups
    // per warp; pf super-blocks read ahead; S = segments if not the family's
    auto tc = [&](int nb, int wpb, int stage, int split, int pf, int segs, int t_min, int t_max) {
        Variant v;
        v.kind = 2, v.tl.nb = nb, v.tl.wpb = wpb, v.tl.stage = stage, v.tl.split = split, v.tl.pf = pf, v.segs = segs;
        v.t_min = t_min, v.t_max = t_max;
        v.name = std::string(split == 2 ? "terms" : split ? "sp" : stage == 3 ? "big" : stage == 2 ? "s2" : stage ? "s1" : "d") + "/nb" + std::to_string(nb) +
                 (stage == 3 || split == 2 ? "/w" + std::to_string(wpb) : "/pf" + std::to_string(pf)) + (segs ? "/S" + std::to_string(segs) : "");
        return v;
    };
    if (!g_quick) {
        // few tokens
        for (int pf : {0, 1, 2, 4}) vars.push_back(tc(1, 4, 0, 0, pf, 0, 1, 64));
        // block terms by several warps per row tile (default arithmetic)
        for (int w : {2, 4, 6, 13, 16})
            if (w <= cols / 256) {
                vars.push_back(tc(1, w, 0, 2, 1, 0, 1, 16)), vars.push_back(tc(2, w, 0, 2, 1, 0, 8, 32));
                for (int nbv : {1, 2}) {    // codes by arithmetic
                    Variant v = tc(nbv, w, 0, 2, 1, 0, nbv == 1 ? 1 : 8, nbv == 1 ? 64 : 128);
                    v.tl.var = 1, v.name += "/a";
                    vars.push_back(v);
                }
            }
        // experimental arithmetic with column segments (other bits; each compared with its own T = 1024 result)
        const int SX = q4k_tc_segments_split(cols);
        if (SX > 1) {
            for (int pf : {1, 2}) vars.push_back(tc(1, 8, 0, 1, pf, SX, 1, 64));
            vars.push_back(tc(2, 8, 0, 1, 1, SX, 8, 128));
            vars.push_back(tc(4, 8, 0, 1, 1, SX, 16, 256));
            vars.push_back(tc(8, 8, 0, 1, 1, SX, 32, 1024));
        }
        for (int pf : {1, 2}) vars.push_back(tc(2, 4, 0, 0, pf, 0, 8, 128));
        // many tokens
        for (int pf : {1, 2}) vars.push_back(tc(4, 4, 0, 0, pf, 0, 16, 256));
        vars.push_back(tc(4, 8, 1, 0, 1, 0, 32, 256));
        vars.push_back(tc(4, 8, 2, 0, 1, 0, 32, 256));
        for (int pf : {0, 1}) vars.push_back(tc(8, 4, 0, 0, pf, 0, 32, 1024));
        vars.push_back(tc(8, 8, 1, 0, 1, 0, 32, 1024));
        vars.push_back(tc(8, 8, 2, 0, 1, 0, 32, 1024));
        vars.push_back(tc(16, 4, 0, 0, 1, 0, 64, 1024));
        vars.push_back(tc(16, 8, 2, 0, 1, 0, 64, 1024));
        // the large tiling (rows and activations of a super-block in shared memory, asynchronous copies)
        for (int w : {8}) vars.push_back(tc(4, w, 3, 0, 1, 0, 16, 256));
        for (int w : {8, 12, 16}) vars.push_back(tc(8, w, 3, 0, 1, 0, 32, 1024));
        // (the grid order with the blocks of the same rows as neighbours: measured, no gain; TcTiling::order)
        // the large tiling with the codes converted by arithmetic
        for (int w : {8}) {
            Variant v = tc(4, w, 3, 0, 1, 0, 16, 256);
            v.tl.var = 1, v.name += "/a";
            vars.push_back(v);
        }
        for (int w : {8, 12, 16}) {
            Variant v = tc(8, w, 3, 0, 1, 0, 32, 1024);
            v.tl.var = 1, v.name += "/a";
            vars.push_back(v);
        }
        // block terms and the large tiling on the tile layout (codes by arithmetic)
        for (int w : {1, 2, 4, 6, 13, 16})
            if (w <= cols / 256)
                for (int nbv : {1, 2}) {
                    Variant v = tc(nbv, w, 0, 2, 1, 0, nbv == 1 ? 1 : 8, nbv == 1 ? 64 : 128);
                    v.tl.var = 1, v.tl.repacked = d_rp, v.name += "/a/rp";
                    vars.push_back(v);
                }
        {
            Variant v = tc(4, 8, 3, 0, 1, 0, 16, 256);
            v.tl.var = 1, v.tl.repacked = d_rp, v.name += "/a/rp";
            vars.push_back(v);
        }
        for (int w : {8, 12, 16}) {
            Variant v = tc(8, w, 3, 0, 1, 0, 32, 1024);
            v.tl.var = 1, v.tl.repacked = d_rp, v.name += "/a/rp";
            vars.push_back(v);
        }
        // the same tilings reading the repacked layout
        {
            const size_t n0 = vars.size();
            for (size_t i = 2; i < n0; ++i) {
                const Variant & o = vars[i];
                if (o.segs || o.tl.stage == 3 || o.tl.split == 2 || o.tl.repacked || !((o.tl.nb == 1 && o.tl.pf == 2) || (o.tl.nb == 2 && o.tl.pf == 1) || (o.tl.nb == 4 && (o.tl.stage == 2 || o.tl.pf == 2)) || (o.tl.nb >= 8 && o.tl.pf == 1 && o.tl.stage != 1)))
                    continue;
                Variant v = o;
                v.tl.repacked = d_rp, v.name += "/rp";
                vars.push_back(v);
            }
        }
        // where the time goes (results are wrong by construction, not checked): without the reads of the activations
        // after the first super-block (x), of the code words (w), of both
        if (g_probe) {
            vars.resize(2);
            // large tiling: codes by arithmetic (/a: correct, checked), then experiments: no conversion of the codes
            // (-dec), one activation load per 8 mma (-xl), no copies (-cp), all three (only mma and the frame)
            for (int w : {8, 12, 16}) {
                Variant v = tc(8, w, 3, 0, 1, 0, 64, 1024);
                if (w == 16) vars.push_back(v);
                v.tl.var = 1, v.name += "/a";
                vars.push_back(v);
            }
            for (int w : {8}) {
                Variant v = tc(4, w, 3, 0, 1, 0, 32, 64);
                v.tl.var = 1, v.name += "/a";
                vars.push_back(v);
            }
            // tile layout: 16 warps, the same with two barriers, 20 warps
            for (int k = 0; k < 5; ++k) {       // (21 warps: the launch is refused)
                static const int ws[5] = {16, 16, 18, 20, 20};
                Variant v = tc(8, ws[k], 3, 0, 1, 0, 64, 1024);
                const bool two = k == 1 || k == 4;
                v.tl.var = two ? 17 : 1, v.tl.repacked = d_rp, v.name += two ? "/a/rp/2bar" : "/a/rp";
                vars.push_back(v);
            }
            // two row tiles per warp; more warps
            for (int k = 0; k < 4; ++k) {
                Variant v = tc(8, k == 2 ? 10 : k == 3 ? 20 : 8, 3, 0, 1, 0, 64, 1024);
                v.tl.var = k > 0, v.tl.rt = k == 3 ? 1 : 2;
                v.name = std::string(k == 3 ? "big" : "big2") + "/nb8/w" + std::to_string(v.tl.wpb) + (k > 0 ? "/a" : "");
                vars.push_back(v);
            }
            {
                Variant v = tc(8, 16, 3, 0, 1, 0, 64, 1024);
                v.tl.var = 17, v.name += "/a/2bar";
                vars.push_back(v);
            }
            for (int var : {2, 4, 8, 9, 14}) {
                Variant v = tc(8, 16, 3, 0, 1, 0, 256, 1024);
                v.tl.var = var, v.tl.dbg = 4;
                v.name += var == 2 ? " -dec" : var == 4 ? " -xl" : var == 8 ? " -cp" : var == 9 ? "/a -cp" : " -dec-xl-cp";
                vars.push_back(v);
            }
            {
                Variant v = tc(8, 8, 3, 0, 1, 0, 256, 1024);
                v.tl.var = 14, v.tl.dbg = 4, v.name += " -dec-xl-cp";
                vars.push_back(v);
            }
        }
    } else {
        Variant v;
        v.kind = 2, v.name = "tc (dispatch)";
        vars.push_back(v);
        v.tl.repacked = d_rp, v.name = "tc (disp/tile)";
        vars.push_back(v);
    }
    auto wanted = [](const Variant & v, int T) { return v.kind != 2 || (T >= v.t_min && T <= v.t_max); };

    // prepared form: time per T
    printf("  q4k_tc_prep (float32 -> float16 + block sums), ms per call:");
    for (int T : kTs) {
        double best = 1e30;
        for (int i = 0; i < 5; ++i) {
            const double t0 = now();
            q4k_tc_prep(d_x, T, inb);
            CK(cudaDeviceSynchronize());
            best = std::min(best, now() - t0);
        }
        printf(" T%d %.3f", T, best * 1e3);
    }
    printf("\n");
    q4k_tc_prep(d_x, kTmax, in);
    CK(cudaDeviceSynchronize());

    // the reference result of an arithmetic (S): one tiling at T = 1024
    std::vector<std::pair<int, std::vector<float>>> fulls;
    auto full_of = [&](int segs) -> const std::vector<float> & {
        for (auto & f : fulls)
            if (f.first == segs) return f.second;
        fulls.emplace_back(segs, run_prefix(tc(8, 4, 0, 0, 0, segs, 1, 1024), kTmax, nullptr));
        return fulls.back().second;
    };
    fulls.reserve(8);
    const std::vector<float> full_tc = full_of(0), full_sc = run_prefix(vars[0], kTmax, nullptr), full_cb = run_prefix(vars[1], kTmax, nullptr);
    {
        const Err a = errors(full_sc, kTmax), b = errors(full_tc, kTmax), c = errors(full_cb, kTmax);
        printf("  accuracy against float64 (%ld values of %zu tokens; error / RMS of the reference result):\n", a.n, ref_tok.size());
        printf("    scalar    vs float32 activations: rms %.3e max %.3e\n", a.rms_f, a.max_f);
        printf("    tc        vs float32 activations: rms %.3e max %.3e | vs float16-rounded activations: rms %.3e max %.3e%s\n", b.rms_f, b.max_f, b.rms_h, b.max_h,
               b.nonfinite ? "  NON-FINITE VALUES" : "");
        printf("    cublas16  vs float32 activations: rms %.3e max %.3e | vs float16-rounded activations: rms %.3e max %.3e\n", c.rms_f, c.max_f, c.rms_h, c.max_h);
        double s2 = 0, r2 = 0, mx = 0;
        for (size_t i = 0; i < full_tc.size(); ++i) {
            const double e = (double) full_tc[i] - full_sc[i];
            s2 += e * e, r2 += (double) full_sc[i] * full_sc[i], mx = std::max(mx, std::fabs(e));
        }
        printf("    tc vs scalar over all %d tokens: rms difference / rms %.3e, max abs %.3e (result rms %.3f)\n", kTmax, std::sqrt(s2 / r2), mx, std::sqrt(r2 / full_tc.size()));
        if (b.nonfinite || !(b.rms_f < 1e-3) || !(b.max_f < 1e-2)) printf("  FAIL tc error out of range\n"), ++g_fail;
    }

    cool_wait(68, 600);
    printf("  %-16s %5s %10s %9s %9s %7s  %s\n", "variant", "T", "ms", "TFLOPS", "GB/s", "passes", "rows bit-identical to the variant family's T=1024 result");
    for (const Variant & v : vars) {
        const std::string before = smi();
        const std::vector<int> Ts = g_quick ? std::vector<int>{1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 1024} : std::vector<int>(std::begin(kTs), std::end(kTs));
        for (int T : Ts) {
            if (!wanted(v, T)) continue;
            double ms = 0;
            const std::vector<float> y = run_prefix(v, T, &ms);
            const std::vector<float> & full = v.kind == 0 ? full_sc : v.kind == 1 ? full_cb : full_of(v.segs);
            long diff = 0;
            for (int r = 0; r < T; ++r) diff += memcmp(&y[(size_t) r * rows], &full[(size_t) r * rows], (size_t) rows * 4) != 0;
            Q4KMat mt = m;
            if (v.kind == 2 && v.tl.repacked) mt.tiles = const_cast<uint32_t *>(v.tl.repacked);
            const TcTiling dt = q4k_tc_default_tiling(mt, T);
            const int vnb = v.kind == 2 ? (v.tl.nb ? v.tl.nb : dt.nb) : 1;
            const long passes = v.kind == 0 ? (T > 8 ? (T + 7) / 8 : 1) : v.kind == 1 ? 1 : (T + vnb * 8 - 1) / (vnb * 8);
            const double bytes = v.kind == 1 ? (double) rows * cols * 2 : (double) (v.tl.repacked ? rp_bytes : m.bytes) * passes;
            printf("  %-16s %5d %10.4f %9.2f %9.1f %7ld  %s", v.name.c_str(), T, ms, 2.0 * rows * cols * T / (ms * 1e-3) / 1e12, bytes / (ms * 1e-3) / 1e9, passes,
                   v.tl.dbg ? "(timing experiment)" : diff ? "NO: " : "yes");
            if (v.kind == 2 && !v.tl.nb) printf("  [%s nb%d w%d]", dt.stage == 3 ? "big" : dt.split == 2 ? "terms" : dt.stage ? "staged" : "direct", dt.nb, dt.wpb);
            if (diff && !v.tl.dbg) printf("%ld of %d rows differ", diff, T);
            printf("\n");
            if (diff && v.kind != 1 && !v.tl.dbg) printf("  FAIL %s T %d: batch dependence\n", v.name.c_str(), T), ++g_fail;
        }
        printf("  [%s: gpu before %s, after %s]\n", v.name.c_str(), before.c_str(), smi().c_str());
        if (temperature() > 76) cool_wait(68, 300);
    }
    // a token at other indexes of other batches
    {
        std::vector<int> rev(257);
        for (int i = 0; i < 257; ++i) rev[i] = 256 - i;
        const std::vector<int> sc = {1000, 3, 500, 77, 1023, 8, 9}, sc2 = {700, 64, 5, 255, 31, 1, 0, 1023, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13};
        for (const Variant & v : vars) {
            if (v.kind == 1) continue;
            if (v.kind == 2 && (v.segs || v.tl.dbg)) continue;
            if (g_probe) continue;
            if (v.kind == 0 && !g_quick) continue;
            const std::vector<float> & full = v.kind == 0 ? full_sc : full_tc;
            long bad = 0, bad2 = 0, bad3 = 0, bad4 = 0;
            const std::vector<float> y = run_idx(v, rev);
            for (int i = 0; i < 257; ++i) bad += memcmp(&y[(size_t) i * rows], &full[(size_t) rev[i] * rows], (size_t) rows * 4) != 0;
            const std::vector<float> y2 = run_idx(v, sc);
            for (size_t i = 0; i < sc.size(); ++i) bad2 += memcmp(&y2[i * rows], &full[(size_t) sc[i] * rows], (size_t) rows * 4) != 0;
            const std::vector<float> y4 = run_idx(v, sc2);
            for (size_t i = 0; i < sc2.size(); ++i) bad4 += memcmp(&y4[i * rows], &full[(size_t) sc2[i] * rows], (size_t) rows * 4) != 0;
            for (int r : {5, 6, 7, 8, 9, 31, 33, 256, 257, 700, 1000, 1023}) {
                const std::vector<float> y3 = run_idx(v, std::vector<int>{r});
                bad3 += memcmp(y3.data(), &full[(size_t) r * rows], (size_t) rows * 4) != 0;
            }
            printf("  %-14s other indexes: reversed batch of 257: %ld tokens differ; scattered 7: %ld; scattered 19: %ld; 12 tokens alone: %ld\n", v.name.c_str(), bad, bad2, bad4, bad3);
            if (bad || bad2 || bad3 || bad4) printf("  FAIL %s: a token's result depends on its batch\n", v.name.c_str()), ++g_fail;
        }
    }
    printf("  [gpu at the end of the matrix: %s]\n", smi().c_str());
    q4k_tc_in_free(in);
    q4k_tc_in_free(inb);
    CK(cudaFree(d_x));
    CK(cudaFree(d_xb));
    CK(cudaFree(d_y));
    CK(cudaFree(d_yh));
    CK(cudaFree(d_wh));
    CK(cudaFree(d_rp));
    q4k_free(m);
}

// ---- --stream: how fast the device delivers the weights for a few tokens, by pattern of the reads (no arithmetic)
// MODE 0: the reads of the tc kernels on the stored blocks (per lane and super-block 20 words of 4 bytes; a warp
//         instruction reads 8 pieces of 16 bytes, in 8 rows); MODE 1: a tile's super-block as 544 consecutive words,
//         a warp instruction reads 32 consecutive words; MODE 2: the same region read with 16-byte loads (a warp
//         instruction reads 512 consecutive bytes). P warps per row tile, each a range of super-blocks.
template <int MODE> __global__ void stream_k(const uint32_t * w, int nb, uint32_t * out) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, P = blockDim.x >> 5;
    const int gid = lane >> 2, tid = lane & 3;
    const int b0 = (int) ((long) warp * nb / P), b1 = (int) ((long) (warp + 1) * nb / P);
    uint32_t acc = 0;
    if (MODE == 0) {
        const uint32_t * wa = w + (size_t) (blockIdx.x * 16 + gid) * nb * 36, * wb = wa + (size_t) 8 * nb * 36;
        for (int b = b0; b < b1; ++b) {
            const uint32_t * pa = wa + b * 36, * pb = wb + b * 36;
            for (int ch = 0; ch < 8; ++ch) acc ^= pa[4 + ch * 4 + tid] ^ pb[4 + ch * 4 + tid];
            acc ^= pa[0] ^ pa[2] ^ pb[0] ^ pb[2];
        }
    } else if (MODE == 1) {
        const uint32_t * t = w + (size_t) blockIdx.x * nb * 544;
        for (int b = b0; b < b1; ++b)
            for (int k = 0; k < 17; ++k) acc ^= t[(size_t) b * 544 + k * 32 + lane];
    } else {
        const uint4 * t = (const uint4 *) (w + (size_t) blockIdx.x * nb * 544);
        for (int b = b0; b < b1; ++b) {
            for (int k = 0; k < 4; ++k) {
                const uint4 v = t[(size_t) b * 136 + k * 32 + lane];
                acc ^= v.x ^ v.y ^ v.z ^ v.w;
            }
            acc ^= ((const uint32_t *) t)[(size_t) b * 544 + 512 + lane];
        }
    }
    for (int o = 16; o; o >>= 1) acc ^= __shfl_xor_sync(0xffffffffu, acc, o);
    if (!lane) out[blockIdx.x * P + warp] = acc;
}

static void stream_test() {
    printf("\n==== stream: delivery of the weights by read pattern (no arithmetic; an upper bound for few tokens)\n");
    const size_t words = (size_t) 1248 * 26 * 576 + 1024;       // the larger of the two layouts of the largest shape
    uint32_t * d_w = nullptr, * d_o = nullptr;
    CK(cudaMalloc(&d_w, words * 4));
    CK(cudaMalloc(&d_o, 1248 * 32 * 4));
    CK(cudaMemset(d_w, 0x5a, words * 4));
    cool_wait(68, 600);
    struct Shape { const char * name; int tiles, nb; };
    for (const Shape sh : {Shape{"19968 x 6656 (ffn_up, ffn_gate)", 1248, 26}, Shape{"6656 x 19968 (ffn_down)", 416, 78}, Shape{"4096 x 6656 (attn_q, attn_gate)", 256, 26}, Shape{"6656 x 4096 (attn_output)", 416, 16}}) {
        printf("  %s  [gpu %s]\n", sh.name, smi().c_str());
        for (int P : {1, 2, 4, 8, 16}) {
            if (P > sh.nb || (long) sh.tiles * P > 24000) continue;
            printf("    %2d warps per row tile (%5d warps):", P, sh.tiles * P);
            for (int mode = 0; mode < 3; ++mode) {
                double best = 1e30;
                for (int i = 0; i < 30; ++i) {
                    const double t0 = now();
                    if (mode == 0) stream_k<0><<<sh.tiles, P * 32>>>(d_w, sh.nb, d_o);
                    else if (mode == 1) stream_k<1><<<sh.tiles, P * 32>>>(d_w, sh.nb, d_o);
                    else stream_k<2><<<sh.tiles, P * 32>>>(d_w, sh.nb, d_o);
                    CK(cudaDeviceSynchronize());
                    best = std::min(best, now() - t0);
                }
                const double bytes = (double) sh.tiles * sh.nb * (mode == 0 ? 2304 : 2176);
                printf("  %s %.4f ms %6.0f GB/s", mode == 0 ? "stored blocks" : mode == 1 ? "| tile layout, 4-byte loads" : "| tile layout, 16-byte loads", best * 1e3, bytes / best / 1e9);
            }
            printf("\n");
        }
    }
    printf("  [gpu %s]\n", smi().c_str());
    CK(cudaFree(d_w));
    CK(cudaFree(d_o));
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: muse_gemm_bench model.gguf [tensor ...]\n");
        return 2;
    }
    setvbuf(stdout, nullptr, _IOLBF, 0);
    try {
        Gguf g(argv[1]);
        std::vector<std::string> names;
        for (int i = 2; i < argc; ++i) {
            if (std::string(argv[i]) == "--dispatch") g_quick = true;
            else if (std::string(argv[i]) == "--probe") g_probe = true;
            else if (std::string(argv[i]) == "--stream") g_stream = true;
            else names.push_back(argv[i]);
        }
        if (g_stream) stream_test();
        if (names.empty() && !g_stream) names = {"blk.0.ffn_up.weight", "blk.0.ffn_down.weight", "blk.0.attn_q.weight", "blk.0.attn_output.weight"};
        cublasHandle_t cb;
        if (cublasCreate(&cb) != CUBLAS_STATUS_SUCCESS) {
            fprintf(stderr, "cublasCreate failed\n");
            return 1;
        }
        printf("gpu at start: %s (temperature C, SM clock, memory used on the device incl. other processes)\n", smi().c_str());
        for (const auto & n : names) bench_matrix(g, n, cb);
        cublasDestroy(cb);
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    printf("\nMUSE_GEMM_BENCH %s (%d failure%s)\n", g_fail ? "FAILED" : "OK", g_fail, g_fail == 1 ? "" : "s");
    return g_fail ? 1 : 0;
}
