// Q4_K kernels (src/native/cuda/q4k.cu) on real tensors of the Muse GGUF against the CPU decoder:
//   product     for T in {1, 2, 7, 32, 257, 1024} tokens with deterministic pseudo-random activations, against a
//               float64 reference computed from the CPU-decoded weights (max abs error, max error relative to the
//               RMS of the token's result), and batch invariance: a token's result must be bit-identical whatever
//               the batch size and its index in the batch
//   embedding   rows gathered and decoded on the GPU, bit-equal to the CPU decoder
//   expansion   the matrix as float16, bit-equal to the CPU decoder's float32 rounded to nearest even
// Times are printed for information. Exit status 1 on any failure.
//   muse_q4k_check model.gguf [tensor ...]     default: blk.0.attn_k.weight blk.0.ffn_up.weight blk.0.ffn_down.weight
#include "housho/native/cuda/q4k.h"
#include "housho/native/q4k.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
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
static void fail(const char * fmt, const std::string & a, long b = 0, long c = 0) {
    printf("  FAIL ");
    printf(fmt, a.c_str(), b, c);
    printf("\n");
    ++g_fail;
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

// activation of token r, column c: depends on (r, c) only. Roughly normal, unit variance (sum of 4 uniforms).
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
static const int kBatches[] = {1, 2, 7, 32, 257, 1024};

static void check_matrix(const Gguf & g, const std::string & name) {
    const GTensor & t = g.get(name);
    const double t_up = now();
    Q4KMat m = q4k_upload(t);
    CK(cudaDeviceSynchronize());
    const int rows = m.rows, cols = m.cols;
    printf("\n%s: Q4_K [%d -> %d], %.1f MiB on the GPU as stored (upload %.2f s)\n", name.c_str(), cols, rows, m.bytes / 1048576.0, now() - t_up);
    // CPU decode
    std::vector<float> W((size_t) rows * cols);
#pragma omp parallel for
    for (int r = 0; r < rows; ++r) q4k_dequant_row(t.data + (size_t) r * m.row_bytes(), cols, &W[(size_t) r * cols]);
    {   // the reader's dequantize() is the same decoder
        std::vector<float> a(cols);
        dequantize(t, (uint64_t) (rows - 1) * cols, cols, a.data());
        if (memcmp(a.data(), &W[(size_t) (rows - 1) * cols], (size_t) cols * 4)) fail("%s: Gguf dequantize differs from q4k_dequant_row", name);
    }
    // activations: float32 and float16 (the engine's convention); the float16 reference uses the rounded values
    std::vector<float> X((size_t) kTmax * cols);
    std::vector<uint16_t> Xh(X.size());
#pragma omp parallel for
    for (int r = 0; r < kTmax; ++r)
        for (int c = 0; c < cols; ++c) {
            X[(size_t) r * cols + c] = act(r, c);
            Xh[(size_t) r * cols + c] = f32_to_f16(X[(size_t) r * cols + c]);
        }
    // float64 reference for some tokens
    const std::vector<int> ref_tok = {0, 1, 2, 3, 4, 5, 6, 31, 32, 255, 256, 511, 512, 767, 1022, 1023};
    std::vector<int> ref_index(kTmax, -1);
    for (size_t i = 0; i < ref_tok.size(); ++i) ref_index[ref_tok[i]] = (int) i;
    std::vector<double> Rh(ref_tok.size() * (size_t) rows), Rf(Rh.size());
    std::vector<double> rms_h(ref_tok.size()), rms_f(ref_tok.size());
    for (size_t i = 0; i < ref_tok.size(); ++i) {
        std::vector<double> xh(cols), xf(cols);
        for (int c = 0; c < cols; ++c) xh[c] = (double) q4k_f16(Xh[(size_t) ref_tok[i] * cols + c]), xf[c] = (double) X[(size_t) ref_tok[i] * cols + c];
        double sh = 0, sf = 0;
#pragma omp parallel for reduction(+ : sh, sf)
        for (int o = 0; o < rows; ++o) {
            const float * w = &W[(size_t) o * cols];
            double a = 0, b = 0;
            for (int c = 0; c < cols; ++c) a += (double) w[c] * xh[c], b += (double) w[c] * xf[c];
            Rh[i * rows + o] = a, Rf[i * rows + o] = b;
            sh += a * a, sf += b * b;
        }
        rms_h[i] = std::sqrt(sh / rows), rms_f[i] = std::sqrt(sf / rows);
    }
    void * d_xh;
    float *d_xf, *d_y;
    CK(cudaMalloc(&d_xh, Xh.size() * 2));
    CK(cudaMalloc(&d_xf, X.size() * 4));
    CK(cudaMalloc(&d_y, (size_t) kTmax * rows * 4));
    // run a batch whose i-th token is activation row idx[i]
    auto run = [&](const std::vector<int> & idx, bool f32, double * ms) {
        const int T = (int) idx.size();
        if (f32) {
            std::vector<float> b((size_t) T * cols);
            for (int i = 0; i < T; ++i) memcpy(&b[(size_t) i * cols], &X[(size_t) idx[i] * cols], (size_t) cols * 4);
            CK(cudaMemcpy(d_xf, b.data(), b.size() * 4, cudaMemcpyHostToDevice));
        } else {
            std::vector<uint16_t> b((size_t) T * cols);
            for (int i = 0; i < T; ++i) memcpy(&b[(size_t) i * cols], &Xh[(size_t) idx[i] * cols], (size_t) cols * 2);
            CK(cudaMemcpy(d_xh, b.data(), b.size() * 2, cudaMemcpyHostToDevice));
        }
        CK(cudaMemset(d_y, 0xff, (size_t) T * rows * 4));        // NaN: an unwritten output cannot pass
        CK(cudaDeviceSynchronize());
        const int reps = ms ? (T >= 257 ? 2 : 5) : 1;
        double best = 1e30;
        for (int i = 0; i < reps; ++i) {
            const double t0 = now();
            if (f32) q4k_matmul_f32(m, d_xf, T, d_y);
            else q4k_matmul(m, d_xh, T, d_y);
            CK(cudaDeviceSynchronize());
            best = std::min(best, now() - t0);
        }
        if (ms) *ms = best * 1e3;
        std::vector<float> y((size_t) T * rows);
        CK(cudaMemcpy(y.data(), d_y, y.size() * 4, cudaMemcpyDeviceToHost));
        return y;
    };
    auto iota = [](int n) {
        std::vector<int> v(n);
        for (int i = 0; i < n; ++i) v[i] = i;
        return v;
    };
    for (int f32 = 0; f32 < 2; ++f32) {
        const std::vector<double> & R = f32 ? Rf : Rh;
        const std::vector<double> & rms = f32 ? rms_f : rms_h;
        printf("  activations %s:\n", f32 ? "float32" : "float16 (engine convention)");
        { std::vector<int> one = {0}; run(one, f32, nullptr); }   // warm-up
        std::vector<float> full;                                 // T = 1024: the result every other batch is compared with
        std::vector<std::vector<float>> ys;
        std::vector<double> times;
        const int nB = (int) (sizeof(kBatches) / sizeof(kBatches[0]));
        for (int bi = nB - 1; bi >= 0; --bi) {
            double ms = 0;
            std::vector<float> y = run(iota(kBatches[bi]), f32, &ms);
            if (kBatches[bi] == kTmax) full = y;
            ys.insert(ys.begin(), std::move(y));
            times.insert(times.begin(), ms);
        }
        for (int bi = 0; bi < nB; ++bi) {
            const int T = kBatches[bi];
            const std::vector<float> & y = ys[bi];
            double max_abs = 0, max_rel = 0;
            long nref = 0, nonfinite = 0;
            for (int r = 0; r < T; ++r) {
                if (ref_index[r] < 0) continue;
                ++nref;
                const size_t i = ref_index[r];
                for (int o = 0; o < rows; ++o) {
                    const float v = y[(size_t) r * rows + o];
                    if (!std::isfinite(v)) { ++nonfinite; continue; }
                    const double e = std::fabs((double) v - R[i * rows + o]);
                    max_abs = std::max(max_abs, e), max_rel = std::max(max_rel, e / rms[i]);
                }
            }
            const bool same = memcmp(y.data(), full.data(), (size_t) T * rows * 4) == 0;
            const long passes = T > 8 ? (T + 7) / 8 : 1;
            printf("    T %4d: max abs err %.3e, max err / result RMS %.3e (%ld reference tokens, result RMS %.3f); bit-identical to the T=1024 rows: %s; "
                   "%.3f ms/call, %.2f GB/s of weight bytes (%ld pass%s), %.1f G weight-activation products/s\n",
                   T, max_abs, max_rel, nref, rms[0], same ? "yes" : "NO", times[bi], m.bytes * (double) passes / (times[bi] * 1e-3) / 1e9, passes, passes == 1 ? "" : "es",
                   (double) rows * cols * T / (times[bi] * 1e-3) / 1e9);
            if (nonfinite) fail("%s: %ld non-finite results at T %ld", name, nonfinite, T);
            if (!(max_rel < 1e-4)) fail("%s: error above 1e-4 of the result RMS at T %ld", name, T);
            if (!same) fail("%s: T %ld differs from the same tokens in the batch of 1024", name, T);
        }
        // a token at other indexes of other batches: reversed 257, and a scattered 7
        {
            std::vector<int> rev(257);
            for (int i = 0; i < 257; ++i) rev[i] = 256 - i;
            const std::vector<float> y = run(rev, f32, nullptr);
            long bad = 0;
            for (int i = 0; i < 257; ++i) bad += memcmp(&y[(size_t) i * rows], &full[(size_t) rev[i] * rows], (size_t) rows * 4) != 0;
            const std::vector<int> sc = {1000, 3, 500, 77, 1023, 8, 9};
            const std::vector<float> y2 = run(sc, f32, nullptr);
            long bad2 = 0;
            for (size_t i = 0; i < sc.size(); ++i) bad2 += memcmp(&y2[i * rows], &full[(size_t) sc[i] * rows], (size_t) rows * 4) != 0;
            long bad3 = 0;                                        // each of 12 tokens alone
            for (int r : {5, 6, 7, 8, 9, 31, 33, 256, 257, 700, 1000, 1023}) {
                const std::vector<float> y3 = run(std::vector<int>{r}, f32, nullptr);
                bad3 += memcmp(y3.data(), &full[(size_t) r * rows], (size_t) rows * 4) != 0;
            }
            printf("    batch invariance at other indexes: reversed batch of 257: %ld tokens differ; scattered batch of 7: %ld differ; 12 tokens alone: %ld differ\n", bad, bad2, bad3);
            if (bad || bad2 || bad3) fail("%s: a token's result depends on its batch (%ld + %ld tokens)", name, bad + bad2, bad3);
        }
    }
    // expansion to float16
    {
        void * d_h;
        CK(cudaMalloc(&d_h, (size_t) rows * cols * 2));
        CK(cudaMemset(d_h, 0xff, (size_t) rows * cols * 2));
        CK(cudaDeviceSynchronize());
        const double t0 = now();
        q4k_expand_fp16(m, d_h);
        CK(cudaDeviceSynchronize());
        const double dt = now() - t0;
        std::vector<uint16_t> h((size_t) rows * cols);
        CK(cudaMemcpy(h.data(), d_h, h.size() * 2, cudaMemcpyDeviceToHost));
        long bad = 0, inexact = 0;
#pragma omp parallel for reduction(+ : bad, inexact)
        for (long i = 0; i < (long) h.size(); ++i) {
            const uint16_t e = f32_to_f16(W[i]);
            bad += e != h[i];
            inexact += q4k_f16(e) != W[i];
        }
        printf("  expand to float16: %ld of %zu values differ from round-to-nearest of the CPU decode; %.3f ms (%.2f GB/s of weight bytes); "
               "%ld weights (%.3f%%) are not exact in float16\n", bad, h.size(), dt * 1e3, m.bytes / dt / 1e9, inexact, 100.0 * inexact / h.size());
        if (bad) fail("%s: float16 expansion differs in %ld values", name, bad);
        CK(cudaFree(d_h));
    }
    CK(cudaFree(d_xh));
    CK(cudaFree(d_xf));
    CK(cudaFree(d_y));
    q4k_free(m);
}

static void check_embed(const Gguf & g, const std::string & name) {
    const GTensor & t = g.get(name);
    const double t0 = now();
    Q4KMat m = q4k_upload(t);
    CK(cudaDeviceSynchronize());
    printf("\n%s: Q4_K [%d -> %d], %.1f MiB on the GPU (upload %.2f s)\n", name.c_str(), m.cols, m.rows, m.bytes / 1048576.0, now() - t0);
    const int cols = m.cols;
    std::vector<int32_t> ids = {0, 1, m.rows - 1, m.rows - 2, 200000 % m.rows, 200001 % m.rows, 200008 % m.rows, 12345 % m.rows, 12345 % m.rows, 0};
    uint64_t z = 88172645463325252ull;
    while (ids.size() < 1024) {
        z ^= z << 13, z ^= z >> 7, z ^= z << 17;
        ids.push_back((int32_t) (z % (uint64_t) m.rows));
    }
    const int T = (int) ids.size();
    std::vector<float> ref((size_t) T * cols);
    std::vector<uint8_t> raw((size_t) T * m.row_bytes());
#pragma omp parallel for
    for (int i = 0; i < T; ++i) {
        const uint8_t * src = t.data + (size_t) ids[i] * m.row_bytes();
        q4k_dequant_row(src, cols, &ref[(size_t) i * cols]);
        memcpy(&raw[(size_t) i * m.row_bytes()], src, m.row_bytes());
    }
    int32_t * d_ids;
    float * d_out;
    uint8_t * d_raw;
    CK(cudaMalloc(&d_ids, (size_t) T * 4));
    CK(cudaMalloc(&d_out, (size_t) T * cols * 4));
    CK(cudaMalloc(&d_raw, raw.size()));
    CK(cudaMemcpy(d_ids, ids.data(), (size_t) T * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_raw, raw.data(), raw.size(), cudaMemcpyHostToDevice));
    std::vector<float> out((size_t) T * cols);
    for (int mode = 0; mode < 2; ++mode)
        for (int n : {1, 7, T}) {
            CK(cudaMemset(d_out, 0xff, (size_t) T * cols * 4));
            CK(cudaDeviceSynchronize());
            const double t1 = now();
            if (mode == 0) q4k_embed(m, d_ids, n, d_out);
            else q4k_decode_rows(d_raw, n, cols, d_out);
            CK(cudaDeviceSynchronize());
            const double dt = now() - t1;
            CK(cudaMemcpy(out.data(), d_out, (size_t) n * cols * 4, cudaMemcpyDeviceToHost));
            long bad = 0;
            for (size_t i = 0; i < (size_t) n * cols; ++i) bad += memcmp(&out[i], &ref[i], 4) != 0;
            printf("  %s, %4d rows: %ld of %zu values differ from the CPU decode (bitwise); %.3f ms\n", mode == 0 ? "gather on the GPU (q4k_embed)       " : "rows staged by the host (decode_rows)",
                   n, bad, (size_t) n * cols, dt * 1e3);
            if (bad) fail("%s: embedding rows differ in %ld values", name, bad);
        }
    CK(cudaFree(d_ids));
    CK(cudaFree(d_out));
    CK(cudaFree(d_raw));
    q4k_free(m);
}

int main(int argc, char ** argv) {
    if (argc < 2) return 2;
    try {
        for (uint32_t h = 0; h < 0x10000; ++h) {     // the test's own float16 rounding
            if ((h & 0x7c00) == 0x7c00 && (h & 0x3ff)) continue;
            if (f32_to_f16(q4k_f16((uint16_t) h)) != h) {
                printf("FAIL float16 round trip of 0x%04x\n", h);
                return 1;
            }
        }
        Gguf g(argv[1]);
        std::vector<std::string> names;
        for (int i = 2; i < argc; ++i) names.push_back(argv[i]);
        if (names.empty()) names = {"blk.0.attn_k.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight"};
        cudaDeviceProp p;
        CK(cudaGetDeviceProperties(&p, 0));
        printf("device: %s\n", p.name);
        const double t0 = now();
        for (const std::string & n : names) check_matrix(g, n);
        check_embed(g, "token_embd.weight");
        printf("\n%s (%d failure%s, %.1f s)\n", g_fail ? "MUSE_Q4K_CHECK FAILED" : "MUSE_Q4K_CHECK PASSED", g_fail, g_fail == 1 ? "" : "s", now() - t0);
        return g_fail ? 1 : 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "muse_q4k_check: %s\n", e.what());
        return 1;
    }
}
