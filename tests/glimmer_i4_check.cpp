// INT4 weight format and kernels: quantiser, dequantiser and the fused GEMM against an independent host decode of the
// stored codes (exact arithmetic in double), for random weights. No checkpoint needed.
//   CUDA_VISIBLE_DEVICES=4 glimmer_i4_check
#include "housho/native/cuda/glimmer_i4.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

using namespace housho::native::cuda;

namespace {

void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

uint16_t to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7FFF + ((u >> 16) & 1);     // round to nearest even
    return (uint16_t) (u >> 16);
}
float from_bf16(uint16_t v) {
    uint32_t u = (uint32_t) v << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
float from_half(uint16_t h) {
    const int s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    float f = e == 0 ? std::ldexp((float) m, -24) : std::ldexp((float) (m + 1024), e - 25);
    return s ? -f : f;
}

// The stored layout, decoded on the host without using any device code: W[row][col] = (code - zero) * scale
struct Decoded {
    std::vector<float> w;     // exact (code - zero) * scale in float
};

Decoded decode(const I4Matrix & m) {
    const int KB = m.in / 64, NG = m.in / m.group;
    std::vector<uint32_t> q((size_t) m.out * m.in / 8);
    const size_t groups = (size_t) (m.out / 16) * NG * 16;
    std::vector<uint16_t> sc(groups);
    std::vector<uint8_t> zr(groups);
    ck(cudaMemcpy(q.data(), m.q, q.size() * 4, cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(sc.data(), m.scale, groups * 2, cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(zr.data(), m.zero, groups, cudaMemcpyDeviceToHost), "copy");
    Decoded d;
    d.w.assign((size_t) m.out * m.in, 0.f);
    for (int rs = 0; rs < m.out / 16; ++rs)
        for (int kb = 0; kb < KB; ++kb)
            for (int lane = 0; lane < 32; ++lane)
                for (int ks = 0; ks < 4; ++ks) {
                    const uint32_t word = q[(((size_t) rs * KB + kb) * 32 + lane) * 4 + ks];
                    const int g = lane / 4, t = lane % 4;
                    for (int reg = 0; reg < 4; ++reg)
                        for (int e = 0; e < 2; ++e) {
                            const int half = reg % 2, hi = reg / 2;
                            const int row = rs * 16 + half * 8 + g, col = kb * 64 + ks * 16 + hi * 8 + 2 * t + e;
                            const int code = (word >> (4 * reg + 16 * e)) & 15;
                            const size_t at = ((size_t) rs * NG + col / m.group) * 16 + half * 8 + g;
                            d.w[(size_t) row * m.in + col] = (float) (code - zr[at]) * from_half(sc[at]);
                        }
                }
    return d;
}

int bad = 0;
void report(const char * what, double v, double limit) {
    const bool ok = v <= limit;
    printf("  %-46s %.3e  %s\n", what, v, ok ? "ok" : "FAIL");
    bad += !ok;
}

}  // namespace

int main() {
    try {
        std::mt19937 rng(7);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (int group : {128, 64}) {
            const int out = 2048, in = 6656;
            printf("group %d, W %d x %d\n", group, out, in);
            std::vector<uint16_t> wh((size_t) out * in);
            std::vector<float> wf((size_t) out * in);
            for (size_t i = 0; i < wh.size(); ++i) {
                float v = nd(rng) * 0.02f;
                if (rng() % 500 == 0) v *= 8.f;     // outliers
                wh[i] = to_bf16(v);
                wf[i] = from_bf16(wh[i]);
            }
            __nv_bfloat16 * dw;
            ck(cudaMalloc(&dw, wh.size() * 2), "alloc");
            ck(cudaMemcpy(dw, wh.data(), wh.size() * 2, cudaMemcpyHostToDevice), "copy");
            I4Matrix m;
            i4_alloc(m, out, in, group);
            i4_quantize(m, dw, 0);
            ck(cudaDeviceSynchronize(), "quantize");
            const Decoded dec = decode(m);
            double num = 0, den = 0;
            for (size_t i = 0; i < wf.size(); ++i) num += (double) (wf[i] - dec.w[i]) * (wf[i] - dec.w[i]), den += (double) wf[i] * wf[i];
            printf("  quantisation error rel L2 %.4f (%.3f bits per weight stored)\n", std::sqrt(num / den), 8.0 * m.bytes() / ((double) out * in));

            // dequant kernel: bitwise the host decode rounded to bf16
            __nv_bfloat16 * dd;
            ck(cudaMalloc(&dd, wh.size() * 2), "alloc");
            i4_dequant(m, dd, 0);
            std::vector<uint16_t> back(wh.size());
            ck(cudaMemcpy(back.data(), dd, back.size() * 2, cudaMemcpyDeviceToHost), "copy");
            size_t diff = 0;
            for (size_t i = 0; i < back.size(); ++i) diff += back[i] != to_bf16(dec.w[i]);
            report("dequant kernel vs host decode (mismatches)", (double) diff, 0);

            for (int n : {1, 3, 8, 9, 16, 17, 32, 33, 64}) {
                std::vector<uint16_t> xh((size_t) n * in);
                std::vector<float> xf(xh.size());
                for (size_t i = 0; i < xh.size(); ++i) xh[i] = to_bf16(nd(rng)), xf[i] = from_bf16(xh[i]);
                __nv_bfloat16 * dx;
                float * dy;
                ck(cudaMalloc(&dx, xh.size() * 2), "alloc");
                ck(cudaMalloc(&dy, (size_t) n * out * 4), "alloc");
                ck(cudaMemcpy(dx, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice), "copy");
                i4_gemm(m, dx, n, dy, 0);
                std::vector<float> y((size_t) n * out), y2((size_t) n * out);
                ck(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost), "copy");
                i4_gemm(m, dx, n, dy, 0);
                ck(cudaMemcpy(y2.data(), dy, y2.size() * 4, cudaMemcpyDeviceToHost), "copy");
                double e2 = 0, r2 = 0;
                for (int t = 0; t < n; ++t)
                    for (int r = 0; r < out; r += 7) {      // every 7th row keeps the host reference fast
                        double acc = 0;
                        for (int k = 0; k < in; ++k) acc += (double) dec.w[(size_t) r * in + k] * xf[(size_t) t * in + k];
                        const double d = y[(size_t) t * out + r] - acc;
                        e2 += d * d, r2 += acc * acc;
                    }
                char name[96];
                snprintf(name, sizeof name, "fused GEMM n=%d vs exact (rel L2)", n);
                report(name, std::sqrt(e2 / r2), 1e-5);
                report("  same inputs twice (mismatches)", (double) (memcmp(y.data(), y2.data(), y.size() * 4) != 0), 0);
                cudaFree(dx);
                cudaFree(dy);
            }

            if (group == 128) {
                // Speed on the projections of one layer. Each shape is cycled through copies totalling over 150 MB so that
                // the L2 cache holds none of it, as in a real step. The timing does not depend on the values.
                struct Shape { const char * name; int out, in, per_model; };
                const Shape shapes[] = {{"qkvg", 8704, 6656, 52}, {"o_proj", 6656, 4096, 52}, {"gate|up", 39936, 6656, 52},
                                        {"down", 6656, 19968, 52}, {"lm_head", 202048, 6656, 1}};
                cudaEvent_t a, b;
                cudaEventCreate(&a);
                cudaEventCreate(&b);
                __nv_bfloat16 * dx;
                float * dy;
                ck(cudaMalloc(&dx, (size_t) 64 * 19968 * 2), "alloc");
                ck(cudaMemset(dx, 0, (size_t) 64 * 19968 * 2), "memset");
                ck(cudaMalloc(&dy, (size_t) 64 * 202048 * 4), "alloc");
                std::vector<std::vector<I4Matrix>> mats;
                for (const Shape & sh : shapes) {
                    I4Matrix proto;
                    i4_alloc(proto, sh.out, sh.in, 128);
                    const int copies = std::max(1, std::min(8, (int) (150e6 / proto.bytes()) + 1));
                    std::vector<I4Matrix> v{proto};
                    for (int c = 1; c < copies; ++c) {
                        I4Matrix mm;
                        i4_alloc(mm, sh.out, sh.in, 128);
                        v.push_back(mm);
                    }
                    for (auto & mm : v) {
                        ck(cudaMemset(mm.q, 0x5A, (size_t) sh.out * sh.in / 2), "memset");
                        ck(cudaMemset(mm.scale, 0x20, (size_t) (sh.out / 16) * (sh.in / 128) * 16 * 2), "memset");
                        ck(cudaMemset(mm.zero, 8, (size_t) (sh.out / 16) * (sh.in / 128) * 16), "memset");
                    }
                    mats.push_back(v);
                }
                printf("  projections of one step (52 layers + lm_head), weights cold in L2:\n  %-9s", "n");
                for (int n : {1, 8, 16, 32, 64}) printf(" %-12d", n);
                printf("\n  %-9s", "");
                double total_ms[5] = {0, 0, 0, 0, 0};
                for (size_t si = 0; si < mats.size(); ++si) {
                    int col = 0;
                    for (int n : {1, 8, 16, 32, 64}) {
                        const int reps = 24;
                        for (int rep = 0; rep < 3; ++rep) i4_gemm(mats[si][rep % mats[si].size()], dx, n, dy, 0);
                        cudaEventRecord(a);
                        for (int rep = 0; rep < reps; ++rep) i4_gemm(mats[si][rep % mats[si].size()], dx, n, dy, 0);
                        cudaEventRecord(b);
                        cudaEventSynchronize(b);
                        float ms;
                        cudaEventElapsedTime(&ms, a, b);
                        total_ms[col++] += ms / reps * shapes[si].per_model;
                    }
                }
                for (int c = 0; c < 5; ++c) printf("%7.2f ms   ", total_ms[c]);
                printf("\n");
                for (auto & v : mats)
                    for (auto & mm : v) i4_free(mm);
                cudaFree(dx);
                cudaFree(dy);
            }
            cudaFree(dw);
            cudaFree(dd);
            i4_free(m);
        }
        printf(bad ? "FAIL\n" : "OK\n");
        return bad ? 1 : 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
