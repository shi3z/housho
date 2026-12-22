// GPU engine for Muse Glimmer 1.5 30B against the official transformers values (scripts/glimmer_ref_dump.py), then
// prefill/decode consistency, a batch of identical sequences, and a rough decode speed.
//   CUDA_VISIBLE_DEVICES=4 glimmer_gpu_check <checkpoint dir> <reference dir> [--bench]
#include "housho/native/cuda/glimmer_gpu.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <fstream>
#include <stdexcept>

using namespace housho::native;
using namespace housho::native::cuda;
using C = GlimmerConfig;

namespace {

template <class T> std::vector<T> read_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path);
    const size_t bytes = (size_t) f.tellg();
    std::vector<T> v(bytes / sizeof(T));
    f.seekg(0);
    f.read((char *) v.data(), (std::streamsize) bytes);
    return v;
}

double rel_l2(const float * a, const float * b, size_t n, double * maxabs = nullptr) {
    double num = 0, den = 0, mx = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = (double) a[i] - b[i];
        num += d * d;
        den += (double) b[i] * b[i];
        mx = std::max(mx, std::fabs(d));
    }
    if (maxabs) *maxabs = mx;
    return std::sqrt(num / std::max(den, 1e-30));
}

int top1(const float * z) {
    int b = 0;
    for (int i = 1; i < C::vocab; ++i)
        if (z[i] > z[b]) b = i;
    return b;
}

int bad = 0;
void check(const char * name, double rel, double limit, double maxabs = -1) {
    const bool ok = rel <= limit;
    if (maxabs >= 0) printf("%-34s rel L2 %.5f  max abs %.4f  %s\n", name, rel, maxabs, ok ? "ok" : "FAIL");
    else printf("%-34s rel L2 %.5f  %s\n", name, rel, ok ? "ok" : "FAIL");
    bad += !ok;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <checkpoint dir> <reference dir> [--bench]\n", argv[0]);
        return 2;
    }
    bool bench = false, q4 = false;
    int group = 128;
    for (int i = 3; i < argc; ++i) {
        if (!strcmp(argv[i], "--bench")) bench = true;
        else if (!strcmp(argv[i], "--int4")) q4 = true;
        else if (!strcmp(argv[i], "--group") && i + 1 < argc) group = atoi(argv[++i]);
    }
    // INT4 weights are not expected to match the official values as closely: the numbers are printed, the limits off
    const double loose = q4 ? 1e9 : 1.0;
    try {
        const std::string ref = argv[2];
        const auto tok32 = read_file<int32_t>(ref + "/tokens.i32");
        const int n = (int) tok32.size();
        const std::vector<int> cap = {0, 3, 4, 25, 50};

        SafeTensors st(argv[1]);
        GlimmerGpu::Options opt;
        opt.device = 0;
        opt.n_seq = 64;
        opt.ctx_max = std::max(2048, n + 64);
        opt.max_tokens = 512;
        opt.int4 = q4;
        opt.group = group;
        const auto t0 = std::chrono::steady_clock::now();
        GlimmerGpu gpu(st, opt);
        printf("loaded in %.1f s, %.2f GB on the GPU\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
               gpu.device_bytes() / 1e9);

        // A: the prompt through the engine in steps of at most max_tokens (one step for a short prompt), compared with
        // the official values. Logits are kept for the last `nref` positions, the residual stream after the captured
        // layers for all positions.
        const auto want = read_file<float>(ref + "/logits.f32");
        const int nref = (int) (want.size() / C::vocab);
        gpu.capture(cap);
        std::vector<float> got_embed, got_logits;
        std::map<int, std::vector<float>> got_layer;
        std::vector<GlimmerItem> items;
        double prefill_ms = 0;
        for (int from = 0; from < n; from += opt.max_tokens) {
            const int to = std::min(n, from + opt.max_tokens);
            items.clear();
            for (int i = from; i < to; ++i) items.push_back({tok32[i], i, 0, i >= n - nref});
            gpu.step(items);
            prefill_ms += gpu.last_step_ms();
            got_embed.insert(got_embed.end(), gpu.captured_embed().begin(), gpu.captured_embed().end());
            for (int l : cap) got_layer[l].insert(got_layer[l].end(), gpu.captured_layer(l).begin(), gpu.captured_layer(l).end());
            got_logits.insert(got_logits.end(), gpu.logits().begin(), gpu.logits().end());
        }
        printf("prefill %d tokens: %.1f ms (%.0f tok/s)\n", n, prefill_ms, n * 1000.0 / prefill_ms);
        check("embed", rel_l2(got_embed.data(), read_file<float>(ref + "/embed.f32").data(), (size_t) n * C::hidden), 0.01 * loose);
        for (int l : cap) {
            const auto w = read_file<float>(ref + "/layer" + std::to_string(l) + ".f32");
            check(("layer" + std::to_string(l)).c_str(), rel_l2(got_layer[l].data(), w.data(), w.size()), 0.06 * loose);
        }
        const float * lg = got_logits.data();
        double mx = 0;
        const double lrel = rel_l2(lg, want.data(), want.size(), &mx);
        check("logits (last positions)", lrel, 0.05 * loose, mx);
        int agree = 0, tie = 0;
        for (int t = 0; t < nref; ++t) {
            const float * a = lg + (size_t) t * C::vocab;
            const float * b = want.data() + (size_t) t * C::vocab;
            const int ia = top1(a), ib = top1(b);
            if (ia == ib) ++agree;
            else if (std::fabs(b[ib] - b[ia]) < 0.25f) ++tie;
        }
        printf("top-1 agrees at %d of %d positions (+%d inside a 0.25 tie)\n", agree, nref, tie);
        bad += (!q4 && agree + tie < nref);
        gpu.capture({});
        if (n > opt.max_tokens) {
            printf(bad ? "FAIL\n" : "OK\n");
            return bad ? 1 : 0;
        }
        const std::vector<float> full_logits = got_logits;

        // Noise floor: the same prompt inside a bigger batch (another sequence next to it) changes the GEMM shapes and
        // so the float32 summation order; the difference of the two runs is what rounding alone gives.
        items.clear();
        for (int i = 0; i < n; ++i) items.push_back({tok32[i], i, 4, true});
        for (int i = 0; i < n; ++i) items.push_back({tok32[(i * 7) % n], i, 5, false});
        gpu.step(items);
        double noise = 0;
        for (int i = 0; i < n; ++i) noise = std::max(noise, rel_l2(&gpu.logits()[(size_t) i * C::vocab], &full_logits[(size_t) i * C::vocab], C::vocab));
        printf("noise floor (same prompt in a batch of %d), worst row   rel L2 %.5f\n", 2 * n, noise);

        // B: prefill m tokens, then decode the rest one at a time (sequence 1); same logits as A
        const int m = n * 3 / 4;
        items.clear();
        for (int i = 0; i < m; ++i) items.push_back({tok32[i], i, 1, false});
        gpu.step(items);
        double worst = 0, sum = 0;
        int flips = 0;
        for (int i = m; i < n; ++i) {
            gpu.step({{tok32[i], i, 1, true}});
            const double r = rel_l2(gpu.logits().data(), &full_logits[(size_t) i * C::vocab], C::vocab);
            printf("  decode pos %d: rel L2 %.5f\n", i, r);
            worst = std::max(worst, r);
            sum += r;
            flips += top1(gpu.logits().data()) != top1(&full_logits[(size_t) i * C::vocab]);
        }
        check("decode vs prefill (worst row)", worst, std::max(0.005, 2.0 * noise) * loose);
        printf("decode vs prefill: mean %.5f, %d top-1 changes of %d\n", sum / (n - m), flips, n - m);

        // C: two identical sequences decoded in one step
        items.clear();
        for (int i = 0; i < m; ++i) items.push_back({tok32[i], i, 2, false});
        gpu.step(items);
        items.clear();
        for (int i = 0; i < m; ++i) items.push_back({tok32[i], i, 3, false});
        gpu.step(items);
        gpu.step({{tok32[m], m, 2, true}, {tok32[m], m, 3, true}});
        check("two identical sequences, one step", rel_l2(gpu.logits().data(), gpu.logits().data() + C::vocab, C::vocab), 1e-3);

        if (bench) {
            printf("\ndecode speed (cache of zeros, positions 100+, time of the GPU work only):\n");
            for (int b : {1, 8, 16, 32, 64}) {
                std::vector<GlimmerItem> it;
                double best = 1e30;
                for (int rep = 0; rep < 8; ++rep) {
                    it.clear();
                    for (int s = 0; s < b; ++s) it.push_back({tok32[0], 100 + rep, s, true});
                    gpu.step(it);
                    if (rep >= 2) best = std::min(best, gpu.last_step_ms());
                }
                printf("  batch %d: %.1f ms/step, %.1f tok/s\n", b, best, b * 1000.0 / best);
            }
        }
        printf(bad ? "FAIL\n" : "OK\n");
        return bad ? 1 : 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
