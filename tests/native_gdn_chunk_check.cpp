// Chunked delta rule on the GPU against the token-by-token rule, on the real checkpoint: the same prompt is
// evaluated in slot 0 token by token (runs) and in slot 1 with chunks of C tokens; then both continue greedily.
// Compared: logits after the prompt (largest difference, top-1, KL), the next 48 greedy tokens, and the time of
// the prompt evaluation.
//   native_gdn_chunk_check <model.gguf> <tokens file> [--lengths 512,2048] [--chunks 16,32] [--run 1024]
#include "housho/native/cuda/model.h"
#include "housho/native/gguf.h"

#include <cuda_profiler_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

using namespace housho::native;
using namespace housho::native::cuda;


static std::vector<int> ints(const std::string & l) {
    std::vector<int> v;
    size_t i = 0;
    while (i < l.size()) { v.push_back(atoi(l.c_str() + i)); i = l.find(',', i); if (i == std::string::npos) break; ++i; }
    return v;
}

int main(int argc, char ** argv) {
    if (argc < 3) return 2;
    std::vector<int> lengths{512, 2048}, chunks{16, 32};
    int run = 1024;
    std::string save_ref, load_ref;      // logits after the prompt of the sequential path, per length (float32-state run -> float16-state run)
    for (int i = 3; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--lengths") lengths = ints(argv[i + 1]);
        else if (a == "--chunks") chunks = ints(argv[i + 1]);
        else if (a == "--run") run = atoi(argv[i + 1]);
        else if (a == "--save-ref") save_ref = argv[i + 1];
        else if (a == "--load-ref") load_ref = argv[i + 1];
    }
    std::vector<int32_t> toks;
    {
        std::ifstream f(argv[2]);
        int t;
        while (f >> t) toks.push_back(t);
    }
    if (toks.empty()) return 2;
    auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    int bad = 0;
    try {
        Gguf g(argv[1]);
        const int Lmax = *std::max_element(lengths.begin(), lengths.end());
        EngineOptions eo;
        eo.max_tokens = run;
        eo.n_slots = 2;
        eo.max_positions = Lmax + 128;
        eo.kv_pages = 2 * ((Lmax + 128 + 63) / 64 + 4);
        eo.max_outputs = 2;
        QwenGpu gpu(g, eo);
        const int V = gpu.config().n_vocab;
        std::printf("state stored as %s; run length %d\n", gpu.state_is_f16() ? "float16" : "float32", run);
        auto prefill = [&](int slot, int L, std::vector<float> * logits, std::vector<int32_t> * cont) {
            std::vector<int32_t> am;
            gpu.synchronize();
            const double t0 = now();
            for (int at = 0; at < L;) {
                const int n = std::min(run, L - at);
                std::vector<int32_t> t(n);
                std::vector<int> s(n, slot);
                std::vector<char> w(n, 0);
                for (int i = 0; i < n; ++i) t[i] = toks[(at + i) % toks.size()];
                w[n - 1] = 1;
                gpu.decode(t, s, w, &am, at + n == L ? logits : nullptr);
                at += n;
            }
            gpu.synchronize();
            const double dt = now() - t0;
            cont->clear();
            std::vector<int32_t> cur{am.back()};
            for (int i = 0; i < 48; ++i) {
                cont->push_back(cur[0]);
                std::vector<int32_t> nx;
                gpu.step(cur, {slot}, &nx);
                cur = nx;
            }
            return dt;
        };
        for (int L : lengths) {
            std::vector<float> la, lb;
            std::vector<int32_t> ca, cb;
            set_gdn_chunk(0);
            prefill(0, std::min(L, 256), &la, &ca);              // warm-up
            gpu.release(0);
            const double ta = prefill(0, L, &la, &ca);
            gpu.release(0);
            std::printf("RESULT length %d sequential %.2f s %.0f tok/s\n", L, ta, L / ta);
            auto cmp = [&](const float * a, const float * b, double * mx, double * kl, bool * top) {
                double za = 0, zb = 0, ma = -1e30, mb = -1e30;
                int ia = 0, ib = 0;
                *mx = 0;
                for (int i = 0; i < V; ++i) {
                    *mx = std::max(*mx, (double) std::fabs(a[i] - b[i]));
                    if (a[i] > ma) ma = a[i], ia = i;
                    if (b[i] > mb) mb = b[i], ib = i;
                }
                for (int i = 0; i < V; ++i) za += std::exp(a[i] - ma), zb += std::exp(b[i] - mb);
                *kl = 0;
                for (int i = 0; i < V; ++i) {
                    const double pa = std::exp(a[i] - ma) / za, pb = std::exp(b[i] - mb) / zb;
                    if (pa > 1e-12) *kl += pa * std::log(pa / std::max(pb, 1e-300));
                }
                *top = ia == ib;
            };
            std::vector<float> ref;
            if (!save_ref.empty()) {
                std::ofstream f(save_ref + "." + std::to_string(L), std::ios::binary);
                f.write((const char *) (la.data() + la.size() - V), (std::streamsize) V * sizeof(float));
            }
            if (!load_ref.empty()) {
                std::ifstream f(load_ref + "." + std::to_string(L), std::ios::binary);
                ref.resize(V);
                f.read((char *) ref.data(), (std::streamsize) V * sizeof(float));
                double mx, kl; bool top;
                cmp(ref.data(), la.data() + la.size() - V, &mx, &kl, &top);
                std::printf("RESULT length %d sequential vs float32-state reference: logit_max_diff %.4g kl %.3g top1_equal %d\n", L, mx, kl, top);
            }
            for (int C : chunks) {
                set_gdn_chunk(C);
                const double tb = prefill(1, L, &lb, &cb);
                gpu.release(1);
                set_gdn_chunk(0);
                const float * a = la.data() + la.size() - V, * b = lb.data() + lb.size() - V;
                double mx = 0, za = 0, zb = 0, ma = -1e30, mb = -1e30;
                int ia = 0, ib = 0;
                for (int i = 0; i < V; ++i) {
                    mx = std::max(mx, (double) std::fabs(a[i] - b[i]));
                    if (a[i] > ma) ma = a[i], ia = i;
                    if (b[i] > mb) mb = b[i], ib = i;
                }
                for (int i = 0; i < V; ++i) za += std::exp(a[i] - ma), zb += std::exp(b[i] - mb);
                double kl = 0;
                for (int i = 0; i < V; ++i) {
                    const double pa = std::exp(a[i] - ma) / za, pb = std::exp(b[i] - mb) / zb;
                    if (pa > 1e-12) kl += pa * std::log(pa / std::max(pb, 1e-300));
                }
                int same = 0;
                while (same < 48 && ca[same] == cb[same]) same++;
                const bool ok = ia == ib && kl < 1e-3;
                bad += !ok;
                if (!ref.empty()) {
                    double mx2, kl2; bool top2;
                    cmp(ref.data(), b, &mx2, &kl2, &top2);
                    std::printf("RESULT length %d chunk %d vs float32-state reference: logit_max_diff %.4g kl %.3g top1_equal %d\n", L, C, mx2, kl2, top2);
                }
                std::printf("RESULT length %d chunk %d %.2f s %.0f tok/s speedup %.2f logit_max_diff %.4g kl %.3g top1_equal %d greedy_equal %d/48 %s\n", L, C, tb, L / tb,
                            ta / tb, mx, kl, ia == ib, same, ok ? "ok" : "DIFFERENT");
            }
        }
    } catch (const std::exception & e) {
        std::printf("FAILED %s\n", e.what());
        return 1;
    }
    return bad != 0;
}
