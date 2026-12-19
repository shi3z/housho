// One recurrent layer on the GPU against the native CPU reference, with the recurrent
// state carried on the GPU across the positions of a text.
//
// The dump (tests/native_moe_dump --hidden N) holds the residual after each of the first
// N layers at every position. The layer under test gets the reference residual of the
// layer below as input at every position (the token embedding for layer 0) and keeps its
// own state, so the comparison covers the layer's arithmetic and the drift of its state.
//
//   native_cuda_layer_check model.gguf layer dump_prefix tokens.txt
#include "housho/native/cuda/layer.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <set>
#include <string>
#include <vector>

using namespace housho::native;
using namespace housho::native::cuda;

template <class T> static std::vector<T> slurp(const std::string & path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        fprintf(stderr, "cannot read %s\n", path.c_str());
        exit(2);
    }
    std::vector<T> v((size_t) f.tellg() / sizeof(T));
    f.seekg(0);
    f.read((char *) v.data(), v.size() * sizeof(T));
    return v;
}
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
#define CK(x)                                                        \
    do {                                                             \
        cudaError_t e_ = (x);                                        \
        if (e_ != cudaSuccess) {                                     \
            fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); \
            exit(1);                                                 \
        }                                                            \
    } while (0)

int main(int argc, char ** argv) {
    if (argc < 5) return 2;
    const int layer = atoi(argv[2]);
    Gguf g(argv[1]);
    const QwenConfig c = QwenConfig::from(g);
    const int d = c.n_embd, hcd = c.hc_dim(), k = c.n_expert_used;
    std::vector<int32_t> toks;
    {
        std::ifstream f(argv[4]);
        int t;
        while (f >> t) toks.push_back(t);
    }
    const std::string dp = argv[3];
    const auto hidden = slurp<float>(dp + ".hidden");
    const auto experts = slurp<int>(dp + ".experts");
    const size_t per_pos = experts.size() ? (size_t) c.n_layer * k : 0;
    const int N = (int) (experts.size() / per_pos);
    const int n_hidden = (int) (hidden.size() / ((size_t) N * hcd));
    if (layer >= n_hidden) {
        fprintf(stderr, "the dump holds %d layers\n", n_hidden);
        return 2;
    }
    auto ref_after = [&](int p, int il) { return &hidden[((size_t) p * n_hidden + il) * hcd]; };
    // input of the layer at each position
    std::vector<float> in((size_t) N * hcd);
    if (layer == 0) {
        const GTensor & te = g.get("token_embd.weight");
        std::vector<float> e(d);
        for (int p = 0; p < N; ++p) {
            dequantize(te, (uint64_t) toks[p] * d, d, e.data());
            for (int s = 0; s < c.hc; ++s) memcpy(&in[(size_t) p * hcd + (size_t) s * d], e.data(), (size_t) d * 4);
        }
    } else {
        for (int p = 0; p < N; ++p) memcpy(&in[(size_t) p * hcd], ref_after(p, layer - 1), (size_t) hcd * 4);
    }

    double t0 = now();
    RecLayerW w = rec_upload(g, c, layer);
    const int Tmax = 128;
    LayerWs ws = layer_workspace(w, Tmax);
    RecState st = rec_state(w, Tmax);
    printf("layer %d (recurrent): weights %.3f GiB, workspace for %d tokens %.3f GiB, state %.4f GiB per sequence, loaded in %.1f s\n", layer,
           w.bytes / 1073741824.0, Tmax, ws.bytes / 1073741824.0, st.bytes / 1073741824.0 / Tmax, now() - t0);
    printf("%d positions\n", N);

    float * d_res;
    int * d_slots;
    CK(cudaMalloc(&d_res, (size_t) Tmax * hcd * 4));
    CK(cudaMalloc(&d_slots, Tmax * 4));
    auto reset = [&] {
        CK(cudaMemset(st.conv, 0, (size_t) st.n_slots * (w.K - 1) * w.cd() * 4));
        CK(cudaMemset(st.s, 0, (size_t) st.n_slots * w.Hv * w.Sd * w.Sd * 4));
    };
    // one step: token i of the batch is position pos[i] of the text in state slot slot[i]
    auto step = [&](const std::vector<int> & pos, const std::vector<int> & slot, std::vector<float> & out, std::vector<int> * sel) {
        const int T = (int) pos.size();
        std::vector<float> xb((size_t) T * hcd);
        for (int i = 0; i < T; ++i) memcpy(&xb[(size_t) i * hcd], &in[(size_t) pos[i] * hcd], (size_t) hcd * 4);
        CK(cudaMemcpy(d_res, xb.data(), xb.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_slots, slot.data(), (size_t) T * 4, cudaMemcpyHostToDevice));
        rec_forward(w, ws, st, d_slots, d_res, T);
        out.resize((size_t) T * hcd);
        CK(cudaMemcpy(out.data(), d_res, out.size() * 4, cudaMemcpyDeviceToHost));
        if (sel) {
            sel->resize((size_t) T * k);
            CK(cudaMemcpy(sel->data(), ws.moe.sel_e, sel->size() * 4, cudaMemcpyDeviceToHost));
        }
    };

    // ---- 1. the sequence alone, against the reference
    std::vector<std::vector<float>> solo(N);
    std::vector<std::vector<int>> solo_sel(N);
    double worst = 0, sum = 0, worst_same = 0;
    int set_same = 0, worst_pos = 0;
    printf("\n1. sequence alone, residual after the layer against the CPU reference\n");
    for (int p = 0; p < N; ++p) {
        step({p}, {0}, solo[p], &solo_sel[p]);
        const float * r = ref_after(p, layer);
        double rm = 0, e = 0;
        for (int i = 0; i < hcd; ++i) {
            // the change the layer makes is what is compared: the input passes through unchanged
            rm = std::max(rm, (double) std::fabs(r[i] - in[(size_t) p * hcd + i]));
            e = std::max(e, (double) std::fabs(solo[p][i] - r[i]));
        }
        const int * re = &experts[(size_t) p * per_pos + (size_t) layer * k];
        std::set<int> a(solo_sel[p].begin(), solo_sel[p].end()), b(re, re + k);
        const bool same = a == b;
        set_same += same;
        if (e / rm > worst) worst = e / rm, worst_pos = p;
        if (same) worst_same = std::max(worst_same, e / rm);
        sum += e / rm;
        if (p < 4 || p % 16 == 15) printf("   position %3d: max |diff| / max |layer update| = %.2e%s\n", p, e / rm, same ? "" : "  (expert set differs)");
    }
    printf("   all %d positions: mean %.2e, max %.2e (position %d); max where the expert set is the same %.2e\n", N, sum / N, worst, worst_pos, worst_same);
    printf("   expert sets equal to the reference at %d/%d positions\n", set_same, N);

    // ---- 2. batch invariance with state: copies of the sequence in other slots, started at different steps
    reset();
    const int B = 5, lag[B] = {0, 1, 3, 7, 20};
    long cmp = 0, bad = 0;
    for (int stp = 0; stp < N + lag[B - 1]; ++stp) {
        std::vector<int> pos, slot;
        for (int b = B - 1; b >= 0; --b) // batch order is not slot order
            if (stp - lag[b] >= 0 && stp - lag[b] < N) pos.push_back(stp - lag[b]), slot.push_back(3 + 11 * b);
        if (pos.empty()) continue;
        std::vector<float> out;
        std::vector<int> sel;
        step(pos, slot, out, &sel);
        for (size_t i = 0; i < pos.size(); ++i) {
            ++cmp;
            bad += memcmp(&out[i * hcd], solo[pos[i]].data(), (size_t) hcd * 4) != 0 || memcmp(&sel[i * k], solo_sel[pos[i]].data(), (size_t) k * 4) != 0;
        }
    }
    printf("\n2. %d copies of the sequence in different state slots, started 0/1/3/7/20 steps apart and batched together:\n"
           "   %ld token results compared bitwise with the sequence run alone: %ld differ\n", B, cmp, bad);

    // ---- 3. time
    printf("\n3. time of the whole layer (different positions of the text in different slots)\n%7s %10s %10s\n", "tokens", "ms/layer", "us/token");
    for (int T : {1, 2, 4, 8, 16, 32, 64, 128}) {
        std::vector<int> pos(T), slot(T);
        for (int i = 0; i < T; ++i) pos[i] = (int) ((long) i * N / T), slot[i] = i;
        std::vector<float> out;
        step(pos, slot, out, nullptr);
        for (int i = 0; i < 5; ++i) rec_forward(w, ws, st, d_slots, d_res, T);
        CK(cudaDeviceSynchronize());
        const int iters = 100;
        const double ts = now();
        for (int i = 0; i < iters; ++i) rec_forward(w, ws, st, d_slots, d_res, T);
        CK(cudaDeviceSynchronize());
        const double ms = (now() - ts) / iters * 1e3;
        printf("%7d %10.3f %10.1f\n", T, ms, ms * 1e3 / T);
    }
    return bad != 0;
}
