// One layer (recurrent or attention) on the GPU against the native CPU reference, with
// the recurrent state or the positional rows carried on the GPU across a text.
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
#include <iterator>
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
    // attended positions of the reference for this layer (attention layers only)
    std::vector<std::vector<int>> ref_att(N);
    if (!c.is_recurrent[layer]) {
        std::ifstream fa(dp + ".attended", std::ios::binary);
        for (int p = 0; p < N && fa; ++p)
            for (int il = 0; il < n_hidden; ++il) {
                if (c.is_recurrent[il]) continue;
                int32_t cnt = 0;
                fa.read((char *) &cnt, 4);
                std::vector<int> v(cnt);
                fa.read((char *) v.data(), (size_t) cnt * 4);
                if (il == layer) ref_att[p] = v;
            }
    }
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
    const bool rec = c.is_recurrent[layer];
    const int Tmax = 128;
    RecLayerW rw;
    AttnLayerW aw;
    RecState st;
    AttnWs aws;
    if (rec) rw = rec_upload(g, c, layer), st = rec_state(rw, Tmax);
    else aw = attn_upload(g, c, layer), aws = attn_workspace(aw, Tmax, N);
    const MoeWeights & moe = rec ? rw.moe : aw.moe;
    // per-layer embedding of the layer that has one: rows gathered on the host for every position
    const bool ple = c.is_ple[layer];
    PleW pw;
    PleState pst;
    std::vector<float> emb;
    float * d_emb = nullptr;
    if (ple) {
        pw = ple_upload(g, c, layer);
        pst = ple_state(c, pw, Tmax);
        emb.resize((size_t) N * d);
        for (int p = 0; p < N; ++p) ple_gather(g, c, toks.data(), p, toks[p], p, &emb[(size_t) p * d]);
        CK(cudaMalloc(&d_emb, (size_t) Tmax * d * 4));
        printf("per-layer embedding: %.1f MiB of weights on the GPU, %.2f MiB of history per sequence; table rows gathered on the host\n", pw.bytes / 1048576.0,
               pst.bytes / 1048576.0 / Tmax);
    }
    LayerWs ws = layer_workspace(c, moe, Tmax);
    int n_attn = 0;
    for (int i = 0; i < c.n_layer; ++i) n_attn += !c.is_recurrent[i];
    // pages for every slot at full length, plus spares for copies on write
    const int page_len = 64, pages_per_seq = (N + page_len - 1) / page_len;
    KvManager kv(n_attn, c.head_dim * c.n_head_kv, c.idx_dim, rec ? 1 : std::min(Tmax * pages_per_seq + 64, 4096), Tmax, N, page_len);
    printf("layer %d (%s): weights %.3f GiB, workspace for %d tokens %.3f GiB, loaded in %.1f s\n", layer, rec ? "recurrent" : "attention",
           (rec ? rw.bytes : aw.bytes) / 1073741824.0, Tmax, (ws.bytes + aws.bytes) / 1073741824.0, now() - t0);
    if (rec) printf("recurrent state %.2f MiB per sequence\n", st.bytes / 1048576.0 / Tmax);
    else printf("positional rows %.1f KiB per position for all %d attention layers (float16), page of %d positions %.2f MiB\n",
                kv.page_bytes() / 1024.0 / page_len, n_attn, page_len, kv.page_bytes() / 1048576.0);
    printf("%d positions\n", N);

    float * d_res;
    int *d_slots, *d_pos;
    CK(cudaMalloc(&d_res, (size_t) Tmax * hcd * 4));
    CK(cudaMalloc(&d_slots, Tmax * 4));
    CK(cudaMalloc(&d_pos, Tmax * 4));
    auto reset = [&] {
        if (ple) CK(cudaMemset(pst.hist, 0, (size_t) pst.n_slots * pw.hist * hcd * 4));
        if (rec) {
            CK(cudaMemset(st.conv, 0, (size_t) st.n_slots * (rw.K - 1) * rw.cd() * 4));
            CK(cudaMemset(st.s, 0, (size_t) st.n_slots * rw.Hv * rw.Sd * rw.Sd * 4));
        } else {
            for (int sl = 0; sl < Tmax; ++sl) kv.release(sl);
        }
    };
    int max_pos = 0;
    auto forward = [&](int T) {
        if (rec) rec_forward(rw, ws, st, d_slots, d_res, T);
        else attn_forward(aw, ws, aws, kv.dev(), d_slots, d_pos, d_res, T, max_pos);
    };
    // one step: token i of the batch is position pos[i] of the text in slot slot[i]
    // (src: take the input of another position instead, to make a sequence diverge)
    auto step = [&](const std::vector<int> & pos, const std::vector<int> & slot, std::vector<float> & out, std::vector<int> * sel, const std::vector<int> * src = nullptr) {
        const int T = (int) pos.size();
        std::vector<float> xb((size_t) T * hcd);
        for (int i = 0; i < T; ++i) memcpy(&xb[(size_t) i * hcd], &in[(size_t) (src ? (*src)[i] : pos[i]) * hcd], (size_t) hcd * 4);
        if (!rec)
            for (int i = 0; i < T; ++i) {
                if (kv.length(slot[i]) != pos[i]) {
                    fprintf(stderr, "slot %d is at %d, not %d\n", slot[i], kv.length(slot[i]), pos[i]);
                    exit(1);
                }
                kv.append(slot[i]);
            }
        CK(cudaMemcpy(d_res, xb.data(), xb.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_slots, slot.data(), (size_t) T * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_pos, pos.data(), (size_t) T * 4, cudaMemcpyHostToDevice));
        max_pos = *std::max_element(pos.begin(), pos.end());
        if (ple) {
            std::vector<float> eb((size_t) T * d);
            for (int i = 0; i < T; ++i) memcpy(&eb[(size_t) i * d], &emb[(size_t) pos[i] * d], (size_t) d * 4);
            CK(cudaMemcpy(d_emb, eb.data(), eb.size() * 4, cudaMemcpyHostToDevice));
            ple_forward(pw, c, ws, pst, d_slots, d_emb, d_res, T);
        }
        forward(T);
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
    double worst = 0, sum = 0, worst_same = 0, sum_sel = 0, worst_sel = 0;
    int set_same = 0, worst_pos = 0, att_same = 0, att_cmp = 0, n_sel = 0;
    long att_common = 0, att_total = 0;
    printf("\n1. sequence alone, residual after the layer against the CPU reference\n");
    for (int p = 0; p < N; ++p) {
        step({p}, {0}, solo[p], &solo_sel[p]);
        bool selected = false, att_equal = true;
        if (!rec && !ref_att[p].empty()) {
            int nv = 0;
            CK(cudaMemcpy(&nv, aws.nvis, 4, cudaMemcpyDeviceToHost));
            std::vector<int> vis(nv);
            CK(cudaMemcpy(vis.data(), aws.vis, (size_t) nv * 4, cudaMemcpyDeviceToHost));
            selected = (int) ref_att[p].size() < p + 1;
            att_equal = vis == ref_att[p];
            if (selected) {
                ++att_cmp;
                att_same += att_equal;
                std::vector<int> common;
                std::set_intersection(vis.begin(), vis.end(), ref_att[p].begin(), ref_att[p].end(), std::back_inserter(common));
                att_common += (long) common.size(), att_total += (long) ref_att[p].size();
            }
        }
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
        if (selected) sum_sel += e / rm, worst_sel = std::max(worst_sel, e / rm), ++n_sel;
        if (p < 4 || (N <= 512 ? p % 16 == 15 : p % 256 == 255) || p == N - 1) printf("   position %3d: max |diff| / max |layer update| = %.2e%s\n", p, e / rm, same ? "" : "  (expert set differs)");
    }
    printf("   all %d positions: mean %.2e, max %.2e (position %d); max where the expert set is the same %.2e\n", N, sum / N, worst, worst_pos, worst_same);
    printf("   expert sets equal to the reference at %d/%d positions\n", set_same, N);
    if (att_cmp)
        printf("   block selection (positions beyond the attend-all budget): attended list identical to the reference at %d/%d positions; %ld of %ld attended positions in common (%.4f%%)\n"
               "   error at those positions: mean %.2e, max %.2e\n", att_same, att_cmp, att_common, att_total, 100.0 * att_common / att_total, sum_sel / n_sel, worst_sel);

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

    // ---- 3. fork (attention layers): shared pages, copy on write, isolation
    long fbad = 0, fcmp = 0;
    if (!rec) {
        reset();
        const int F = N > 512 ? N - 200 : std::min(N - 8, 37); // fork inside a page
        std::vector<float> out;
        std::vector<int> sel;
        for (int p = 0; p < F; ++p) step({p}, {0}, out, &sel);
        kv.fork(0, 1);
        kv.fork(0, 2);
        const int shared0 = kv.pages_shared(1), used0 = kv.pages_in_use();
        // slot 1 continues with the same text, slot 2 with other inputs, slot 0 stays where it is until later
        long diverged = 0;
        for (int p = F; p < N; ++p) {
            const std::vector<int> src = {(p * 7 + 3) % N, p}; // slot 2 diverges: other inputs at the same positions
            step({p, p}, {2, 1}, out, &sel, &src);
            ++fcmp;
            fbad += memcmp(&out[(size_t) hcd], solo[p].data(), (size_t) hcd * 4) != 0;
            diverged += memcmp(&out[0], solo[p].data(), (size_t) hcd * 4) != 0;
        }
        const long cow = kv.copies_on_write();
        // the parent continues after both children have written past the fork point
        for (int p = F; p < N; ++p) {
            step({p}, {0}, out, &sel);
            ++fcmp;
            fbad += memcmp(out.data(), solo[p].data(), (size_t) hcd * 4) != 0;
        }
        // nested fork of a child, parent released first
        kv.fork(1, 3);
        kv.release(1);
        kv.release(0);
        kv.release(2);
        const int used1 = kv.pages_in_use();
        kv.release(3);
        printf("\n3. fork at position %d into two children; one child and then the parent continue with the text, the other child with different inputs (%ld of its %d results differ from the text's, as they should):\n"
               "   %ld token results of the first child and the parent compared bitwise with the unforked run: %ld differ\n"
               "   pages shared right after the fork: %d of %d in use; copies on write: %ld; pages held by a nested fork after its ancestors were released: %d; after release: %d\n",
               F, diverged, N - F, fcmp, fbad, shared0, used0, cow, used1, kv.pages_in_use());
    }

    // ---- 4. time
    reset();
    if (!rec && N > 512) {
        // long context: one sequence up to the last position, forked into T slots; the timed call repeats the last position
        std::vector<float> out;
        for (int p = 0; p + 1 < N; ++p) step({p}, {0}, out, nullptr);
        for (int sl = 1; sl < Tmax; ++sl) kv.fork(0, sl);
        printf("\n4. time of the whole layer with %d positions of context per sequence (%d attended)\n%7s %10s %10s\n", N, aw.top_k + (N % aw.ratio), "tokens", "ms/layer", "us/token");
        std::vector<int> pos(Tmax, N - 1), slot(Tmax);
        for (int i = 0; i < Tmax; ++i) slot[i] = i;
        step(pos, slot, out, nullptr);
        for (int T : {1, 8, 32, 64, 128}) {
            for (int i = 0; i < 3; ++i) forward(T);
            CK(cudaDeviceSynchronize());
            const int iters = 30;
            const double ts = now();
            for (int i = 0; i < iters; ++i) forward(T);
            CK(cudaDeviceSynchronize());
            const double ms = (now() - ts) / iters * 1e3;
            printf("%7d %10.3f %10.1f\n", T, ms, ms * 1e3 / T);
        }
        return bad + fbad != 0;
    }
    printf("\n4. time of the whole layer\n%7s %10s %10s\n", "tokens", "ms/layer", "us/token");
    for (int T : {1, 2, 4, 8, 16, 32, 64, 128}) {
        std::vector<int> pos(T), slot(T);
        std::vector<float> out;
        if (rec) {
            for (int i = 0; i < T; ++i) pos[i] = (int) ((long) i * N / T), slot[i] = i;
            step(pos, slot, out, nullptr);
        } else {
            // every slot holds the whole text; the timed call repeats the last position
            for (int sl = (T == 1 ? 0 : T / 2); sl < T; ++sl)
                for (int p = 0; p < N; ++p) step({p}, {sl}, out, nullptr);
            for (int i = 0; i < T; ++i) pos[i] = N - 1, slot[i] = i;
            std::vector<float> xb((size_t) T * hcd);
            for (int i = 0; i < T; ++i) memcpy(&xb[(size_t) i * hcd], &in[(size_t) (N - 1) * hcd], (size_t) hcd * 4);
            CK(cudaMemcpy(d_res, xb.data(), xb.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_slots, slot.data(), (size_t) T * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_pos, pos.data(), (size_t) T * 4, cudaMemcpyHostToDevice));
        }
        for (int i = 0; i < 5; ++i) forward(T);
        CK(cudaDeviceSynchronize());
        const int iters = 100;
        const double ts = now();
        for (int i = 0; i < iters; ++i) forward(T);
        CK(cudaDeviceSynchronize());
        const double ms = (now() - ts) / iters * 1e3;
        printf("%7d %10.3f %10.1f\n", T, ms, ms * 1e3 / T);
    }
    bad += fbad;
    return bad != 0;
}
