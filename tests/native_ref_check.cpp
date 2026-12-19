// Native scalar reference (src/native) against the patched llama.cpp reference backend.
//
// Both evaluate the same random token string one token at a time. Compared per position:
// the wide residual after every layer ("l_last-N" in the backend graph) and the logits.
// The backend is used here as a numerical reference only.
//
//   HOUSHO_KV_PAGED=1 HOUSHO_QSA_EXACT_BLOCKS=1 CUDA_VISIBLE_DEVICES= \
//       native_ref_check tiny.gguf [--tokens N] [--seed S] [--tol X]
//
// With those two variables the backend attends to whole blocks plus the tail, which is the
// rule the native code implements; without them it adds up to r-1 single positions chosen
// among equal scores by an unspecified order, and long contexts differ slightly.

#include "housho/native/qwen38.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace housho::native;

namespace {
std::map<std::string, std::vector<float>> g_cap;
bool cb_eval(struct ggml_tensor * t, bool ask, void *) {
    const char * name = ggml_get_name(t);
    static const std::string dbg_sfx = getenv("NRC_DEBUG_LAYER") ? std::string("-") + getenv("NRC_DEBUG_LAYER") : std::string();
    const size_t nl = name ? strlen(name) : 0;
    const bool dbg = !dbg_sfx.empty() && nl > dbg_sfx.size() && dbg_sfx == name + nl - dbg_sfx.size();
    const bool want = name && (dbg || strncmp(name, "ffn_moe_", 8) == 0 || strncmp(name, "ffn_out", 7) == 0 || strncmp(name, "ffn_inp", 7) == 0 ||strncmp(name, "l_last-", 7) == 0 || strncmp(name, "indexer_top_k-", 14) == 0 ||
                               strncmp(name, "indexer_score-", 14) == 0 || strncmp(name, "ffn_moe_topk-", 13) == 0);
    if (ask) return want;
    if (want && ggml_is_contiguous(t)) {
        std::vector<float> v(ggml_nelements(t));
        if (t->type == GGML_TYPE_F32) {
            ggml_backend_tensor_get(t, v.data(), 0, v.size() * sizeof(float));
        } else if (t->type == GGML_TYPE_I32) {
            std::vector<int32_t> iv(v.size());
            ggml_backend_tensor_get(t, iv.data(), 0, iv.size() * sizeof(int32_t));
            for (size_t i = 0; i < v.size(); ++i) v[i] = (float) iv[i];
        } else {
            return true;
        }
        g_cap[name] = std::move(v);
    }
    return true;
}
} // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s model.gguf [--tokens N] [--seed S] [--tol X] [--lowest-first]\n", argv[0]);
        return 2;
    }
    int N = 64, seed = 1;
    double tol = 2e-3;
    int debug_layer = -1;
    bool teacher = false, per_layer = false, lowest_first = false, verbose = false, f16 = true; // the backend caches in float16
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&] { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--tokens") N = atoi(next());
        else if (a == "--seed") seed = atoi(next());
        else if (a == "--tol") tol = atof(next());
        else if (a == "--lowest-first") lowest_first = true;
        else if (a == "-v") verbose = true;
        else if (a == "--per-layer") per_layer = true;
        else if (a == "--teacher") teacher = true;
        else if (a == "--debug-layer") debug_layer = atoi(next());
        else if (a == "--backend-rounding") QwenRef::emulate_backend_rounding(true);
        else if (a == "--f32-cache") f16 = false;
    }

    QwenRef ref(argv[1]);
    const QwenConfig & c = ref.config();
    if (lowest_first) ref.tail_fill = TailFill::LowestFirst;
    ref.f16_cache = f16;
    printf("native: %s\n", c.describe().c_str());

    llama_log_set([](ggml_log_level lvl, const char * text, void *) {
        if (lvl >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
    }, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 2;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = N + 64;
    cp.n_batch = 512;
    cp.n_seq_max = 1;
    cp.kv_unified = true;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.n_threads = 4;
    cp.n_threads_batch = 4;
    cp.cb_eval = cb_eval;
    llama_context * ctx = llama_init_from_model(model, cp);

    std::mt19937 rng(seed);
    QwenState st = ref.new_state();
    std::vector<float> logits(c.n_vocab);
    QwenTrace trace;

    double worst_logit = 0, worst_hidden = 0, worst_gdn = 0, worst_attn = 0, worst_ple = 0;
    int n_expert_sets = 0, expert_diff = 0;
    int bad = 0, top1_same = 0, first_bad_pos = -1, first_bad_layer = -1;
    for (int p = 0; p < N; ++p) {
        const llama_token tok = 2 + (llama_token) (rng() % (c.n_vocab - 2));

        llama_batch b = llama_batch_init(1, 0, 1);
        b.token[0] = tok;
        b.pos[0] = p;
        b.n_seq_id[0] = 1;
        b.seq_id[0][0] = 0;
        b.logits[0] = 1;
        b.n_tokens = 1;
        g_cap.clear();
        if (llama_decode(ctx, b) != 0) {
            fprintf(stderr, "reference decode failed\n");
            return 2;
        }
        llama_batch_free(b);
        const float * rl = llama_get_logits_ith(ctx, 0);

        std::vector<std::vector<float>> forced(c.n_layer);
        if (teacher)
            for (int il = 0; il < c.n_layer; ++il) {
                auto it = g_cap.find("l_last-" + std::to_string(il));
                if (it != g_cap.end()) forced[il] = it->second;
            }
        trace.teacher = teacher ? &forced : nullptr;
        trace.debug_layer = debug_layer;
        trace.debug.clear();
        ref.step(st, tok, logits.data(), &trace);

        double dl = 0;
        int ia = 0, ib = 0;
        for (int i = 0; i < c.n_vocab; ++i) {
            dl = std::max(dl, (double) std::fabs(logits[i] - rl[i]));
            if (logits[i] > logits[ia]) ia = i;
            if (rl[i] > rl[ib]) ib = i;
        }
        if (!(dl == dl)) dl = 1e30;
        top1_same += ia == ib;
        int layer_bad = -1;
        double dh_max = 0;
        for (int il = 0; il < c.n_layer; ++il) {
            auto it = g_cap.find("l_last-" + std::to_string(il));
            if (it == g_cap.end() || it->second.size() != trace.hidden[il].size()) continue;
            double dh = 0, scale = 0;
            for (size_t i = 0; i < it->second.size(); ++i) {
                dh = std::max(dh, (double) std::fabs(it->second[i] - trace.hidden[il][i]));
                scale = std::max(scale, (double) std::fabs(it->second[i]));
            }
            dh /= std::max(scale, 1e-9);
            dh_max = std::max(dh_max, dh);
            (c.is_recurrent[il] ? worst_gdn : worst_attn) = std::max(c.is_recurrent[il] ? worst_gdn : worst_attn, dh);
            if (c.is_ple[il]) worst_ple = std::max(worst_ple, dh);
            if (per_layer) printf("  pos %d layer %2d (%s): hidden rel diff %.3e\n", p, il, c.is_recurrent[il] ? "gdn " : "attn", dh);
            if (dh > tol && layer_bad < 0) layer_bad = il;
        }
        for (int il = 0; il < c.n_layer; ++il) {
            auto it = g_cap.find("ffn_moe_topk-" + std::to_string(il));
            if (it == g_cap.end()) continue;
            std::vector<int> a(trace.experts[il]), b2(it->second.begin(), it->second.end());
            std::sort(a.begin(), a.end());
            std::sort(b2.begin(), b2.end());
            n_expert_sets++;
            if (a != b2) {
                expert_diff++;
                if (per_layer) printf("  pos %d layer %d: expert sets differ\n", p, il);
            }
        }
        if (debug_layer >= 0) {
            const std::string sfx = "-" + std::to_string(debug_layer);
            for (auto & [nm, v] : g_cap)
                if (false) {
                    double mx = 0;
                    for (float x : v) mx = std::max(mx, (double) std::fabs(x));
                    printf("  backend %-28s n=%zu max|x|=%.4g\n", nm.c_str(), v.size(), mx);
                }
            // every native intermediate against every backend tensor of the same size
            if (const char * dp = getenv("NRC_DUMP")) {
                FILE * f = fopen(dp, "wb");
                fwrite(trace.debug["mix_in"].data(), sizeof(float), trace.debug["mix_in"].size(), f);
                fclose(f);
            }
            for (auto & [nn, nv] : trace.debug) {
                if (nn.find(':') != std::string::npos) continue;
                std::string best = "(no backend tensor of this size)";
                double bd = 1e30, mx = 0;
                for (float x : nv) mx = std::max(mx, (double) std::fabs(x));
                for (auto & [bn, bv] : g_cap) {
                    if (bv.size() != nv.size() || bn.compare(bn.size() - sfx.size(), sfx.size(), sfx) != 0) continue;
                    double dd = 0;
                    for (size_t j = 0; j < nv.size(); ++j) dd = std::max(dd, (double) std::fabs(nv[j] - bv[j]));
                    if (dd < bd) { bd = dd; best = bn; }
                }
                printf("  native %-16s max %.3e  closest backend tensor %-28s max|d|=%.3e\n", nn.c_str(), mx, best.c_str(), bd);
                if (g_cap.count(best)) {
                    auto & bv = g_cap[best];
                    int cnt = 0;
                    std::string where;
                    for (size_t j = 0; j < nv.size(); ++j)
                        if (std::fabs(nv[j] - bv[j]) > 1e-5 * mx) {
                            if (cnt++ < 12) where += " " + std::to_string(j);
                        }
                    if (nn == "gdn_qkv") {
                        printf("      first values  native :");
                        for (int j = 0; j < 6; ++j) printf(" %.7f", nv[j]);
                        printf("\n      first values  backend:");
                        for (int j = 0; j < 6; ++j) printf(" %.7f", bv[j]);
                        printf("\n");
                    }
                    printf("      %d of %zu elements differ by more than 1e-5 of the maximum; first:%s\n", cnt, nv.size(), where.c_str());
                }
            }
            auto topk = g_cap.find("ffn_moe_topk" + sfx);
            auto cmp = [&](const char * bname, const char * nname, int width) {
                auto it = g_cap.find(std::string(bname) + sfx);
                if (it == g_cap.end() || topk == g_cap.end()) return;
                for (size_t i = 0; i < topk->second.size(); ++i) {
                    const int e = (int) topk->second[i];
                    auto nt = trace.debug.find(std::string(nname) + ":" + std::to_string(e));
                    if (nt == trace.debug.end()) { printf("  %s expert %d not chosen natively\n", nname, e); continue; }
                    double dmax = 0, mx = 0;
                    for (int j = 0; j < width; ++j) {
                        dmax = std::max(dmax, (double) std::fabs(it->second[i * width + j] - nt->second[j]));
                        mx = std::max(mx, (double) std::fabs(nt->second[j]));
                    }
                    printf("  %-8s expert %3d: max|d|=%.3e of max %.3e\n", nname, e, dmax, mx);
                }
            };
            cmp("ffn_moe_up", "up", c.n_ff_exp);
            cmp("ffn_moe_up", "up_f32", c.n_ff_exp);
            cmp("ffn_moe_up", "up_q8_0", c.n_ff_exp);
            cmp("ffn_moe_up", "up_q8_k", c.n_ff_exp);
            cmp("ffn_moe_up", "up_bf16", c.n_ff_exp);
            cmp("ffn_moe_gate", "gate", c.n_ff_exp);
            cmp("ffn_moe_down", "down", c.n_embd);
            auto rl2 = g_cap.find("ffn_moe_logits" + sfx);
            if (rl2 != g_cap.end()) {
                double dmax = 0;
                for (int j = 0; j < c.n_expert; ++j) dmax = std::max(dmax, (double) std::fabs(rl2->second[j] - trace.debug["router_logits"][j]));
                printf("  router logits: max|d|=%.3e\n", dmax);
            }
            auto mo = g_cap.find("ffn_moe_out" + sfx);
            if (mo != g_cap.end()) {
                double dmax = 0, mx = 0;
                for (int j = 0; j < c.n_embd; ++j) {
                    dmax = std::max(dmax, (double) std::fabs(mo->second[j] - trace.debug["moe_out"][j]));
                    mx = std::max(mx, (double) std::fabs(mo->second[j]));
                }
                printf("  moe_out: max|d|=%.3e of max %.3e\n", dmax, mx);
            }
        }
        worst_logit = std::max(worst_logit, dl);
        worst_hidden = std::max(worst_hidden, dh_max);
        const bool is_bad = dl > tol || layer_bad >= 0;
        if (is_bad) {
            bad++;
            if (first_bad_pos < 0) {
                first_bad_pos = p;
                first_bad_layer = layer_bad;
            }
        }
        if (verbose || (is_bad && bad <= 5))
            printf("pos %3d: logits max|d|=%.3e  hidden rel max=%.3e  first layer over tol=%d\n", p, dl, dh_max, layer_bad);
        if (is_bad && bad <= 2 && layer_bad >= 0 && !c.is_recurrent[layer_bad]) {
            // the positions each side attended to, and the block scores of the backend
            auto tk = g_cap.find("indexer_top_k-" + std::to_string(layer_bad));
            printf("    native  attends:");
            for (int x : trace.attended[layer_bad]) printf(" %d", x);
            printf("\n    backend top-k  :");
            if (tk != g_cap.end()) {
                std::vector<int> v(tk->second.begin(), tk->second.end());
                std::sort(v.begin(), v.end());
                for (int x : v) printf(" %d", x);
            }
            auto sc = g_cap.find("indexer_score-" + std::to_string(layer_bad));
            printf("\n    backend block scores:");
            if (sc != g_cap.end())
                for (size_t i = 0; i < sc->second.size() && i < 12; ++i) printf(" %.4f", sc->second[i]);
            printf("\n    native  block scores:");
            for (float x : trace.scores[layer_bad]) printf(" %.4f", x);
            printf("\n");
        }
    }
    printf("\n%d tokens: logits max|d|=%.3e, hidden relative max=%.3e, top-1 equal %d/%d, positions over tol %d", N, worst_logit, worst_hidden,
           top1_same, N, bad);
    if (first_bad_pos >= 0) printf(" (first at position %d, layer %d)", first_bad_pos, first_bad_layer);
    printf("\nexpert sets that differ: %d of %d", expert_diff, n_expert_sets);
    printf("\nworst per-layer relative difference: delta-net layers %.3e, attention layers %.3e, PLE layer %.3e%s", worst_gdn, worst_attn, worst_ple,
           teacher ? " (teacher forced: each layer starts from the backend's residual)" : "");
    printf("\nstate of the sequence after %d tokens: %.1f KiB\n%s\n", N, st.bytes() / 1024.0, bad == 0 ? "NATIVE REFERENCE MATCHES" : "MISMATCH");
    llama_free(ctx);
    llama_model_free(model);
    return bad == 0 ? 0 : 1;
}
