// NemoChonk CPU reference (src/native/nemochonk_ref.cpp) against the upstream llama.cpp
// reference build, CPU only. llama.cpp / ggml are linked by this test alone.
//
//   nemochonk_ref_check model.gguf [--ids a,b,c | --text "..."] [--tokens N] [--top-k K]
//                       [--teacher] [--per-layer] [--debug-layer L] [--no-control]
//                       [--skip-float32] [--f16-cache] [--threads T] [--tol X]
//
// Both sides evaluate the same token ids, one token per call. Parts of the output:
//
//   mxfp4      rows of the MXFP4 expert tensors decoded by the native reader and by ggml's
//              decoder, compared bit for bit
//   [A]        native with "backend rounding" against the reference, per position: logits
//              (max abs difference, top-1, top-10 overlap), the residual streams after every
//              layer ("l_out-N" of the reference graph), the experts chosen by every MoE
//              layer. Backend rounding = activations are rounded before each product with
//              stored weights the way the llama.cpp CPU backend does (Q8_0 blocks for Q8_0
//              and MXFP4 weights, bfloat16 for BF16 weights).
//   [B]        native in plain float32 against the reference.
//   [C]        control, native against native: the same run with the token embedding
//              multiplied by 1 + 1e-6. This is the comparison floor: with activations
//              rounded to 8 bits the output is not continuous in its input, a change in the
//              last bits moves a rounding somewhere and the logits by about as much as [A]
//              differs from the reference.
//   [T]        (--teacher) native with backend rounding where every layer starts from the
//              reference's streams and every recurrent layer from the reference's state and
//              convolution window: the difference each single layer adds at each position.
//
// The reference context uses a float32 K/V cache and no flash attention, so that the
// attention itself is computed in float32 on both sides (--f16-cache: the reference's
// default float16 cache, emulated natively).
//
// What this covers: every layer kind, the delta-net state and convolution window across
// positions, the router and the experts, attention over all earlier positions.
// What it does not cover with the model's own top_k = 2048: the indexer selection, which
// the reference skips while the cache is not larger than top_k. --top-k K overrides the
// metadata value on both sides (llama.cpp: kv override of <arch>.attention.indexer.top_k)
// so that the scoring and selection path runs on a short sequence and is compared too.

#include "housho/native/nemochonk.h"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace housho::native;

namespace {

std::map<std::string, std::vector<float>> g_cap;
std::string g_debug_suffix; // "-L": capture every tensor of layer L
bool g_capture_state = false;

bool has_prefix(const char * s, const char * p) { return strncmp(s, p, strlen(p)) == 0; }

bool cb_eval(struct ggml_tensor * t, bool ask, void *) {
    const char * name = ggml_get_name(t);
    bool want = name && (has_prefix(name, "l_out-") || has_prefix(name, "ffn_moe_topk-") || has_prefix(name, "indexer_top_k-") ||
                         has_prefix(name, "indexer_score-"));
    if (name && !want && g_capture_state) want = has_prefix(name, "new_state-") || has_prefix(name, "conv_input-");
    if (name && !want && !g_debug_suffix.empty()) {
        const size_t n = strlen(name);
        want = n > g_debug_suffix.size() && g_debug_suffix == name + n - g_debug_suffix.size();
    }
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

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

std::vector<int> top_n(const float * x, int n_vocab, int n) {
    std::vector<int> idx(n_vocab);
    for (int i = 0; i < n_vocab; ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + n, idx.end(), [&](int a, int b) { return x[a] > x[b] || (x[a] == x[b] && a < b); });
    idx.resize(n);
    return idx;
}

// max |a - b|; NaN anywhere gives infinity
double max_abs_diff(const float * a, const float * b, size_t n) {
    double d = 0;
    for (size_t i = 0; i < n; ++i) {
        const double x = std::fabs((double) a[i] - b[i]);
        if (!(x <= d)) d = x == x ? x : INFINITY;
    }
    return d;
}

void print_memory() {
    FILE * f = fopen("/proc/self/status", "r");
    if (!f) return;
    char line[256];
    printf("memory of this process:");
    while (fgets(line, sizeof(line), f))
        if (has_prefix(line, "VmHWM") || has_prefix(line, "RssAnon") || has_prefix(line, "RssFile")) {
            line[strcspn(line, "\n")] = 0;
            printf("  %s", line);
        }
    printf("\n");
    fclose(f);
}

// Rows of MXFP4 tensors: native decoder against ggml's (type traits to_float). Bit equality.
int check_mxfp4(const Gguf & g, int n_rows) {
    const ggml_type_traits * tt = ggml_get_type_traits(GGML_TYPE_MXFP4);
    if (!tt || !tt->to_float) {
        printf("mxfp4: the reference library has no MXFP4 decoder\n");
        return 1;
    }
    std::mt19937_64 rng(7);
    long rows = 0, elems = 0, bad = 0;
    int tensors = 0;
    for (auto & t : g.tensors()) {
        if (t.type != GType::MXFP4) continue;
        tensors++;
        const uint64_t n_in = t.dim(0), total_rows = t.elements() / n_in;
        std::vector<float> a(n_in), b(n_in);
        for (int r = 0; r < n_rows; ++r) {
            const uint64_t row = rng() % total_rows;
            dequantize(t, row * n_in, n_in, a.data());
            tt->to_float(t.data + row * n_in / 32 * 17, b.data(), (int64_t) n_in);
            for (uint64_t i = 0; i < n_in; ++i) bad += memcmp(&a[i], &b[i], 4) != 0;
            rows++;
            elems += (long) n_in;
        }
    }
    printf("mxfp4: %d tensors, %ld random rows, %ld elements decoded by both: %ld differ bitwise\n", tensors, rows, elems, bad);
    return bad != 0 || tensors == 0;
}

using Logits = std::vector<std::vector<float>>;

struct Summary {
    double worst = 0;
    int top1 = 0, top10 = 0;
};

// per-position table of two sets of logits
Summary compare_logits(const char * title, const Logits & a, const Logits & b, const std::vector<int32_t> & ids, const std::vector<std::string> * extra = nullptr) {
    Summary s;
    const int N = (int) a.size(), V = (int) a[0].size();
    printf("\n%s\n pos  token   max|dlogit|  top-1  top-10 overlap%s\n", title, extra ? "  worst streams rel diff (layer)" : "");
    for (int p = 0; p < N; ++p) {
        const double dl = max_abs_diff(a[p].data(), b[p].data(), V);
        const auto ta = top_n(a[p].data(), V, 10), tb = top_n(b[p].data(), V, 10);
        int common = 0;
        for (int x : ta) common += std::find(tb.begin(), tb.end(), x) != tb.end();
        printf(" %3d %6d   %.3e   %s    %2d/10        %s\n", p, ids[p], dl, ta[0] == tb[0] ? "same" : "DIFF", common, extra ? (*extra)[p].c_str() : "");
        s.worst = std::max(s.worst, dl);
        s.top1 += ta[0] == tb[0];
        s.top10 += common;
    }
    printf(" summary: max|dlogit| %.3e, top-1 equal %d/%d, top-10 overlap %d/%d\n", s.worst, s.top1, N, s.top10, 10 * N);
    return s;
}

int run_main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s model.gguf [--ids a,b,c | --text \"...\"] [--tokens N] [--top-k K] [--teacher] [--per-layer] [--debug-layer L] "
                        "[--no-control] [--skip-float32] [--f16-cache] [--threads T] [--tol X] [--mxfp4-rows N]\n", argv[0]);
        return 2;
    }
    std::vector<int32_t> ids;
    std::string text;
    int n_tokens = 1 << 20, top_k = 0, threads = 8, mxfp4_rows = 64, debug_layer = -1;
    double tol = 0.0;
    bool per_layer = false, teacher = false, f16 = false, skip_f32 = false, control = true;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&] { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--ids") {
            ids.clear();
            std::string s = next();
            for (char * p = strtok(s.data(), ","); p; p = strtok(nullptr, ",")) ids.push_back(atoi(p));
        } else if (a == "--text") text = next();
        else if (a == "--tokens") n_tokens = atoi(next());
        else if (a == "--top-k") top_k = atoi(next());
        else if (a == "--threads") threads = std::min(8, std::max(1, atoi(next())));
        else if (a == "--per-layer") per_layer = true;
        else if (a == "--teacher") teacher = true;
        else if (a == "--f16-cache") f16 = true;
        else if (a == "--tol") tol = atof(next());
        else if (a == "--mxfp4-rows") mxfp4_rows = atoi(next());
        else if (a == "--skip-float32") skip_f32 = true;
        else if (a == "--no-control") control = false;
        else if (a == "--debug-layer") {
            debug_layer = atoi(next());
            g_debug_suffix = "-" + std::to_string(debug_layer);
        } else {
            fprintf(stderr, "unknown option %s\n", a.c_str());
            return 2;
        }
    }
    g_capture_state = teacher;

    NemoRef ref(argv[1]);
    const NemoConfig & c = ref.config();
    ref.n_threads = threads;
    ref.f16_cache = f16;
    ref.top_k_override = top_k;
    printf("native: %s\n", c.describe().c_str());

    int fail = check_mxfp4(ref.gguf(), mxfp4_rows);

    // ---- reference
    llama_log_set([](ggml_log_level lvl, const char * t, void *) {
        if (lvl >= GGML_LOG_LEVEL_ERROR) fputs(t, stderr);
    }, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    // Keep the weights in the file mapping. With the extra buffer types the CPU backend
    // repacks every MXFP4 tensor into anonymous memory (measured: 47 GB for this model).
    mp.use_extra_bufts = false;
    std::vector<llama_model_kv_override> ov;
    if (top_k > 0) {
        llama_model_kv_override o{};
        o.tag = LLAMA_KV_OVERRIDE_TYPE_INT;
        snprintf(o.key, sizeof(o.key), "nemochonk.attention.indexer.top_k");
        o.val_i64 = top_k;
        ov.push_back(o);
        ov.push_back(llama_model_kv_override{}); // terminator: empty key
        mp.kv_overrides = ov.data();
    }
    double t0 = now();
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        fprintf(stderr, "reference: cannot load the model\n");
        return 2;
    }
    if (!text.empty()) {
        const llama_vocab * vocab = llama_model_get_vocab(model);
        std::vector<llama_token> tk(text.size() + 16);
        const int n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), tk.data(), (int32_t) tk.size(), true, false);
        if (n < 0) return 2;
        ids.assign(tk.begin(), tk.begin() + n);
    }
    if (ids.empty()) {
        // fixed default: BOS, then the reference tokenization of an English sentence
        ids = {
#include "data/nemochonk_ref_ids.inc"
        };
    }
    if ((int) ids.size() > n_tokens) ids.resize(n_tokens);
    const int N = (int) ids.size();
    printf("tokens (%d):", N);
    for (int id : ids) printf(" %d", id);
    printf("\n");
    for (int id : ids)
        if (id < 0 || id >= c.n_vocab) {
            fprintf(stderr, "token id %d is out of range\n", id);
            return 2;
        }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = std::max(256, N + 64);
    cp.n_batch = 64;
    cp.n_ubatch = 64;
    cp.n_seq_max = 1;
    cp.n_rs_seq = 0;
    cp.kv_unified = true;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if (!f16) {
        cp.type_k = GGML_TYPE_F32;
        cp.type_v = GGML_TYPE_F32;
    }
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    cp.cb_eval = cb_eval;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        fprintf(stderr, "reference: cannot create the context\n");
        return 2;
    }
    printf("reference: model and context ready in %.1f s (CPU, %d threads, %s cache, flash attention off%s)\n", now() - t0, threads,
           f16 ? "float16" : "float32", top_k > 0 ? ", indexer top_k overridden" : "");

    Logits r_logits(N);
    std::vector<std::map<std::string, std::vector<float>>> r_cap(N);
    t0 = now();
    for (int p = 0; p < N; ++p) {
        llama_batch b = llama_batch_init(1, 0, 1);
        b.token[0] = ids[p];
        b.pos[0] = p;
        b.n_seq_id[0] = 1;
        b.seq_id[0][0] = 0;
        b.logits[0] = 1;
        b.n_tokens = 1;
        g_cap.clear();
        if (llama_decode(ctx, b) != 0) {
            fprintf(stderr, "reference decode failed at position %d\n", p);
            return 2;
        }
        llama_batch_free(b);
        const float * rl = llama_get_logits_ith(ctx, 0);
        r_logits[p].assign(rl, rl + c.n_vocab);
        r_cap[p] = std::move(g_cap);
    }
    printf("reference: %d tokens in %.1f s\n", N, now() - t0);
    if (debug_layer >= 0) {
        printf("reference tensors of layer %d:", debug_layer);
        for (auto & [bn, bv] : r_cap[0])
            if (bn.size() > g_debug_suffix.size() && bn.compare(bn.size() - g_debug_suffix.size(), g_debug_suffix.size(), g_debug_suffix) == 0)
                printf(" %s[%zu]", bn.c_str(), bv.size());
        printf("\n");
    }
    printf("with the reference loaded, ");
    print_memory();
    llama_free(ctx);
    llama_model_free(model);

    auto layer_kind = [&](int il) {
        return std::string(c.is_recurrent[il] ? "gdp" : "mqa") + (c.n_ff_exp[il] ? "+moe" : c.n_ff[il] ? "+ffn" : "");
    };

    // ---- one native run; with `against_ref` it is compared layer by layer with the reference
    struct Run {
        Logits logits;
        std::vector<std::string> worst;        // per position: worst layer difference
        std::map<std::string, std::vector<double>> by_kind; // per layer kind: all layer differences
        int expert_sets = 0, expert_diff = 0, sel_sets = 0, sel_diff = 0;
        double score_diff = 0, seconds = 0;
        size_t recurrent_bytes = 0, positional_bytes = 0;
    };
    auto run = [&](bool rounding, float perturb, bool forced, bool against_ref, const char * label) {
        Run R;
        ref.backend_rounding = rounding;
        ref.input_perturbation = perturb;
        NemoState st = ref.new_state();
        NemoTrace trace;
        R.logits.assign(N, std::vector<float>(c.n_vocab));
        const double t1 = now();
        for (int p = 0; p < N; ++p) {
            std::vector<std::vector<float>> f_streams(c.n_layer), f_state(c.n_layer), f_conv(c.n_layer);
            if (forced)
                for (int il = 0; il < c.n_layer; ++il) {
                    const std::string sfx = "-" + std::to_string(il);
                    auto it = r_cap[p].find("l_out" + sfx);
                    if (it != r_cap[p].end()) f_streams[il] = it->second;
                    it = r_cap[p].find("new_state" + sfx);
                    if (it != r_cap[p].end()) f_state[il] = it->second;
                    it = r_cap[p].find("conv_input" + sfx);
                    if (it != r_cap[p].end()) f_conv[il] = it->second;
                }
            trace.teacher = forced ? &f_streams : nullptr;
            trace.teacher_state = forced ? &f_state : nullptr;
            trace.teacher_conv = forced ? &f_conv : nullptr;
            trace.debug_layer = against_ref ? debug_layer : -1;
            ref.step(st, ids[p], R.logits[p].data(), &trace);
            if (!against_ref) continue;

            // native intermediates of the debug layer against reference tensors of the same name
            for (auto & [nn, nv] : trace.debug) {
                auto it = r_cap[p].find(nn + g_debug_suffix);
                if (it == r_cap[p].end() || it->second.size() != nv.size()) continue;
                double dd = 0, mx = 0;
                size_t at = 0;
                for (size_t j = 0; j < nv.size(); ++j) {
                    const double x = std::fabs((double) nv[j] - it->second[j]);
                    if (!(x <= dd)) {
                        dd = x;
                        at = j;
                    }
                    mx = std::max(mx, (double) std::fabs(it->second[j]));
                }
                printf("  [%s] pos %2d %-12s n=%zu: max|d|=%.3e at %zu (native %.7g, reference %.7g), max|x|=%.3g\n", label, p, nn.c_str(), nv.size(), dd,
                       at, nv[at], it->second[at], mx);
            }

            double worst = 0;
            int worst_il = -1;
            for (int il = 0; il < c.n_layer; ++il) {
                const std::string sfx = "-" + std::to_string(il);
                auto it = r_cap[p].find("l_out" + sfx);
                if (it == r_cap[p].end() || it->second.size() != trace.hidden[il].size()) {
                    if (p == 0) printf("  note: no reference tensor l_out-%d of the expected size\n", il);
                    continue;
                }
                double scale = 0;
                for (float x : it->second) scale = std::max(scale, (double) std::fabs(x));
                const double dh = max_abs_diff(it->second.data(), trace.hidden[il].data(), it->second.size()) / std::max(scale, 1e-30);
                R.by_kind[layer_kind(il)].push_back(dh);
                if (per_layer) printf("  [%s] pos %2d layer %2d (%s): streams rel diff %.3e (max |x| %.3g)\n", label, p, il, layer_kind(il).c_str(), dh, scale);
                if (!(dh <= worst)) {
                    worst = dh;
                    worst_il = il;
                }
                auto ex = r_cap[p].find("ffn_moe_topk" + sfx);
                if (ex != r_cap[p].end() && !trace.experts[il].empty()) {
                    std::vector<int> a(trace.experts[il]), b(ex->second.begin(), ex->second.end());
                    std::sort(a.begin(), a.end());
                    std::sort(b.begin(), b.end());
                    R.expert_sets++;
                    if (a != b) {
                        R.expert_diff++;
                        if (per_layer) printf("  [%s] pos %2d layer %2d: expert sets differ (native selection margin %.3e)\n", label, p, il, trace.router_margin[il]);
                    }
                }
                // indexer selection, when one was made natively (more positions than top_k)
                auto tk = r_cap[p].find("indexer_top_k" + sfx);
                auto sc = r_cap[p].find("indexer_score" + sfx);
                if (!trace.scores[il].empty() && tk != r_cap[p].end() && sc != r_cap[p].end()) {
                    std::vector<int> b(tk->second.begin(), tk->second.end());
                    std::sort(b.begin(), b.end());
                    R.sel_sets++;
                    if (b != trace.attended[il]) {
                        R.sel_diff++;
                        if (per_layer) {
                            printf("  [%s] pos %2d layer %2d: selected positions differ\n    native   :", label, p, il);
                            for (int x : trace.attended[il]) printf(" %d", x);
                            printf("\n    reference:");
                            for (int x : b) printf(" %d", x);
                            printf("\n");
                        }
                    }
                    const size_t n = std::min(trace.scores[il].size(), sc->second.size());
                    R.score_diff = std::max(R.score_diff, max_abs_diff(trace.scores[il].data(), sc->second.data(), n));
                }
            }
            char buf[64];
            snprintf(buf, sizeof(buf), "%.3e (%d)", worst, worst_il);
            R.worst.push_back(buf);
        }
        R.seconds = now() - t1;
        R.recurrent_bytes = st.recurrent_bytes();
        R.positional_bytes = st.bytes() - st.recurrent_bytes();
        return R;
    };
    auto print_run = [&](const Run & R) {
        if (R.expert_sets) printf(" expert sets that differ: %d of %d\n", R.expert_diff, R.expert_sets);
        if (R.sel_sets)
            printf(" indexer selections that differ: %d of %d; max |score difference| %.3e\n", R.sel_diff, R.sel_sets, R.score_diff);
        else
            printf(" indexer selection: not exercised (never more than top_k = %d positions)\n", top_k > 0 ? top_k : c.idx_top_k);
        printf(" streams, relative difference per layer and position (max |d| / max |x|):\n");
        for (auto kv : R.by_kind) {
            auto & v = kv.second;
            std::sort(v.begin(), v.end());
            int below = 0;
            for (double x : v) below += x < 1e-4;
            printf("   %-8s n=%4zu  median %.2e  90%% %.2e  max %.2e  below 1e-4: %d\n", kv.first.c_str(), v.size(), v[v.size() / 2], v[v.size() * 9 / 10], v.back(),
                   below);
        }
        printf(" native: %d tokens in %.1f s; sequence state %.1f KiB recurrent + %.1f KiB positional\n", N, R.seconds, R.recurrent_bytes / 1024.0,
               R.positional_bytes / 1024.0);
    };

    const Run A = run(true, 0.0f, false, true, "A");
    const Summary sa = compare_logits("[A] native with backend rounding against the reference", A.logits, r_logits, ids, &A.worst);
    print_run(A);

    Run B;
    if (!skip_f32) {
        B = run(false, 0.0f, false, true, "B");
        compare_logits("[B] native float32 against the reference", B.logits, r_logits, ids, &B.worst);
        print_run(B);
    }
    if (control) {
        const float eps = 1e-6f;
        const Run C1 = run(true, eps, false, false, "C");
        compare_logits("[C] control, native against native with backend rounding: token embedding times 1 + 1e-6", C1.logits, A.logits, ids);
        if (!skip_f32) {
            const Run C2 = run(false, eps, false, false, "C");
            compare_logits("[C] control, native against native in float32: token embedding times 1 + 1e-6", C2.logits, B.logits, ids);
        }
    }
    if (teacher) {
        const Run T = run(true, 0.0f, true, true, "T");
        compare_logits("[T] native with backend rounding, every layer and recurrent state forced to the reference's (logits: last layers only)", T.logits, r_logits,
                       ids, &T.worst);
        print_run(T);
    }

    printf("at the end (reference freed), ");
    print_memory();
    if (tol > 0 && (sa.worst > tol || sa.top1 != N)) fail++;
    printf("\n%s\n", fail ? "CHECK FAILED" : tol > 0 ? "CHECK PASSED" : "CHECK DONE (no tolerance given; MXFP4 decode equal)");
    return fail ? 1 : 0;
}

} // namespace

int main(int argc, char ** argv) {
    try {
        return run_main(argc, argv);
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}
