// Find the first operation at which a batched run departs from a solo run.
//
// K sequences are evaluated together (a prefill of P tokens each, then one token per
// sequence per call) and, in lockstep, each sequence alone in its own context with the same
// call pattern. Every named tensor of the graph is captured in both runs. For each call the
// slice that belongs to a sequence is compared with the solo tensor, in graph order.
//
//   CUDA_VISIBLE_DEVICES= trace_divergence model.gguf [--seqs K] [--prefill P] [--steps N]
//        [--seed S] [--pool] [--eps 1e-3] [--show name-substring] [--all]
//
// --pool evaluates the batched run in one shared cell pool (kv_unified); with
// HOUSHO_KV_PAGED=1 in the environment that is the paged path.
// The report lists, for the first call whose logits differ by more than eps, every tensor
// with its largest difference, so the operation where a small rounding difference turns
// into a different selection (or where a real fault starts) can be read off.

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

namespace {

struct Capture {
    std::vector<std::string> order;
    std::map<std::string, std::vector<float>> data;
    std::map<std::string, std::vector<int64_t>> shape;
    bool on = false;
};

bool cb_eval(struct ggml_tensor * t, bool ask, void * user) {
    auto * cap = (Capture *) user;
    if (!cap->on) return ask ? false : true;
    const char * name = ggml_get_name(t);
    if (!name || !name[0]) return ask ? false : true;
    if (strncmp(name, "leaf_", 5) == 0 || strncmp(name, "node_", 5) == 0) return ask ? false : true;
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_I32) return ask ? false : true;
    if (ask) return true;
    if (!ggml_is_contiguous(t)) return true;
    const size_t n = ggml_nelements(t);
    std::vector<float> v(n);
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, v.data(), 0, n * sizeof(float));
    } else {
        std::vector<int32_t> iv(n);
        ggml_backend_tensor_get(t, iv.data(), 0, n * sizeof(int32_t));
        for (size_t i = 0; i < n; ++i) v[i] = (float) iv[i];
    }
    std::string key = name;
    int dup = 1;
    while (cap->data.count(key)) key = std::string(name) + "#" + std::to_string(++dup);
    cap->order.push_back(key);
    cap->shape[key] = {t->ne[0], t->ne[1], t->ne[2], t->ne[3]};
    cap->data[key] = std::move(v);
    return true;
}

llama_model * g_model;
int g_vocab;

struct Run {
    llama_context * ctx;
    Capture cap;
};

Run * make(int n_ctx, int n_seq, bool pool) {
    Run * r = new Run;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = 4096;
    cp.n_ubatch = 4096;
    cp.n_seq_max = n_seq;
    cp.kv_unified = pool;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.n_threads = 4;
    cp.n_threads_batch = 4;
    cp.cb_eval = cb_eval;
    cp.cb_eval_user_data = &r->cap;
    r->ctx = llama_init_from_model(g_model, cp);
    return r;
}

struct Item {
    llama_seq_id seq;
    llama_pos pos;
    llama_token tok;
};

std::vector<std::vector<float>> eval(Run * r, const std::vector<Item> & items, bool capture) {
    llama_batch b = llama_batch_init((int) items.size(), 0, 1);
    for (size_t i = 0; i < items.size(); ++i) {
        b.token[i] = items[i].tok;
        b.pos[i] = items[i].pos;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = items[i].seq;
        b.logits[i] = 1;
    }
    b.n_tokens = (int) items.size();
    r->cap.order.clear();
    r->cap.data.clear();
    r->cap.shape.clear();
    r->cap.on = capture;
    if (llama_decode(r->ctx, b) != 0) {
        fprintf(stderr, "decode failed\n");
        exit(2);
    }
    r->cap.on = false;
    std::vector<std::vector<float>> out;
    for (size_t i = 0; i < items.size(); ++i) {
        const float * l = llama_get_logits_ith(r->ctx, (int) i);
        out.emplace_back(l, l + g_vocab);
    }
    llama_batch_free(b);
    return out;
}

double maxdiff(const float * a, const float * b, size_t n) {
    double m = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = std::fabs((double) a[i] - (double) b[i]);
        if (d > m || d != d) m = d != d ? 1e30 : d;
    }
    return m;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s model.gguf [--seqs K] [--prefill P] [--steps N] [--seed S] [--pool] [--eps X] [--show s] [--all]\n", argv[0]);
        return 2;
    }
    int K = 3, P = 41, N = 12, seed = 1, gpu_layers = 0;
    bool pool = false, all = false;
    double eps = 1e-3;
    std::string show;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&] { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--seqs") K = atoi(next());
        else if (a == "--prefill") P = atoi(next());
        else if (a == "--steps") N = atoi(next());
        else if (a == "--seed") seed = atoi(next());
        else if (a == "--pool") pool = true;
        else if (a == "--eps") eps = atof(next());
        else if (a == "--show") show = next();
        else if (a == "--all") all = true;
        else if (a == "--gpu-layers") gpu_layers = atoi(next());
    }
    llama_log_set([](ggml_log_level lvl, const char * text, void *) {
        if (lvl >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
    }, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = gpu_layers;
    g_model = llama_model_load_from_file(argv[1], mp);
    if (!g_model) return 2;
    g_vocab = llama_vocab_n_tokens(llama_model_get_vocab(g_model));

    std::mt19937 rng(seed);
    std::vector<std::vector<llama_token>> toks(K, std::vector<llama_token>(P + N));
    for (auto & s : toks)
        for (auto & x : s) x = 2 + (llama_token) (rng() % (g_vocab - 2));

    const int len = P + N + 64;
    Run * batched = make(pool ? len * K : len * (K + 1), K + 1, pool);
    std::vector<Run *> solo;
    for (int k = 0; k < K; ++k) solo.push_back(make(len * 2, 2, false));

    printf("seqs=%d prefill=%d steps=%d seed=%d batched cache=%s\n", K, P, N, seed, pool ? "pool" : "streams");

    int reported = 0;
    for (int step = -1; step < N; ++step) {
        const int first = step < 0 ? 0 : P + step;
        const int count = step < 0 ? P : 1;
        if (count == 0) continue;
        std::vector<Item> items;
        for (int k = 0; k < K; ++k)
            for (int i = 0; i < count; ++i) items.push_back({k, first + i, toks[k][first + i]});
        auto got = eval(batched, items, true);

        for (int k = 0; k < K; ++k) {
            std::vector<Item> one;
            for (int i = 0; i < count; ++i) one.push_back({0, first + i, toks[k][first + i]});
            auto ref = eval(solo[k], one, true);

            double dl = 0;
            for (int i = 0; i < count; ++i) dl = std::max(dl, maxdiff(got[k * count + i].data(), ref[i].data(), g_vocab));
            const bool bad = dl > eps;
            if (!bad && !all) continue;
            if (reported++ >= 3 && !all) continue;
            printf("\n== call %d (positions %d..%d) sequence %d: logits max|d| = %.3e %s\n", step, first, first + count - 1, k, dl,
                   bad ? "<-- differs" : "");
            double running = 0;
            for (const auto & name : batched->cap.order) {
                auto it = solo[k]->cap.data.find(name);
                if (it == solo[k]->cap.data.end()) continue;
                const auto & a = batched->cap.data[name];
                const auto & b = it->second;
                // the slice of sequence k: tensors laid out per sequence divide evenly by K
                if (a.size() != b.size() * (size_t) K) continue;
                const double d = maxdiff(a.data() + b.size() * k, b.data(), b.size());
                double scale = 0;
                for (float x : b) scale = std::max(scale, (double) std::fabs(x));
                const bool jump = d > 100 * std::max(running, 1e-7) && d > 1e-4;
                if (!show.empty() ? name.find(show) != std::string::npos : (jump || d > running)) {
                    printf("  %-28s max|d|=%.3e  (max|x|=%.3e)%s\n", name.c_str(), d, scale, jump ? "  <-- jump" : "");
                }
                running = std::max(running, d);
            }
        }
    }
    if (reported == 0) printf("\nno call differs by more than %.1e\n", eps);
    return 0;
}
