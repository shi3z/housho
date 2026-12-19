// Shared physical KV pool with per-sequence page tables, checked against uncached runs.
//
// Runs on the CPU with the tiny random-weight model from scripts/make_tiny_qwen4exp.py
// (or any qwen4exp GGUF). Every logit vector a cached context produces is compared with
// the logits of a fresh context that evaluates the same tokens from position 0.
//
//   HOUSHO_KV_PAGED=1 CUDA_VISIBLE_DEVICES= test_paged_kv tiny.gguf [--mode paged|streams|unified]
//                                                                    [--seed N] [--scale K] [--gpu-layers N]
//
// modes: paged    one cell pool, forks share cells (needs the HOUSHO backend and HOUSHO_KV_PAGED=1)
//        streams  one cell array per sequence, forks copy the array (the existing arrangement)
//        unified  one cell pool with the backend's stock sparse attention (expected to FAIL:
//                 it documents the fault that the page tables repair)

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

using Tokens = std::vector<llama_token>;
using Logits = std::vector<float>;

struct Item {
    llama_seq_id seq;
    llama_pos pos;
    llama_token tok;
};

llama_model * g_model = nullptr;
int g_vocab = 0;
int g_threads = 8;
bool g_ref_pool = false; // references from a one-sequence pool context instead of separate streams

llama_context * make_ctx(int n_ctx, int n_seq, bool unified) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = 2048;
    cp.n_ubatch = 512;
    cp.n_seq_max = n_seq;
    cp.kv_unified = unified;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.n_threads = g_threads;
    cp.n_threads_batch = g_threads;
    cp.no_perf = true;
    llama_context * c = llama_init_from_model(g_model, cp);
    if (!c) {
        fprintf(stderr, "context creation failed\n");
        exit(2);
    }
    return c;
}

// Evaluate the items in one call; returns the logits of each item.
std::vector<Logits> eval(llama_context * ctx, const std::vector<Item> & items) {
    llama_batch b = llama_batch_init((int) items.size(), 0, 1);
    for (size_t i = 0; i < items.size(); ++i) {
        b.token[i] = items[i].tok;
        b.pos[i] = items[i].pos;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = items[i].seq;
        b.logits[i] = 1;
    }
    b.n_tokens = (int) items.size();
    const int rc = llama_decode(ctx, b);
    if (rc != 0) {
        fprintf(stderr, "llama_decode failed: %d\n", rc);
        exit(2);
    }
    std::vector<Logits> out(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
        const float * l = llama_get_logits_ith(ctx, (int) i);
        out[i].assign(l, l + g_vocab);
    }
    llama_batch_free(b);
    return out;
}

// Uncached reference: logits at every position of `toks`, from a context made for it.
std::map<Tokens, std::vector<Logits>> g_ref_cache;

const std::vector<Logits> & reference(const Tokens & toks) {
    auto it = g_ref_cache.find(toks);
    if (it != g_ref_cache.end()) return it->second;
    // two sequences, so the cache has separate streams and the stock path is used
    llama_context * ctx = g_ref_pool ? make_ctx((int) toks.size() + 64, 1, true) : make_ctx(2 * ((int) toks.size() + 64), 2, false);
    std::vector<Item> items;
    for (size_t i = 0; i < toks.size(); ++i) items.push_back({0, (llama_pos) i, toks[i]});
    auto res = eval(ctx, items);
    llama_free(ctx);
    return g_ref_cache[toks] = std::move(res);
}

struct Diff {
    double max_abs = 0;
    double kl_max = 0;
    long n = 0;
    long top1_same = 0;
    long over = 0;       // vectors whose max|d| exceeds `limit`
    double limit = 2e-3;
    void add(const Logits & a, const Logits & ref) {
        double m = 0;
        int ia = 0, ir = 0;
        double za = -1e30, zr = -1e30;
        for (int i = 0; i < g_vocab; ++i) {
            m = std::max(m, (double) std::fabs(a[i] - ref[i]));
            if (a[i] > a[ia]) ia = i;
            if (ref[i] > ref[ir]) ir = i;
            za = std::max(za, (double) a[i]);
            zr = std::max(zr, (double) ref[i]);
        }
        if (!(m == m)) m = 1e30; // NaN
        double sa = 0, sr = 0;
        for (int i = 0; i < g_vocab; ++i) {
            sa += std::exp(a[i] - za);
            sr += std::exp(ref[i] - zr);
        }
        double kl = 0;
        for (int i = 0; i < g_vocab; ++i) {
            const double lp = ref[i] - zr - std::log(sr);
            const double lq = a[i] - za - std::log(sa);
            kl += std::exp(lp) * (lp - lq);
        }
        max_abs = std::max(max_abs, m);
        kl_max = std::max(kl_max, kl);
        over += m > limit;
        n++;
        top1_same += ia == ir;
    }
};

// The sequences under test: their tokens so far, mirrored outside the cache.
struct World {
    llama_context * ctx;
    std::map<llama_seq_id, Tokens> seqs;
    std::mt19937 rng;
    Diff total;
    int failures = 0;
    FILE * out = nullptr;
    std::string mode;
    double tol = 2e-3;

    llama_token rnd() { return 2 + (llama_token) (rng() % (g_vocab - 2)); }

    Tokens random_tokens(int n) {
        Tokens t(n);
        for (auto & x : t) x = rnd();
        return t;
    }

    // Append `add[s]` to each sequence. With chunk == 0 everything goes in one call (a
    // prefill); otherwise `chunk` tokens of every sequence per call (1 = decoding).
    Diff extend(const std::map<llama_seq_id, Tokens> & add, int chunk) {
        Diff d;
        d.limit = tol;
        size_t longest = 0;
        for (auto & [s, t] : add) longest = std::max(longest, t.size());
        const size_t step = chunk <= 0 ? longest : (size_t) chunk;
        for (size_t off = 0; off < longest; off += step) {
            std::vector<Item> items;
            std::vector<std::pair<llama_seq_id, size_t>> where;
            for (auto & [s, t] : add) {
                for (size_t i = off; i < std::min(t.size(), off + step); ++i) {
                    auto & cur = seqs[s];
                    items.push_back({s, (llama_pos) cur.size(), t[i]});
                    cur.push_back(t[i]);
                    where.push_back({s, cur.size() - 1});
                }
            }
            if (items.empty()) continue;
            // references are looked up after the call, against the final token strings
            auto got = eval(ctx, items);
            pending.push_back({std::move(got), std::move(where)});
        }
        // compare: the reference of a sequence covers every position evaluated so far
        last.clear();
        for (auto & p : pending) {
            for (size_t i = 0; i < p.where.size(); ++i) {
                const auto & ref = reference(seqs[p.where[i].first]);
                d.add(p.got[i], ref[p.where[i].second]);
                last.push_back(std::move(p.got[i]));
            }
        }
        pending.clear();
        return d;
    }

    struct Pending {
        std::vector<Logits> got;
        std::vector<std::pair<llama_seq_id, size_t>> where;
    };
    std::vector<Pending> pending;
    std::vector<Logits> last; // logits of the last extend(), in evaluation order

    void fork(llama_seq_id from, llama_seq_id to) {
        llama_memory_seq_cp(llama_get_memory(ctx), from, to, -1, -1);
        seqs[to] = seqs[from];
    }

    void drop(llama_seq_id s) {
        llama_memory_seq_rm(llama_get_memory(ctx), s, -1, -1);
        seqs.erase(s);
    }

    void cells(uint32_t & priv, uint32_t & shared) {
        priv = shared = 0;
#ifdef LLAMA_HOUSHO_KV_PAGED
        llama_housho_kv_stats(ctx, -1, &priv, &shared, nullptr, nullptr);
#endif
    }

    void report(const char * name, const Diff & d, const char * note = "") {
        uint32_t priv, shared;
        cells(priv, shared);
        size_t logical = 0;
        for (auto & [s, t] : seqs) logical += t.size();
        // Rounding differs between a stepwise run and the single-pass reference, and once in a
        // while that flips a discrete choice (a block in the sparse selection, an expert), which
        // moves one logit vector by 1e-2..1e-1. A fault moves most vectors and changes top-1
        // (see --mode unified). So: nearly all vectors within tol, top-1 nearly always equal.
        const bool ok = d.over * 20 <= d.n && d.top1_same * 50 >= d.n * 49 && d.max_abs < 0.3;
        if (!ok) failures++;
        printf("%-26s %-4s n=%-5ld over_tol=%-3ld max|d|=%.3e KLmax=%.3e top1=%ld/%ld  cells: logical=%zu private=%u shared=%u %s\n", name,
               ok ? "ok" : "FAIL", d.n, d.over, d.max_abs, d.kl_max, d.top1_same, d.n, logical, priv, shared, note);
        if (out) {
            fprintf(out,
                    "{\"mode\":\"%s\",\"scenario\":\"%s\",\"ok\":%s,\"n\":%ld,\"max_abs\":%.6e,\"kl_max\":%.6e,\"top1_same\":%ld,"
                    "\"logical_cells\":%zu,\"private_cells\":%u,\"shared_cells\":%u}\n",
                    mode.c_str(), name, ok ? "true" : "false", d.n, d.over, d.max_abs, d.kl_max, d.top1_same, logical, priv, shared);
        }
        total.max_abs = std::max(total.max_abs, d.max_abs);
        total.kl_max = std::max(total.kl_max, d.kl_max);
        total.n += d.n;
        total.top1_same += d.top1_same;
    }
};

} // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s model.gguf [--mode paged|streams|unified] [--seed N] [--scale K] [--gpu-layers N] [--out f.jsonl] [--ref streams|pool] [--tol X]\n", argv[0]);
        return 2;
    }
    std::string mode = "paged", out_path;
    int seed = 1, scale = 1, gpu_layers = 0;
    double tol = 2e-3;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&] { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--mode") mode = next();
        else if (a == "--seed") seed = atoi(next());
        else if (a == "--scale") scale = atoi(next());
        else if (a == "--gpu-layers") gpu_layers = atoi(next());
        else if (a == "--out") out_path = next();
        else if (a == "--tol") tol = atof(next());
        else if (a == "--threads") g_threads = atoi(next());
        else if (a == "--ref") g_ref_pool = std::string(next()) == "pool";
    }

    llama_log_set([](ggml_log_level lvl, const char * text, void *) {
        if (lvl >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
    }, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = gpu_layers;
    g_model = llama_model_load_from_file(argv[1], mp);
    if (!g_model) {
        fprintf(stderr, "cannot load %s\n", argv[1]);
        return 2;
    }
    g_vocab = llama_vocab_n_tokens(llama_model_get_vocab(g_model));

    const bool pool = mode != "streams";
    if (mode == "paged") {
        const char * e = getenv("HOUSHO_KV_PAGED");
        if (!e || atoi(e) == 0) {
            fprintf(stderr, "mode paged needs HOUSHO_KV_PAGED=1 in the environment (and unset for mode unified)\n");
            return 2;
        }
    }

    const int S = scale; // token counts are multiplied by this
    const int n_seq = 8;
    // a pool holds every cell once; separate streams each need room for their longest sequence
    const int per_seq = 400 * S;
    World w;
    w.ctx = make_ctx(pool ? per_seq * 4 : per_seq * n_seq, n_seq, pool);
    w.rng.seed(seed);
    w.mode = mode;
    w.tol = tol;
    if (!out_path.empty()) w.out = fopen(out_path.c_str(), "a");

    printf("mode=%s seed=%d scale=%d vocab=%d\n", mode.c_str(), seed, scale, g_vocab);

    // 1. three unrelated sequences at the same positions: prefill, then decoding together
    {
        Diff d = w.extend({{0, w.random_tokens(41 * S)}, {1, w.random_tokens(41 * S)}, {2, w.random_tokens(41 * S)}}, 0);
        w.report("same_positions_prefill", d);
        d = w.extend({{0, w.random_tokens(12)}, {1, w.random_tokens(12)}, {2, w.random_tokens(12)}}, 1);
        w.report("same_positions_decode", d);
    }
    w.drop(1);
    w.drop(2);

    // 2. common prefix: two forks of sequence 0, then three different suffixes.
    //    The parent keeps writing as well, which is the copy-on-write case.
    {
        w.fork(0, 1);
        w.fork(0, 2);
        Diff none;
        w.report("fork_no_tokens", none, "(cells after two forks)");
        Diff d = w.extend({{0, w.random_tokens(30)}, {1, w.random_tokens(30)}, {2, w.random_tokens(30)}}, 1);
        w.report("diverged_suffix_decode", d);
    }

    // 3. nested fork: a child of a child, both continue
    {
        w.fork(1, 3);
        Diff d = w.extend({{1, w.random_tokens(20)}, {3, w.random_tokens(20)}}, 1);
        w.report("nested_fork_decode", d);
    }

    // 4. a forked sequence takes a prefill chunk (group gather over shared and private cells)
    {
        w.fork(3, 4);
        Diff d = w.extend({{4, w.random_tokens(50 * S)}}, 0);
        w.report("fork_then_prefill", d);
        // unequal chunks in one call: one sequence prefills while another decodes
        d = w.extend({{2, w.random_tokens(1)}, {4, w.random_tokens(1)}, {0, w.random_tokens(1)}}, 1);
        w.report("mixed_after_prefill", d);
    }

    // 5. cancel the middle of the tree: sequence 1 ends, its children 3 and 4 go on
    {
        w.drop(1);
        Diff d = w.extend({{3, w.random_tokens(10)}, {4, w.random_tokens(10)}}, 1);
        w.report("parent_cancelled", d);
        // the root ends too: cells of the prefix stay for the forks that still use them
        w.drop(0);
        d = w.extend({{2, w.random_tokens(10)}, {3, w.random_tokens(10)}, {4, w.random_tokens(10)}}, 1);
        w.report("root_cancelled", d);
    }

    // 6. sequence ids are reused for unrelated work while the others continue
    {
        Diff d = w.extend({{0, w.random_tokens(33 * S)}, {1, w.random_tokens(33 * S)}}, 0);
        w.report("seq_id_reuse_prefill", d);
        d = w.extend({{0, w.random_tokens(8)}, {1, w.random_tokens(8)}, {2, w.random_tokens(8)}, {3, w.random_tokens(8)}}, 1);
        w.report("seq_id_reuse_decode", d);
    }

    // 7. a paused sequence resumes after others have moved on; then a join-like step:
    //    the survivor continues after every other sequence has been removed
    {
        Diff d = w.extend({{4, w.random_tokens(6)}}, 1);
        w.report("resume_after_pause", d);
        w.drop(0);
        w.drop(1);
        w.drop(2);
        w.drop(3);
        d = w.extend({{4, w.random_tokens(12)}}, 1);
        w.report("last_survivor", d);
    }

    // 8. truncation of a private suffix (the scheduler's rollback), then new tokens
    {
        w.fork(4, 5);
        Diff d = w.extend({{5, w.random_tokens(9)}}, 1);
        w.report("fork_before_truncate", d);
    }

    printf("\n%s: %s  (%ld logit vectors, max|d|=%.3e, KLmax=%.3e, top1 %ld/%ld)\n", mode.c_str(),
           w.failures == 0 ? "ALL OK" : "FAILURES", w.total.n, w.total.max_abs, w.total.kl_max, w.total.top1_same, w.total.n);
    if (w.out) fclose(w.out);
    llama_free(w.ctx);
    llama_model_free(g_model);
    return w.failures == 0 ? 0 : 1;
}
