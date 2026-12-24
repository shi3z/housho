// The host side of sampling (scheduler.h: sample_logits, sample_candidates) on synthetic logits. No model, no GPU.
//
//   sampler_test [draws, default 200000]
//
// Muse Glimmer's official settings are temperature 1.0, top_p 0.95, top_k 64, applied in the official order: keep the
// top_k logits, softmax with the temperature over those, cut the nucleus at top_p (the token that crosses top_p is
// kept), renormalize, draw. The expected distribution is computed here independently of the scheduler's code and the
// sampled frequencies are compared with it; the candidate-pool path (what the GPU hands back: at least the 128 largest
// logits, unordered) must give the same tokens as the whole-row path draw for draw.
#include "housho/scheduler.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <numeric>

using namespace housho;

static int g_fail = 0;
static void check(bool ok, const std::string & what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    g_fail += !ok;
}

// Reference: token -> probability under (top_k, temperature, top_p), written from the definition.
static std::map<Token, double> expected(const std::vector<float> & logits, int top_k, double temp, double top_p) {
    std::vector<int> idx(logits.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return logits[a] > logits[b]; });     // stable: the lower id first among equals
    idx.resize(std::min<size_t>(idx.size(), (size_t) top_k));
    std::vector<double> w;
    double sum = 0;
    for (int i : idx) { w.push_back(std::exp(((double) logits[i] - (double) logits[idx[0]]) / temp)); sum += w.back(); }
    std::map<Token, double> out;
    double acc = 0, kept = 0;
    size_t n = 0;
    for (; n < idx.size(); ++n) {
        if (acc >= top_p * sum) break;
        acc += w[n];
        kept += w[n];
    }
    for (size_t i = 0; i < n; ++i) out[idx[i]] = w[i] / kept;
    return out;
}

static std::vector<float> synthetic(int n, uint64_t seed, float cap) {
    // a peaked head and a long tail, like a language model's row; cap > 0: soft-capped as Muse Glimmer's head does (cap * tanh(x / cap))
    std::mt19937_64 g(seed);
    std::normal_distribution<float> nd(0.0f, 2.5f);
    std::vector<float> v(n);
    for (float & x : v) x = nd(g);
    for (int i = 0; i < 40; ++i) v[(size_t) (g() % n)] += 6.0f + 0.2f * (float) i;
    if (cap > 0) for (float & x : v) x = cap * std::tanh(x / cap);
    return v;
}

static bool distribution(const char * name, const std::vector<float> & logits, GenParams p, long draws) {
    const std::map<Token, double> want = expected(logits, p.top_k, p.temperature, p.top_p);
    std::map<Token, long> got;
    std::mt19937_64 rng(12345);
    for (long i = 0; i < draws; ++i) got[sample_logits(logits.data(), (int) logits.size(), p, rng)]++;
    bool inside = true;
    for (const auto & kv : got) inside &= want.count(kv.first) > 0;
    double chi2 = 0, worst = 0;
    int dof = 0, missing = 0;
    for (const auto & kv : want) {
        const double e = kv.second * (double) draws, o = (double) (got.count(kv.first) ? got[kv.first] : 0);
        if (e >= 5) { chi2 += (o - e) * (o - e) / e; dof++; }
        if (e >= 20 && o == 0) missing++;
        worst = std::max(worst, std::fabs(o - e) / std::sqrt(std::max(1.0, e * (1 - kv.second))));
    }
    dof = std::max(1, dof - 1);
    // chi-square: mean dof, standard deviation sqrt(2 dof); 5 standard deviations is far beyond chance
    const bool ok = inside && missing == 0 && chi2 < dof + 5.0 * std::sqrt(2.0 * dof) && worst < 5.0;
    std::printf("  %-34s support %zu token(s), sampled %zu, outside the support %s, chi2 %.1f for %d degrees of freedom, largest deviation %.2f sigma\n", name, want.size(),
                got.size(), inside ? "none" : "SOME", chi2, dof, worst);
    return ok;
}

int main(int argc, char ** argv) {
    const long draws = argc > 1 ? atol(argv[1]) : 200000;
    // The distributions are measured on a row of 4,096 logits (a draw from a whole row costs a pass over it); the
    // comparisons draw for draw use a row of Muse Glimmer's vocabulary size.
    const int V = 4096, VB = 202048;
    const std::vector<float> row = synthetic(V, 7, 0.0f), capped = synthetic(V, 7, 30.0f);
    const std::vector<float> big = synthetic(VB, 11, 0.0f), big_capped = synthetic(VB, 11, 30.0f);
    GenParams official;
    official.temperature = 1.0f;
    official.top_p = 0.95f;
    official.top_k = 64;

    std::printf("1. distribution against the definition (%ld draws each)\n", draws);
    check(distribution("official 1.0 / 0.95 / 64", row, official, draws), "temperature 1.0, top_p 0.95, top_k 64");
    check(distribution("official, soft-capped logits", capped, official, draws), "the same on soft-capped logits (cap 30)");
    {
        GenParams p = official;
        p.temperature = 0.5f;
        check(distribution("temperature 0.5", row, p, draws), "temperature 0.5");
        p.temperature = 1.5f; p.top_p = 1.0f;
        check(distribution("temperature 1.5, top_p 1 (top_k only)", row, p, draws), "top_k alone: exactly 64 tokens can appear");
        check(expected(row, 64, 1.5, 1.0).size() == 64, "top_k 64 without nucleus keeps 64 tokens");
        p.temperature = 1.0f; p.top_p = 0.5f; p.top_k = 64;
        check(distribution("top_p 0.5", row, p, draws), "top_p 0.5");
        p.top_k = 8; p.top_p = 0.95f;
        check(distribution("top_k 8", row, p, draws), "top_k 8");
    }
    {
        // the nucleus keeps the token that crosses top_p: four tokens at 0.4 / 0.3 / 0.2 / 0.1 with top_p 0.7 keep exactly the first two; with 0.71 three
        std::vector<float> v(1000, -40.0f);
        v[10] = std::log(0.4f); v[20] = std::log(0.3f); v[30] = std::log(0.2f); v[40] = std::log(0.1f);
        GenParams p = official;
        p.top_p = 0.69f;
        std::map<Token, long> g;
        std::mt19937_64 rng(1);
        for (int i = 0; i < 20000; ++i) g[sample_logits(v.data(), 1000, p, rng)]++;
        check(g.size() == 2 && g.count(10) && g.count(20) && std::fabs((double) g[10] / 20000 - 4.0 / 7.0) < 0.02, "nucleus 0.69 over 0.4/0.3/0.2/0.1: two tokens, renormalized to 4/7 and 3/7");
        p.top_p = 0.75f;
        g.clear();
        for (int i = 0; i < 20000; ++i) g[sample_logits(v.data(), 1000, p, rng)]++;
        check(g.size() == 3 && g.count(30) && !g.count(40), "nucleus 0.75: the token that crosses the threshold is kept, the next is not");
        // ties: the lower token id comes first
        std::vector<float> t(1000, -40.0f);
        t[700] = t[5] = t[300] = 1.0f;
        p = official;
        p.top_k = 2; p.top_p = 1.0f;
        g.clear();
        for (int i = 0; i < 20000; ++i) g[sample_logits(t.data(), 1000, p, rng)]++;
        check(g.size() == 2 && g.count(5) && g.count(300), "equal logits: top_k 2 keeps the two lower ids");
    }

    std::printf("2. greedy limits\n");
    {
        const Token best = (Token) (std::max_element(row.begin(), row.end()) - row.begin());
        std::mt19937_64 rng(3);
        GenParams p = official;
        bool all = true;
        p.temperature = 0.0f;
        for (int i = 0; i < 50; ++i) all &= sample_logits(row.data(), V, p, rng) == best;
        p = official; p.top_k = 1;
        for (int i = 0; i < 50; ++i) all &= sample_logits(row.data(), V, p, rng) == best;
        p = official; p.top_p = 1e-6f;
        for (int i = 0; i < 50; ++i) all &= sample_logits(row.data(), V, p, rng) == best;
        check(all, "temperature 0, top_k 1 and a vanishing top_p all give the largest logit");
    }

    std::printf("3. seeds\n");
    {
        auto run = [&](uint64_t seed) {
            std::mt19937_64 rng(seed);
            std::vector<Token> out;
            for (int i = 0; i < 2000; ++i) out.push_back(sample_logits(capped.data(), V, official, rng));
            for (int i = 0; i < 200; ++i) out.push_back(sample_logits(big_capped.data(), VB, official, rng));
            return out;
        };
        const std::vector<Token> a = run(42), b = run(42), c = run(43);
        size_t differ = 0;
        for (size_t i = 0; i < a.size(); ++i) differ += a[i] != c[i];
        check(a == b, "the same seed gives the same 2,200 tokens");
        check(differ > 500, "another seed gives another sequence (" + std::to_string(differ) + " of 2200 positions differ)");
    }

    std::printf("4. candidate pool (what the GPU hands back) against the whole row\n");
    for (int which = 0; which < 2; ++which) {
        const std::vector<float> & v = which ? big_capped : big;
        const int V = VB;
        // at least the 128 largest logits, in no particular order, some more around them (the pool is not exact above 128)
        std::vector<int> idx(V);
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + 190, idx.end(), [&](int a, int b) { return v[a] > v[b] || (v[a] == v[b] && a < b); });
        std::vector<Token> ids(idx.begin(), idx.begin() + 128);
        for (int i = 128; i < 190; i += 3) ids.push_back(idx[i]);
        std::mt19937_64 sh(99);
        std::shuffle(ids.begin(), ids.end(), sh);
        std::vector<float> vals;
        for (Token t : ids) vals.push_back(v[t]);
        std::mt19937_64 r1(2024), r2(2024);
        long same = 0;
        const long n = 3000;
        for (long i = 0; i < n; ++i) same += sample_logits(v.data(), V, official, r1) == sample_candidates(ids, vals, official, r2);
        check(same == n, std::string(which ? "soft-capped" : "plain") + " logits: " + std::to_string(same) + " of " + std::to_string(n) + " draws identical with the same seed");
    }

    std::printf("%s\n", g_fail ? "FAILED" : "ALL PASSED");
    return g_fail ? 1 : 0;
}
