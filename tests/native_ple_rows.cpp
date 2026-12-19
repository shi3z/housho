// Per-layer-embedding rows referenced by token streams: how many are distinct, how often
// a GPU-side cache of a given size would hit, and how many rows concurrent agents share.
// Host only (no GPU).  native_ple_rows model.gguf a.tokens [b.tokens ...]
#include "housho/native/qwen38.h"

#include <cstdio>
#include <fstream>
#include <string>
#include <unordered_set>
#include <vector>

using namespace housho::native;

static std::vector<uint64_t> rows_of(const QwenConfig & c, const std::vector<int32_t> & t, size_t p) {
    std::vector<uint64_t> out;
    const int n_gram = c.ple_ngram;
    std::vector<int64_t> ctx(n_gram);
    ctx[0] = t[p];
    bool cut = false;
    for (int s = 1; s < n_gram; ++s) {
        int64_t v = (int64_t) c.ple_eos;
        if (!cut && (size_t) s <= p) v = t[p - s];
        ctx[s] = cut ? (int64_t) c.ple_eos : v;
        if (ctx[s] == (int64_t) c.ple_eos) cut = true;
    }
    for (int n = 2; n <= n_gram; ++n) {
        uint64_t mixed = (uint64_t) ctx[0] * c.ple_mult[0];
        for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * c.ple_mult[j];
        for (int gi = 0; gi < c.ple_heads_per_ngram; ++gi) {
            const int h = (n - 2) * c.ple_heads_per_ngram + gi;
            out.push_back(mixed % c.ple_vocab[h] + c.ple_offsets[h]);
        }
    }
    return out;
}

int main(int argc, char ** argv) {
    if (argc < 3) return 2;
    Gguf g(argv[1]);
    const QwenConfig c = QwenConfig::from(g);
    const GTensor & table = g.get("per_layer_token_embd.weight");
    const uint64_t n_rows = table.elements() / (uint64_t) c.ple_dim;
    const size_t row_bytes = table.nbytes / n_rows;
    printf("table: %llu rows of %d values, %zu bytes per row as stored (%s), %.2f GiB; %d rows per token (%d-gram, %d heads per n-gram)\n", (unsigned long long) n_rows,
           c.ple_dim, row_bytes, gtype_name(table.type), table.nbytes / 1073741824.0, c.ple_heads(), c.ple_ngram, c.ple_heads_per_ngram);
    printf("per token: %zu bytes of stored rows, %zu bytes once decoded to float32\n\n", row_bytes * c.ple_heads(), (size_t) c.ple_dim * c.ple_heads() * 4);
    std::vector<std::vector<int32_t>> texts;
    for (int a = 2; a < argc; ++a) {
        std::ifstream f(argv[a]);
        std::vector<int32_t> t;
        int32_t v;
        while (f >> v) t.push_back(v);
        texts.push_back(t);
    }
    printf("%-28s %8s %10s %9s | hit rate of a direct-mapped cache with 2^k rows: %6s %6s %6s %6s %6s\n", "text", "tokens", "row refs", "distinct", "k=14", "16", "18", "20", "22");
    for (size_t x = 0; x < texts.size(); ++x) {
        const auto & t = texts[x];
        std::unordered_set<uint64_t> seen;
        long refs = 0;
        const int ks[5] = {14, 16, 18, 20, 22};
        std::vector<std::vector<uint64_t>> tag(5);
        long hit[5] = {};
        for (int i = 0; i < 5; ++i) tag[i].assign((size_t) 1 << ks[i], ~0ull);
        for (size_t p = 0; p < t.size(); ++p)
            for (uint64_t r : rows_of(c, t, p)) {
                ++refs;
                seen.insert(r);
                for (int i = 0; i < 5; ++i) {
                    uint64_t & s = tag[i][(r * 0x9e3779b97f4a7c15ull) >> (64 - ks[i])];
                    hit[i] += s == r;
                    s = r;
                }
            }
        std::string name = argv[2 + x];
        name = name.substr(name.find_last_of('/') + 1);
        printf("%-28s %8zu %10ld %8.1f%% |%55.1f%% %5.1f%% %5.1f%% %5.1f%% %5.1f%%\n", name.c_str(), t.size(), refs, 100.0 * seen.size() / refs, 100.0 * hit[0] / refs,
               100.0 * hit[1] / refs, 100.0 * hit[2] / refs, 100.0 * hit[3] / refs, 100.0 * hit[4] / refs);
    }
    // rows shared inside one step by agents at the same step index of different texts / of one text at different offsets
    if (texts.size() >= 2) {
        long refs = 0, uniq = 0;
        for (size_t p = 0; p < 2000; ++p) {
            std::unordered_set<uint64_t> s;
            for (int a = 0; a < 64; ++a) {
                const auto & t = texts[a % texts.size()];
                const size_t q = (p + (size_t) a * 997) % t.size();
                for (uint64_t r : rows_of(c, t, q)) ++refs, s.insert(r);
            }
            uniq += (long) s.size();
        }
        printf("\n64 agents reading different places of these texts, 2000 steps: %.1f%% of the row references of a step are distinct\n", 100.0 * uniq / refs);
    }
    return 0;
}
