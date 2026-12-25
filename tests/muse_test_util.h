// Shared by the Muse checks (CPU reference and CUDA engine): token id files, the top-k logit dumps of the study's
// references (JSON: "tokens": [...], "topk": [[[id, logit] x k] per position]), comparison statistics.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace muse_test {

inline std::string read_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

inline std::vector<int32_t> read_ids(const std::string & path) {
    std::istringstream in(read_file(path));
    std::vector<int32_t> ids;
    long v;
    while (in >> v) ids.push_back((int32_t) v);
    return ids;
}

inline std::vector<float> read_f32(const std::string & path) {
    const std::string s = read_file(path);
    std::vector<float> v(s.size() / 4);
    memcpy(v.data(), s.data(), v.size() * 4);
    return v;
}

using TopRow = std::vector<std::pair<int32_t, float>>;   // sorted by logit, largest first

struct TopDump {
    std::vector<int32_t> tokens;
    std::vector<TopRow> rows;
};

// The k largest logits of a row, largest first (ties: smaller id first).
inline TopRow top_k(const float * x, int n, int k) {
    std::vector<int32_t> idx((size_t) n);
    for (int i = 0; i < n; ++i) idx[(size_t) i] = i;
    auto before = [&](int32_t a, int32_t b) { return x[a] > x[b] || (x[a] == x[b] && a < b); };
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), before);
    TopRow r;
    for (int i = 0; i < k; ++i) r.emplace_back(idx[(size_t) i], x[idx[(size_t) i]]);
    return r;
}

inline TopDump read_dump(const std::string & path) {
    const std::string s = read_file(path);
    TopDump d;
    size_t p = s.find("\"tokens\":[");
    if (p == std::string::npos) throw std::runtime_error(path + ": no tokens");
    p += 10;
    const char * c = s.c_str();
    while (c[p] != ']') {
        char * e;
        d.tokens.push_back((int32_t) strtol(c + p, &e, 10));
        p = (size_t) (e - c);
        if (c[p] == ',') ++p;
    }
    p = s.find("\"topk\":[", p);
    if (p == std::string::npos) throw std::runtime_error(path + ": no topk");
    p += 8;
    for (;;) {
        while (c[p] == ',' || c[p] == '\n' || c[p] == ' ') ++p;
        if (c[p] != '[') break;         // "]" closes the list of positions
        ++p;
        TopRow row;
        while (c[p] == '[') {
            char * e;
            const long id = strtol(c + p + 1, &e, 10);
            const double v = strtod(e + 1, &e);
            p = (size_t) (e - c) + 1;   // past "]"
            if (c[p] == ',') ++p;
            row.emplace_back((int32_t) id, (float) v);
        }
        ++p;                            // past the "]" of the position
        d.rows.push_back(std::move(row));
    }
    return d;
}

inline void write_dump(const std::string & path, const char * engine, const TopDump & d) {
    FILE * f = fopen(path.c_str(), "w");
    if (!f) throw std::runtime_error("cannot write " + path);
    fprintf(f, "{\"model\":\"Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf\",\"n_vocab\":202048,\"chunk\":%zu,\"engine\":\"%s\",\"tokens\":[", d.tokens.size(), engine);
    for (size_t i = 0; i < d.tokens.size(); ++i) fprintf(f, "%s%d", i ? "," : "", d.tokens[i]);
    fprintf(f, "],\n\"topk\":[\n");
    for (size_t i = 0; i < d.rows.size(); ++i) {
        fprintf(f, "%s[", i ? ",\n" : "");
        for (size_t j = 0; j < d.rows[i].size(); ++j) fprintf(f, "%s[%d,%.9g]", j ? "," : "", d.rows[i][j].first, (double) d.rows[i][j].second);
        fprintf(f, "]");
    }
    fprintf(f, "\n]}\n");
    fclose(f);
}

struct TopStats {
    int positions = 0, top1 = 0, top5set = 0;
    double max_d = 0, sum_d = 0;
    long n_d = 0;
    int worst_pos = -1;
    std::vector<std::pair<int, float>> flips;   // (position, reference top1 - top2)
};

// Reference `a` against candidate `b` over positions [from, to): argmax agreement, equality of the top-5 sets, and
// |difference| of the logits of ids present in both lists.
inline TopStats compare(const TopDump & a, const TopDump & b, int from = 0, int to = -1) {
    TopStats s;
    const int n = (int) std::min(a.rows.size(), b.rows.size());
    if (to < 0 || to > n) to = n;
    for (int i = from; i < to; ++i) {
        const TopRow & ra = a.rows[(size_t) i];
        const TopRow & rb = b.rows[(size_t) i];
        ++s.positions;
        if (ra[0].first == rb[0].first) ++s.top1;
        else s.flips.emplace_back(i, ra[0].second - ra[1].second);
        std::vector<int32_t> sa, sb;
        for (int j = 0; j < 5; ++j) sa.push_back(ra[(size_t) j].first), sb.push_back(rb[(size_t) j].first);
        std::sort(sa.begin(), sa.end()), std::sort(sb.begin(), sb.end());
        s.top5set += sa == sb;
        for (const auto & x : ra)
            for (const auto & y : rb)
                if (x.first == y.first) {
                    const double dd = std::fabs((double) x.second - (double) y.second);
                    s.sum_d += dd, ++s.n_d;
                    if (dd > s.max_d) s.max_d = dd, s.worst_pos = i;
                }
    }
    return s;
}

inline void print_stats(const char * label, const TopStats & s) {
    printf("%-58s positions %5d  top-1 %8.4f %%  top-5 set %8.4f %%  |dlogit| over shared top-20: max %.6f (pos %d) mean %.7f\n", label, s.positions,
           s.positions ? 100.0 * s.top1 / s.positions : 0.0, s.positions ? 100.0 * s.top5set / s.positions : 0.0, s.max_d, s.worst_pos, s.n_d ? s.sum_d / s.n_d : 0.0);
    if (!s.flips.empty()) {
        printf("    argmax differs at (position, reference top1 - top2):");
        for (size_t i = 0; i < s.flips.size() && i < 12; ++i) printf(" (%d, %.4f)", s.flips[i].first, (double) s.flips[i].second);
        printf("%s\n", s.flips.size() > 12 ? " ..." : "");
    }
}

// Two full rows of logits.
inline void print_full(const char * label, const float * a, const float * b, int n) {
    double mx = 0, sum = 0;
    int am_a = 0, am_b = 0;
    for (int i = 0; i < n; ++i) {
        const double dd = std::fabs((double) a[i] - (double) b[i]);
        mx = std::max(mx, dd), sum += dd;
        if (a[i] > a[am_a]) am_a = i;
        if (b[i] > b[am_b]) am_b = i;
    }
    printf("%-58s all %d logits of the last position: max |d| %.6f  mean |d| %.7f  argmax %d / %d\n", label, n, mx, sum / n, am_a, am_b);
}

// Residual after a layer against a reference row: largest |difference| and the difference relative to the row's RMS.
inline void hidden_err(const float * a, const float * ref, int n, double * max_abs, double * rel_rms) {
    double mx = 0, se = 0, sr = 0;
    for (int i = 0; i < n; ++i) {
        const double dd = (double) a[i] - (double) ref[i];
        mx = std::max(mx, std::fabs(dd)), se += dd * dd, sr += (double) ref[i] * (double) ref[i];
    }
    *max_abs = mx, *rel_rms = std::sqrt(se / std::max(sr, 1e-300));
}

inline uint64_t hash_bits(const float * x, size_t n) {
    uint64_t h = 1469598103934665603ull;
    const unsigned char * p = (const unsigned char *) x;
    for (size_t i = 0; i < n * 4; ++i) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

} // namespace muse_test
