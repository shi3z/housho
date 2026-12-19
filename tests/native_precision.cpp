// Precision sensitivity of single operations, measured with the native reference only.
//
// The token string is evaluated once in float32 (the baseline) and once per variant; a
// variant rounds exactly one kind of intermediate value to one format. All runs see the
// same tokens (teacher forcing on tokens), each keeps its own state, so the effect of the
// rounding on later positions through the recurrent state and the caches is included.
//
//   native_precision model.gguf tokens.txt [--tokens N] [--label NAME] [--variants a,b] > rows.jsonl
#include "housho/native/qwen38.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace housho::native;

namespace {
struct Variant {
    std::string op, fmt;
    Precision p;
    QwenState st;
    // accumulators
    double kl = 0, nll = 0, hid_err = 0, t = 0;
    long sets = 0, sets_same = 0, experts_common = 0, top1_same = 0, npos = 0, nnll = 0;
    double state_err = 0;
};
double log_softmax_at(const std::vector<float> & l, std::vector<double> & lp) {
    double mx = l[0];
    for (float x : l) mx = std::max(mx, (double) x);
    double sum = 0;
    for (float x : l) sum += std::exp(x - mx);
    const double lz = mx + std::log(sum);
    lp.resize(l.size());
    for (size_t i = 0; i < l.size(); ++i) lp[i] = l[i] - lz;
    return lz;
}
} // namespace

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s model.gguf tokens.txt [--tokens N] [--label NAME] [--variants op:fmt,...]\n", argv[0]);
        return 2;
    }
    int N = 1 << 30;
    std::string label = "text", only;
    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--tokens") N = atoi(argv[++i]);
        else if (a == "--label") label = argv[++i];
        else if (a == "--variants") only = argv[++i];
    }
    std::vector<int32_t> toks;
    {
        std::ifstream f(argv[2]);
        int t;
        while (f >> t && (int) toks.size() < N) toks.push_back(t);
    }
    N = (int) toks.size();

    QwenRef ref(argv[1]);
    const QwenConfig & c = ref.config();
    fprintf(stderr, "%s\n%d tokens (%s)\n", c.describe().c_str(), N, label.c_str());

    const std::pair<const char *, Fmt Precision::*> ops[] = {
        {"router_in", &Precision::router_in},     {"expert_in", &Precision::expert_in}, {"gdn_proj_in", &Precision::gdn_proj_in},
        {"gdn_state", &Precision::gdn_state},     {"kv_cache", &Precision::kv_cache},   {"indexer", &Precision::indexer},
        {"norm_out", &Precision::norm_out},       {"out_proj_in", &Precision::out_proj_in},
    };
    const std::pair<const char *, Fmt> fmts[] = {{"bf16", Fmt::BF16}, {"f16", Fmt::F16}, {"int8", Fmt::I8}};
    std::vector<Variant> vars;
    for (auto & [on, om] : ops)
        for (auto & [fn, ff] : fmts) {
            const std::string key = std::string(on) + ":" + fn;
            if (!only.empty() && ("," + only + ",").find("," + key + ",") == std::string::npos) continue;
            Variant v;
            v.op = on;
            v.fmt = fn;
            v.p.*om = ff;
            v.st = ref.new_state();
            vars.push_back(std::move(v));
        }
    {
        // everything that the llama.cpp CPU path rounds, at once, as one more variant
        Variant v;
        v.op = "all_matmul_inputs";
        v.fmt = "int8";
        v.p.router_in = Fmt::F32; // float32 weights there: the backend does not round this one
        v.p.expert_in = v.p.gdn_proj_in = v.p.norm_out = v.p.out_proj_in = Fmt::I8;
        v.st = ref.new_state();
        if (only.empty() || ("," + only + ",").find(",all_matmul_inputs:int8,") != std::string::npos) vars.push_back(std::move(v));
    }

    QwenState base = ref.new_state();
    std::vector<float> lb(c.n_vocab), lv(c.n_vocab);
    std::vector<double> lpb, lpv;
    QwenTrace tb, tv;
    double base_nll = 0, base_t = 0;
    long nnll = 0;
    std::vector<double> margins; // baseline router margins, all layers and positions
    auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };

    for (int p = 0; p < N; ++p) {
        double t0 = now();
        ref.precision = Precision();
        ref.step(base, toks[p], lb.data(), &tb);
        base_t += now() - t0;
        log_softmax_at(lb, lpb);
        const int top_b = (int) (std::max_element(lb.begin(), lb.end()) - lb.begin());
        const bool has_next = p + 1 < N;
        if (has_next) {
            base_nll -= lpb[toks[p + 1]];
            nnll++;
        }
        for (float m : tb.router_margin) margins.push_back(m);

        for (auto & v : vars) {
            t0 = now();
            ref.precision = v.p;
            ref.step(v.st, toks[p], lv.data(), &tv);
            v.t += now() - t0;
            log_softmax_at(lv, lpv);
            double kl = 0;
            for (int i = 0; i < c.n_vocab; ++i)
                if (lpb[i] > -40) kl += std::exp(lpb[i]) * (lpb[i] - lpv[i]);
            v.kl += kl;
            if (has_next) {
                v.nll -= lpv[toks[p + 1]];
                v.nnll++;
            }
            v.top1_same += top_b == (int) (std::max_element(lv.begin(), lv.end()) - lv.begin());
            for (int il = 0; il < c.n_layer; ++il) {
                std::vector<int> a(tb.experts[il]), b(tv.experts[il]), common;
                std::sort(a.begin(), a.end());
                std::sort(b.begin(), b.end());
                std::set_intersection(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(common));
                v.sets++;
                v.sets_same += a == b;
                v.experts_common += (long) common.size();
            }
            const auto & hb = tb.hidden[c.n_layer - 1];
            const auto & hv = tv.hidden[c.n_layer - 1];
            double num = 0, den = 0;
            for (size_t i = 0; i < hb.size(); ++i) {
                num += ((double) hb[i] - hv[i]) * ((double) hb[i] - hv[i]);
                den += (double) hb[i] * hb[i];
            }
            v.hid_err += std::sqrt(num / std::max(den, 1e-30));
            v.npos++;
        }
        if ((p + 1) % 16 == 0) fprintf(stderr, "  %d/%d positions, baseline %.2f s/token\n", p + 1, N, base_t / (p + 1));
    }
    ref.precision = Precision();

    // recurrent state error at the end of the string
    for (auto & v : vars) {
        double num = 0, den = 0;
        for (int il = 0; il < c.n_layer; ++il) {
            const auto & a = base.layers[il].s;
            const auto & b = v.st.layers[il].s;
            for (size_t i = 0; i < a.size(); ++i) {
                num += ((double) a[i] - b[i]) * ((double) a[i] - b[i]);
                den += (double) a[i] * a[i];
            }
        }
        v.state_err = std::sqrt(num / std::max(den, 1e-30));
    }

    std::sort(margins.begin(), margins.end());
    auto q = [&](double f) { return margins.empty() ? 0.0 : margins[(size_t) (f * (margins.size() - 1))]; };
    auto below = [&](double x) { return (double) (std::lower_bound(margins.begin(), margins.end(), x) - margins.begin()) / std::max<size_t>(1, margins.size()); };
    printf("{\"label\":\"%s\",\"row\":\"baseline\",\"tokens\":%d,\"ppl\":%.4f,\"s_per_token\":%.3f,\"router_margin_p01\":%.5g,\"router_margin_p10\":%.5g,"
           "\"router_margin_median\":%.5g,\"frac_margin_below_1e-3\":%.5g,\"frac_margin_below_1e-2\":%.5g,\"frac_margin_below_1e-1\":%.5g,\"n_router_decisions\":%zu}\n",
           label.c_str(), N, std::exp(base_nll / std::max(1L, nnll)), base_t / N, q(0.01), q(0.10), q(0.5), below(1e-3), below(1e-2), below(1e-1), margins.size());
    for (auto & v : vars)
        printf("{\"label\":\"%s\",\"row\":\"variant\",\"op\":\"%s\",\"fmt\":\"%s\",\"tokens\":%d,\"expert_set_agreement\":%.5f,\"expert_overlap\":%.5f,"
               "\"top1_agreement\":%.5f,\"kl_mean\":%.6g,\"ppl\":%.4f,\"ppl_baseline\":%.4f,\"hidden_rel_err_mean\":%.5g,\"gdn_state_rel_err_end\":%.5g}\n",
               label.c_str(), v.op.c_str(), v.fmt.c_str(), N, (double) v.sets_same / v.sets, (double) v.experts_common / (v.sets * c.n_expert_used),
               (double) v.top1_same / v.npos, v.kl / v.npos, std::exp(v.nll / std::max(1L, v.nnll)), std::exp(base_nll / std::max(1L, nnll)),
               v.hid_err / v.npos, v.state_err);
    return 0;
}
