// Scalar reference implementation of Qwen3.8 Flash Next. One token of one sequence per
// call, plain loops, float32. It is written to be read next to the model definition and
// compared with, not to be fast: every optimized path of the native engine is checked
// against it, and it is itself checked against the patched llama.cpp reference backend.

#include "housho/native/qwen38.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace housho::native {

namespace {

inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float silu(float x) { return x * sigmoid(x); }
inline float softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

// A weight matrix with ggml layout: dims {n_in, n_out, [n_mat]}, row j holds the n_in
// coefficients of output j. Rows are decoded on demand, so quantized files work unchanged.
struct Mat {
    const GTensor * t = nullptr;
    int n_in = 0, n_out = 0;

    Mat() = default;
    explicit Mat(const GTensor & g) : t(&g), n_in((int) g.dim(0)), n_out((int) g.dim(1)) {}

    const float * row(int64_t j, std::vector<float> & tmp) const {
        if (t->type == GType::F32) return (const float *) t->data + j * n_in;
        tmp.resize(n_in);
        dequantize(*t, (uint64_t) j * n_in, n_in, tmp.data());
        return tmp.data();
    }

    // The reference backend multiplies quantized weights with activations that it first
    // rounds to 8 bits (blocks of 32 or 256 with one scale each) or to bfloat16. The native
    // engine keeps activations in floating point. To tell that rounding apart from a real
    // difference, the comparison test can ask for the same rounding here.
    static bool & emulate_act_quant() {
        static bool on = false;
        return on;
    }
    void round_like_backend(std::vector<float> & x) const { round_as(x, t->type); }
    static void round_as(std::vector<float> & x, GType type) {
        const int n = (int) x.size();
        auto blocks = [&](int bs, bool k_style) {
            for (int b = 0; b + bs <= n; b += bs) {
                float amax = 0, mx = 0;
                for (int i = 0; i < bs; ++i)
                    if (std::fabs(x[b + i]) > amax) {
                        amax = std::fabs(x[b + i]);
                        mx = x[b + i];
                    }
                if (amax == 0) continue;
                if (k_style) {
                    const float iscale = -127.0f / mx;
                    for (int i = 0; i < bs; ++i) x[b + i] = std::min(127.0f, std::nearbyint(iscale * x[b + i])) / iscale;
                } else {
                    const float d = amax / 127.0f, id = 127.0f / amax;
                    const float ds = f16_round(d);
                    for (int i = 0; i < bs; ++i) x[b + i] = std::nearbyint(x[b + i] * id) * ds;
                }
            }
        };
        switch (type) {
            case GType::Q8_0: case GType::IQ4_NL: if (n % 32 == 0) blocks(32, false); break;
            case GType::Q6_K: case GType::IQ4_XS: case GType::IQ3_S: if (n % 256 == 0) blocks(256, true); break;
            case GType::BF16:
                for (auto & v : x) {
                    uint32_t u;
                    memcpy(&u, &v, 4);
                    u = (u + (0x7fff + ((u >> 16) & 1))) & 0xffff0000u;
                    memcpy(&v, &u, 4);
                }
                break;
            default: break;
        }
    }
    static float f16_round(float f) {
        int e;
        const float m = std::frexp(f, &e); // f = m * 2^e, 0.5 <= |m| < 1
        if (f == 0) return f;
        if (e < -13) return std::ldexp(std::nearbyint(std::ldexp(f, 24)), -24); // subnormal float16
        return std::ldexp(std::nearbyint(std::ldexp(m, 11)), e - 11);
    }

    // y[0..n_out) = W x, for the matrix with index `mat` of a 3-D tensor
    void mul(const float * x_in, float * y, int64_t mat = 0) const {
        std::vector<float> xq;
        const float * x = x_in;
        if (emulate_act_quant() && t->type != GType::F32) {
            xq.assign(x_in, x_in + n_in);
            round_like_backend(xq);
            x = xq.data();
        }
        // products are accumulated in double: this is the numerical reference
        #pragma omp parallel if ((int64_t) n_out * n_in > 100000)
        {
            std::vector<float> tmp;
            #pragma omp for schedule(static)
            for (int j = 0; j < n_out; ++j) {
                const float * r = row(mat * n_out + j, tmp);
                double a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                int i = 0;
                for (; i + 4 <= n_in; i += 4) {
                    a0 += (double) r[i] * x[i];
                    a1 += (double) r[i + 1] * x[i + 1];
                    a2 += (double) r[i + 2] * x[i + 2];
                    a3 += (double) r[i + 3] * x[i + 3];
                }
                for (; i < n_in; ++i) a0 += (double) r[i] * x[i];
                y[j] = (float) ((a0 + a1) + (a2 + a3));
            }
        }
    }
};

struct Vec {
    std::vector<float> v;
    Vec() = default;
    explicit Vec(const GTensor & g) : v(to_f32(g)) {}
    float operator[](size_t i) const { return v[i]; }
};

// x / sqrt(mean(x^2) + eps), in place
void rms_norm(float * x, int n, float eps) {
    double sum = 0;
    for (int i = 0; i < n; ++i) sum += (double) x[i] * x[i];
    const float scale = 1.0f / std::sqrt((float) (sum / n) + eps);
    for (int i = 0; i < n; ++i) x[i] *= scale;
}

void l2_norm(float * x, int n, float eps) {
    double sum = 0;
    for (int i = 0; i < n; ++i) sum += (double) x[i] * x[i];
    const float scale = 1.0f / std::max(std::sqrt((float) sum), eps);
    for (int i = 0; i < n; ++i) x[i] *= scale;
}

float round_f16(float f) {
    // nearest float16 value, as stored by a half-precision cache
    uint32_t x;
    memcpy(&x, &f, 4);
    const uint32_t sign = x & 0x80000000u;
    const int32_t exp = (int32_t) ((x >> 23) & 0xff) - 127;
    if (exp > 15) return f; // out of range for the values met here; left unchanged
    if (exp < -14) {
        // subnormal half: quantum 2^-24
        const float q = std::ldexp(1.0f, -24);
        return std::nearbyint(f / q) * q;
    }
    (void) sign;
    const float q = std::ldexp(1.0f, exp - 10);
    return std::nearbyint(f / q) * q;
}

void round_to(float * x, size_t n, Fmt f) {
    switch (f) {
        case Fmt::F32: return;
        case Fmt::F16:
            for (size_t i = 0; i < n; ++i) x[i] = Mat::f16_round(x[i]);
            return;
        case Fmt::BF16:
            for (size_t i = 0; i < n; ++i) {
                uint32_t u;
                memcpy(&u, &x[i], 4);
                u = (u + (0x7fff + ((u >> 16) & 1))) & 0xffff0000u;
                memcpy(&x[i], &u, 4);
            }
            return;
        case Fmt::I8:
            for (size_t b = 0; b < n; b += 32) {
                const size_t e = std::min(n, b + 32);
                float amax = 0;
                for (size_t i = b; i < e; ++i) amax = std::max(amax, std::fabs(x[i]));
                if (amax == 0) continue;
                const float d = amax / 127.0f;
                for (size_t i = b; i < e; ++i) x[i] = std::nearbyint(x[i] / d) * d;
            }
            return;
    }
}
void round_to(std::vector<float> & x, Fmt f) { round_to(x.data(), x.size(), f); }

} // namespace

struct QwenRef::Weights {
    Mat tok_embd, output, head_down, head_up, ple_table;
    Vec head_norm;
    struct Layer {
        Vec hc_attn_norm, hc_ffn_norm;
        Mat hc_attn_down, hc_attn_up, hc_attn_inject, hc_ffn_down, hc_ffn_up, hc_ffn_inject;
        // recurrent
        Mat qkv, gate, beta, alpha, out;
        Vec conv, dt, a, norm;
        // attention
        Mat wq, wk, wv, wo, idx_q, idx_k;
        Vec q_norm, k_norm, idx_q_norm, idx_k_norm;
        // PLE
        Mat ple_key, ple_value;
        Vec ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv;
        // feed forward
        Mat gate_inp, down_exps, gate_exps, up_exps, gate_shexp, up_shexp, down_shexp;
        Vec gate_inp_shexp;
    };
    std::vector<Layer> layers;
};

QwenConfig QwenConfig::from(const Gguf & g) {
    const std::string arch = g.str("general.architecture");
    if (arch != "qwen4exp") throw std::runtime_error("qwen38: architecture is '" + arch + "', expected qwen4exp");
    auto k = [&](const char * s) { return arch + "." + s; };
    QwenConfig c;
    c.n_layer = (int) g.u64(k("block_count"));
    c.n_embd = (int) g.u64(k("embedding_length"));
    c.n_head = (int) g.u64(k("attention.head_count"));
    c.n_head_kv = (int) g.u64(k("attention.head_count_kv"));
    c.head_dim = (int) g.u64(k("attention.key_length"));
    if (g.u64(k("attention.value_length")) != (uint64_t) c.head_dim) throw std::runtime_error("qwen38: key and value head sizes differ");
    c.n_rot = (int) g.u64(k("rope.dimension_count"));
    const auto sec = g.u64s(k("rope.dimension_sections"));
    for (size_t i = 0; i < 4 && i < sec.size(); ++i) c.rope_sections[i] = (int) sec[i];
    c.rope_freq_base = (float) g.f64(k("rope.freq_base"), 10000.0);
    c.eps = (float) g.f64(k("attention.layer_norm_rms_epsilon"));
    c.n_expert = (int) g.u64(k("expert_count"));
    c.n_expert_used = (int) g.u64(k("expert_used_count"));
    c.n_ff_exp = (int) g.u64(k("expert_feed_forward_length"));
    c.n_ff_shexp = (int) g.u64(k("expert_shared_feed_forward_length"));
    c.ssm_conv = (int) g.u64(k("ssm.conv_kernel"));
    c.ssm_state = (int) g.u64(k("ssm.state_size"));
    c.ssm_groups = (int) g.u64(k("ssm.group_count"));
    c.ssm_rank = (int) g.u64(k("ssm.time_step_rank"));
    if (g.u64(k("ssm.inner_size")) != (uint64_t) c.value_dim()) throw std::runtime_error("qwen38: ssm.inner_size is not state_size * time_step_rank");
    c.hc = (int) g.u64(k("hyper_connection.count"));
    c.hc_low_rank = (int) g.u64(k("hyper_connection.low_rank"));
    c.idx_heads = (int) g.u64(k("attention.indexer.head_count"));
    c.idx_dim = (int) g.u64(k("attention.indexer.key_length"));
    c.idx_top_k = (int) g.u64(k("attention.indexer.top_k"));
    const auto ratios = g.u64s(k("attention.compress_ratios"));
    const uint64_t interval = g.u64(k("full_attention_interval"), 4);
    c.compress_ratio.assign(c.n_layer, 0);
    c.is_recurrent.assign(c.n_layer, 0);
    c.is_ple.assign(c.n_layer, 0);
    for (int i = 0; i < c.n_layer; ++i) {
        c.is_recurrent[i] = (uint64_t) (i + 1) % interval != 0;
        if ((size_t) i < ratios.size()) c.compress_ratio[i] = (int) ratios[i];
        if (!c.is_recurrent[i] && c.compress_ratio[i] <= 0) throw std::runtime_error("qwen38: attention layer without a compress ratio");
    }
    for (auto il : g.u64s(k("ple.layers"))) c.is_ple.at(il) = 1;
    if (g.has(k("ple.layers"))) {
        c.ple_ngram = (int) g.u64(k("ple.ngram_size"));
        c.ple_heads_per_ngram = (int) g.u64(k("ple.heads_per_ngram"));
        c.ple_conv = (int) g.u64(k("ple.conv_kernel"));
        c.ple_eos = g.u64(k("ple.eos_token_id"));
        c.ple_dim = (int) g.u64(k("embedding_length_per_layer_input"));
        c.ple_mult = g.u64s(k("ple.layer_multipliers"));
        c.ple_offsets = g.u64s(k("ple.head_offsets"));
        c.ple_vocab = g.u64s(k("ple.head_vocab_sizes"));
        if (c.ple_dim * c.ple_heads() != c.n_embd) throw std::runtime_error("qwen38: PLE heads do not add up to the embedding width");
    }
    c.n_vocab = (int) g.get("token_embd.weight").dim(1);
    if (c.head_dim * c.n_head != c.ssm_state * c.ssm_rank && false) throw std::runtime_error("unreachable");
    return c;
}

std::string QwenConfig::describe() const {
    std::ostringstream o;
    int n_attn = 0, n_ple = 0;
    for (int i = 0; i < n_layer; ++i) {
        n_attn += !is_recurrent[i];
        n_ple += is_ple[i];
    }
    o << "layers " << n_layer << " (" << n_layer - n_attn << " delta-net, " << n_attn << " sparse attention, " << n_ple << " with PLE), d " << n_embd
      << ", streams " << hc << ", vocab " << n_vocab << ", heads " << n_head << "/" << n_head_kv << " x " << head_dim << ", experts " << n_expert
      << " top " << n_expert_used << " ff " << n_ff_exp << ", delta-net " << ssm_rank << " heads x " << ssm_state << "^2, indexer " << idx_heads
      << " x " << idx_dim << " budget " << idx_top_k;
    return o.str();
}

size_t QwenState::recurrent_bytes() const {
    size_t n = ple_tokens.size() * sizeof(int32_t);
    for (auto & l : layers) n += (l.conv.size() + l.s.size() + l.ple_conv.size()) * sizeof(float);
    return n;
}

size_t QwenState::bytes() const { return recurrent_bytes() + (ctx.pool() ? (size_t) ctx.n_pages() * ctx.pool()->page_bytes() : 0); }

QwenState QwenState::fork() const {
    QwenState f;
    f.pos = pos;
    f.ple_tokens = ple_tokens;
    f.layers = layers;
    f.ctx = ctx.fork();
    return f;
}

QwenRef::QwenRef(const std::string & path) : gguf_(path), cfg_(QwenConfig::from(gguf_)), w_(new Weights) {
    const Gguf & g = gguf_;
    auto M = [&](const std::string & n) { return Mat(g.get(n)); };
    auto V = [&](const std::string & n) { return Vec(g.get(n)); };
    w_->tok_embd = M("token_embd.weight");
    w_->output = g.find("output.weight") ? M("output.weight") : w_->tok_embd;
    w_->head_norm = V("output_hc_norm.weight");
    w_->head_down = M("output_hc_down.weight");
    w_->head_up = M("output_hc_up.weight");
    if (cfg_.ple_ngram > 0) w_->ple_table = M("per_layer_token_embd.weight");
    w_->layers.resize(cfg_.n_layer);
    for (int il = 0; il < cfg_.n_layer; ++il) {
        auto & L = w_->layers[il];
        const std::string b = "blk." + std::to_string(il) + ".";
        L.hc_attn_norm = V(b + "hc_attn_norm.weight");
        L.hc_attn_down = M(b + "hc_attn_down.weight");
        L.hc_attn_up = M(b + "hc_attn_up.weight");
        L.hc_attn_inject = M(b + "hc_attn_inject.weight");
        L.hc_ffn_norm = V(b + "hc_ffn_norm.weight");
        L.hc_ffn_down = M(b + "hc_ffn_down.weight");
        L.hc_ffn_up = M(b + "hc_ffn_up.weight");
        L.hc_ffn_inject = M(b + "hc_ffn_inject.weight");
        if (cfg_.is_recurrent[il]) {
            L.qkv = M(b + "attn_qkv.weight");
            L.gate = M(b + "attn_gate.weight");
            L.conv = V(b + "ssm_conv1d.weight");
            L.dt = V(b + "ssm_dt.bias");
            L.a = V(b + "ssm_a");
            L.beta = M(b + "ssm_beta.weight");
            L.alpha = M(b + "ssm_alpha.weight");
            L.norm = V(b + "ssm_norm.weight");
            L.out = M(b + "ssm_out.weight");
        } else {
            L.wq = M(b + "attn_q.weight");
            L.wk = M(b + "attn_k.weight");
            L.wv = M(b + "attn_v.weight");
            L.wo = M(b + "attn_output.weight");
            L.q_norm = V(b + "attn_q_norm.weight");
            L.k_norm = V(b + "attn_k_norm.weight");
            L.idx_q = M(b + "indexer.q_proj.weight");
            L.idx_k = M(b + "indexer.k_proj.weight");
            L.idx_q_norm = V(b + "indexer.q_norm.weight");
            L.idx_k_norm = V(b + "indexer.k_norm.weight");
        }
        if (cfg_.is_ple[il]) {
            L.ple_key = M(b + "ple_key.weight");
            L.ple_value = M(b + "ple_value.weight");
            L.ple_norm_key = V(b + "ple_norm_key.weight");
            L.ple_norm_query = V(b + "ple_norm_query.weight");
            L.ple_norm_conv = V(b + "ple_norm_conv.weight");
            L.ple_conv = V(b + "ple_conv1d.weight");
        }
        L.gate_inp = M(b + "ffn_gate_inp.weight");
        L.down_exps = M(b + "ffn_down_exps.weight");
        L.gate_exps = M(b + "ffn_gate_exps.weight");
        L.up_exps = M(b + "ffn_up_exps.weight");
        L.gate_inp_shexp = V(b + "ffn_gate_inp_shexp.weight");
        L.gate_shexp = M(b + "ffn_gate_shexp.weight");
        L.up_shexp = M(b + "ffn_up_shexp.weight");
        L.down_shexp = M(b + "ffn_down_shexp.weight");
    }
    int n_attn = 0;
    attn_index_.assign(cfg_.n_layer, -1);
    for (int il = 0; il < cfg_.n_layer; ++il)
        if (!cfg_.is_recurrent[il]) attn_index_[il] = n_attn++;
    pool_.reset(new PagePool(n_attn, cfg_.head_dim * cfg_.n_head_kv, cfg_.idx_dim));
}

QwenRef::~QwenRef() = default;

void QwenRef::emulate_backend_rounding(bool on) { Mat::emulate_act_quant() = on; }

QwenState QwenRef::new_state() const {
    const auto & c = cfg_;
    QwenState st;
    st.ctx = Context(pool_.get());
    st.layers.resize(c.n_layer);
    for (int il = 0; il < c.n_layer; ++il) {
        auto & l = st.layers[il];
        if (c.is_recurrent[il]) {
            l.conv.assign((size_t) (c.ssm_conv - 1) * c.conv_dim(), 0.0f);
            l.s.assign((size_t) c.ssm_rank * c.ssm_state * c.ssm_state, 0.0f);
        }
        if (c.is_ple[il]) l.ple_conv.assign((size_t) (c.ple_conv - 1) * c.ple_ngram * c.hc_dim(), 0.0f);
    }
    return st;
}

namespace {

// Rotary embedding of the model ("interleaved M-RoPE"). For text all position components
// are the token position, so every rotated pair i of the first n_rot dimensions turns by
// pos * base^(-2i/n_rot); pairs are (i, i + n_rot/2). Dimensions past n_rot are unchanged.
void rope(float * x, int n_rot, float freq_base, int pos) {
    const float theta_scale = std::pow(freq_base, -2.0f / (float) n_rot);
    float theta = (float) pos;
    const int half = n_rot / 2;
    for (int i = 0; i < half; ++i) {
        const float c = std::cos(theta), s = std::sin(theta);
        const float x0 = x[i], x1 = x[i + half];
        x[i] = x0 * c - x1 * s;
        x[i + half] = x0 * s + x1 * c;
        theta *= theta_scale;
    }
}

} // namespace

void QwenRef::step(QwenState & st, int32_t token, float * logits, QwenTrace * trace) const {
    const auto & c = cfg_;
    const int d = c.n_embd, hc = c.hc, hcd = c.hc_dim();
    const int pos = st.pos;
    std::vector<float> tmp;
    if (st.ctx.size() != pos) throw std::logic_error("qwen38: context and position are out of step");
    st.ctx.append();

    if (trace) {
        trace->attended.assign(c.n_layer, {});
        trace->scores.assign(c.n_layer, {});
        trace->experts.assign(c.n_layer, {});
        trace->router_margin.assign(c.n_layer, 0.0f);
        trace->hidden.assign(c.n_layer, {});
    }

    // wide residual: hc copies of the token embedding, stream-major
    std::vector<float> res((size_t) hcd);
    {
        const float * e = w_->tok_embd.row(token, tmp);
        for (int s = 0; s < hc; ++s) memcpy(&res[(size_t) s * d], e, sizeof(float) * d);
    }

    // hyper-connection mix: grouped norm, low-rank gate over all streams, mean of the streams
    auto hc_mix = [&](const Vec & w_norm, const Mat & w_down, const Mat & w_up, const Mat * w_inject, std::vector<float> & mixed,
                      std::vector<float> & inject) {
        std::vector<float> xn(res);
        for (int s = 0; s < hc; ++s) rms_norm(&xn[(size_t) s * d], d, c.eps);
        for (int i = 0; i < hcd; ++i) xn[i] *= w_norm[i];
        round_to(xn, precision.norm_out);
        std::vector<float> lo(c.hc_low_rank), gate(hcd);
        w_down.mul(xn.data(), lo.data());
        for (auto & x : lo) x = silu(x / (float) hc);
        w_up.mul(lo.data(), gate.data());
        mixed.assign(d, 0.0f);
        for (int s = 0; s < hc; ++s)
            for (int i = 0; i < d; ++i) mixed[i] += xn[(size_t) s * d + i] * sigmoid(gate[(size_t) s * d + i]);
        for (auto & x : mixed) x /= (float) hc;
        if (w_inject) {
            inject.resize(hc);
            w_inject->mul(xn.data(), inject.data());
        }
    };
    auto hc_combine = [&](const std::vector<float> & block, const std::vector<float> & inject) {
        for (int s = 0; s < hc; ++s) {
            const float w = 2.0f * sigmoid(inject[s] / (float) hc);
            for (int i = 0; i < d; ++i) res[(size_t) s * d + i] += block[i] * w;
        }
    };
    auto grouped_norm = [&](std::vector<float> & x, const Vec & w) {
        for (int s = 0; s < hc; ++s) rms_norm(&x[(size_t) s * d], d, c.eps);
        for (int i = 0; i < hcd; ++i) x[i] *= w[i];
    };

    for (int il = 0; il < c.n_layer; ++il) {
        const auto & L = w_->layers[il];
        auto & S = st.layers[il];

        // ---- PLE: hashed n-gram embedding gated by the residual, plus a dilated causal conv
        if (c.is_ple[il]) {
            const int n_gram = c.ple_ngram, n_heads = c.ple_heads();
            std::vector<int64_t> ctx(n_gram);
            ctx[0] = token;
            bool cut = false;
            for (int s = 1; s < n_gram; ++s) {
                int64_t t = (int64_t) c.ple_eos;
                const int have = (int) st.ple_tokens.size();
                if (!cut && s <= have && pos - s >= 0) t = st.ple_tokens[have - s];
                ctx[s] = cut ? (int64_t) c.ple_eos : t;
                if (ctx[s] == (int64_t) c.ple_eos) cut = true;
            }
            std::vector<float> emb(d);
            for (int n = 2; n <= n_gram; ++n) {
                uint64_t mixed = (uint64_t) ctx[0] * c.ple_mult[0];
                for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * c.ple_mult[j];
                for (int g = 0; g < c.ple_heads_per_ngram; ++g) {
                    const int h = (n - 2) * c.ple_heads_per_ngram + g;
                    const uint64_t row = mixed % c.ple_vocab[h] + c.ple_offsets[h];
                    const float * r = w_->ple_table.row((int64_t) row, tmp);
                    memcpy(&emb[(size_t) h * c.ple_dim], r, sizeof(float) * c.ple_dim);
                }
            }
            (void) n_heads;
            std::vector<float> key(hcd), value(d), query(res);
            L.ple_key.mul(emb.data(), key.data());
            L.ple_value.mul(emb.data(), value.data());
            grouped_norm(key, L.ple_norm_key);
            grouped_norm(query, L.ple_norm_query);
            std::vector<float> gated(hcd);
            for (int s = 0; s < hc; ++s) {
                double dot = 0;
                for (int i = 0; i < d; ++i) dot += (double) key[(size_t) s * d + i] * query[(size_t) s * d + i];
                const float sc = (float) dot / std::sqrt((float) d);
                const float sgn = sc > 0 ? 1.0f : (sc < 0 ? -1.0f : 0.0f);
                const float gate = sigmoid(sgn * std::sqrt(std::max(std::fabs(sc), 1e-6f)));
                for (int i = 0; i < d; ++i) gated[(size_t) s * d + i] = value[i] * gate;
            }
            std::vector<float> normalized(gated);
            grouped_norm(normalized, L.ple_norm_conv);
            // out[ch] = sum_k w[k, ch] * x[t - (K-1-k)*dil][ch]; history holds x[t-hist .. t-1]
            const int K = c.ple_conv, dil = c.ple_ngram, hist = (K - 1) * dil;
            std::vector<float> conv(hcd);
            for (int ch = 0; ch < hcd; ++ch) {
                float acc = 0;
                for (int k = 0; k < K; ++k) {
                    const int back = (K - 1 - k) * dil;
                    const float x = back == 0 ? normalized[ch] : S.ple_conv[(size_t) (hist - back) * hcd + ch];
                    acc += L.ple_conv.v[(size_t) ch * K + k] * x;
                }
                conv[ch] = silu(acc);
            }
            // shift the history and append this token
            if (hist > 1) memmove(S.ple_conv.data(), S.ple_conv.data() + hcd, sizeof(float) * (size_t) (hist - 1) * hcd);
            memcpy(&S.ple_conv[(size_t) (hist - 1) * hcd], normalized.data(), sizeof(float) * hcd);
            for (int i = 0; i < hcd; ++i) res[i] += gated[i] + conv[i];
        }

        std::vector<float> cur, inject, block(d);
        hc_mix(L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, &L.hc_attn_inject, cur, inject);
        if (trace && trace->debug_layer == il) trace->debug["mix_in"] = cur;
        if (trace && trace->debug_layer == il) trace->debug["mix_inject"] = inject;

        if (c.is_recurrent[il]) {
            // ---- gated delta net
            const int Sd = c.ssm_state, Hk = c.ssm_groups, Hv = c.ssm_rank;
            const int kd = c.key_dim(), vd = c.value_dim(), cd = c.conv_dim(), K = c.ssm_conv;
            std::vector<float> qkv(cd), z(vd), beta(Hv), alpha(Hv);
            std::vector<float> pin(cur);
            round_to(pin, precision.gdn_proj_in);
            L.qkv.mul(pin.data(), qkv.data());
            L.gate.mul(pin.data(), z.data());
            L.beta.mul(pin.data(), beta.data());
            L.alpha.mul(pin.data(), alpha.data());
            if (trace && trace->debug_layer == il) trace->debug["gdn_qkv"] = qkv;
            if (trace && trace->debug_layer == il) trace->debug["gdn_z"] = z;
            if (trace && trace->debug_layer == il) trace->debug["gdn_beta_raw"] = beta;
            if (trace && trace->debug_layer == il) trace->debug["gdn_alpha_raw"] = alpha;

            // causal depthwise conv over the last K inputs, then silu
            std::vector<float> co(cd);
            for (int ch = 0; ch < cd; ++ch) {
                float acc = 0;
                for (int k = 0; k < K - 1; ++k) acc += S.conv[(size_t) k * cd + ch] * L.conv.v[(size_t) ch * K + k];
                acc += qkv[ch] * L.conv.v[(size_t) ch * K + (K - 1)];
                co[ch] = silu(acc);
            }
            if (K > 2) memmove(S.conv.data(), S.conv.data() + cd, sizeof(float) * (size_t) (K - 2) * cd);
            if (K > 1) memcpy(&S.conv[(size_t) (K - 2) * cd], qkv.data(), sizeof(float) * cd);

            float * q = co.data();
            if (trace && trace->debug_layer == il) trace->debug["gdn_conv_silu"] = co;
            float * k = co.data() + kd;
            float * v = co.data() + 2 * kd;
            for (int h = 0; h < Hk; ++h) {
                l2_norm(q + h * Sd, Sd, c.eps);
                l2_norm(k + h * Sd, Sd, c.eps);
            }
            const float qscale = 1.0f / std::sqrt((float) Sd);
            std::vector<float> o(vd);
            for (int h = 0; h < Hv; ++h) {
                const float * qh = q + (h % Hk) * Sd;
                const float * kh = k + (h % Hk) * Sd;
                const float * vh = v + h * Sd;
                float * s = &S.s[(size_t) h * Sd * Sd]; // s[i + j*Sd]
                const float g = std::exp(softplus(alpha[h] + L.dt[h]) * L.a[h]);
                const float b = sigmoid(beta[h]);
                for (int j = 0; j < Sd; ++j) {
                    float * col = s + (size_t) j * Sd;
                    float sk = 0;
                    for (int i = 0; i < Sd; ++i) {
                        col[i] *= g;
                        sk += col[i] * kh[i];
                    }
                    const float dj = (vh[j] - sk) * b;
                    float acc = 0;
                    for (int i = 0; i < Sd; ++i) {
                        col[i] += kh[i] * dj;
                        acc += col[i] * qh[i] * qscale;
                    }
                    o[(size_t) h * Sd + j] = acc;
                }
            }
            round_to(S.s, precision.gdn_state);
            // gated norm: rms over each head, weight, sigmoid of the gate projection
            if (trace && trace->debug_layer == il) trace->debug["gdn_o_raw"] = o;
            for (int h = 0; h < Hv; ++h) {
                rms_norm(&o[(size_t) h * Sd], Sd, c.eps);
                for (int j = 0; j < Sd; ++j) o[(size_t) h * Sd + j] *= L.norm[j] * sigmoid(z[(size_t) h * Sd + j]);
            }
            L.out.mul(o.data(), block.data());
            if (trace && trace->debug_layer == il) trace->debug["gdn_o_gated"] = o;
            if (trace && trace->debug_layer == il) trace->debug["gdn_out"] = block;
        } else {
            // ---- block-sparse attention
            const int hd = c.head_dim, nh = c.n_head, nkv = c.n_head_kv, r = c.compress_ratio[il];
            const int kvw = hd * nkv;

            // indexer key of this token (raw; pooled per block when scored)
            std::vector<float> ik(c.idx_dim);
            L.idx_k.mul(cur.data(), ik.data());
            if (f16_cache) for (auto & x : ik) x = round_f16(x);
            round_to(ik, precision.indexer);
            const int al = attn_index_[il];
            memcpy(st.ctx.idx(al, pos), ik.data(), sizeof(float) * c.idx_dim);

            std::vector<float> qfull((size_t) 2 * hd * nh), kcur(kvw), vcur(kvw);
            L.wq.mul(cur.data(), qfull.data());
            L.wk.mul(cur.data(), kcur.data());
            L.wv.mul(cur.data(), vcur.data());
            std::vector<float> q((size_t) hd * nh), gate((size_t) hd * nh);
            for (int h = 0; h < nh; ++h) {
                memcpy(&q[(size_t) h * hd], &qfull[(size_t) h * 2 * hd], sizeof(float) * hd);
                memcpy(&gate[(size_t) h * hd], &qfull[(size_t) h * 2 * hd + hd], sizeof(float) * hd);
                rms_norm(&q[(size_t) h * hd], hd, c.eps);
                for (int i = 0; i < hd; ++i) q[(size_t) h * hd + i] *= L.q_norm[i];
                rope(&q[(size_t) h * hd], c.n_rot, c.rope_freq_base, pos);
            }
            for (int h = 0; h < nkv; ++h) {
                rms_norm(&kcur[(size_t) h * hd], hd, c.eps);
                for (int i = 0; i < hd; ++i) kcur[(size_t) h * hd + i] *= L.k_norm[i];
                rope(&kcur[(size_t) h * hd], c.n_rot, c.rope_freq_base, pos);
            }
            if (f16_cache) {
                for (auto & x : kcur) x = round_f16(x);
                for (auto & x : vcur) x = round_f16(x);
            }
            round_to(kcur, precision.kv_cache);
            round_to(vcur, precision.kv_cache);
            memcpy(st.ctx.k(al, pos), kcur.data(), sizeof(float) * kvw);
            memcpy(st.ctx.v(al, pos), vcur.data(), sizeof(float) * kvw);

            // which positions the query may attend to
            const int n = pos + 1;
            std::vector<int> vis;
            const int budget = c.idx_top_k + r - 1;
            if (n <= budget) {
                vis.resize(n);
                std::iota(vis.begin(), vis.end(), 0);
            } else {
                const int tail_start = n / r * r;
                const int n_blocks = tail_start / r;
                std::vector<float> iq((size_t) c.idx_dim * c.idx_heads);
                L.idx_q.mul(cur.data(), iq.data());
                for (int h = 0; h < c.idx_heads; ++h) {
                    float * x = &iq[(size_t) h * c.idx_dim];
                    rms_norm(x, c.idx_dim, c.eps);
                    for (int i = 0; i < c.idx_dim; ++i) x[i] *= L.idx_q_norm[i];
                    rope(x, c.n_rot, c.rope_freq_base, pos);
                }
                round_to(iq, precision.indexer);
                std::vector<float> score(n_blocks);
                std::vector<float> pooled(c.idx_dim);
                for (int b = 0; b < n_blocks; ++b) {
                    std::fill(pooled.begin(), pooled.end(), 0.0f);
                    for (int m = 0; m < r; ++m) {
                        const float * key = st.ctx.idx(al, b * r + m);
                        for (int i = 0; i < c.idx_dim; ++i) pooled[i] += key[i];
                    }
                    for (auto & x : pooled) x *= 1.0f / (float) r;
                    rms_norm(pooled.data(), c.idx_dim, c.eps);
                    for (int i = 0; i < c.idx_dim; ++i) pooled[i] *= L.idx_k_norm[i];
                    rope(pooled.data(), c.n_rot, c.rope_freq_base, b * r);
                    float sc = 0;
                    for (int h = 0; h < c.idx_heads; ++h) {
                        float dot = 0;
                        for (int i = 0; i < c.idx_dim; ++i) dot += iq[(size_t) h * c.idx_dim + i] * pooled[i];
                        sc += std::max(dot, 0.0f);
                    }
                    score[b] = sc;
                }
                if (trace) trace->scores[il] = score;
                std::vector<int> order(n_blocks);
                std::iota(order.begin(), order.end(), 0);
                std::stable_sort(order.begin(), order.end(), [&](int a, int b2) { return score[a] > score[b2]; });
                const int whole = std::min(n_blocks, c.idx_top_k / r);
                for (int i = 0; i < whole; ++i)
                    for (int m = 0; m < r; ++m) vis.push_back(order[i] * r + m);
                const int tail = n - tail_start;
                if (tail_fill == TailFill::LowestFirst && whole < n_blocks)
                    for (int m = 0; m < r - 1 - tail; ++m) vis.push_back(order[whole] * r + m);
                for (int p = tail_start; p < n; ++p) vis.push_back(p);
                std::sort(vis.begin(), vis.end());
            }
            if (trace) trace->attended[il] = vis;

            const float kq_scale = 1.0f / std::sqrt((float) hd);
            const int per_kv = nh / nkv;
            std::vector<float> att((size_t) hd * nh, 0.0f), sc(vis.size());
            for (int h = 0; h < nh; ++h) {
                const int kvh = h / per_kv;
                float mx = -INFINITY;
                for (size_t t = 0; t < vis.size(); ++t) {
                    const float * kp = st.ctx.k(al, vis[t]) + (size_t) kvh * hd;
                    float dot = 0;
                    for (int i = 0; i < hd; ++i) dot += q[(size_t) h * hd + i] * kp[i];
                    sc[t] = dot * kq_scale;
                    mx = std::max(mx, sc[t]);
                }
                double sum = 0;
                for (auto & x : sc) {
                    x = std::exp(x - mx);
                    sum += x;
                }
                for (size_t t = 0; t < vis.size(); ++t) {
                    const float wgt = (float) (sc[t] / sum);
                    const float * vp = st.ctx.v(al, vis[t]) + (size_t) kvh * hd;
                    for (int i = 0; i < hd; ++i) att[(size_t) h * hd + i] += wgt * vp[i];
                }
            }
            for (size_t i = 0; i < att.size(); ++i) att[i] *= sigmoid(gate[i]);
            L.wo.mul(att.data(), block.data());
        }
        hc_combine(block, inject);

        // ---- feed forward: top-k of n_expert experts plus a gated shared expert
        hc_mix(L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, &L.hc_ffn_inject, cur, inject);
        if (trace && trace->debug_layer == il) trace->debug["ffn_mix_in"] = cur;
        if (trace && trace->debug_layer == il) trace->debug["res_after_mixer"] = res;
        {
            const int ne = c.n_expert, nu = c.n_expert_used, nf = c.n_ff_exp;
            std::vector<float> lg(ne);
            {
                std::vector<float> rin(cur);
                round_to(rin, precision.router_in);
                L.gate_inp.mul(rin.data(), lg.data());
            }
            std::vector<float> raw_logits;
            if (trace) raw_logits = lg;
            if (trace && trace->debug_layer == il) trace->debug["router_logits"] = lg;
            const float mx = *std::max_element(lg.begin(), lg.end());
            double sum = 0;
            for (auto & x : lg) {
                x = std::exp(x - mx);
                sum += x;
            }
            for (auto & x : lg) x = (float) (x / sum);
            std::vector<int> order(ne);
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int a, int b2) { return lg[a] > lg[b2]; });
            if (trace && nu < ne) trace->router_margin[il] = raw_logits[order[nu - 1]] - raw_logits[order[nu]];
            float wsum = 0;
            for (int i = 0; i < nu; ++i) wsum += lg[order[i]];
            wsum = std::max(wsum, 6.103515625e-5f);
            std::fill(block.begin(), block.end(), 0.0f);
            std::vector<float> up(nf), gt(nf), dn(d);
            std::vector<float> ein(cur);
            round_to(ein, precision.expert_in);
            for (int i = 0; i < nu; ++i) {
                const int e = order[i];
                if (trace) trace->experts[il].push_back(e);
                L.up_exps.mul(ein.data(), up.data(), e);
                L.gate_exps.mul(ein.data(), gt.data(), e);
                if (trace && trace->debug_layer == il) {
                    // the same product with the activation rounded in each of the backend's ways
                    const bool was = Mat::emulate_act_quant();
                    Mat::emulate_act_quant() = false;
                    const std::pair<const char *, GType> variants[] = {{"f32", GType::F32}, {"q8_0", GType::Q8_0}, {"q8_k", GType::Q6_K}, {"bf16", GType::BF16}};
                    for (auto & [vn, vt] : variants) {
                        std::vector<float> xr(cur), yr(nf);
                        Mat::round_as(xr, vt);
                        L.up_exps.mul(xr.data(), yr.data(), e);
                        trace->debug[std::string("up_") + vn + ":" + std::to_string(e)] = yr;
                    }
                    Mat::emulate_act_quant() = was;
                }
                if (trace && trace->debug_layer == il) {
                    trace->debug["up:" + std::to_string(e)] = up;
                    trace->debug["gate:" + std::to_string(e)] = gt;
                }
                for (int j = 0; j < nf; ++j) up[j] *= silu(gt[j]);
                round_to(up, precision.expert_in);
                L.down_exps.mul(up.data(), dn.data(), e);
                if (trace && trace->debug_layer == il) trace->debug["down:" + std::to_string(e)] = dn;
                const float wgt = lg[e] / wsum;
                for (int j = 0; j < d; ++j) block[j] += wgt * dn[j];
            }
            if (trace && trace->debug_layer == il) {
                trace->debug["moe_out"] = block;
                trace->debug["ffn_in"] = cur;
            }
            const int nfs = c.n_ff_shexp;
            std::vector<float> sup(nfs), sgt(nfs);
            L.up_shexp.mul(ein.data(), sup.data());
            L.gate_shexp.mul(ein.data(), sgt.data());
            for (int j = 0; j < nfs; ++j) sup[j] *= silu(sgt[j]);
            round_to(sup, precision.expert_in);
            L.down_shexp.mul(sup.data(), dn.data());
            double gdot = 0;
            for (int j = 0; j < d; ++j) gdot += (double) L.gate_inp_shexp[j] * cur[j];
            const float sg = sigmoid((float) gdot);
            for (int j = 0; j < d; ++j) block[j] += sg * dn[j];
        }
        hc_combine(block, inject);
        if (trace) trace->hidden[il] = res;
        if (trace && trace->teacher && (size_t) il < trace->teacher->size() && (*trace->teacher)[il].size() == res.size()) res = (*trace->teacher)[il];
    }

    // the final mixer is the output norm
    std::vector<float> cur, none;
    hc_mix(w_->head_norm, w_->head_down, w_->head_up, nullptr, cur, none);
    round_to(cur, precision.out_proj_in);
    w_->output.mul(cur.data(), logits);

    // sequence bookkeeping
    if (c.ple_ngram > 0) {
        st.ple_tokens.push_back(token);
        if ((int) st.ple_tokens.size() > c.ple_ngram - 1) st.ple_tokens.erase(st.ple_tokens.begin());
    }
    st.pos = pos + 1;
}

} // namespace housho::native
