// CPU reference implementation of NemoChonk. One token of one sequence per step, plain
// loops, float32 values with products accumulated in float64. Written to be read next to
// the upstream model definition (llama.cpp reference tree, src/models/nemochonk.cpp) and
// to be compared with: tests/nemochonk_ref_check.cpp checks it against that reference.
// Each block below names the upstream function it follows.

#include "housho/native/nemochonk.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <sstream>
#include <stdexcept>

#include <omp.h>

namespace housho::native {

namespace {

inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float silu(float x) { return x / (1.0f + std::exp(-x)); }
inline float softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

// nearest float16 value (ties to even), as a float32
float f16_round(float f) {
    if (f == 0 || !std::isfinite(f)) return f;
    int e;
    const float m = std::frexp(f, &e); // f = m * 2^e, 0.5 <= |m| < 1
    if (e < -13) return std::ldexp(std::nearbyint(std::ldexp(f, 24)), -24); // subnormal float16
    return std::ldexp(std::nearbyint(std::ldexp(m, 11)), e - 11);
}

// nearest bfloat16 value (ties to even), as a float32
float bf16_round(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u = (u + (0x7fff + ((u >> 16) & 1))) & 0xffff0000u;
    memcpy(&f, &u, 4);
    return f;
}

// What the llama.cpp CPU backend does to the activation vector of a matrix product before
// the product, depending on the encoding of the weights (ggml-cpu.c, type_traits_cpu
// vec_dot_type): Q8_0 and MXFP4 weights -> activations as Q8_0 (blocks of 32: float16
// scale max|x|/127, codes round(x * 127/max|x|)); BF16 weights -> bfloat16; F32 -> as is.
void round_like_backend(std::vector<float> & x, GType weight_type) {
    const int n = (int) x.size();
    switch (weight_type) {
        case GType::Q8_0:
        case GType::MXFP4:
            if (n % 32) return;
            for (int b = 0; b < n; b += 32) {
                float amax = 0;
                for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[b + i]));
                if (amax == 0) continue;
                const float id = 127.0f / amax;
                const float ds = f16_round(amax / 127.0f);
                // a scale that rounds to zero in float16 makes the whole block zero in the
                // reference (and 127 / amax may overflow): do not compute inf * 0 here
                if (ds == 0 || !std::isfinite(id)) {
                    for (int i = 0; i < 32; ++i) x[b + i] = 0.0f;
                    continue;
                }
                for (int i = 0; i < 32; ++i) x[b + i] = std::nearbyint(x[b + i] * id) * ds;
            }
            return;
        case GType::BF16:
            for (auto & v : x) v = bf16_round(v);
            return;
        default:
            return;
    }
}

struct MulOpt {
    bool round = false; // emulate the activation rounding of the reference CPU backend
    int threads = 1;
};

// A weight matrix with ggml layout: dims {n_in, n_out, [n_mat]}, row j holds the n_in
// coefficients of output j. Rows are decoded on demand from the mapped file, so the
// original quantization is used unchanged and nothing but the rows read is paged in.
struct Mat {
    const GTensor * t = nullptr;
    int n_in = 0, n_out = 0, n_mat = 1;

    Mat() = default;
    Mat(const GTensor & g, int in, int out, int mats = 1) : t(&g), n_in(in), n_out(out), n_mat(mats) {
        bool ok = g.dim(0) == (uint64_t) in && g.dim(1) == (uint64_t) out && g.dim(2) == (uint64_t) mats;
        for (size_t i = 3; i < g.dims.size(); ++i) ok = ok && g.dims[i] == 1;
        if (!ok) throw std::runtime_error("nemochonk: tensor " + g.name + " has an unexpected shape");
        if (!can_dequantize(g.type)) throw std::runtime_error("nemochonk: tensor " + g.name + " has an encoding without a decoder");
    }

    const float * row(int64_t j, std::vector<float> & tmp) const {
        if (t->type == GType::F32) return (const float *) t->data + j * n_in;
        tmp.resize(n_in);
        dequantize(*t, (uint64_t) j * n_in, n_in, tmp.data());
        return tmp.data();
    }

    // y[0..n_out) = W x, for the matrix with index `mat` of a 3-D tensor
    void mul(const float * x_in, float * y, const MulOpt & o, int64_t mat = 0) const {
        std::vector<float> xq;
        const float * x = x_in;
        if (o.round && t->type != GType::F32) {
            xq.assign(x_in, x_in + n_in);
            round_like_backend(xq, t->type);
            x = xq.data();
        }
        const int nt = (int64_t) n_out * n_in > 100000 ? std::max(1, o.threads) : 1;
        #pragma omp parallel num_threads(nt)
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
    GType type = GType::F32;
    Vec() = default;
    Vec(const GTensor & g, size_t n) : v(to_f32(g)), type(g.type) {
        if (v.size() != n) throw std::runtime_error("nemochonk: tensor " + g.name + " has an unexpected size");
    }
    float operator[](size_t i) const { return v[i]; }
};

// x / sqrt(mean(x^2) + eps), in place (ggml_rms_norm)
void rms_norm(float * x, int n, float eps) {
    double sum = 0;
    for (int i = 0; i < n; ++i) sum += (double) (x[i] * x[i]);
    const float mean = (float) (sum / n);
    const float scale = 1.0f / std::sqrt(mean + eps);
    for (int i = 0; i < n; ++i) x[i] *= scale;
}

// (x - mean) / sqrt(var + eps), in place (ggml_norm)
void layer_norm(float * x, int n, float eps) {
    double sum = 0;
    for (int i = 0; i < n; ++i) sum += x[i];
    const float mean = (float) (sum / n);
    double var = 0;
    for (int i = 0; i < n; ++i) {
        x[i] -= mean;
        var += (double) (x[i] * x[i]);
    }
    const float scale = 1.0f / std::sqrt((float) (var / n) + eps);
    for (int i = 0; i < n; ++i) x[i] *= scale;
}

// x / sqrt(sum(x^2) + eps), written as upstream build_gdn_l2_norm does:
// rms_norm with eps / n, then a scale by 1 / sqrt(n)
void gdn_l2_norm(float * x, int n, float eps) {
    rms_norm(x, n, eps / (float) n);
    const float s = 1.0f / std::sqrt((float) n);
    for (int i = 0; i < n; ++i) x[i] *= s;
}

// LLM_FFN_RELU_SQR with build_relu_clamp: relu(limit * tanh(x / limit))^2
inline float relu_clamp_sqr(float x, float limit) {
    if (limit > 0) x = std::tanh(x * (1.0f / limit)) * limit;
    x = std::max(x, 0.0f);
    return x * x;
}

double dot(const float * a, const float * b, int n) {
    double s = 0;
    for (int i = 0; i < n; ++i) s += (double) a[i] * b[i];
    return s;
}

std::vector<int> per_layer(const Gguf & g, const std::string & key, int n_layer, bool required) {
    const auto it = g.metadata().find(key);
    if (it == g.metadata().end()) {
        if (required) throw std::runtime_error("nemochonk: missing key " + key);
        return std::vector<int>(n_layer, 0);
    }
    const bool is_arr = std::holds_alternative<std::vector<uint64_t>>(it->second) || std::holds_alternative<std::vector<int64_t>>(it->second);
    if (!is_arr) return std::vector<int>(n_layer, (int) g.u64(key));
    const auto a = g.u64s(key);
    if ((int) a.size() != n_layer) throw std::runtime_error("nemochonk: key " + key + " has the wrong array length");
    return std::vector<int>(a.begin(), a.end());
}

bool ends_with(const std::string & s, const char * suffix) {
    const size_t n = strlen(suffix);
    return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

} // namespace

struct NemoRef::Weights {
    Mat tok_embd, output;
    Vec output_norm, hc_head_read;
    struct Layer {
        Vec attn_norm, hc_attn_read, hc_attn_write, hc_attn_mix;
        Vec ffn_norm, hc_ffn_read, hc_ffn_write, hc_ffn_mix;
        // recurrent (GDP)
        Mat wq, wk, wv, wo, wg, alpha, beta;
        Vec conv, a, dt_b, norm;
        // attention (MQA) and its indexer: wq, wk, wv, wo above are shared names
        Mat idx_q, idx_k, idx_proj;
        Vec idx_q_norm, idx_q_norm_b, idx_k_norm, idx_k_norm_b;
        // dense FFN
        Mat ffn_up, ffn_down;
        // MoE
        Vec hc_moe_read, pre_exp_norm, exp_probs_b, routed_norm;
        Mat gate_inp, latent_down, latent_up, up_exps, down_exps, up_shexp, down_shexp;
    };
    std::vector<Layer> layers;
};

// Follows llama_model_nemochonk::load_arch_hparams and the generic part of
// llama_model_base::load_hparams it depends on.
NemoConfig NemoConfig::from(const Gguf & g) {
    const std::string arch = g.str("general.architecture");
    if (arch != "nemochonk") throw std::runtime_error("nemochonk: architecture is '" + arch + "', expected nemochonk");
    auto k = [&](const char * s) { return arch + "." + s; };
    NemoConfig c;

    // not implemented here; a file that uses them would be evaluated wrongly, so refuse it
    if (g.has("prism.hadamard.version")) throw std::runtime_error("nemochonk: Hadamard-folded weights are not supported");
    if (g.has("general.tensor_extra.name")) throw std::runtime_error("nemochonk: per-tensor precision policy is not supported");
    for (auto & t : g.tensors())
        if (ends_with(t.name, ".scale") || ends_with(t.name, ".input_scale"))
            throw std::runtime_error("nemochonk: weight scale tensor " + t.name + " is not supported");
    if (g.u64(k("nextn_predict_layers"), 0) != 0)
        throw std::runtime_error("nemochonk: files with an MTP layer are not supported (upstream accepts one, as a draft model)");

    const uint64_t n_layer = g.u64(k("block_count"));
    if (n_layer == 0 || n_layer > 512) throw std::runtime_error("nemochonk: invalid layer count");
    c.n_layer = (int) n_layer;
    const uint64_t n_embd = g.u64(k("embedding_length"));
    if (n_embd == 0 || n_embd > INT32_MAX) throw std::runtime_error("nemochonk: invalid embedding length");
    c.n_embd = (int) n_embd;

    c.eps_rms = (float) g.f64(k("attention.layer_norm_rms_epsilon"));
    c.eps_norm = (float) g.f64(k("attention.layer_norm_epsilon"));
    c.idx_heads = (int) g.u64(k("attention.indexer.head_count"));
    c.idx_dim = (int) g.u64(k("attention.indexer.key_length"));
    c.idx_top_k = (int) g.u64(k("attention.indexer.top_k"));
    c.ssm_conv = (int) g.u64(k("ssm.conv_kernel"));
    c.ssm_inner = (int) g.u64(k("ssm.inner_size"));
    c.ssm_state = (int) g.u64(k("ssm.state_size"));
    const uint64_t dt_rank = g.u64(k("ssm.time_step_rank"));
    c.ssm_groups = (int) g.u64(k("ssm.group_count"));
    c.ssm_decay_min = (float) g.f64(k("ssm.decay_min"), 0.0);
    c.hc = (int) g.u64(k("hyper_connection.count"));
    c.moe_latent = (int) g.u64(k("moe_latent_size"));
    const uint64_t n_shared = g.u64(k("expert_shared_count"));
    c.expert_scale = (float) g.f64(k("expert_weights_scale"));
    c.expert_norm = g.u64(k("expert_weights_norm")) != 0;
    const uint64_t gating = g.u64(k("expert_gating_func"));
    c.n_ff_exp = per_layer(g, k("expert_feed_forward_length"), c.n_layer, true);
    c.n_expert = (int) g.u64(k("expert_count"), 0);
    const std::vector<int> n_used = per_layer(g, k("expert_used_count"), c.n_layer, false);
    c.n_ff = per_layer(g, k("feed_forward_length"), c.n_layer, false);
    const std::vector<int> n_head = per_layer(g, k("attention.head_count"), c.n_layer, false);
    const std::vector<int> n_head_kv = per_layer(g, k("attention.head_count_kv"), c.n_layer, false);
    c.n_head = n_head[0];
    // generic loader: key and value head sizes default to n_embd / n_head
    const uint64_t head_k = g.u64(k("attention.key_length"), c.n_head ? n_embd / c.n_head : 0);
    const uint64_t head_v = g.u64(k("attention.value_length"), c.n_head ? n_embd / c.n_head : 0);
    c.head_dim = (int) head_k;

    c.ssm_steps = 3;      // hparams.ssm_householder_count, set by the loader
    c.relu_clamp = 16.0f; // hparams.relu_clamp, set by the loader

    const std::string bias = g.str(k("router_bias_space"));
    if (bias != "score" && bias != "logit") throw std::runtime_error("nemochonk: unsupported router bias space");
    c.router_bias_on_logits = bias == "logit";

    const uint64_t SIGMOID = 2; // LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID
    if (c.ssm_state != 128 || dt_rank != (uint64_t) c.ssm_groups || c.ssm_groups == 0 || c.ssm_groups > 256 ||
        c.ssm_inner != 64 * c.ssm_groups || c.ssm_conv != 4 || c.hc != 3 || gating != SIGMOID || n_shared != 1 || c.idx_top_k == 0)
        throw std::runtime_error("nemochonk: unsupported configuration");
    const uint64_t max_elements = (uint64_t) INT64_MAX / sizeof(float);
    const uint64_t max_width = std::min<uint64_t>(INT32_MAX, max_elements / n_embd);
    if (c.idx_dim == 0 || c.idx_heads == 0 || (uint64_t) c.idx_heads > max_width / c.idx_dim)
        throw std::runtime_error("nemochonk: invalid indexer dimensions");
    if (c.n_head == 0 || head_k == 0 || head_k != head_v || (uint64_t) c.n_head > max_width / head_k)
        throw std::runtime_error("nemochonk: invalid attention dimensions");

    if (c.n_expert > 0) {
        int used_max = 0;
        for (int u : n_used) used_max = std::max(used_max, u);
        if (used_max == 0 || used_max > c.n_expert) throw std::runtime_error("nemochonk: invalid expert count");
    }
    c.is_recurrent.assign(c.n_layer, 0);
    for (int i = 0; i < c.n_layer; ++i) {
        c.is_recurrent[i] = n_head_kv[i] == 0;
        if (!c.is_recurrent[i] && (n_head_kv[i] != 1 || n_head[i] != c.n_head))
            throw std::runtime_error("nemochonk: invalid attention head counts in layer " + std::to_string(i));
        if ((uint64_t) c.n_ff[i] > max_width) throw std::runtime_error("nemochonk: invalid FFN size in layer " + std::to_string(i));
        if (c.n_ff_exp[i] == 0) continue;
        if (n_used[i] == 0 || n_used[i] > c.n_expert)
            throw std::runtime_error("nemochonk: invalid active expert count in layer " + std::to_string(i));
        if (c.moe_latent == 0 || (uint64_t) c.moe_latent > max_width || (uint64_t) c.n_ff_exp[i] > max_width ||
            (uint64_t) c.n_ff_exp[i] > max_elements / c.moe_latent / c.n_expert)
            throw std::runtime_error("nemochonk: invalid expert dimensions in layer " + std::to_string(i));
        // upstream keeps a count per layer; this implementation holds one and requires them equal
        if (c.n_expert_used == 0) c.n_expert_used = n_used[i];
        if (c.n_expert_used != n_used[i]) throw std::runtime_error("nemochonk: a different number of active experts per layer is not supported");
    }
    c.n_vocab = (int) g.get("token_embd.weight").dim(1);
    return c;
}

std::string NemoConfig::describe() const {
    std::ostringstream o;
    int n_attn = 0, n_dense = 0, n_moe = 0, n_none = 0;
    for (int i = 0; i < n_layer; ++i) {
        n_attn += !is_recurrent[i];
        n_dense += n_ff[i] > 0 && n_ff_exp[i] == 0;
        n_moe += n_ff_exp[i] > 0;
        n_none += !has_ffn(i);
    }
    o << "layers " << n_layer << " (" << n_layer - n_attn << " recurrent, " << n_attn << " sparse attention; " << n_dense << " dense FFN, " << n_moe
      << " MoE, " << n_none << " without FFN), d " << n_embd << ", streams " << hc << ", vocab " << n_vocab << ", attention " << n_head << " heads x "
      << head_dim << " (1 KV head), indexer " << idx_heads << " x " << idx_dim << " top " << idx_top_k << ", experts " << n_expert << " top "
      << n_expert_used << " latent " << moe_latent << " scale " << expert_scale << ", delta net " << ssm_groups << " groups x " << value_head() << "x"
      << ssm_state << ", " << ssm_steps << " updates per token, conv " << ssm_conv << " over " << conv_dim() << " channels";
    return o.str();
}

size_t NemoConfig::state_elements_reference() const {
    size_t n = 0;
    for (int i = 0; i < n_layer; ++i)
        if (is_recurrent[i]) n += (size_t) ssm_groups * ssm_state * ssm_state;
    return n;
}
size_t NemoConfig::state_elements_effective() const {
    size_t n = 0;
    for (int i = 0; i < n_layer; ++i)
        if (is_recurrent[i]) n += (size_t) ssm_groups * value_head() * ssm_state;
    return n;
}
size_t NemoConfig::conv_elements() const {
    size_t n = 0;
    for (int i = 0; i < n_layer; ++i)
        if (is_recurrent[i]) n += (size_t) (ssm_conv - 1) * conv_dim();
    return n;
}
size_t NemoConfig::kv_elements_per_position() const {
    size_t n = 0;
    for (int i = 0; i < n_layer; ++i)
        if (!is_recurrent[i]) n += (size_t) 2 * head_dim + idx_dim;
    return n;
}

size_t NemoState::recurrent_bytes() const {
    size_t n = 0;
    for (auto & l : layers) n += (l.conv.size() + l.s.size()) * sizeof(float);
    return n;
}

size_t NemoState::bytes() const { return recurrent_bytes() + (ctx.pool() ? (size_t) ctx.n_pages() * ctx.pool()->page_bytes() : 0); }

NemoState NemoState::fork() const {
    NemoState f;
    f.pos = pos;
    f.layers = layers;
    f.ctx = ctx.fork();
    return f;
}

// Follows llama_model_nemochonk::load_arch_tensors (names and shapes).
NemoRef::NemoRef(const std::string & path) : gguf_(path), cfg_(NemoConfig::from(gguf_)), w_(new Weights) {
    const Gguf & g = gguf_;
    const auto & c = cfg_;
    const int d = c.n_embd, hc = c.hc;
    auto M = [&](const std::string & n, int in, int out, int mats = 1) { return Mat(g.get(n), in, out, mats); };
    auto V = [&](const std::string & n, size_t size) { return Vec(g.get(n), size); };
    w_->tok_embd = M("token_embd.weight", d, c.n_vocab);
    w_->output = M("output.weight", d, c.n_vocab);
    w_->output_norm = V("output_norm.weight", d);
    w_->hc_head_read = V("hc_head_read.weight", hc);
    w_->layers.resize(c.n_layer);
    for (int il = 0; il < c.n_layer; ++il) {
        auto & L = w_->layers[il];
        const std::string b = "blk." + std::to_string(il) + ".";
        L.attn_norm = V(b + "attn_norm.weight", d);
        L.hc_attn_read = V(b + "hc_attn_read.weight", hc);
        L.hc_attn_write = V(b + "hc_attn_write.weight", hc);
        L.hc_attn_mix = V(b + "hc_attn_mix.weight", (size_t) hc * hc);
        if (c.is_recurrent[il]) {
            const int h = c.ssm_groups, q = c.q_dim(), v = c.ssm_inner, r = c.ssm_steps, kk = c.ssm_conv;
            L.wq = M(b + "attn_q.weight", d, q);
            L.wk = M(b + "attn_k.weight", d, q * r);
            L.wv = M(b + "attn_v.weight", d, v * r);
            L.wo = M(b + "attn_output.weight", v, d);
            L.wg = M(b + "attn_gate.weight", d, v);
            L.conv = V(b + "ssm_conv1d.weight", (size_t) kk * c.conv_dim());
            L.alpha = M(b + "ssm_alpha.weight", d, h);
            L.beta = M(b + "ssm_beta.weight", d, h * r);
            L.a = V(b + "ssm_a.weight", h);
            L.dt_b = V(b + "ssm_dt.bias", h);
            L.norm = V(b + "ssm_norm.weight", v);
        } else {
            const int h = c.idx_heads, id = c.idx_dim;
            L.wq = M(b + "attn_q.weight", d, c.head_dim * c.n_head);
            L.wk = M(b + "attn_k.weight", d, c.head_dim);
            L.wv = M(b + "attn_v.weight", d, c.head_dim);
            L.wo = M(b + "attn_output.weight", c.head_dim * c.n_head, d);
            L.idx_q_norm = V(b + "indexer.q_norm.weight", d);
            L.idx_q_norm_b = V(b + "indexer.q_norm.bias", d);
            L.idx_k_norm = V(b + "indexer.k_norm.weight", id);
            L.idx_k_norm_b = V(b + "indexer.k_norm.bias", id);
            L.idx_q = M(b + "indexer.attn_q_b.weight", d, id * h);
            L.idx_k = M(b + "indexer.attn_k.weight", d, id);
            L.idx_proj = M(b + "indexer.proj.weight", d, h);
        }
        if (!c.has_ffn(il)) continue;
        L.ffn_norm = V(b + "ffn_norm.weight", d);
        L.hc_ffn_read = V(b + "hc_ffn_read.weight", hc);
        L.hc_ffn_write = V(b + "hc_ffn_write.weight", hc);
        L.hc_ffn_mix = V(b + "hc_ffn_mix.weight", (size_t) hc * hc);
        if (!c.n_ff_exp[il]) {
            L.ffn_up = M(b + "ffn_up.weight", d, c.n_ff[il]);
            L.ffn_down = M(b + "ffn_down.weight", c.n_ff[il], d);
        } else {
            const int lat = c.moe_latent, f = c.n_ff_exp[il];
            L.hc_moe_read = V(b + "hc_moe_read.weight", hc);
            L.pre_exp_norm = V(b + "ffn_pre_exp_norm.weight", d);
            L.gate_inp = M(b + "ffn_gate_inp.weight", d, c.n_expert);
            L.exp_probs_b = V(b + "exp_probs_b.bias", c.n_expert);
            L.latent_down = M(b + "ffn_latent_down.weight", d, lat);
            L.latent_up = M(b + "ffn_latent_up.weight", lat, d);
            L.routed_norm = V(b + "ffn_routed_norm.weight", lat);
            L.up_exps = M(b + "ffn_up_exps.weight", lat, f, c.n_expert);
            L.down_exps = M(b + "ffn_down_exps.weight", f, lat, c.n_expert);
            L.up_shexp = M(b + "ffn_up_shexp.weight", d, f);
            L.down_shexp = M(b + "ffn_down_shexp.weight", f, d);
        }
    }
    int n_attn = 0;
    attn_index_.assign(c.n_layer, -1);
    for (int il = 0; il < c.n_layer; ++il)
        if (!c.is_recurrent[il]) attn_index_[il] = n_attn++;
    pool_.reset(new PagePool(n_attn, c.head_dim, c.idx_dim));
}

NemoRef::~NemoRef() = default;

NemoState NemoRef::new_state() const {
    const auto & c = cfg_;
    NemoState st;
    st.ctx = Context(pool_.get());
    st.layers.resize(c.n_layer);
    for (int il = 0; il < c.n_layer; ++il) {
        if (!c.is_recurrent[il]) continue;
        st.layers[il].conv.assign((size_t) (c.ssm_conv - 1) * c.conv_dim(), 0.0f);
        st.layers[il].s.assign((size_t) c.ssm_groups * c.value_head() * c.ssm_state, 0.0f);
    }
    return st;
}

std::vector<float> NemoRef::eval(NemoState & st, const std::vector<int32_t> & tokens, const std::vector<uint8_t> * want) const {
    if (want && want->size() != tokens.size()) throw std::invalid_argument("nemochonk: want and tokens differ in length");
    size_t n_out = 0;
    for (size_t i = 0; i < tokens.size(); ++i) n_out += !want || (*want)[i];
    std::vector<float> out(n_out * (size_t) cfg_.n_vocab);
    size_t o = 0;
    for (size_t i = 0; i < tokens.size(); ++i) {
        const bool w = !want || (*want)[i];
        step(st, tokens[i], w ? &out[o * (size_t) cfg_.n_vocab] : nullptr);
        o += w;
    }
    return out;
}

void NemoRef::step(NemoState & st, int32_t token, float * logits, NemoTrace * trace) const {
    const auto & c = cfg_;
    const int d = c.n_embd, hc = c.hc;
    const int pos = st.pos;
    if (token < 0 || token >= c.n_vocab) throw std::invalid_argument("nemochonk: token id out of range");
    if (st.ctx.size() != pos) throw std::logic_error("nemochonk: context and position are out of step");
    st.ctx.append();
    MulOpt mo;
    mo.round = backend_rounding;
    mo.threads = std::max(1, std::min(n_threads, omp_get_max_threads()));
    std::vector<float> tmp;

    if (trace) {
        trace->attended.assign(c.n_layer, {});
        trace->scores.assign(c.n_layer, {});
        trace->experts.assign(c.n_layer, {});
        trace->router_margin.assign(c.n_layer, 0.0f);
        trace->hidden.assign(c.n_layer, {});
        trace->debug.clear();
    }

    // ---- build_trunk: `hc` residual streams, each starts as the token embedding.
    // Stored stream-major here: stream s is str[s*d .. s*d+d).
    std::vector<float> str((size_t) hc * d);
    {
        const float * e = w_->tok_embd.row(token, tmp);
        for (int s = 0; s < hc; ++s) memcpy(&str[(size_t) s * d], e, sizeof(float) * d);
        if (input_perturbation != 0.0f)
            for (auto & x : str) x *= 1.0f + input_perturbation;
    }

    // read: x[i] = sum_s w[s] * stream_s[i], then RMS norm with a weight
    auto read = [&](const Vec & w, const Vec & norm, std::vector<float> & x) {
        x.resize(d);
        for (int i = 0; i < d; ++i) {
            double a = 0;
            for (int s = 0; s < hc; ++s) a += (double) w[s] * str[(size_t) s * d + i];
            x[i] = (float) a;
        }
        rms_norm(x.data(), d, c.eps_rms);
        for (int i = 0; i < d; ++i) x[i] *= norm[i];
    };
    // write: stream_j <- sum_s mix[j][s] * stream_s + w[j] * update   (mix row j = mix.v[j*hc ..])
    auto write = [&](const Vec & mix, const Vec & w, const std::vector<float> & update) {
        std::vector<float> src(str);
        if (backend_rounding) round_like_backend(src, mix.type); // the mix is a product with a stored matrix
        for (int j = 0; j < hc; ++j)
            for (int i = 0; i < d; ++i) {
                double a = 0;
                for (int s = 0; s < hc; ++s) a += (double) mix[(size_t) j * hc + s] * src[(size_t) s * d + i];
                str[(size_t) j * d + i] = (float) a + w[j] * update[i];
            }
    };

    std::vector<float> cur, shortcut, block(d);
    for (int il = 0; il < c.n_layer; ++il) {
        const auto & L = w_->layers[il];
        auto & S = st.layers[il];
        const bool moe = c.n_ff_exp[il] > 0;

        read(L.hc_attn_read, L.attn_norm, cur);
        // the router input of the MoE is read from the streams as they enter the layer
        if (moe) read(L.hc_moe_read, L.pre_exp_norm, shortcut);
        const bool dbg = trace && trace->debug_layer == il;
        if (dbg) trace->debug["attn_norm"] = cur;

        if (c.is_recurrent[il]) {
            // ---- build_gdp: gated delta net with ssm_steps rank-1 updates per token
            const int H = c.ssm_groups, D = c.ssm_state, V = c.value_head(), R = c.ssm_steps, K = c.ssm_conv;
            const int qd = c.q_dim(), vd = c.ssm_inner, cd = c.conv_dim();
            // channels: [ q: H x D | k: R x H x D | v: R x H x V ]
            std::vector<float> qkv(cd);
            L.wq.mul(cur.data(), qkv.data(), mo);
            L.wk.mul(cur.data(), qkv.data() + qd, mo);
            L.wv.mul(cur.data(), qkv.data() + qd + (size_t) R * qd, mo);

            // causal depthwise convolution over the last K inputs (ggml_ssm_conv), then silu;
            // the window keeps the K-1 previous inputs (build_conv_state)
            std::vector<float> mixed(cd);
            for (int ch = 0; ch < cd; ++ch) {
                float acc = 0.0f;
                for (int i = 0; i < K - 1; ++i) acc += S.conv[(size_t) i * cd + ch] * L.conv[(size_t) ch * K + i];
                acc += qkv[ch] * L.conv[(size_t) ch * K + (K - 1)];
                mixed[ch] = silu(acc);
            }
            if (dbg) {
                // layout of the reference's conv_input: [K, channels], time first
                auto & ci = trace->debug["conv_input"];
                ci.resize((size_t) K * cd);
                for (int ch = 0; ch < cd; ++ch) {
                    for (int i = 0; i < K - 1; ++i) ci[(size_t) ch * K + i] = S.conv[(size_t) i * cd + ch];
                    ci[(size_t) ch * K + K - 1] = qkv[ch];
                }
                trace->debug["conv_silu"] = mixed;
            }
            if (K > 2) memmove(S.conv.data(), S.conv.data() + cd, sizeof(float) * (size_t) (K - 2) * cd);
            if (K > 1) memcpy(&S.conv[(size_t) (K - 2) * cd], qkv.data(), sizeof(float) * cd);

            float * q = mixed.data();
            float * k = mixed.data() + qd;
            const float * val = mixed.data() + qd + (size_t) R * qd;
            for (int h = 0; h < H; ++h) gdn_l2_norm(q + (size_t) h * D, D, 1e-6f);
            for (int h = 0; h < R * H; ++h) gdn_l2_norm(k + (size_t) h * D, D, 1e-6f);

            std::vector<float> beta(H * R), g(H);
            L.beta.mul(cur.data(), beta.data(), mo);
            L.alpha.mul(cur.data(), g.data(), mo);
            for (auto & x : beta) x = sigmoid(x);
            for (int h = 0; h < H; ++h) {
                g[h] = softplus(g[h] + L.dt_b[h]) * L.a[h];
                if (c.ssm_decay_min < 0.0f) g[h] = std::min(std::max(g[h], c.ssm_decay_min), 0.0f);
            }

            // ggml gated_delta_net op, called with R sub-steps per token: the decay applies on
            // the first sub-step only (g is zero-padded), the query reads after the last one
            // (q is zero-padded in front). The op works on D x D states with the value padded
            // by zeros from V to D; rows V..D-1 of the state stay zero, so they are not kept.
            const float out_scale = 1.0f / std::sqrt((float) D);
            std::vector<float> o(vd), delta(V);
            for (int h = 0; h < H; ++h) {
                float * s = &S.s[(size_t) h * V * D]; // s[j*D + i]
                const float decay = std::exp(g[h]);
                for (int i = 0; i < V * D; ++i) s[i] *= decay;
                for (int r = 0; r < R; ++r) {
                    const float * kr = k + ((size_t) r * H + h) * D;
                    const float * vr = val + ((size_t) r * H + h) * V;
                    const float b = beta[(size_t) r * H + h];
                    for (int j = 0; j < V; ++j) delta[j] = (vr[j] - (float) dot(s + (size_t) j * D, kr, D)) * b;
                    for (int j = 0; j < V; ++j)
                        for (int i = 0; i < D; ++i) s[(size_t) j * D + i] += kr[i] * delta[j];
                }
                const float * qh = q + (size_t) h * D;
                for (int j = 0; j < V; ++j) o[(size_t) h * V + j] = (float) dot(s + (size_t) j * D, qh, D) * out_scale;
            }

            if (dbg) {
                // layouts of the reference's attn_output [D, H, R] and new_state [D, D, H]
                auto & ao = trace->debug["attn_output"];
                ao.assign((size_t) D * H * R, 0.0f);
                for (int h = 0; h < H; ++h)
                    for (int j = 0; j < V; ++j) ao[((size_t) (R - 1) * H + h) * D + j] = o[(size_t) h * V + j];
                auto & ns = trace->debug["new_state"];
                ns.assign((size_t) D * D * H, 0.0f);
                for (int h = 0; h < H; ++h) memcpy(&ns[(size_t) h * D * D], &S.s[(size_t) h * V * D], sizeof(float) * V * D);
                trace->debug["beta"] = beta;
                trace->debug["g"] = g;
            }
            // output gate, RMS norm per group, weight, output projection
            std::vector<float> gate(vd);
            L.wg.mul(cur.data(), gate.data(), mo);
            for (int i = 0; i < vd; ++i) o[i] *= silu(gate[i]);
            for (int h = 0; h < H; ++h) rms_norm(&o[(size_t) h * V], V, c.eps_rms);
            for (int i = 0; i < vd; ++i) o[i] *= L.norm[i];
            L.wo.mul(o.data(), block.data(), mo);
            if (dbg) trace->debug["gdp_gated"] = o;
            if (trace && trace->teacher_state && (size_t) il < trace->teacher_state->size()) {
                const auto & t = (*trace->teacher_state)[il];
                if (t.size() == (size_t) D * D * H)
                    for (int h = 0; h < H; ++h) memcpy(&S.s[(size_t) h * V * D], &t[(size_t) h * D * D], sizeof(float) * V * D);
            }
            if (trace && trace->teacher_conv && (size_t) il < trace->teacher_conv->size()) {
                const auto & t = (*trace->teacher_conv)[il];
                if (t.size() == (size_t) K * cd)
                    for (int ch = 0; ch < cd; ++ch)
                        for (int i = 0; i < K - 1; ++i) S.conv[(size_t) i * cd + ch] = t[(size_t) ch * K + i + 1];
            }
        } else {
            // ---- build_mqa: n_head query heads over one shared key/value head, no positional
            // encoding, restricted to the positions the indexer selects (build_indexer_top_k)
            const int hd = c.head_dim, nh = c.n_head, al = attn_index_[il];
            std::vector<float> q((size_t) hd * nh), kcur(hd), vcur(hd);
            L.wq.mul(cur.data(), q.data(), mo);
            L.wk.mul(cur.data(), kcur.data(), mo);
            L.wv.mul(cur.data(), vcur.data(), mo);

            // indexer key of this token: projection, layer norm with weight and bias
            std::vector<float> ik(c.idx_dim);
            L.idx_k.mul(cur.data(), ik.data(), mo);
            layer_norm(ik.data(), c.idx_dim, c.eps_norm);
            for (int i = 0; i < c.idx_dim; ++i) ik[i] = ik[i] * L.idx_k_norm[i] + L.idx_k_norm_b[i];

            if (f16_cache) {
                for (auto & x : ik) x = f16_round(x);
                for (auto & x : kcur) x = f16_round(x);
                for (auto & x : vcur) x = f16_round(x);
            }
            memcpy(st.ctx.idx(al, pos), ik.data(), sizeof(float) * c.idx_dim);
            memcpy(st.ctx.k(al, pos), kcur.data(), sizeof(float) * hd);
            memcpy(st.ctx.v(al, pos), vcur.data(), sizeof(float) * hd);

            // which positions the query attends to: all while they fit in top_k, else the
            // top_k positions (this one included in the candidates) with the best indexer score
            const int n = pos + 1;
            const int top_k = top_k_override > 0 ? top_k_override : c.idx_top_k;
            std::vector<int> vis;
            if (n <= top_k) {
                vis.resize(n);
                std::iota(vis.begin(), vis.end(), 0);
            } else {
                const int ih = c.idx_heads, id = c.idx_dim;
                std::vector<float> qn(cur), iq((size_t) ih * id), wgt(ih);
                layer_norm(qn.data(), d, c.eps_norm);
                for (int i = 0; i < d; ++i) qn[i] = qn[i] * L.idx_q_norm[i] + L.idx_q_norm_b[i];
                L.idx_q.mul(qn.data(), iq.data(), mo);
                L.idx_proj.mul(cur.data(), wgt.data(), mo);
                const float ws = 1.0f / std::sqrt((float) (id * ih));
                for (auto & x : wgt) x *= ws;
                // ggml lightning_indexer: score = sum_h relu(q_h . k) * w_h
                std::vector<float> score(n);
                for (int p = 0; p < n; ++p) {
                    const float * key = st.ctx.idx(al, p);
                    float sc = 0.0f;
                    for (int h = 0; h < ih; ++h) sc += std::max((float) dot(&iq[(size_t) h * id], key, id), 0.0f) * wgt[h];
                    score[p] = sc;
                }
                // ggml top_k: the top_k largest; among equal scores the reference order is
                // unspecified (std::partial_sort), here the lower position wins
                std::vector<int> order(n);
                std::iota(order.begin(), order.end(), 0);
                std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return score[a] > score[b]; });
                vis.assign(order.begin(), order.begin() + top_k);
                std::sort(vis.begin(), vis.end());
                if (trace) trace->scores[il] = score;
            }
            if (trace) trace->attended[il] = vis;

            const float kq_scale = 1.0f / std::sqrt((float) hd);
            std::vector<float> att((size_t) hd * nh, 0.0f), sc(vis.size());
            for (int h = 0; h < nh; ++h) {
                float mx = -INFINITY;
                for (size_t t = 0; t < vis.size(); ++t) {
                    sc[t] = (float) dot(&q[(size_t) h * hd], st.ctx.k(al, vis[t]), hd) * kq_scale;
                    mx = std::max(mx, sc[t]);
                }
                double sum = 0;
                for (auto & x : sc) {
                    x = std::exp(x - mx);
                    sum += x;
                }
                for (size_t t = 0; t < vis.size(); ++t) {
                    const float wt = (float) (sc[t] / sum);
                    const float * vp = st.ctx.v(al, vis[t]);
                    for (int i = 0; i < hd; ++i) att[(size_t) h * hd + i] += wt * vp[i];
                }
            }
            L.wo.mul(att.data(), block.data(), mo);
            if (dbg) trace->debug["kqv_out"] = att;
        }
        if (dbg) trace->debug["mixer_out"] = block;
        write(L.hc_attn_mix, L.hc_attn_write, block);

        if (c.has_ffn(il)) {
            read(L.hc_ffn_read, L.ffn_norm, cur);
            if (!moe) {
                // ---- build_ffn, LLM_FFN_RELU_SQR: down(relu_clamp(up x)^2)
                const int nf = c.n_ff[il];
                std::vector<float> up(nf);
                L.ffn_up.mul(cur.data(), up.data(), mo);
                if (dbg) trace->debug["ffn_up"] = up;
                for (auto & x : up) x = relu_clamp_sqr(x, c.relu_clamp);
                L.ffn_down.mul(up.data(), block.data(), mo);
            } else {
                // ---- build_moe: router and experts work on `shortcut`, the experts in a
                // latent space of moe_latent; the shared expert works on `cur`
                const int ne = c.n_expert, nu = c.n_expert_used, nf = c.n_ff_exp[il], lat = c.moe_latent;
                std::vector<float> lg(ne), probs(ne), sel(ne);
                L.gate_inp.mul(shortcut.data(), lg.data(), mo);
                for (int e = 0; e < ne; ++e) {
                    probs[e] = sigmoid(lg[e]);
                    sel[e] = (c.router_bias_on_logits ? lg[e] : probs[e]) + L.exp_probs_b[e];
                }
                std::vector<int> order(ne);
                std::iota(order.begin(), order.end(), 0);
                std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return sel[a] > sel[b]; });
                if (trace && nu < ne) trace->router_margin[il] = sel[order[nu - 1]] - sel[order[nu]];
                // weights: the unbiased sigmoid of the chosen experts, normalized, scaled
                std::vector<float> wgt(nu);
                double wsum = 0;
                for (int i = 0; i < nu; ++i) {
                    wgt[i] = probs[order[i]];
                    wsum += wgt[i];
                }
                if (c.expert_norm) {
                    const float ws = std::max((float) wsum, 6.103515625e-5f);
                    for (auto & x : wgt) x /= ws;
                }
                if (c.expert_scale != 0.0f && c.expert_scale != 1.0f)
                    for (auto & x : wgt) x *= c.expert_scale;

                std::vector<float> latent(lat), up(nf), dn(lat), sum(lat, 0.0f);
                L.latent_down.mul(shortcut.data(), latent.data(), mo);
                for (int i = 0; i < nu; ++i) {
                    const int e = order[i];
                    if (trace) trace->experts[il].push_back(e);
                    L.up_exps.mul(latent.data(), up.data(), mo, e);
                    for (auto & x : up) x = relu_clamp_sqr(x, c.relu_clamp);
                    L.down_exps.mul(up.data(), dn.data(), mo, e);
                    for (int j = 0; j < lat; ++j) sum[j] = i == 0 ? dn[j] * wgt[i] : sum[j] + dn[j] * wgt[i];
                }
                if (dbg) {
                    trace->debug["ffn_moe_probs"] = probs;
                    trace->debug["ffn_moe_out"] = sum;
                    trace->debug["moe_weights"] = wgt;
                }
                rms_norm(sum.data(), lat, c.eps_rms);
                for (int j = 0; j < lat; ++j) sum[j] *= L.routed_norm[j];

                std::vector<float> sup(nf), shared(d);
                L.up_shexp.mul(cur.data(), sup.data(), mo);
                if (dbg) trace->debug["ffn_up"] = sup;
                for (auto & x : sup) x = relu_clamp_sqr(x, c.relu_clamp);
                L.down_shexp.mul(sup.data(), shared.data(), mo);
                L.latent_up.mul(sum.data(), block.data(), mo);
                for (int j = 0; j < d; ++j) block[j] = shared[j] + block[j];
            }
            if (dbg) trace->debug["ffn_out"] = block;
            write(L.hc_ffn_mix, L.hc_ffn_write, block);
        }

        if (trace) {
            auto & hdn = trace->hidden[il];
            hdn.resize((size_t) hc * d);
            for (int s = 0; s < hc; ++s)
                for (int i = 0; i < d; ++i) hdn[(size_t) i * hc + s] = str[(size_t) s * d + i];
            if (trace->teacher && (size_t) il < trace->teacher->size() && (*trace->teacher)[il].size() == hdn.size()) {
                const auto & t = (*trace->teacher)[il];
                for (int s = 0; s < hc; ++s)
                    for (int i = 0; i < d; ++i) str[(size_t) s * d + i] = t[(size_t) i * hc + s];
            }
        }
    }

    // the final read is the output norm; then the output projection
    if (logits) {
        read(w_->hc_head_read, w_->output_norm, cur);
        w_->output.mul(cur.data(), logits, mo);
    }
    st.pos = pos + 1;
}

} // namespace housho::native
