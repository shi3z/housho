#include "housho/native/glimmer.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

namespace housho::native {

namespace {

using C = GlimmerConfig;

const uint16_t * bf(const SafeTensors & st, const std::string & name, int64_t rows, int64_t cols) {
    const StTensor & t = st.get(name);
    const int64_t want = rows * (cols ? cols : 1);
    if (t.dtype != StDtype::BF16 || t.numel() != want) throw std::runtime_error("glimmer: unexpected tensor " + name);
    return (const uint16_t *) t.data;
}

// y[t][o] = sum_i W[o][i] * x[t][i]; W is [out][in] bfloat16.
void matmul(const uint16_t * W, int out, int in, const float * x, int n, float * y) {
#pragma omp parallel
    {
        std::vector<float> row(in);
#pragma omp for schedule(static)
        for (int o = 0; o < out; ++o) {
            const uint16_t * w = W + (size_t) o * in;
            for (int i = 0; i < in; ++i) row[i] = bf16_to_f32(w[i]);
            for (int t = 0; t < n; ++t) {
                const float * xt = x + (size_t) t * in;
                float acc = 0.f;
#pragma omp simd reduction(+ : acc)
                for (int i = 0; i < in; ++i) acc += row[i] * xt[i];
                y[(size_t) t * out + o] = acc;
            }
        }
    }
}

// x * rsqrt(mean(x^2) + eps) * (1 + w) when w is given (centered norm), or * w when plain, or no weight.
void rms_row(const float * x, int d, float eps, const uint16_t * w, bool centered, float * y) {
    double ss = 0;
    for (int i = 0; i < d; ++i) ss += (double) x[i] * x[i];
    const float r = 1.0f / std::sqrt((float) (ss / d) + eps);
    for (int i = 0; i < d; ++i) {
        float s = x[i] * r;
        if (w) s *= centered ? 1.0f + bf16_to_f32(w[i]) : bf16_to_f32(w[i]);
        y[i] = s;
    }
}

}  // namespace

void GlimmerRef::forward(const std::vector<int> & tokens, const std::vector<int> & capture, std::vector<float> * embed,
                         std::map<int, std::vector<float>> * layers, std::vector<float> * logits) const {
    const int n = (int) tokens.size();
    const int H = C::hidden, FF = C::ffn, NH = C::n_head, NKV = C::n_kv, HD = C::head_dim;
    const int QD = NH * HD, KD = NKV * HD;
    const std::string L = "model.language_model.";

    std::vector<float> x((size_t) n * H), h((size_t) n * H), q((size_t) n * QD), k((size_t) n * KD), v((size_t) n * KD);
    std::vector<float> gate((size_t) n * QD), att((size_t) n * QD), tmp((size_t) n * H);
    std::vector<float> g((size_t) n * FF), u((size_t) n * FF);

    // embedding, then the weight-less norm
    const uint16_t * emb = bf(st_, L + "embed_tokens.weight", C::vocab, H);
    for (int t = 0; t < n; ++t) {
        if (tokens[t] < 0 || tokens[t] >= C::vocab) throw std::runtime_error("glimmer: token id out of range");
        std::vector<float> e(H);
        for (int i = 0; i < H; ++i) e[i] = bf16_to_f32(emb[(size_t) tokens[t] * H + i]);
        rms_row(e.data(), H, C::rms_eps, nullptr, false, &x[(size_t) t * H]);
    }
    if (embed) *embed = x;

    // rotate_half RoPE tables for the positions
    std::vector<float> inv_freq(HD / 2);
    for (int i = 0; i < HD / 2; ++i) inv_freq[i] = std::pow(C::rope_theta, -2.0f * i / HD);

    for (int l = 0; l < C::n_layer; ++l) {
        const std::string p = L + "layers." + std::to_string(l) + ".";
        const uint16_t * w_in = bf(st_, p + "input_layernorm.weight", H, 0);
        const uint16_t * w_pa = bf(st_, p + "post_attention_layernorm.weight", H, 0);
        const uint16_t * w_pf = bf(st_, p + "pre_feedforward_layernorm.weight", H, 0);
        const uint16_t * w_po = bf(st_, p + "post_feedforward_layernorm.weight", H, 0);

        for (int t = 0; t < n; ++t) rms_row(&x[(size_t) t * H], H, C::rms_eps, w_in, true, &h[(size_t) t * H]);

        matmul(bf(st_, p + "self_attn.q_proj.weight", QD, H), QD, H, h.data(), n, q.data());
        matmul(bf(st_, p + "self_attn.k_proj.weight", KD, H), KD, H, h.data(), n, k.data());
        matmul(bf(st_, p + "self_attn.v_proj.weight", KD, H), KD, H, h.data(), n, v.data());
        matmul(bf(st_, p + "self_attn.gate_proj.weight", QD, H), QD, H, h.data(), n, gate.data());

        const bool full = C::is_full(l);
        for (int t = 0; t < n; ++t) {
            for (int hd = 0; hd < NH + NKV; ++hd) {
                float * vec = hd < NH ? &q[(size_t) t * QD + (size_t) hd * HD] : &k[(size_t) t * KD + (size_t) (hd - NH) * HD];
                rms_row(vec, HD, C::rms_eps, nullptr, false, vec);
                if (hd < NH)
                    for (int i = 0; i < HD; ++i) vec[i] *= C::qk_scale;
                if (!full) {
                    for (int i = 0; i < HD / 2; ++i) {
                        const float a = t * inv_freq[i], cs = std::cos(a), sn = std::sin(a);
                        const float x0 = vec[i], x1 = vec[i + HD / 2];
                        vec[i] = x0 * cs - x1 * sn;
                        vec[i + HD / 2] = x1 * cs + x0 * sn;
                    }
                }
            }
        }

        // causal attention, grouped KV heads, window on the sliding layers
        const float scale = 1.0f / std::sqrt((float) HD);
#pragma omp parallel for collapse(2) schedule(static)
        for (int t = 0; t < n; ++t) {
            for (int head = 0; head < NH; ++head) {
                const int kvh = head / (NH / NKV);
                const int j0 = full ? 0 : std::max(0, t - C::window + 1);
                const float * qh = &q[(size_t) t * QD + (size_t) head * HD];
                std::vector<float> s(t - j0 + 1);
                float m = -INFINITY;
                for (int j = j0; j <= t; ++j) {
                    const float * kj = &k[(size_t) j * KD + (size_t) kvh * HD];
                    float d = 0.f;
                    for (int i = 0; i < HD; ++i) d += qh[i] * kj[i];
                    s[j - j0] = d * scale;
                    m = std::max(m, s[j - j0]);
                }
                float sum = 0.f;
                for (float & e : s) sum += (e = std::exp(e - m));
                float * o = &att[(size_t) t * QD + (size_t) head * HD];
                for (int i = 0; i < HD; ++i) o[i] = 0.f;
                for (int j = j0; j <= t; ++j) {
                    const float * vj = &v[(size_t) j * KD + (size_t) kvh * HD];
                    const float pj = s[j - j0] / sum;
                    for (int i = 0; i < HD; ++i) o[i] += pj * vj[i];
                }
            }
        }
        for (size_t i = 0; i < att.size(); ++i) att[i] *= 1.0f / (1.0f + std::exp(-gate[i]));

        matmul(bf(st_, p + "self_attn.o_proj.weight", H, QD), H, QD, att.data(), n, tmp.data());
        for (int t = 0; t < n; ++t) {
            std::vector<float> a(H);
            rms_row(&tmp[(size_t) t * H], H, C::post_eps, w_pa, true, a.data());
            for (int i = 0; i < H; ++i) x[(size_t) t * H + i] += a[i];
        }

        for (int t = 0; t < n; ++t) rms_row(&x[(size_t) t * H], H, C::rms_eps, w_pf, true, &h[(size_t) t * H]);
        matmul(bf(st_, p + "mlp.gate_proj.weight", FF, H), FF, H, h.data(), n, g.data());
        matmul(bf(st_, p + "mlp.up_proj.weight", FF, H), FF, H, h.data(), n, u.data());
        for (size_t i = 0; i < g.size(); ++i) g[i] = g[i] / (1.0f + std::exp(-g[i])) * u[i];
        matmul(bf(st_, p + "mlp.down_proj.weight", H, FF), H, FF, g.data(), n, tmp.data());
        for (int t = 0; t < n; ++t) {
            std::vector<float> a(H);
            rms_row(&tmp[(size_t) t * H], H, C::post_eps, w_po, true, a.data());
            for (int i = 0; i < H; ++i) x[(size_t) t * H + i] += a[i];
        }

        for (int c : capture)
            if (c == l && layers) (*layers)[l] = x;
        fprintf(stderr, "\rglimmer ref: layer %d/%d", l + 1, C::n_layer);
    }
    fprintf(stderr, "\n");

    if (logits) {
        const uint16_t * wn = bf(st_, L + "norm.weight", H, 0);
        for (int t = 0; t < n; ++t) rms_row(&x[(size_t) t * H], H, C::rms_eps, wn, false, &h[(size_t) t * H]);
        logits->assign((size_t) n * C::vocab, 0.f);
        matmul(bf(st_, "lm_head.weight", C::vocab, H), C::vocab, H, h.data(), n, logits->data());
        for (float & z : *logits) z = C::softcap * std::tanh(z * C::logit_mult / C::softcap);
    }
}

}  // namespace housho::native
