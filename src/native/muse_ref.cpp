// CPU reference of Muse Glimmer 1.5 (see housho/native/muse_ref.h for the formulas and the arithmetic).
#include "housho/native/muse_ref.h"

#include "housho/native/q4k.h"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

namespace housho::native {

namespace {

// Dot products of one weight row with one or four activation rows, summed in float64.
inline double dot1(const float * w, const float * x, int n) {
    double s = 0;
#pragma omp simd reduction(+ : s)
    for (int i = 0; i < n; ++i) s += (double) w[i] * (double) x[i];
    return s;
}
inline void dot4(const float * w, const float * x0, const float * x1, const float * x2, const float * x3, int n, double * out) {
    double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma omp simd reduction(+ : s0, s1, s2, s3)
    for (int i = 0; i < n; ++i) {
        const double wi = w[i];
        s0 += wi * (double) x0[i];
        s1 += wi * (double) x1[i];
        s2 += wi * (double) x2[i];
        s3 += wi * (double) x3[i];
    }
    out[0] = s0, out[1] = s1, out[2] = s2, out[3] = s3;
}

// out = x / sqrt(mean(x^2) + eps) * gain   (gain may be null: 1)
void rms_norm(const float * x, int n, float eps, const float * gain, float * out) {
    double ss = 0;
    for (int i = 0; i < n; ++i) ss += (double) x[i] * (double) x[i];
    const double r = 1.0 / std::sqrt(ss / n + (double) eps);
    if (gain)
        for (int i = 0; i < n; ++i) out[i] = (float) ((double) x[i] * r * (double) gain[i]);
    else
        for (int i = 0; i < n; ++i) out[i] = (float) ((double) x[i] * r);
}

// Rotary position embedding over all n dims of one head: the pair (2i, 2i + 1) turns by pos * base^(-2i/n).
// cs: [n / 2][2] cosine and sine of the angles of this position (rope_angles).
void rope_angles(int n, double base, int pos, double * cs) {
    for (int i = 0; i < n / 2; ++i) {
        const double ang = (double) pos * std::pow(base, -2.0 * i / n);
        cs[2 * i] = std::cos(ang), cs[2 * i + 1] = std::sin(ang);
    }
}
void rope(float * x, int n, const double * cs) {
    for (int i = 0; i < n / 2; ++i) {
        const double c = cs[2 * i], s = cs[2 * i + 1];
        const double a = x[2 * i], b = x[2 * i + 1];
        x[2 * i] = (float) (a * c - b * s);
        x[2 * i + 1] = (float) (a * s + b * c);
    }
}

inline float round_f16(float v) { return _cvtsh_ss(_cvtss_sh(v, 0)); }

const float * f32_data(const GTensor & t, uint64_t n) {
    if (t.type != GType::F32 || t.elements() != n) throw std::runtime_error("muse_ref: " + t.name + " is not float32 of the expected size");
    return (const float *) t.data;
}

// Diagnosis: rows appended to <dir>/L<layer>.<name>.f32
void dump_rows(const std::string & dir, int layer, const char * name, const float * x, size_t n) {
    if (dir.empty()) return;
    const std::string path = dir + "/L" + std::to_string(layer) + "." + name + ".f32";
    FILE * f = fopen(path.c_str(), "ab");
    if (!f || fwrite(x, 4, n, f) != n) throw std::runtime_error("muse_ref: cannot write " + path);
    fclose(f);
}

} // namespace

MuseRef::MuseRef(const Gguf & g, MuseRefOptions o) : g_(g), c_(MuseConfig::from(g)), o_(o) {
    c_.validate(g_);
    if (c_.n_rot != c_.key_length || c_.key_length != c_.value_length || c_.n_head % c_.n_head_kv)
        throw std::runtime_error("muse_ref: head geometry not supported (rotation over the whole head, equal key and value length expected)");
    if (o_.threads < 1) o_.threads = 1;
}

MuseSeq MuseRef::new_seq() const {
    MuseSeq s;
    s.k.resize((size_t) c_.n_layer);
    s.v.resize((size_t) c_.n_layer);
    return s;
}

void MuseRef::matmul(const GTensor & w, const float * x, int T, float * out) const {
    if (w.type != GType::Q4_K) throw std::runtime_error("muse_ref: " + w.name + " is not Q4_K");
    const int cols = (int) w.dim(0), rows = (int) w.dim(1);
    std::vector<float> xr;
    if (o_.act_f16) {       // diagnosis: the activations as a float16 engine would feed them
        xr.resize((size_t) T * cols);
        for (size_t i = 0; i < xr.size(); ++i) xr[i] = round_f16(x[i]);
        x = xr.data();
    }
    const size_t row_bytes = (size_t) cols / kQ4KBlock * kQ4KBytes;
    const int RB = 16;  // weight rows decoded at a time (kept in the cache while all tokens pass)
#pragma omp parallel num_threads(o_.threads)
    {
        std::vector<float> wr((size_t) RB * cols);
#pragma omp for schedule(dynamic, 1)
        for (int r0 = 0; r0 < rows; r0 += RB) {
            const int nr = std::min(RB, rows - r0);
            for (int r = 0; r < nr; ++r) q4k_dequant_row(w.data + (size_t) (r0 + r) * row_bytes, (size_t) cols, &wr[(size_t) r * cols]);
            int t = 0;
            for (; t + 4 <= T; t += 4) {
                const float * x0 = x + (size_t) t * cols;
                for (int r = 0; r < nr; ++r) {
                    double s[4];
                    dot4(&wr[(size_t) r * cols], x0, x0 + cols, x0 + 2 * (size_t) cols, x0 + 3 * (size_t) cols, cols, s);
                    for (int j = 0; j < 4; ++j) out[(size_t) (t + j) * rows + r0 + r] = (float) s[j];
                }
            }
            for (; t < T; ++t)
                for (int r = 0; r < nr; ++r) out[(size_t) t * rows + r0 + r] = (float) dot1(&wr[(size_t) r * cols], x + (size_t) t * cols, cols);
        }
    }
}

void MuseRef::forward(MuseSeq & seq, const int32_t * tokens, int T, std::vector<float> & y, MuseTrace * trace) const {
    const MuseConfig & c = c_;
    const int d = c.n_embd, H = c.n_head, Hkv = c.n_head_kv, hd = c.key_length, qd = c.q_dim(), kvd = c.kv_dim(), ff = c.n_ff;
    const int per_kv = H / Hkv, p0 = seq.n;
    if (T < 1) return;
    if (trace) trace->hidden.assign((size_t) c.n_layer, {});

    // token embedding rows, then the norm without gain
    std::vector<float> x((size_t) T * d);
    {
        const GTensor & te = g_.get("token_embd.weight");
        const size_t row_bytes = (size_t) d / kQ4KBlock * kQ4KBytes;
        std::vector<float> e((size_t) d);
        for (int t = 0; t < T; ++t) {
            if (tokens[t] < 0 || tokens[t] >= c.n_vocab) throw std::runtime_error("muse_ref: token id out of range");
            q4k_dequant_row(te.data + (size_t) tokens[t] * row_bytes, (size_t) d, e.data());
            rms_norm(e.data(), d, c.eps, nullptr, &x[(size_t) t * d]);
        }
    }

    std::vector<float> h((size_t) T * d), q((size_t) T * qd), kn((size_t) T * kvd), vn((size_t) T * kvd), gate((size_t) T * qd), a((size_t) T * qd), br((size_t) T * d);
    std::vector<float> fg((size_t) T * ff), fu((size_t) T * ff);
    const double score_scale = 1.0 / std::sqrt((double) hd);

    for (int l = 0; l < c.n_layer; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const bool sliding = c.sliding[(size_t) l] != 0;
        const double base = sliding ? c.rope_freq_base_swa : c.rope_freq_base;
        const float * w_attn_norm = f32_data(g_.get(p + "attn_norm.weight"), d);
        const float * w_q_norm = f32_data(g_.get(p + "attn_q_norm.weight"), hd);
        const float * w_k_norm = f32_data(g_.get(p + "attn_k_norm.weight"), hd);
        const float * w_post_attn = f32_data(g_.get(p + "post_attention_norm.weight"), d);
        const float * w_ffn_norm = f32_data(g_.get(p + "ffn_norm.weight"), d);
        const float * w_post_ffw = f32_data(g_.get(p + "post_ffw_norm.weight"), d);

        // ---- attention
        for (int t = 0; t < T; ++t) rms_norm(&x[(size_t) t * d], d, c.eps, w_attn_norm, &h[(size_t) t * d]);
        matmul(g_.get(p + "attn_q.weight"), h.data(), T, q.data());
        matmul(g_.get(p + "attn_k.weight"), h.data(), T, kn.data());
        matmul(g_.get(p + "attn_v.weight"), h.data(), T, vn.data());
        matmul(g_.get(p + "attn_gate.weight"), h.data(), T, gate.data());
        std::vector<float> & K = seq.k[(size_t) l];
        std::vector<float> & V = seq.v[(size_t) l];
        K.resize((size_t) (p0 + T) * kvd);
        V.resize((size_t) (p0 + T) * kvd);
        std::vector<double> cs((size_t) hd);
        for (int t = 0; t < T; ++t) {
            const int pos = p0 + t;
            if (sliding) rope_angles(hd, base, pos, cs.data());
            for (int hh = 0; hh < H; ++hh) {
                float * qh = &q[(size_t) t * qd + (size_t) hh * hd];
                rms_norm(qh, hd, c.eps, w_q_norm, qh);
                if (sliding) rope(qh, hd, cs.data());
            }
            float * krow = &K[(size_t) pos * kvd];
            float * vrow = &V[(size_t) pos * kvd];
            for (int hh = 0; hh < Hkv; ++hh) {
                rms_norm(&kn[(size_t) t * kvd + (size_t) hh * hd], hd, c.eps, w_k_norm, krow + (size_t) hh * hd);
                if (sliding) rope(krow + (size_t) hh * hd, hd, cs.data());
            }
            memcpy(vrow, &vn[(size_t) t * kvd], sizeof(float) * kvd);
            dump_rows(o_.dump_dir, l, "k", krow, (size_t) kvd), dump_rows(o_.dump_dir, l, "v", vrow, (size_t) kvd);
            const bool here = o_.f16_layers == 0 || (o_.f16_layers == 1) == !sliding;
            if (here && (o_.kv_f16 || o_.k_f16))
                for (int i = 0; i < kvd; ++i) krow[i] = round_f16(krow[i]);
            if (here && (o_.kv_f16 || o_.v_f16))
                for (int i = 0; i < kvd; ++i) vrow[i] = round_f16(vrow[i]);
        }
#pragma omp parallel num_threads(o_.threads)
        {
            std::vector<double> sc, acc((size_t) hd);
#pragma omp for schedule(dynamic, 1)
            for (int t = 0; t < T; ++t) {
                const int pos = p0 + t;
                const int lo = sliding ? std::max(0, pos - c.sliding_window + 1) : 0;   // attend iff 0 <= pos - s < window
                const int n = pos - lo + 1;
                sc.resize((size_t) n);
                for (int hh = 0; hh < H; ++hh) {
                    const int kvh = hh / per_kv;
                    const float * qh = &q[(size_t) t * qd + (size_t) hh * hd];
                    double mx = -INFINITY;
                    for (int j = 0; j < n; ++j) {
                        sc[(size_t) j] = dot1(qh, &K[(size_t) (lo + j) * kvd + (size_t) kvh * hd], hd) * score_scale;
                        mx = std::max(mx, sc[(size_t) j]);
                    }
                    double sum = 0;
                    std::fill(acc.begin(), acc.end(), 0.0);
                    for (int j = 0; j < n; ++j) {
                        const double w = std::exp(sc[(size_t) j] - mx);
                        sum += w;
                        const float * vs = &V[(size_t) (lo + j) * kvd + (size_t) kvh * hd];
                        for (int i = 0; i < hd; ++i) acc[(size_t) i] += w * (double) vs[i];
                    }
                    float * ah = &a[(size_t) t * qd + (size_t) hh * hd];
                    const float * gh = &gate[(size_t) t * qd + (size_t) hh * hd];
                    for (int i = 0; i < hd; ++i) ah[i] = (float) (acc[(size_t) i] / sum * (1.0 / (1.0 + std::exp(-(double) gh[i]))));
                }
            }
        }
        matmul(g_.get(p + "attn_output.weight"), a.data(), T, br.data());
        for (int t = 0; t < T; ++t) {
            rms_norm(&br[(size_t) t * d], d, kMusePostNormEps, w_post_attn, &br[(size_t) t * d]);
            for (int i = 0; i < d; ++i) x[(size_t) t * d + i] += br[(size_t) t * d + i];
        }
        dump_rows(o_.dump_dir, l, "att", a.data(), a.size()), dump_rows(o_.dump_dir, l, "xa", x.data(), x.size());

        // ---- feed-forward
        for (int t = 0; t < T; ++t) rms_norm(&x[(size_t) t * d], d, c.eps, w_ffn_norm, &h[(size_t) t * d]);
        matmul(g_.get(p + "ffn_gate.weight"), h.data(), T, fg.data());
        matmul(g_.get(p + "ffn_up.weight"), h.data(), T, fu.data());
        for (size_t i = 0; i < (size_t) T * ff; ++i) {
            const double g = fg[i];
            fg[i] = (float) (g / (1.0 + std::exp(-g)) * (double) fu[i]);
        }
        matmul(g_.get(p + "ffn_down.weight"), fg.data(), T, br.data());
        for (int t = 0; t < T; ++t) {
            rms_norm(&br[(size_t) t * d], d, kMusePostNormEps, w_post_ffw, &br[(size_t) t * d]);
            for (int i = 0; i < d; ++i) x[(size_t) t * d + i] += br[(size_t) t * d + i];
        }
        dump_rows(o_.dump_dir, l, "xf", x.data(), x.size());
        if (trace) trace->hidden[(size_t) l].assign(x.begin() + (size_t) (T - 1) * d, x.begin() + (size_t) T * d);
    }
    seq.n = p0 + T;

    const float * w_out_norm = f32_data(g_.get("output_norm.weight"), d);
    y.resize((size_t) T * d);
    for (int t = 0; t < T; ++t) rms_norm(&x[(size_t) t * d], d, c.eps, w_out_norm, &y[(size_t) t * d]);
}

void MuseRef::logits(const float * y, int T, float * out) const {
    matmul(g_.get("output.weight"), y, T, out);
    const double cap = c_.final_logit_softcapping, scale = c_.logit_scale;
    const size_t n = (size_t) T * c_.n_vocab;
#pragma omp parallel for num_threads(o_.threads)
    for (size_t i = 0; i < n; ++i) out[i] = (float) (cap * std::tanh((double) out[i] * scale / cap));
}

} // namespace housho::native
