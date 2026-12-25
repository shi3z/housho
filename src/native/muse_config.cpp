#include "housho/native/muse.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <map>
#include <set>
#include <stdexcept>

namespace housho::native {

int MuseConfig::n_full() const {
    int n = 0;
    for (char s : sliding) n += !s;
    return n;
}

MuseConfig MuseConfig::from(const Gguf & g) {
    const std::string arch = g.str("general.architecture");
    if (arch != "muse-glimmer") throw std::runtime_error("muse: architecture is '" + arch + "', expected muse-glimmer");
    auto k = [&](const char * s) { return arch + "." + s; };
    auto bad = [](const std::string & m) { throw std::runtime_error("muse: " + m); };
    MuseConfig c;
    c.n_layer = (int) g.u64(k("block_count"));
    c.n_embd = (int) g.u64(k("embedding_length"));
    c.n_ff = (int) g.u64(k("feed_forward_length"));
    c.n_head = (int) g.u64(k("attention.head_count"));
    c.n_head_kv = (int) g.u64(k("attention.head_count_kv"));
    c.key_length = (int) g.u64(k("attention.key_length"));
    c.value_length = (int) g.u64(k("attention.value_length"));
    c.n_rot = (int) g.u64(k("rope.dimension_count"));
    c.rope_freq_base = (float) g.f64(k("rope.freq_base"));
    c.rope_freq_base_swa = (float) g.f64(k("rope.freq_base_swa"));
    c.eps = (float) g.f64(k("attention.layer_norm_rms_epsilon"));
    c.sliding_window = (int) g.u64(k("attention.sliding_window"));
    if (!g.has(k("attention.sliding_window_pattern"))) bad("missing key " + k("attention.sliding_window_pattern"));
    for (uint64_t v : g.u64s(k("attention.sliding_window_pattern"))) c.sliding.push_back(v != 0);
    c.logit_scale = (float) g.f64(k("logit_scale"));
    c.final_logit_softcapping = (float) g.f64(k("final_logit_softcapping"));
    c.n_vocab = (int) g.u64(k("vocab_size"));
    c.n_ctx_train = (int) g.u64(k("context_length"));
    c.bos = (int) g.u64("tokenizer.ggml.bos_token_id", (uint64_t) -1);
    c.eos = (int) g.u64("tokenizer.ggml.eos_token_id", (uint64_t) -1);
    c.eot = (int) g.u64("tokenizer.ggml.eot_token_id", (uint64_t) -1);
    c.pad = (int) g.u64("tokenizer.ggml.padding_token_id", (uint64_t) -1);
    c.add_bos = g.u64("tokenizer.ggml.add_bos_token", 0) != 0;
    c.add_eos = g.u64("tokenizer.ggml.add_eos_token", 0) != 0;
    c.tokenizer_model = g.str("tokenizer.ggml.model");
    c.tokenizer_pre = g.str("tokenizer.ggml.pre");
    c.sampling_temp = (float) g.f64("general.sampling.temp", 1.0);
    c.sampling_top_p = (float) g.f64("general.sampling.top_p", 1.0);
    c.sampling_top_k = (int) g.u64("general.sampling.top_k", 0);
    c.file_type = (uint32_t) g.u64("general.file_type", 0);

    if (c.n_layer <= 0 || c.n_embd <= 0 || c.n_ff <= 0 || c.n_head <= 0 || c.n_head_kv <= 0 || c.key_length <= 0 || c.n_vocab <= 0) bad("a size is not positive");
    if ((int) c.sliding.size() != c.n_layer)
        bad("sliding_window_pattern has " + std::to_string(c.sliding.size()) + " entries for " + std::to_string(c.n_layer) + " blocks");
    if (c.value_length != c.key_length) bad("key and value head sizes differ");
    if (c.n_head % c.n_head_kv) bad("head_count is not a multiple of head_count_kv");
    if (c.n_rot <= 0 || c.n_rot > c.key_length || c.n_rot % 2) bad("rope.dimension_count does not fit the head size");
    if (c.sliding_window <= 0) bad("sliding_window is not positive");
    if (!(c.eps > 0) || !(c.logit_scale > 0) || !(c.final_logit_softcapping > 0)) bad("epsilon, logit_scale or final_logit_softcapping is not positive");
    // every unknown muse-glimmer.* key is an error: the forward pass must not silently ignore a parameter
    static const std::set<std::string> known = {"block_count", "embedding_length", "feed_forward_length", "attention.head_count", "attention.head_count_kv",
        "attention.key_length", "attention.value_length", "rope.dimension_count", "rope.freq_base", "rope.freq_base_swa", "attention.layer_norm_rms_epsilon",
        "attention.sliding_window", "attention.sliding_window_pattern", "logit_scale", "final_logit_softcapping", "vocab_size", "context_length"};
    for (const auto & kv : g.metadata())
        if (kv.first.rfind(arch + ".", 0) == 0 && !known.count(kv.first.substr(arch.size() + 1))) bad("unknown key " + kv.first);
    return c;
}

std::vector<MuseTensorSpec> MuseConfig::expected_tensors() const {
    std::vector<MuseTensorSpec> v;
    const uint64_t d = n_embd, ff = n_ff, q = q_dim(), kv = kv_dim(), hd = key_length;
    auto mat = [&](const std::string & n, uint64_t n_in, uint64_t n_out) { v.push_back({n, GType::Q4_K, {n_in, n_out}}); };
    auto vec = [&](const std::string & n, uint64_t len) { v.push_back({n, GType::F32, {len}}); };
    mat("token_embd.weight", d, n_vocab);
    mat("output.weight", d, n_vocab);
    vec("output_norm.weight", d);
    for (int l = 0; l < n_layer; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        mat(b + "attn_q.weight", d, q);
        mat(b + "attn_k.weight", d, kv);
        mat(b + "attn_v.weight", d, kv);
        mat(b + "attn_gate.weight", d, q);
        mat(b + "attn_output.weight", q, d);
        mat(b + "ffn_gate.weight", d, ff);
        mat(b + "ffn_up.weight", d, ff);
        mat(b + "ffn_down.weight", ff, d);
        vec(b + "attn_norm.weight", d);
        vec(b + "ffn_norm.weight", d);
        vec(b + "post_attention_norm.weight", d);
        vec(b + "post_ffw_norm.weight", d);
        vec(b + "attn_q_norm.weight", hd);
        vec(b + "attn_k_norm.weight", hd);
    }
    return v;
}

void MuseConfig::validate(const Gguf & g) const {
    std::string err;
    int n_err = 0;
    auto add = [&](const std::string & m) {
        if (++n_err <= 12) err += "\n  " + m;
    };
    auto shape = [](const std::vector<uint64_t> & d) {
        std::string s = "[";
        for (size_t i = 0; i < d.size(); ++i) s += (i ? ", " : "") + std::to_string(d[i]);
        return s + "]";
    };
    std::set<std::string> names;
    for (const MuseTensorSpec & e : expected_tensors()) {
        names.insert(e.name);
        const GTensor * t = g.find(e.name);
        if (!t) {
            add("missing " + e.name);
            continue;
        }
        if (t->type != e.type) add(e.name + ": type " + gtype_name(t->type) + ", expected " + gtype_name(e.type));
        if (t->dims != e.dims) add(e.name + ": shape " + shape(t->dims) + ", expected " + shape(e.dims));
        if (e.type == GType::Q4_K) {
            // rows of whole 256-weight blocks, 144 bytes each
            if (e.dims[0] % 256) add(e.name + ": row length is not a multiple of 256");
            else if (t->nbytes != e.dims[0] / 256 * 144 * e.dims[1]) add(e.name + ": " + std::to_string(t->nbytes) + " bytes, expected n_out * n_in / 256 * 144");
        } else if (t->nbytes != e.dims[0] * 4) add(e.name + ": byte size is not 4 per element");
    }
    for (const GTensor & t : g.tensors())
        if (!names.count(t.name)) add("unexpected tensor " + t.name + " " + gtype_name(t.type) + " " + shape(t.dims));
    if (n_err) throw std::runtime_error("muse: " + std::to_string(n_err) + " tensor mismatch(es):" + err + (n_err > 12 ? "\n  ..." : ""));
}

std::string MuseConfig::describe() const {
    char b[1024];
    std::string pat;
    for (char s : sliding) pat += s ? 'w' : 'F';
    std::snprintf(b, sizeof b,
                  "muse-glimmer: %d blocks, d_model %d, ffn %d, vocab %d, train context %d\n"
                  "attention: %d query heads, %d kv heads (%d query heads per kv head), head %d (value %d); q/gate rows %d, k/v rows %d\n"
                  "rope: %d dims, freq_base %.9g, freq_base_swa %.9g; norm eps %.9g\n"
                  "sliding window %d; %d window layers (w), %d full layers (F): %s\n"
                  "logit_scale %.9g, final_logit_softcapping %.9g\n"
                  "tokenizer %s / %s: bos %d (add %d), eos %d (add %d), eot %d, pad %d; sampling temp %.9g top_p %.9g top_k %d; file_type %u\n"
                  "float16 KV per position: %zu bytes",
                  n_layer, n_embd, n_ff, n_vocab, n_ctx_train, n_head, n_head_kv, n_head / n_head_kv, key_length, value_length, q_dim(), kv_dim(), n_rot,
                  (double) rope_freq_base, (double) rope_freq_base_swa, (double) eps, sliding_window, n_layer - n_full(), n_full(), pat.c_str(),
                  (double) logit_scale, (double) final_logit_softcapping, tokenizer_model.c_str(), tokenizer_pre.c_str(), bos, (int) add_bos, eos, (int) add_eos, eot, pad,
                  (double) sampling_temp, (double) sampling_top_p, sampling_top_k, file_type, kv_bytes_per_position());
    return b;
}

} // namespace housho::native

namespace housho::native {

namespace {
std::vector<char> layer_list(const char * env, int n_layer) {
    std::vector<char> on((size_t) n_layer, 0);
    const char * e = getenv(env);
    const std::string spec = e ? e : "";
    if (spec.empty() || spec == "0") return on;
    if (spec == "all") return std::vector<char>((size_t) n_layer, 1);
    size_t at = 0;
    while (at <= spec.size()) {
        const size_t plus = std::min(spec.find('+', at), spec.size());
        const std::string part = spec.substr(at, plus - at);
        if (part.empty() || part.find_first_not_of("0123456789-") != std::string::npos) throw std::runtime_error(std::string(env) + ": layers as a-b+c-d or all");
        const size_t dash = part.find('-');
        const int a = atoi(part.c_str()), b = dash == std::string::npos ? a : atoi(part.c_str() + dash + 1);
        for (int l = std::max(0, a); l <= b && l < n_layer; ++l) on[(size_t) l] = 1;
        at = plus + 1;
    }
    return on;
}

} // namespace

std::vector<char> MuseConfig::kv_lo_layers() const { return layer_list("HOUSHO_MUSE_KV_LO", n_layer); }
std::vector<char> MuseConfig::kv_i16_layers() const { return layer_list("HOUSHO_MUSE_KV_I16", n_layer); }
std::vector<char> MuseConfig::kv_lo8_layers() const { return layer_list("HOUSHO_MUSE_KV_LO8", n_layer); }

size_t MuseConfig::kv_pool_bytes_per_position() const {
    size_t n = (size_t) n_layer;
    bool i16 = false;
    for (char c : kv_lo_layers()) n += c ? 1 : 0;
    for (char c : kv_i16_layers()) i16 = i16 || c;
    // HOUSHO_MUSE_KV_LO8: the int8 residuals of two layers of the same kind share one plane
    const std::vector<char> lo8 = kv_lo8_layers();
    size_t n8[2] = {0, 0};
    for (int l = 0; l < n_layer; ++l)
        if (lo8[(size_t) l]) n8[sliding[(size_t) l] ? 1 : 0]++, i16 = true;
    n += (n8[0] + 1) / 2 + (n8[1] + 1) / 2;
    return n * (2 * (size_t) kv_dim() + (i16 ? 2 * (size_t) n_head_kv : 0)) * 2;       // every plane carries the scales' index columns
}

} // namespace housho::native
