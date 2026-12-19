#include "housho/native/tokenizer.h"

#include <algorithm>
#include <stdexcept>

namespace housho::native {

namespace {

#include "unicode_tables.inc"

template <size_t N> bool in_table(const uint32_t (&t)[N][2], uint32_t cp) {
    size_t lo = 0, hi = N;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (cp > t[mid][1]) lo = mid + 1;
        else hi = mid;
    }
    return lo < N && cp >= t[lo][0];
}
bool is_l(uint32_t c) { return in_table(kUniL, c); }
bool is_m(uint32_t c) { return in_table(kUniM, c); }
bool is_n(uint32_t c) { return in_table(kUniN, c); }
bool is_ws(uint32_t c) { return in_table(kUniWs, c); }
bool is_nl(uint32_t c) { return c == '\r' || c == '\n'; }

// One code point of UTF-8 at p; invalid bytes are returned as single units above the
// Unicode range so that they fall into the "other" class and stay one byte long.
uint32_t next_cp(std::string_view s, size_t p, size_t & len) {
    const unsigned char c = (unsigned char) s[p];
    auto cont = [&](size_t k) { return p + k < s.size() && ((unsigned char) s[p + k] & 0xc0) == 0x80; };
    if (c < 0x80) return len = 1, c;
    if ((c & 0xe0) == 0xc0 && cont(1)) return len = 2, ((uint32_t) (c & 0x1f) << 6) | ((unsigned char) s[p + 1] & 0x3f);
    if ((c & 0xf0) == 0xe0 && cont(1) && cont(2))
        return len = 3, ((uint32_t) (c & 0x0f) << 12) | (((uint32_t) (unsigned char) s[p + 1] & 0x3f) << 6) | ((unsigned char) s[p + 2] & 0x3f);
    if ((c & 0xf8) == 0xf0 && cont(1) && cont(2) && cont(3))
        return len = 4, ((uint32_t) (c & 0x07) << 18) | (((uint32_t) (unsigned char) s[p + 1] & 0x3f) << 12) | (((uint32_t) (unsigned char) s[p + 2] & 0x3f) << 6) |
                            ((unsigned char) s[p + 3] & 0x3f);
    return len = 1, 0x110000u + c;
}

void put_utf8(std::string & o, uint32_t cp) {
    if (cp < 0x80) o += (char) cp;
    else if (cp < 0x800) o += (char) (0xc0 | (cp >> 6)), o += (char) (0x80 | (cp & 0x3f));
    else if (cp < 0x10000) o += (char) (0xe0 | (cp >> 12)), o += (char) (0x80 | ((cp >> 6) & 0x3f)), o += (char) (0x80 | (cp & 0x3f));
    else o += (char) (0xf0 | (cp >> 18)), o += (char) (0x80 | ((cp >> 12) & 0x3f)), o += (char) (0x80 | ((cp >> 6) & 0x3f)), o += (char) (0x80 | (cp & 0x3f));
}

// The byte-level alphabet of GPT-2: printable bytes are themselves, the others are moved
// to U+0100 and up in order.
struct ByteAlphabet {
    uint32_t cp[256];
    std::string utf8[256];
    std::unordered_map<uint32_t, uint8_t> back;
    ByteAlphabet() {
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            const bool keep = (b >= '!' && b <= '~') || (b >= 0xa1 && b <= 0xac) || (b >= 0xae && b <= 0xff);
            cp[b] = keep ? (uint32_t) b : (uint32_t) (256 + n++);
            put_utf8(utf8[b], cp[b]);
            back[cp[b]] = (uint8_t) b;
        }
    }
};
const ByteAlphabet & alphabet() {
    static const ByteAlphabet a;
    return a;
}

} // namespace

// The split pattern, one alternative after the other at each position (leftmost match,
// first alternative that matches, greedy with backtracking as in the regex).
std::vector<std::string_view> Tokenizer::split(std::string_view s) {
    std::vector<uint32_t> cp;
    std::vector<size_t> at;
    for (size_t p = 0; p < s.size();) {
        size_t len;
        cp.push_back(next_cp(s, p, len));
        at.push_back(p);
        p += len;
    }
    at.push_back(s.size());
    const size_t n = cp.size();
    auto lower = [&](size_t i) -> uint32_t { return i < n ? (cp[i] >= 'A' && cp[i] <= 'Z' ? cp[i] + 32 : cp[i]) : 0; };
    std::vector<std::string_view> out;
    size_t i = 0;
    while (i < n) {
        size_t e = 0; // end of the match, 0: none yet
        // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (cp[i] == '\'') {
            const uint32_t a = lower(i + 1), b = lower(i + 2);
            // (?i) with Unicode case folding: U+017F (long s) also matches s
            if (a == 's' || a == 0x17f || a == 't' || a == 'm' || a == 'd') e = i + 2;
            else if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) e = i + 3;
        }
        // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (!e) {
            auto run_lm = [&](size_t j) {
                while (j < n && (is_l(cp[j]) || is_m(cp[j]))) ++j;
                return j;
            };
            if (!is_nl(cp[i]) && !is_l(cp[i]) && !is_n(cp[i])) {
                const size_t j = run_lm(i + 1);
                if (j > i + 1) e = j;
            }
            if (!e) {
                const size_t j = run_lm(i);
                if (j > i) e = j;
            }
        }
        // 3. \p{N}
        if (!e && is_n(cp[i])) e = i + 1;
        // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        if (!e) {
            auto other = [&](size_t j) { return j < n && !is_ws(cp[j]) && !is_l(cp[j]) && !is_m(cp[j]) && !is_n(cp[j]); };
            size_t j = i;
            if (cp[i] == ' ' && other(i + 1)) j = i + 1;
            if (other(j)) {
                while (other(j)) ++j;
                while (j < n && is_nl(cp[j])) ++j;
                e = j;
            }
        }
        if (!e && is_ws(cp[i])) {
            size_t j = i;
            while (j < n && is_ws(cp[j])) ++j;
            // 5. \s*[\r\n]+ : up to the last line break of the whitespace run
            size_t k = j;
            while (k > i && !is_nl(cp[k - 1])) --k;
            if (k > i) e = k;
            // 6. \s+(?!\S) : the run when the text ends there, else all but its last character
            else if (j == n) e = j;
            else if (j - i >= 2) e = j - 1;
            // 7. \s+
            else e = j;
        }
        if (!e) e = i + 1; // not reachable: every character is in one of the classes
        out.push_back(s.substr(at[i], at[e] - at[i]));
        i = e;
    }
    return out;
}

Tokenizer::Tokenizer(const Gguf & g) {
    const auto & md = g.metadata();
    if (g.str("tokenizer.ggml.model") != "gpt2" || g.str("tokenizer.ggml.pre") != "qwen35")
        throw std::runtime_error("tokenizer: only the byte-level BPE with the qwen35 pre-tokenizer is implemented");
    text_ = std::get<std::vector<std::string>>(md.at("tokenizer.ggml.tokens"));
    const auto & merges = std::get<std::vector<std::string>>(md.at("tokenizer.ggml.merges"));
    std::vector<int64_t> types;
    if (auto p = std::get_if<std::vector<int64_t>>(&md.at("tokenizer.ggml.token_type"))) types = *p;
    else
        for (auto v : std::get<std::vector<uint64_t>>(md.at("tokenizer.ggml.token_type"))) types.push_back((int64_t) v);
    if (types.size() != text_.size()) throw std::runtime_error("tokenizer: token types do not match the vocabulary");
    eos_ = (int32_t) g.u64("tokenizer.ggml.eos_token_id", (uint64_t) -1);
    bos_ = (int32_t) g.u64("tokenizer.ggml.bos_token_id", (uint64_t) -1);
    if (g.has("tokenizer.ggml.add_bos_token") && std::get<bool>(md.at("tokenizer.ggml.add_bos_token")))
        throw std::runtime_error("tokenizer: a vocabulary that adds a BOS token is not implemented");
    const ByteAlphabet & ab = alphabet();
    type_.resize(text_.size());
    bytes_.resize(text_.size());
    id_.reserve(text_.size() * 2);
    for (size_t i = 0; i < text_.size(); ++i) {
        type_[i] = (uint8_t) types[i];
        id_.emplace(text_[i], (int32_t) i);
        if (types[i] == 1) {
            for (size_t p = 0; p < text_[i].size();) {
                size_t len;
                const uint32_t c = next_cp(text_[i], p, len);
                auto it = ab.back.find(c);
                if (it == ab.back.end()) throw std::runtime_error("tokenizer: token outside the byte-level alphabet: " + text_[i]);
                bytes_[i] += (char) it->second;
                p += len;
            }
        } else {
            bytes_[i] = text_[i];
            if (types[i] == 3) special_control_.emplace_back(text_[i], (int32_t) i);
            if (types[i] == 4) special_user_.emplace_back(text_[i], (int32_t) i);
        }
    }
    rank_.reserve(merges.size() * 2);
    for (size_t i = 0; i < merges.size(); ++i) rank_.emplace(merges[i], (int32_t) i);
}

int32_t Tokenizer::id_of(const std::string & special) const {
    auto it = id_.find(special);
    return it == id_.end() ? -1 : it->second;
}

void Tokenizer::bpe(std::string_view piece, std::vector<int32_t> & out) const {
    const std::string key(piece);
    {
        std::lock_guard<std::mutex> lk(cache_mu_);
        if (auto it = cache_.find(key); it != cache_.end()) {
            out.insert(out.end(), it->second.begin(), it->second.end());
            return;
        }
    }
    const ByteAlphabet & ab = alphabet();
    std::vector<std::string> sym;
    sym.reserve(piece.size());
    for (unsigned char b : piece) sym.push_back(ab.utf8[b]);
    // merge the adjacent pair of lowest rank, leftmost first, until none is left
    std::string k;
    while (sym.size() > 1) {
        int32_t best = INT32_MAX;
        size_t where = 0;
        for (size_t i = 0; i + 1 < sym.size(); ++i) {
            k.assign(sym[i]);
            k += ' ';
            k += sym[i + 1];
            auto it = rank_.find(k);
            if (it != rank_.end() && it->second < best) best = it->second, where = i;
        }
        if (best == INT32_MAX) break;
        // all occurrences of this pair, left to right
        const std::string a = sym[where], b = sym[where + 1];
        std::vector<std::string> next;
        next.reserve(sym.size());
        for (size_t i = 0; i < sym.size(); ++i) {
            if (i + 1 < sym.size() && sym[i] == a && sym[i + 1] == b) next.push_back(a + b), ++i;
            else next.push_back(std::move(sym[i]));
        }
        sym.swap(next);
    }
    std::vector<int32_t> ids;
    for (const std::string & s : sym) {
        auto it = id_.find(s);
        if (it != id_.end() && type_[it->second] == 1) {
            ids.push_back(it->second);
            continue;
        }
        for (size_t p = 0; p < s.size();) { // a symbol without a token: its bytes
            size_t len;
            next_cp(s, p, len);
            auto bt = id_.find(s.substr(p, len));
            if (bt == id_.end()) throw std::runtime_error("tokenizer: byte without a token");
            ids.push_back(bt->second);
            p += len;
        }
    }
    out.insert(out.end(), ids.begin(), ids.end());
    std::lock_guard<std::mutex> lk(cache_mu_);
    if (cache_.size() < (1u << 20)) cache_.emplace(key, std::move(ids));
}

std::vector<int32_t> Tokenizer::encode(std::string_view text, bool parse_special) const {
    // split the text at special tokens, the longest tokens first
    struct Frag {
        std::string_view text;
        int32_t id; // >= 0: a special token
    };
    std::vector<std::pair<std::string, int32_t>> specials = special_user_;
    if (parse_special) specials.insert(specials.end(), special_control_.begin(), special_control_.end());
    std::stable_sort(specials.begin(), specials.end(), [](const auto & a, const auto & b) { return a.first.size() > b.first.size(); });
    std::vector<Frag> frags = {{text, -1}};
    for (const auto & sp : specials) {
        if (text.find(sp.first) == std::string_view::npos) continue;
        std::vector<Frag> next;
        for (const Frag & f : frags) {
            if (f.id >= 0) {
                next.push_back(f);
                continue;
            }
            size_t p = 0;
            for (;;) {
                const size_t q = f.text.find(sp.first, p);
                if (q == std::string_view::npos) break;
                if (q > p) next.push_back({f.text.substr(p, q - p), -1});
                next.push_back({f.text.substr(q, sp.first.size()), sp.second});
                p = q + sp.first.size();
            }
            if (p < f.text.size()) next.push_back({f.text.substr(p), -1});
        }
        frags.swap(next);
    }
    std::vector<int32_t> out;
    for (const Frag & f : frags) {
        if (f.id >= 0) {
            out.push_back(f.id);
            continue;
        }
        for (std::string_view piece : split(f.text)) bpe(piece, out);
    }
    return out;
}

std::string Tokenizer::piece(int32_t id, bool render_special) const {
    if (id < 0 || id >= (int32_t) bytes_.size()) throw std::out_of_range("tokenizer: token id out of range");
    if (type_[id] != 1 && !render_special) return "";
    return bytes_[id];
}

std::string Tokenizer::decode(const std::vector<int32_t> & ids, bool render_special) const {
    std::string o;
    for (int32_t id : ids) o += piece(id, render_special);
    return o;
}

// ---- chat template

namespace {

// Python's str.strip()
std::string_view trim(std::string_view s) {
    auto ws = [](uint32_t c) { return is_ws(c) || (c >= 0x1c && c <= 0x1f); };
    size_t a = 0;
    while (a < s.size()) {
        size_t len;
        if (!ws(next_cp(s, a, len))) break;
        a += len;
    }
    size_t b = s.size();
    while (b > a) {
        size_t p = b - 1;
        while (p > a && ((unsigned char) s[p] & 0xc0) == 0x80) --p;
        size_t len;
        if (!ws(next_cp(s, p, len)) || p + len != b) break;
        b = p;
    }
    return s.substr(a, b - a);
}

bool starts_with(std::string_view s, std::string_view p) { return s.substr(0, p.size()) == p; }
bool ends_with(std::string_view s, std::string_view p) { return s.size() >= p.size() && s.substr(s.size() - p.size()) == p; }

const char * const kToolsIntro = "# Tools\n\nYou have access to the following functions:\n\n<tools>";
const char * const kToolsOutro =
    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n"
    "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\n"
    "multiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner "
    "<function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide "
    "optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, "
    "answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

} // namespace

std::string render_chat(const std::vector<ChatMessage> & messages, const ChatOptions & o) {
    if (messages.empty()) throw std::runtime_error("No messages provided.");
    auto is_sys = [](const ChatMessage & m) { return m.role == "system" || m.role == "developer"; };
    size_t num_sys = 0;
    std::string merged_system;
    for (size_t i = 0; i < messages.size(); ++i)
        if (num_sys == i && is_sys(messages[i])) {
            const std::string_view c = trim(messages[i].content);
            if (!c.empty()) {
                if (!merged_system.empty()) merged_system += '\n';
                merged_system += c;
            }
            ++num_sys;
        }
    std::string reasoning;
    if (o.enable_thinking != 0) {
        std::string effort = o.reasoning_effort.empty() ? "xhigh" : o.reasoning_effort;
        if (effort == "high") effort = "xhigh";
        if (effort != "xhigh" && effort != "medium" && effort != "low")
            throw std::runtime_error("Unexpected reasoning effort " + o.reasoning_effort + ". Supported types are xhigh (default), medium, and low.");
        if (effort == "xhigh")
            reasoning = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, "
                        "and prioritize correctness, consistency, and clarity in the final answer.";
        else if (effort == "low")
            reasoning = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";
    }
    std::string out;
    if (!o.tools_json.empty()) {
        out += "<|im_start|>system\n";
        if (!reasoning.empty()) out += reasoning + "\n\n";
        out += kToolsIntro;
        for (const std::string & t : o.tools_json) out += "\n" + t;
        out += "\n</tools>";
        out += kToolsOutro;
        if (!merged_system.empty()) out += "\n\n" + merged_system;
        out += "<|im_end|>\n";
    } else if (!merged_system.empty()) {
        out += "<|im_start|>system\n" + (reasoning.empty() ? std::string() : reasoning + "\n\n") + merged_system + "<|im_end|>\n";
    } else if (!reasoning.empty()) {
        out += "<|im_start|>system\n" + reasoning + "<|im_end|>\n";
    }
    // the last user message that is a query, not a tool response
    size_t last_query = messages.size() - 1;
    for (size_t i = messages.size(); i-- > 0;)
        if (messages[i].role == "user") {
            const std::string_view c = trim(messages[i].content);
            if (!(starts_with(c, "<tool_response>") && ends_with(c, "</tool_response>"))) {
                last_query = i;
                break;
            }
        }
    for (size_t i = num_sys; i < messages.size(); ++i) {
        const ChatMessage & m = messages[i];
        const std::string content(trim(m.content));
        if (is_sys(m)) throw std::runtime_error("System message must be at the beginning.");
        if (m.role == "user") {
            out += "<|im_start|>user\n" + content + "<|im_end|>\n";
        } else if (m.role == "assistant") {
            if (o.preserve_thinking != 0 || i > last_query) out += "<|im_start|>assistant\n<think>\n" + std::string(trim(m.reasoning_content)) + "\n</think>\n\n" + content;
            else out += "<|im_start|>assistant\n" + content;
            for (size_t k = 0; k < m.tool_calls.size(); ++k) {
                const ToolCall & tc = m.tool_calls[k];
                if (k == 0) out += content.empty() ? "<tool_call>\n<function=" : "\n\n<tool_call>\n<function=";
                else out += "\n<tool_call>\n<function=";
                out += tc.name + ">\n";
                for (const auto & a : tc.arguments) out += "<parameter=" + a.first + ">\n" + a.second + "\n</parameter>\n";
                out += "</function>\n</tool_call>";
            }
            out += "<|im_end|>\n";
        } else if (m.role == "tool") {
            if (i > 0 && messages[i - 1].role != "tool") out += "<|im_start|>user";
            out += "\n<tool_response>\n" + content + "\n</tool_response>";
            if (i + 1 == messages.size() || messages[i + 1].role != "tool") out += "<|im_end|>\n";
        } else {
            throw std::runtime_error("Unexpected message role.");
        }
    }
    if (o.add_generation_prompt) out += o.enable_thinking == 0 ? "<|im_start|>assistant\n<think>\n\n</think>\n\n" : "<|im_start|>assistant\n<think>\n";
    return out;
}

} // namespace housho::native
