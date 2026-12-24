// Chat formats (housho/chat_format.h).
//
// ChatMl: the strings and the parsing of the agent runtime as they were in src/agent/agent.cpp before this layer
// (moved, not rewritten: tests/agent_prompt_golden.cpp compares what the runtime builds with a record made before).
//
// Muse: Muse Glimmer 1.5's template, text-only subset. Source of every string: the model's own template
// (GGUF `tokenizer.chat_template`, the same text as muse-inference/tokenizers/glimmer_1_5/chat_template.jinja; line
// numbers below are that file's). Parsing follows the official server: tokenizer_config.json `response_template`
// and executorch examples/models/muse-glimmer/serving (stream_parser.py, framing.py, tool_parsers/atem.py,
// tool_parsers/schema.py `coerce`). Not implemented from the template: image and video parts, tool namespaces and
// deferred tools (`defer_loading`), message timestamps; render() throws for namespaces and deferred tools.
#include "housho/chat_format.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstring>
#include <ctime>
#include <stdexcept>

namespace housho {

using ojson = nlohmann::ordered_json;

namespace {

// ---------------------------------------------------------------------------------------------------------------
// small helpers
// ---------------------------------------------------------------------------------------------------------------

std::string trim(const std::string & s) {
    size_t a = 0, b = s.size();
    while (a < b && isspace((unsigned char) s[a])) a++;
    while (b > a && isspace((unsigned char) s[b - 1])) b--;
    return s.substr(a, b - a);
}

std::string replace_all(std::string s, const std::string & a, const std::string & b) {
    for (size_t p = s.find(a); p != std::string::npos; p = s.find(a, p + b.size())) s.replace(p, a.size(), b);
    return s;
}

bool starts_with(const std::string & s, size_t pos, const char * t) { return s.compare(pos, strlen(t), t) == 0; }

// Bytes at the end of `s` that are the beginning of an unfinished UTF-8 character.
size_t utf8_tail(const std::string & s) {
    const size_t n = s.size();
    for (size_t back = 1; back <= 3 && back <= n; ++back) {
        const unsigned char c = (unsigned char) s[n - back];
        if ((c & 0xC0) == 0x80) continue;                        // continuation byte: look further back
        const size_t need = (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 1;
        return need > back ? back : 0;
    }
    return 0;
}

// json.dumps(x, ensure_ascii=False): ", " and ": " separators, key order kept, text not escaped beyond JSON's rules.
std::string py_dumps(const ojson & j) {
    if (j.is_object()) {
        std::string s = "{";
        bool first = true;
        for (auto it = j.begin(); it != j.end(); ++it) {
            s += (first ? "" : ", ") + ojson(it.key()).dump(-1, ' ', false, ojson::error_handler_t::replace) + ": " + py_dumps(it.value());
            first = false;
        }
        return s + "}";
    }
    if (j.is_array()) {
        std::string s = "[";
        for (size_t i = 0; i < j.size(); ++i) s += (i ? ", " : "") + py_dumps(j[i]);
        return s + "]";
    }
    return j.dump(-1, ' ', false, ojson::error_handler_t::replace);
}

ojson schema_of(const ChatTool & t) {
    if (!t.parameters_json.empty()) {
        ojson p = ojson::parse(t.parameters_json, nullptr, false);
        if (p.is_discarded()) throw std::runtime_error("chat format: the parameters of tool " + t.name + " are not JSON");
        return p;
    }
    ojson props = ojson::object(), req = ojson::array();
    for (const ChatToolParam & p : t.params) {
        props[p.name] = ojson{{"type", p.type}, {"description", p.description}};
        if (p.required) req.push_back(p.name);
    }
    return ojson{{"type", "object"}, {"properties", props}, {"required", req}};
}

// ---------------------------------------------------------------------------------------------------------------
// ChatML (the old model). Strings and logic moved from src/agent/agent.cpp.
// ---------------------------------------------------------------------------------------------------------------

std::string json_escape(const std::string & s) {
    std::string o;
    for (unsigned char c : s) {
        switch (c) {
            case '"':  o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\t': o += "\\t"; break;
            case '\r': o += "\\r"; break;
            default:
                if (c < 0x20) { char b[8]; snprintf(b, sizeof(b), "\\u%04x", c); o += b; }
                else o += (char) c;
        }
    }
    return o;
}

// <tool_call>\n<function=name>\n<parameter=p>\nvalue\n</parameter>\n</function>\n</tool_call>
// A call whose closing tag is missing was cut off by the token limit: it is not returned (running half a
// write_file would leave a truncated file) and *truncated is set.
std::vector<ChatCall> chatml_calls(const std::string & text, bool * truncated) {
    std::vector<ChatCall> out;
    *truncated = false;
    size_t pos = 0;
    for (;;) {
        const size_t f = text.find("<function=", pos);
        if (f == std::string::npos) break;
        const size_t gt = text.find('>', f);
        if (gt == std::string::npos) break;
        const size_t end = text.find("</function>", gt);
        if (end == std::string::npos) {
            *truncated = true;
            break;
        }
        ChatCall c;
        c.name = trim(text.substr(f + 10, gt - f - 10));
        size_t p = gt;
        for (;;) {
            const size_t ps = text.find("<parameter=", p);
            if (ps == std::string::npos || ps >= end) break;
            const size_t pg = text.find('>', ps);
            if (pg == std::string::npos) break;
            size_t pe = text.find("</parameter>", pg);
            if (pe == std::string::npos || pe > end) pe = end;
            std::string v = text.substr(pg + 1, pe - pg - 1);
            if (!v.empty() && v.front() == '\n') v.erase(0, 1);
            if (!v.empty() && v.back() == '\n') v.pop_back();
            c.args.push_back({trim(text.substr(ps + 11, pg - ps - 11)), v});
            p = pe + 1;
        }
        out.push_back(std::move(c));
        pos = end + 1;
    }
    return out;
}

class ChatMl final : public ChatFormat {
public:
    explicit ChatMl(ChatVocab v) : v_(std::move(v)) { think_end_ = v_.id_of ? single("</think>") : -1; }
    const char * family() const override { return "chatml"; }

    std::string system_message(const ChatSystem & s) const override {
        std::string o = "<|im_start|>system\n";
        if (s.reasoning == "low") {
            o += "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.\n\n";
        } else if (s.reasoning == "xhigh") {
            o += "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.\n\n";
        }
        o += "# Tools\n\nYou have access to the following functions:\n\n<tools>";
        for (const ChatTool & t : s.tools) {
            std::string props, req;
            for (const ChatToolParam & p : t.params) {
                props += (props.empty() ? "" : ", ") + ("\"" + p.name + "\": {\"type\": \"" + p.type + "\", \"description\": \"" + json_escape(p.description) + "\"}");
                if (p.required) req += (req.empty() ? "" : ", ") + ("\"" + p.name + "\"");
            }
            const std::string schema = t.parameters_json.empty() ? "{\"type\": \"object\", \"properties\": {" + props + "}, \"required\": [" + req + "]}" : t.parameters_json;
            o += "\n{\"type\": \"function\", \"function\": {\"name\": \"" + t.name + "\", \"description\": \"" + json_escape(t.description) + "\", \"parameters\": " + schema + "}}";
        }
        o += "\n</tools>";
        o += "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n"
             "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\n"
             "that can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
             "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
             "- Required parameters MUST be specified\n"
             "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
             "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
             "</IMPORTANT>";
        o += "\n\n" + s.instructions;
        o += "<|im_end|>\n";
        return o;
    }
    std::string user_open() const override { return "<|im_start|>user\n"; }
    std::string user_text(const std::string & text) const override { return text; }
    std::string user_close() const override { return "<|im_end|>\n"; }
    std::string assistant_message(const std::string & content) const override { return "<|im_start|>assistant\n" + content + "<|im_end|>\n"; }
    bool is_assistant_message(const std::string & fragment) const override { return fragment.rfind("<|im_start|>assistant", 0) == 0; }
    std::string generation_prompt(const std::string & reasoning) const override {
        return reasoning == "off" ? "<|im_start|>assistant\n<think>\n\n</think>\n\n" : "<|im_start|>assistant\n<think>\n";
    }
    std::string generation_prompt_direct() const override { return "<|im_start|>assistant\n<think>\n\n</think>\n\n"; }
    std::string after_turn(bool model_ended) const override { return model_ended ? "\n" : "<|im_end|>\n"; }
    std::string tool_results(const std::vector<ToolResult> & results, const std::string & more_text) const override {
        std::string responses;
        for (const ToolResult & r : results) responses += "\n<tool_response>\n" + r.output + "\n</tool_response>";
        if (!more_text.empty()) responses += (responses.empty() ? "\n" : "\n\n") + more_text;
        return "<|im_start|>user" + responses + "<|im_end|>\n";
    }
    std::string append_notice(const std::string & pending_in, const std::string & notice) const override {
        std::string pending = pending_in;
        const std::string tail = "<|im_end|>\n";
        if (pending.size() >= tail.size() && pending.compare(pending.size() - tail.size(), tail.size(), tail) == 0)
            pending.insert(pending.size() - tail.size(), "\n\n[Runtime notice] " + notice);
        return pending;
    }
    bool has_think_block() const override { return true; }
    std::string think_close() const override { return "</think>"; }

    ParsedTurn parse_turn(const std::vector<Token> & tokens, bool direct) const override {
        ParsedTurn t;
        std::string full;
        for (Token k : tokens) full += v_.piece(k, true);
        t.raw = full;
        const size_t th = full.find("</think>");
        t.reasoning_closed = th != std::string::npos;
        t.reasoning_chars = th == std::string::npos ? 0 : th;
        t.reasoning = th == std::string::npos ? std::string() : full.substr(0, th);
        t.content = trim(th == std::string::npos ? full : full.substr(th + 8));
        t.calls = chatml_calls(t.content, &t.truncated_call);
        const size_t tc = t.content.find("<tool_call>");
        t.visible = trim(tc == std::string::npos ? t.content : t.content.substr(0, tc));
        // tokens: the think block is open at the start unless the prompt closed it
        long n_think = 0;
        if (!direct && think_end_ >= 0) {
            const auto it = std::find(tokens.begin(), tokens.end(), think_end_);
            if (it != tokens.end()) n_think = (long) (it - tokens.begin()) + 1;
        }
        t.reasoning_tokens = n_think;
        // the rest by characters: prose before the first call is visible text, the calls are calls
        const long rest = (long) tokens.size() - n_think;
        const double share = t.content.empty() ? 1.0 : (double) t.visible.size() / (double) t.content.size();
        t.visible_tokens = (long) ((double) rest * share + 0.5);
        t.call_tokens = rest - t.visible_tokens;
        return t;
    }
    std::unique_ptr<ChatStreamParser> stream(bool direct) const override;
    std::vector<ChatCall> text_calls(const std::string & content, bool * truncated) const override { return chatml_calls(content, truncated); }
    size_t calls_begin(const std::string & content) const override { return content.find("<tool_call>"); }
    std::vector<std::string> stop_tokens() const override { return {"<|im_end|>", "<|endoftext|>"}; }

    std::string render(const std::vector<ChatMessage> & messages, const ChatSystem & sys_in, bool add_generation_prompt) const override {
        ChatSystem sys = sys_in;
        size_t i = 0;
        if (!messages.empty() && (messages[0].role == "system" || messages[0].role == "developer")) sys.instructions = messages[i++].content;
        std::string p = system_message(sys);
        std::vector<ToolResult> run;
        auto flush = [&] {
            if (!run.empty()) p += tool_results(run, "");
            run.clear();
        };
        for (; i < messages.size(); ++i) {
            const ChatMessage & m = messages[i];
            if (m.role == "tool") { run.push_back({m.name, m.content}); continue; }
            flush();
            if (m.role == "assistant") {
                std::string body = m.reasoning.empty() ? std::string() : "<think>\n" + m.reasoning + "\n</think>\n\n";
                body += m.content;
                for (const ChatCall & c : m.calls) {
                    body += std::string(body.empty() || body.back() == '\n' ? "" : "\n\n") + "<tool_call>\n<function=" + c.name + ">\n";
                    for (const auto & a : c.args) body += "<parameter=" + a.first + ">\n" + a.second + "\n</parameter>\n";
                    body += "</function>\n</tool_call>";
                }
                p += assistant_message(body);
            } else if (m.role == "user") {
                p += user_message(m.content);
            } else {
                p += "<|im_start|>system\n" + m.content + "<|im_end|>\n";
            }
        }
        flush();
        if (add_generation_prompt) p += generation_prompt(sys.reasoning);
        return p;
    }

private:
    Token single(const char * text) const {
        // the id of the closing tag when it is one token of this vocabulary
        return v_.id_of(text);
    }
    ChatVocab v_;
    Token think_end_ = -1;
    friend class ChatMlStream;
};

// Deltas for the old family: text of the think block, then prose up to the first call; calls when the turn ends.
class ChatMlStream final : public ChatStreamParser {
public:
    ChatMlStream(const ChatMl & f, bool direct) : f_(f), direct_(direct), in_think_(!direct) {}
    std::vector<Delta> feed(Token t) override {
        toks_.push_back(t);
        buf_ += f_.v_.piece(t, true);
        return drain(false);
    }
    std::vector<Delta> finish() override {
        std::vector<Delta> d = drain(true);
        turn_ = f_.parse_turn(toks_, direct_);
        for (const ChatCall & c : turn_.calls) d.push_back({Delta::Call, "", c});
        return d;
    }
    const ParsedTurn & turn() const override { return turn_; }

private:
    std::vector<Delta> drain(bool final) {
        std::vector<Delta> d;
        for (;;) {
            if (calls_) { buf_.clear(); break; }
            const char * tag = in_think_ ? "</think>" : "<tool_call>";
            const size_t at = buf_.find(tag);
            size_t n = at != std::string::npos ? at : buf_.size();
            if (at == std::string::npos && !final) {
                // keep what could be the beginning of the tag, and an unfinished character
                size_t hold = 0;
                for (size_t k = std::min(buf_.size(), strlen(tag) - 1); k > 0; --k)
                    if (buf_.compare(buf_.size() - k, k, tag, k) == 0) { hold = k; break; }
                n -= hold;
                if (hold == 0) n -= utf8_tail(buf_);
            }
            if (n > 0) d.push_back({in_think_ ? Delta::Reasoning : Delta::Visible, buf_.substr(0, n), {}});
            buf_.erase(0, n);
            if (at == std::string::npos) break;
            buf_.erase(0, strlen(tag));
            if (in_think_) in_think_ = false; else calls_ = true;
        }
        return d;
    }
    const ChatMl & f_;
    bool direct_, in_think_, calls_ = false;
    std::vector<Token> toks_;
    std::string buf_;
    ParsedTurn turn_;
};

std::unique_ptr<ChatStreamParser> ChatMl::stream(bool direct) const { return std::make_unique<ChatMlStream>(*this, direct); }

// ---------------------------------------------------------------------------------------------------------------
// Muse Glimmer 1.5
// ---------------------------------------------------------------------------------------------------------------

// Template lines 16-21: caller text can never produce a control token.
std::string esc(const std::string & s) { return replace_all(replace_all(replace_all(s, "<|", "< |"), "<image>", "< image>"), "<video>", "< video>"); }
// lines 23-25
std::string esc_header(const std::string & s) { return replace_all(replace_all(esc(s), "\r", " "), "\n", " "); }
// lines 27-34
std::string esc_attr(const std::string & s) {
    return replace_all(replace_all(replace_all(replace_all(replace_all(esc_header(s), "&", "&amp;"), "\"", "&quot;"), "'", "&#39;"), "<", "&lt;"), ">", "&gt;");
}

// lines 54-78; values are already text (see chat_call_from_json for typed values)
std::string render_atem(const ChatCall & c, bool escape) {
    std::string s = "<atem:function_calls>\n<atem:invoke name=\"" + (escape ? esc_attr(c.name) : c.name) + "\">\n";
    for (const auto & a : c.args) s += "<atem:parameter name=\"" + (escape ? esc_attr(a.first) : a.first) + "\">" + (escape ? esc(a.second) : a.second) + "</atem:parameter>\n";
    return s + "</atem:invoke>\n</atem:function_calls>";
}

// `<atem:TAG\s+name="([^"]*)"\s*>` at pos (atem.py _OPEN_RE). 1: matched, 0: something else, -1: the text ends inside it.
int match_open(const std::string & t, size_t pos, const char * tag, std::string * name, size_t * end) {
    const std::string head = std::string("<atem:") + tag;
    const size_t n = t.size();
    for (size_t i = 0; i < head.size(); ++i) {
        if (pos + i >= n) return -1;
        if (t[pos + i] != head[i]) return 0;
    }
    size_t p = pos + head.size();
    if (p >= n) return -1;
    if (!isspace((unsigned char) t[p])) return 0;
    while (p < n && isspace((unsigned char) t[p])) p++;
    const char * attr = "name=\"";
    for (size_t i = 0; i < 6; ++i) {
        if (p + i >= n) return -1;
        if (t[p + i] != attr[i]) return 0;
    }
    p += 6;
    const size_t q = t.find('"', p);
    if (q == std::string::npos) return -1;
    *name = t.substr(p, q - p);
    p = q + 1;
    while (p < n && isspace((unsigned char) t[p])) p++;
    if (p >= n) return -1;
    if (t[p] != '>') return 0;
    *end = p + 1;
    return 1;
}

// The text from pos is a proper beginning of `tag` and ends there.
bool partial_tag(const std::string & t, size_t pos, const char * tag) {
    const size_t left = t.size() - pos;
    return left > 0 && left < strlen(tag) && t.compare(pos, left, tag, left) == 0;
}

// Calls of an ATEM text. A parameter value ends at a closing tag that is followed (after white space) by the next
// parameter, by the end of the invocation or by the end of the text (atem.py _PARAMETER_END_RE), so values may
// contain markup, including closing tags of their own. Returns where the first block starts (npos: no block).
size_t parse_atem(const std::string & t, std::vector<ChatCall> * calls, bool * truncated, std::string * malformed) {
    *truncated = false;
    const size_t wrap = t.find("<atem:function_calls>"), inv = t.find("<atem:invoke");
    size_t first = std::min(wrap, inv);
    if (first == std::string::npos) {
        // nothing yet; a cut-off turn may end inside the opening tag
        for (size_t k = std::min<size_t>(t.size(), 20); k > 0; --k)
            if (partial_tag(t, t.size() - k, "<atem:function_calls>") || partial_tag(t, t.size() - k, "<atem:invoke")) { *truncated = true; return t.size() - k; }
        return std::string::npos;
    }
    size_t pos = first;
    for (;;) {
        const size_t at = t.find("<atem:invoke", pos);
        if (at == std::string::npos) {
            // after a wrapper was opened and no invocation followed
            const std::string rest = trim(replace_all(replace_all(t.substr(pos), "<atem:function_calls>", ""), "</atem:function_calls>", ""));
            if (calls->empty() && malformed->empty()) {
                if (rest.empty() || partial_tag(t, t.size() - rest.size(), "<atem:invoke") || t.find("</atem:function_calls>", pos) == std::string::npos) *truncated = true;
                else *malformed = "a call block without an invocation";
            }
            break;
        }
        ChatCall c;
        size_t cur = 0;
        const int m = match_open(t, at, "invoke", &c.name, &cur);
        if (m < 0) { *truncated = true; break; }
        if (m == 0) { *malformed = "an invocation without a name attribute"; break; }
        bool done = false, bad = false;
        for (;;) {
            while (cur < t.size() && isspace((unsigned char) t[cur])) cur++;
            if (cur >= t.size()) { *truncated = true; break; }
            if (starts_with(t, cur, "</atem:invoke>")) { cur += 14; done = true; break; }
            std::string key;
            size_t vs = 0;
            const int pm = match_open(t, cur, "parameter", &key, &vs);
            if (pm < 0 || partial_tag(t, cur, "</atem:invoke>")) { *truncated = true; break; }
            if (pm == 0) { *malformed = "text between the parameters of " + c.name; bad = true; break; }
            // the closing tag of this value
            size_t close = std::string::npos, after = 0;
            bool at_end = false;
            for (size_t s = vs;;) {
                const size_t e = t.find("</atem:parameter>", s);
                if (e == std::string::npos) break;
                size_t r = e + 17;
                while (r < t.size() && isspace((unsigned char) t[r])) r++;
                if (r >= t.size() || partial_tag(t, r, "<atem:parameter") || partial_tag(t, r, "</atem:invoke>")) { close = e; after = r; at_end = true; break; }
                if (starts_with(t, r, "<atem:parameter") || starts_with(t, r, "</atem:invoke>")) { close = e; after = r; break; }
                s = e + 1;
            }
            if (close == std::string::npos || at_end) { *truncated = true; break; }
            for (const auto & a : c.args)
                if (a.first == key) { *malformed = "parameter " + key + " of " + c.name + " is given twice"; bad = true; }
            if (bad) break;
            c.args.push_back({key, t.substr(vs, close - vs)});
            cur = after;
        }
        if (!done) break;
        calls->push_back(std::move(c));
        pos = cur;
    }
    return first;
}

constexpr const char * kMuseSystemLine = "You are an open source large language model trained by Meta Superintelligence Labs";
constexpr const char * kMuseCutoff = "2026-02-28";

class Muse final : public ChatFormat {
public:
    explicit Muse(ChatVocab v) : v_(std::move(v)) {
        start_ = v_.id_of("<|start|>");
        message_ = v_.id_of("<|message|>");
        eom_ = v_.id_of("<|eom|>");
        eot_ = v_.id_of("<|eot|>");
        eos_ = v_.id_of("<|end_of_text|>");
        if (start_ < 0 || message_ < 0 || eom_ < 0 || eot_ < 0) throw std::runtime_error("chat format muse: the vocabulary lacks <|start|>, <|message|>, <|eom|> or <|eot|>");
    }
    const char * family() const override { return "muse"; }

    static const char * strength(const std::string & reasoning) {
        // template line 6; default line 3
        if (reasoning == "low" || reasoning == "off") return "8";
        if (reasoning == "medium") return "32";
        if (reasoning == "high") return "256";
        if (reasoning == "xhigh" || reasoning.empty()) return "512";
        throw std::runtime_error("Unsupported reasoning_effort: " + reasoning + ". Expected one of: low, medium, high, xhigh.");
    }

    // lines 83-99, a function that is not deferred
    static std::string fn_line(const ChatTool & t) {
        const ojson p = schema_of(t);
        std::string ps;
        if (p.is_object() && p.empty()) ps = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
        else if (p.is_object() && !p.contains("additionalProperties")) { ps = py_dumps(p); ps.pop_back(); ps += ", \"additionalProperties\": false}"; }
        else ps = py_dumps(p);
        return "\n{\"name\": " + esc(py_dumps(ojson(t.name))) + ", \"description\": " + esc(py_dumps(ojson(t.description))) + ", \"parameters\": " + esc(ps) + "}";
    }
    // lines 104-151
    static std::string tool_defs(const std::vector<ChatTool> & tools) {
        std::string s = "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
                        "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
                        "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n"
                        "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. "
                        "The output is not expected to be valid XML and is parsed with regular expressions.\n"
                        "Here are the functions available in JSONSchema format:\n";
        std::string fns;
        for (const ChatTool & t : tools) fns += fn_line(t);
        s += "// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas" + fns;
        s += "\n\n"
             "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n"
             "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n"
             "to=example_tool_name_1.example_function_name_1\n\n"
             "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
             "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
             "</atem:invoke>\n</atem:function_calls>\n\n"
             "to=example_tool_name_2.example_function_name_2\n\n"
             "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
             "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n"
             "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
             "</atem:invoke>\n</atem:function_calls>\n\n"
             "Tool Use Constraints:\n"
             "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.";
        return s;
    }
    // lines 153-180
    static std::string recipients(const std::vector<ChatTool> & tools) {
        std::string s = "Use the appropriate recipient for each message:\n\n"
                        "- \"self\": private reasoning and tool planning.\n"
                        "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n";
        std::string list = "\"self\", \"commentary\"";
        if (!tools.empty()) {
            list += ", \"" + esc_header("[func_name] (e.g., " + tools[0].name + ")") + "\"";
            s += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
        }
        list += ", \"user\"";
        s += "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n";
        s += "\n# Valid recipients: " + list + ".";
        return s;
    }

    // lines 182-213
    std::string system_message(const ChatSystem & s) const override {
        std::string instructions = esc(s.instructions);
        instructions = replace_all(instructions, "Reasoning effort", "Reasoning strength");
        instructions = replace_all(instructions, "Reasoning Effort", "Reasoning Strength");
        instructions = replace_all(instructions, "reasoning effort", "reasoning strength");
        instructions = replace_all(instructions, "REASONING EFFORT", "REASONING STRENGTH");
        const char * n = strength(s.reasoning);                  // raises for an unknown value whether or not the line is printed, as the template does
        std::vector<std::string> parts{kMuseSystemLine, std::string("Knowledge cutoff: ") + kMuseCutoff + "."};
        if (!s.current_date.empty()) parts.push_back("Current date: " + s.current_date + ".");
        if (!instructions.empty()) parts.push_back(instructions);
        if (!s.tools.empty()) parts.push_back(trim(tool_defs(s.tools)));
        if (!s.response_schema_json.empty()) {
            const ojson schema = ojson::parse(s.response_schema_json, nullptr, false);
            if (schema.is_object())
                parts.push_back("In your final response to the user's latest message the output must adhere to the following json schema: " + esc(py_dumps(schema)));
        }
        std::string lower = instructions;
        for (char & c : lower) c = (char) tolower((unsigned char) c);
        if (lower.find("reasoning strength:") == std::string::npos) parts.push_back(std::string("Reasoning strength: ") + n + ".");
        parts.push_back(trim(recipients(s.tools)));
        std::string o = "<|begin_of_text|><|start|>system<|message|>";
        for (size_t i = 0; i < parts.size(); ++i) o += (i ? "\n\n" : "") + parts[i];
        return o + "<|eot|>";
    }
    std::string user_open() const override { return "<|start|>user<|message|>"; }
    std::string user_text(const std::string & text) const override { return esc(text); }
    std::string user_close() const override { return "<|eot|>"; }
    std::string assistant_message(const std::string & content) const override { return "<|start|>assistant to=user<|message|>" + esc(content) + "<|eot|>"; }
    bool is_assistant_message(const std::string & fragment) const override { return fragment.rfind("<|start|>assistant", 0) == 0; }
    std::string generation_prompt(const std::string &) const override { return "<|start|>assistant"; }      // lines 286-288
    std::string generation_prompt_direct() const override { return "<|start|>assistant to=user<|message|>"; }   // the header of lines 280-281
    std::string after_turn(bool model_ended) const override { return model_ended ? "" : "<|eot|>"; }
    // lines 229-249: one tool turn per result
    static std::string tool_message(const std::string & name, const std::string & output) {
        return "<|start|>tool " + esc_header(name) + "<|message|><tool_output name=\"" + esc_attr(name) + "\">\n" + esc(output) + "\n</tool_output><|eot|>";
    }
    std::string tool_results(const std::vector<ToolResult> & results, const std::string & more_text) const override {
        std::string o, more;
        for (const ToolResult & r : results) {
            if (!r.name.empty()) o += tool_message(r.name, r.output);
            else more += (more.empty() ? "" : "\n\n") + r.output;
        }
        if (!more_text.empty()) more += (more.empty() ? "" : "\n\n") + more_text;
        if (!more.empty()) o += user_message(more);
        return o;
    }
    std::string append_notice(const std::string & pending, const std::string & notice) const override { return pending + user_message("[Runtime notice] " + notice); }
    bool has_think_block() const override { return false; }
    std::string think_close() const override { return ""; }

    ParsedTurn parse_turn(const std::vector<Token> & tokens, bool direct) const override {
        std::unique_ptr<ChatStreamParser> p = stream(direct);
        for (Token t : tokens) p->feed(t);
        p->finish();
        return p->turn();
    }
    std::unique_ptr<ChatStreamParser> stream(bool direct) const override;
    std::vector<ChatCall> text_calls(const std::string & content, bool * truncated) const override {
        std::vector<ChatCall> calls;
        std::string bad;
        parse_atem(content, &calls, truncated, &bad);
        return calls;
    }
    size_t calls_begin(const std::string & content) const override { return std::min(content.find("<atem:function_calls>"), content.find("<atem:invoke")); }
    std::vector<std::string> stop_tokens() const override { return {"<|eot|>", "<|end_of_text|>"}; }

    // lines 182-289
    std::string render(const std::vector<ChatMessage> & messages, const ChatSystem & sys_in, bool add_generation_prompt) const override {
        ChatSystem sys = sys_in;
        size_t i = 0;
        if (!messages.empty() && (messages[0].role == "system" || messages[0].role == "developer")) sys.instructions = messages[i++].content;
        std::string p = system_message(sys);
        for (; i < messages.size(); ++i) {
            const ChatMessage & m = messages[i];
            if (m.role == "system" || m.role == "developer") {
                p += "<|start|>" + m.role + "<|message|>" + esc(m.content) + "<|eot|>";
            } else if (m.role == "user") {
                p += user_message(m.content);
            } else if (m.role == "tool") {
                std::string name = m.name;
                if (name.empty()) {
                    name = m.tool_call_id;
                    if (!m.tool_call_id.empty())
                        for (const ChatMessage & o : messages)
                            for (const ChatCall & c : o.calls)
                                if (c.id == m.tool_call_id) name = c.name;
                }
                if (name.empty()) throw std::runtime_error("tool message has no name and no matching tool_call_id");
                p += tool_message(name, m.content);
            } else if (m.role == "assistant") {
                // the last call of a turn ends the turn unless the next message is the assistant's too (line 216)
                const bool more = i + 1 < messages.size() && messages[i + 1].role == "assistant";
                if (!m.reasoning.empty()) p += "<|start|>assistant to=self<|message|>" + esc(m.reasoning) + "<|eom|>";
                const std::string body = esc(m.content);
                if (!m.calls.empty()) {
                    if (!body.empty()) p += "<|start|>assistant to=commentary<|message|>" + body + "<|eom|>";
                    for (size_t k = 0; k < m.calls.size(); ++k)
                        p += "<|start|>assistant to=" + esc_header(m.calls[k].name) + "<|message|>" + render_atem(m.calls[k], true) + (k + 1 < m.calls.size() || more ? "<|eom|>" : "<|eot|>");
                } else if (!body.empty() || m.reasoning.empty()) {
                    p += "<|start|>assistant to=user<|message|>" + body + "<|eot|>";
                }
            }
        }
        if (add_generation_prompt) p += generation_prompt(sys.reasoning);
        return p;
    }

private:
    ChatVocab v_;
    Token start_ = -1, message_ = -1, eom_ = -1, eot_ = -1, eos_ = -1;
    friend class MuseStream;
};

// The generated tokens of one assistant turn. The control tokens are known by id, so the framing is exact:
//   [header text] <|message|> body ( <|eom|> <|start|> header <|message|> body )* ( <|eot|> | <|end_of_text|> )
// A header is `assistant to=RECIPIENT`; the first one continues the generation prompt `<|start|>assistant`.
// Recipient self: reasoning. user, commentary, or none: visible text. Anything else: a tool call message whose body
// is an ATEM block (parsed when the message ends; text before the block is visible text, as the official parser
// keeps it). Visible text is trimmed at both ends and separate messages are joined with a blank line; reasoning is
// kept as written and joined with a newline (stream_parser.py `_body`, `_close_block`).
class MuseStream final : public ChatStreamParser {
public:
    MuseStream(const Muse & f, bool direct) : f_(f) {
        if (direct) { st_ = Body; chan_ = Visible; open_message(); }
        else { st_ = Header; header_ = "assistant"; }
    }
    std::vector<Delta> feed(Token t) override {
        std::vector<Delta> d;
        if (ended_) { turn_.other_tokens++; turn_.raw += f_.v_.piece(t, true); return d; }
        turn_.raw += f_.v_.piece(t, true);
        if (t == f_.start_) {
            if (st_ == Body) close_message(d, false);
            st_ = Header;
            header_.clear();
            frame_ = 1;
        } else if (t == f_.message_) {
            if (st_ == Header) {
                chan_ = channel(header_);
                st_ = Body;
                open_message();
                count(frame_ + 1);
                frame_ = 0;
            } else {
                count(1);                                        // a stray control token in a body: dropped, as the official parser does
            }
        } else if (t == f_.eom_ || t == f_.eot_ || (f_.eos_ >= 0 && t == f_.eos_)) {
            if (st_ == Body) { count(1); close_message(d, false); }
            else turn_.other_tokens += frame_ + 1, frame_ = 0;
            st_ = Between;
            if (t != f_.eom_) {
                ended_ = true;
                turn_.end = t == f_.eot_ ? ParsedTurn::End::Turn : ParsedTurn::End::Text;
            }
        } else {
            const std::string piece = f_.v_.piece(t, true);
            if (st_ == Header) {
                header_ += piece;
                frame_++;
            } else {
                if (st_ == Between) {
                    // text after a message's end without a new header: it belongs to the visible text
                    if (trim(piece).empty()) { turn_.other_tokens++; return d; }
                    st_ = Body;
                    chan_ = Visible;
                    open_message();
                }
                count(1);
                body_ += piece;
                emit(d, false);
            }
        }
        return d;
    }
    std::vector<Delta> finish() override {
        std::vector<Delta> d;
        if (finished_) return d;
        finished_ = true;
        if (st_ == Body) close_message(d, true);
        else if (st_ == Header) turn_.other_tokens += frame_;
        // the archive text: what the user saw, then the calls in the model's own syntax
        turn_.content = turn_.visible;
        for (const ChatCall & c : turn_.calls) turn_.content += (turn_.content.empty() ? "" : "\n\n") + render_atem(c, false);
        return d;
    }
    const ParsedTurn & turn() const override { return turn_; }

private:
    enum State { Header, Body, Between };
    enum Chan { Reasoning, Visible, Tool };
    static Chan channel(const std::string & header) {
        // framing.py HEADER_RE: `to=` RECIPIENT, RECIPIENT = IDENT(.IDENT)*, IDENT = [a-zA-Z0-9_-]+
        const size_t at = header.find("to=");
        if (at == std::string::npos) return Visible;
        size_t e = at + 3;
        while (e < header.size() && (isalnum((unsigned char) header[e]) || header[e] == '_' || header[e] == '-' || header[e] == '.')) e++;
        const std::string r = header.substr(at + 3, e - at - 3);
        return r == "self" ? Reasoning : (r == "user" || r == "commentary" || r.empty()) ? Visible : Tool;
    }
    void count(long n) { (chan_ == Reasoning ? turn_.reasoning_tokens : chan_ == Visible ? turn_.visible_tokens : turn_.call_tokens) += n; }
    void open_message() {
        body_.clear();
        sent_ = 0;
        started_ = false;
    }
    // Text of the open message that can be given out now.
    void emit(std::vector<Delta> & d, bool final) {
        if (chan_ == Tool) return;
        size_t end = body_.size();
        if (!final) end -= utf8_tail(body_);
        if (chan_ == Visible) {
            if (!started_) {
                while (sent_ < end && isspace((unsigned char) body_[sent_])) sent_++;      // leading white space of a message is framing
            }
            while (end > sent_ && isspace((unsigned char) body_[end - 1])) end--;          // trailing white space waits for what follows
        }
        if (end <= sent_) return;
        std::string text = body_.substr(sent_, end - sent_);
        sent_ = end;
        std::string & all = chan_ == Reasoning ? turn_.reasoning : turn_.visible;
        if (!started_ && !all.empty()) text = (chan_ == Reasoning ? "\n" : "\n\n") + text;
        started_ = true;
        all += text;
        d.push_back({chan_ == Reasoning ? Delta::Reasoning : Delta::Visible, text, {}});
    }
    void close_message(std::vector<Delta> & d, bool cut) {
        if (chan_ != Tool) {
            emit(d, true);
        } else {
            std::vector<ChatCall> calls;
            bool truncated = false;
            std::string bad;
            const size_t at = parse_atem(body_, &calls, &truncated, &bad);
            const std::string before = trim(at == std::string::npos ? body_ : body_.substr(0, at));
            if (!before.empty()) {
                const std::string text = (turn_.visible.empty() ? "" : "\n\n") + before;
                turn_.visible += text;
                d.push_back({Delta::Visible, text, {}});
            }
            if (at == std::string::npos && !cut && before.empty()) bad = "a message to a tool without a call block";
            // a block that stops short of its end is a cut-off call when the generation stopped there, a malformed one otherwise
            if (truncated && !cut) bad = bad.empty() ? "a call block that is not closed" : bad;
            if (truncated && cut) turn_.truncated_call = true;
            if (!bad.empty() && turn_.malformed.empty()) turn_.malformed = bad;
            for (ChatCall & c : calls) {
                d.push_back({Delta::Call, "", c});
                turn_.calls.push_back(std::move(c));
            }
        }
        body_.clear();
        sent_ = 0;
    }

    const Muse & f_;
    State st_ = Header;
    Chan chan_ = Visible;
    std::string header_, body_;
    size_t sent_ = 0;
    bool started_ = false, ended_ = false, finished_ = false;
    long frame_ = 0;                     // framing tokens seen since the last message ended
    ParsedTurn turn_;
};

std::unique_ptr<ChatStreamParser> Muse::stream(bool direct) const { return std::make_unique<MuseStream>(*this, direct); }

}  // namespace

std::unique_ptr<ChatFormat> make_chat_format(const std::string & architecture, ChatVocab vocab) {
    if (architecture == "muse-glimmer") return std::make_unique<Muse>(std::move(vocab));
    return std::make_unique<ChatMl>(std::move(vocab));
}

std::string chat_json_dumps(const std::string & json_text) {
    const ojson j = ojson::parse(json_text, nullptr, false);
    if (j.is_discarded()) throw std::runtime_error("chat_json_dumps: not JSON");
    return py_dumps(j);
}

std::string chat_tool_schema(const ChatTool & t) { return py_dumps(schema_of(t)); }

std::string chat_today() {
    if (const char * e = getenv("HOUSHO_CHAT_DATE")) return strcmp(e, "none") == 0 ? std::string() : std::string(e);
    const time_t now = time(nullptr);
    struct tm tmv;
    localtime_r(&now, &tmv);
    char b[16];
    strftime(b, sizeof b, "%Y-%m-%d", &tmv);
    return b;
}

// schema.py `coerce`, without full JSON-schema validation: the declared types decide.
std::string chat_arguments_json(const ChatCall & call, const std::string & parameters_json) {
    ojson props = ojson::object();
    if (!parameters_json.empty()) {
        const ojson s = ojson::parse(parameters_json, nullptr, false);
        if (s.is_object() && s.contains("properties") && s["properties"].is_object()) props = s["properties"];
    }
    auto declared = [](const ojson & p, std::vector<std::string> & out) {
        auto take = [&](const ojson & q) {
            if (!q.is_object() || !q.contains("type")) return;
            if (q["type"].is_string()) out.push_back(q["type"].get<std::string>());
            else if (q["type"].is_array())
                for (const auto & x : q["type"]) if (x.is_string()) out.push_back(x.get<std::string>());
        };
        take(p);
        for (const char * k : {"anyOf", "oneOf"})
            if (p.is_object() && p.contains(k) && p[k].is_array())
                for (const auto & q : p[k]) take(q);
    };
    ojson out = ojson::object();
    for (const auto & a : call.args) {
        const std::string & value = a.second;
        std::vector<std::string> types;
        if (props.contains(a.first)) declared(props[a.first], types);
        auto has = [&](const char * t) { return std::find(types.begin(), types.end(), t) != types.end(); };
        const std::string s = trim(value);
        std::string lower = s;
        for (char & c : lower) c = (char) tolower((unsigned char) c);
        if (types.empty() || has("string")) {
            if (s == "null" && has("null")) out[a.first] = nullptr; else out[a.first] = value;
        } else if (s == "null" && has("null")) {
            out[a.first] = nullptr;
        } else if (has("boolean") && (lower == "true" || lower == "false")) {
            out[a.first] = lower == "true";
        } else {
            ojson parsed = ojson::parse(s, nullptr, false);
            if (parsed.is_discarded()) {
                // numbers JSON does not accept (+5, 5., .5) where a number is declared
                bool numeric = (has("integer") || has("number")) && !s.empty();
                size_t i = 0;
                if (numeric && (s[0] == '+' || s[0] == '-')) i++;
                size_t digits = 0;
                bool frac = false, expo = false;
                for (; numeric && i < s.size(); ++i) {
                    const char c = s[i];
                    if (isdigit((unsigned char) c)) digits++;
                    else if (c == '.' && !frac && !expo) frac = true;
                    else if ((c == 'e' || c == 'E') && !expo && digits > 0) { expo = true; if (i + 1 < s.size() && (s[i + 1] == '+' || s[i + 1] == '-')) i++; digits = 0; }
                    else numeric = false;
                }
                if (numeric && digits > 0) {
                    if (frac || expo) out[a.first] = strtod(s.c_str(), nullptr); else out[a.first] = strtoll(s.c_str(), nullptr, 10);
                } else {
                    out[a.first] = value;
                }
            } else if (parsed.is_string()) {
                out[a.first] = value;
            } else {
                out[a.first] = parsed;
            }
        }
    }
    return out.dump(-1, ' ', false, ojson::error_handler_t::replace);
}

// Template lines 61-75: the text a typed value is printed as.
ChatCall chat_call_from_json(const std::string & name, const std::string & arguments_json) {
    ChatCall c;
    c.name = name;
    const ojson a = ojson::parse(arguments_json.empty() ? "{}" : arguments_json, nullptr, false);
    if (!a.is_object()) throw std::runtime_error("This chat template requires tool_call.function.arguments to be a dict (mapping).");
    for (auto it = a.begin(); it != a.end(); ++it) {
        const ojson & v = it.value();
        std::string text;
        if (v.is_boolean()) text = v.get<bool>() ? "true" : "false";
        else if (v.is_null()) text = "null";
        else if (v.is_string()) text = v.get<std::string>();
        else text = py_dumps(v);                                 // numbers as written; arrays and objects as JSON
        c.args.push_back({it.key(), text});
    }
    return c;
}

}  // namespace housho
