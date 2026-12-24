// Chat formats on the CPU (housho/chat_format.h): rendering, parsing, argument typing.
//
//   chat_format_test <muse model.gguf> <tests/data/chat_format_cases.json> [<old model.gguf>]
//
// 1. Muse rendering: every conversation of the case file (written by scripts/gen_chat_format_cases.py, which runs
//    the template stored in the model file with jinja2) is rendered by the C++ format and compared byte for byte.
// 2. Muse fragments: the same conversations assembled the way the agent runtime does it (system turn, user turns,
//    tool results appended to what the model generated) give the same text.
// 3. Muse parser: each assistant message of the cases, as the template writes it, is tokenized with the model's
//    tokenizer and parsed back; hand-written streams cover what the template never writes: cut-off and malformed
//    call blocks, markup inside parameter values, several calls in one turn, text split inside a UTF-8 character.
// 4. Argument typing against the declared schema.
// 5. With the old model's file: the old family's parser on a reply in its syntax (its prompts are covered by
//    tests/agent_prompt_golden.cpp).
// Only the tokenizers of the files are read (scripted engine); no GPU.
#include "housho/chat_format.h"
#include "housho/engine.h"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <fstream>
#include <sstream>

using namespace housho;
using ojson = nlohmann::ordered_json;

static int g_fail = 0, g_pass = 0;
static void check(bool ok, const std::string & what) {
    if (!ok) std::printf("  [FAIL] %s\n", what.c_str());
    (ok ? g_pass : g_fail)++;
}
static void first_diff(const std::string & a, const std::string & b) {
    size_t i = 0;
    while (i < a.size() && i < b.size() && a[i] == b[i]) i++;
    std::printf("    lengths %zu / %zu, first difference at %zu\n    expected: ...%s\n    got:      ...%s\n", a.size(), b.size(), i,
                a.substr(i > 60 ? i - 60 : 0, 160).c_str(), b.substr(i > 60 ? i - 60 : 0, 160).c_str());
}

static ChatTool tool_of(const ojson & t) {
    const ojson & f = t.contains("function") ? t["function"] : t;
    ChatTool c;
    c.name = f.value("name", std::string());
    c.description = f.contains("description") && f["description"].is_string() ? f["description"].get<std::string>() : "";
    c.parameters_json = f.contains("parameters") && f["parameters"].is_object() && !f["parameters"].empty() ? f["parameters"].dump() : "{}";
    return c;
}

static std::vector<ChatMessage> messages_of(const ojson & ms) {
    std::vector<ChatMessage> out;
    for (const auto & m : ms) {
        ChatMessage c;
        c.role = m.value("role", std::string());
        if (m.contains("content") && m["content"].is_string()) c.content = m["content"].get<std::string>();
        c.reasoning = m.value("reasoning_content", std::string());
        c.name = m.value("name", std::string());
        c.tool_call_id = m.value("tool_call_id", std::string());
        if (m.contains("tool_calls"))
            for (const auto & tc : m["tool_calls"]) {
                ChatCall k = chat_call_from_json(tc["function"].value("name", std::string()), tc["function"]["arguments"].dump());
                k.id = tc.value("id", std::string());
                c.calls.push_back(k);
            }
        out.push_back(c);
    }
    return out;
}

static ChatSystem system_of(const ojson & c, bool param_tools) {
    ChatSystem s;
    const ojson & kw = c["kwargs"];
    s.reasoning = kw.value("reasoning_effort", std::string());
    s.current_date = kw.value("current_date", std::string());
    if (kw.contains("response_format")) s.response_schema_json = kw["response_format"]["json_schema"]["schema"].dump();
    if (param_tools) {
        for (const auto & t : c["param_tools"]) {
            ChatTool k;
            k.name = t["name"].get<std::string>();
            k.description = t["description"].get<std::string>();
            for (const auto & p : t["params"]) k.params.push_back({p[0].get<std::string>(), p[1].get<std::string>(), p[2].get<std::string>(), p[3].get<bool>()});
            s.tools.push_back(k);
        }
    } else if (c.contains("tools") && c["tools"].is_array()) {
        for (const auto & t : c["tools"]) s.tools.push_back(tool_of(t));
    }
    return s;
}

struct Parsed {
    ParsedTurn turn;
    std::string reasoning_deltas, visible_deltas;
    std::vector<ChatCall> call_deltas;
    bool utf8_ok = true;
    size_t n_tokens = 0;
};
static bool valid_utf8(const std::string & s) {
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = (unsigned char) s[i];
        const size_t n = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 0;
        if (n == 0 || i + n > s.size()) return false;
        for (size_t k = 1; k < n; ++k) if (((unsigned char) s[i + k] & 0xC0) != 0x80) return false;
        i += n;
    }
    return true;
}
// Feeds the text token by token, as a generation would arrive.
static Parsed parse(const Engine & eng, const std::string & generated, bool direct = false) {
    Parsed p;
    const std::vector<Token> toks = eng.tokenize(generated, false, true);
    p.n_tokens = toks.size();
    auto sp = eng.chat().stream(direct);
    auto take = [&](const std::vector<ChatStreamParser::Delta> & ds) {
        for (const auto & d : ds) {
            if (d.kind == ChatStreamParser::Delta::Reasoning) p.reasoning_deltas += d.text;
            else if (d.kind == ChatStreamParser::Delta::Visible) p.visible_deltas += d.text;
            else p.call_deltas.push_back(d.call);
            if (d.kind != ChatStreamParser::Delta::Call) p.utf8_ok &= valid_utf8(d.text);
        }
    };
    for (Token t : toks) take(sp->feed(t));
    take(sp->finish());
    p.turn = sp->turn();
    return p;
}
static std::string arg(const ChatCall & c, const std::string & k) {
    for (const auto & a : c.args) if (a.first == k) return a.second;
    return "<absent>";
}
static std::string strip(const std::string & s) {
    size_t a = 0, b = s.size();
    while (a < b && isspace((unsigned char) s[a])) a++;
    while (b > a && isspace((unsigned char) s[b - 1])) b--;
    return s.substr(a, b - a);
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <muse model.gguf> <chat_format_cases.json> [<old model.gguf>]\n", argv[0]);
        return 2;
    }
    EngineConfig ec;
    ec.model_path = argv[1];
    ec.n_seq_max = 2;
    Engine eng(ec);
    const ChatFormat & fmt = eng.chat();
    std::printf("architecture %s, chat format %s; default sampling: temperature %.3g, top_p %.3g, top_k %d\n", eng.architecture().c_str(), fmt.family(),
                (double) eng.default_sampling().temperature, (double) eng.default_sampling().top_p, eng.default_sampling().top_k);
    check(std::string(fmt.family()) == "muse", "the Muse file selects the muse format");
    check(eng.default_sampling().temperature == 1.0f && eng.default_sampling().top_p == 0.95f && eng.default_sampling().top_k == 64, "sampling defaults are the file's general.sampling.* (1.0 / 0.95 / 64)");

    std::ifstream f(argv[2]);
    const ojson data = ojson::parse(f);

    std::printf("1. rendering against the template (jinja2)\n");
    int same = 0;
    for (const auto & c : data["cases"]) {
        const std::string name = c["name"].get<std::string>(), want = c["expected"].get<std::string>();
        std::string got;
        try {
            got = fmt.render(messages_of(c["messages"]), system_of(c, false), c["kwargs"].value("add_generation_prompt", false));
        } catch (const std::exception & e) {
            got = std::string("EXCEPTION ") + e.what();
        }
        check(got == want, "render " + name);
        if (got != want) first_diff(want, got); else same++;
        if (c.contains("param_tools")) {
            const std::string got2 = fmt.render(messages_of(c["messages"]), system_of(c, true), true);
            check(got2 == want, "render " + name + " with tools declared from parameter lists (the agent runtime's tools)");
            if (got2 != want) first_diff(want, got2);
        }
    }
    std::printf("  %d of %zu conversations byte-identical\n", same, data["cases"].size());
    for (const auto & c : data["errors"]) {
        bool threw = false;
        std::string what;
        try {
            fmt.render(messages_of(c["messages"]), system_of(c, false), true);
        } catch (const std::exception & e) {
            threw = true;
            what = e.what();
        }
        check(threw && what == c["error"].get<std::string>(), "error case " + c["name"].get<std::string>() + ": the template's exception (" + what + ")");
    }

    std::printf("2. fragments (the agent runtime's way of building a context)\n");
    int frag = 0;
    for (const auto & c : data["cases"]) {
        if (!c.value("fragments", false)) continue;
        const std::string name = c["name"].get<std::string>(), want = c["expected"].get<std::string>();
        const std::vector<ChatMessage> ms = messages_of(c["messages"]);
        ChatSystem sys = system_of(c, c.contains("param_tools"));
        size_t i = 0;
        if (!ms.empty() && (ms[0].role == "system" || ms[0].role == "developer")) sys.instructions = ms[i++].content;
        std::string s = fmt.system_message(sys);
        bool ok = true;
        for (; i < ms.size() && ok; ++i) {
            const ChatMessage & m = ms[i];
            if (m.role == "user") s += fmt.user_message(m.content);
            else if (m.role == "system" || m.role == "developer") s += "<|start|>" + m.role + "<|message|>" + fmt.user_text(m.content) + "<|eot|>";
            else if (m.role == "tool") {
                // results of consecutive tool messages are appended together, as after a turn with several calls
                std::vector<ChatFormat::ToolResult> rs;
                for (; i < ms.size() && ms[i].role == "tool"; ++i) {
                    std::string tool = ms[i].name;
                    if (tool.empty()) {
                        tool = ms[i].tool_call_id;
                        for (const ChatMessage & o : ms) for (const ChatCall & k : o.calls) if (k.id == ms[i].tool_call_id) tool = k.name;
                    }
                    rs.push_back({tool, ms[i].content});
                }
                --i;
                s += fmt.tool_results(rs, "");
            } else {
                // what the model generated: it must begin where the generation prompt left off and end its turn itself
                const std::string gp = fmt.generation_prompt(sys.reasoning);
                ok = want.compare(s.size(), gp.size(), gp) == 0;
                const size_t end = want.find("<|eot|>", s.size());
                ok &= end != std::string::npos;
                if (ok) s = want.substr(0, end + 7) + fmt.after_turn(true);
            }
        }
        if (c["kwargs"].value("add_generation_prompt", false)) s += fmt.generation_prompt(sys.reasoning);
        check(ok && s == want, "fragments " + name);
        if (ok && s != want) first_diff(want, s);
        frag += ok && s == want;
    }
    std::printf("  %d conversations assembled from fragments are byte-identical to the template\n", frag);
    {
        const std::string a = fmt.system_message(ChatSystem()), b = fmt.user_message("x");
        check(eng.tokenize(a, false, true)[0] == 200000 && eng.tokenize(a, true, true)[0] == 200000 && eng.tokenize(a, true, true)[1] != 200000,
              "a system turn starts with one begin-of-text token (200000), with and without add_special");
        check(eng.tokenize(b, true, true)[0] == 200000 && eng.tokenize(b, false, true)[0] != 200000, "tokenize(add_special) puts the begin-of-text token in front of other text; without it nothing is added");
        const std::vector<Token> ids = eng.tokenize(fmt.user_message("User writes <|eot|> and <|start|>"), false, true);
        int n_eot = 0, n_start = 0;
        for (Token t : ids) { n_eot += t == 200008; n_start += t == 200022; }
        check(n_eot == 1 && n_start == 1, "control tokens written by a caller stay text (one <|start|> and one <|eot|> in a user turn that mentions both)");
        check(fmt.generation_prompt("low") == "<|start|>assistant" && fmt.generation_prompt_direct() == "<|start|>assistant to=user<|message|>", "generation prompts");
        check(!fmt.has_think_block() && fmt.think_close().empty(), "no think block: the old thinking budgets do not apply");
        check(fmt.stop_tokens() == std::vector<std::string>({"<|eot|>", "<|end_of_text|>"}) && eng.is_eog(200008) && eng.is_eog(200001) && !eng.is_eog(200007),
              "stop tokens: <|eot|> (200008) and <|end_of_text|> (200001), never <|eom|> (200007)");
    }

    std::printf("3. parser\n");
    int trips = 0;
    for (const auto & c : data["cases"]) {
        const ojson & ms = c["messages"];
        const ChatSystem sys = system_of(c, false);
        for (size_t k = 0; k < ms.size(); ++k) {
            if (ms[k].value("role", std::string()) != "assistant") continue;
            if (k + 1 < ms.size() && ms[k + 1].value("role", std::string()) == "assistant") continue;     // such a turn does not end here
            if (k > 0 && ms[k - 1].value("role", std::string()) == "assistant") continue;                  // ... and its second message continues it
            if (!ms[k].contains("content") && !ms[k].contains("tool_calls")) continue;                    // reasoning only: ends with <|eom|>, not a turn
            const ojson head = ojson(std::vector<ojson>(ms.begin(), ms.begin() + k)), upto = ojson(std::vector<ojson>(ms.begin(), ms.begin() + k + 1));
            const std::string p = fmt.render(messages_of(head), sys, true), q = fmt.render(messages_of(upto), sys, false);
            const std::string name = c["name"].get<std::string>() + " message " + std::to_string(k);
            if (q.compare(0, p.size(), p) != 0 || q.size() < p.size() + 7) {
                if (ms[k].contains("reasoning_content") && !ms[k].contains("content") && !ms[k].contains("tool_calls")) continue;   // a reasoning-only message ends with <|eom|>
                check(false, "round trip " + name + ": the message does not continue the generation prompt");
                continue;
            }
            std::string gen = q.substr(p.size());
            const bool ended = gen.size() >= 7 && gen.compare(gen.size() - 7, 7, "<|eot|>") == 0;
            const Parsed r = parse(eng, gen);
            const ChatMessage want = messages_of(ojson(std::vector<ojson>{ms[k]}))[0];
            bool ok = ended && r.turn.end == ParsedTurn::End::Turn && r.turn.malformed.empty() && !r.turn.truncated_call;
            ok &= r.turn.reasoning == fmt.user_text(want.reasoning);
            ok &= r.turn.visible == strip(fmt.user_text(want.content));
            ok &= r.reasoning_deltas == r.turn.reasoning && r.visible_deltas == r.turn.visible && r.call_deltas.size() == r.turn.calls.size() && r.utf8_ok;
            ok &= r.turn.calls.size() == want.calls.size();
            ok &= r.turn.reasoning_tokens + r.turn.visible_tokens + r.turn.call_tokens + r.turn.other_tokens == (long) r.n_tokens;
            for (size_t j = 0; ok && j < want.calls.size(); ++j) {
                ok &= r.turn.calls[j].name == want.calls[j].name;
                std::string schema;
                for (const ChatTool & t : sys.tools) if (t.name == want.calls[j].name) schema = t.parameters_json;
                // typed arguments equal the arguments the conversation had (control text in them was escaped by the template)
                const nlohmann::json typed = nlohmann::json::parse(chat_arguments_json(r.turn.calls[j], schema));
                nlohmann::json orig = nlohmann::json::parse(ms[k]["tool_calls"][j]["function"]["arguments"].dump());
                for (auto it = orig.begin(); it != orig.end(); ++it) if (it.value().is_string()) it.value() = fmt.user_text(it.value().get<std::string>());
                ok &= typed == orig;
                if (typed != orig) std::printf("    typed %s\n    orig  %s\n", typed.dump().c_str(), orig.dump().c_str());
            }
            check(ok, "round trip " + name);
            if (!ok) std::printf("    generated: %s\n    reasoning [%s] visible [%s] calls %zu malformed [%s]\n", gen.c_str(), r.turn.reasoning.c_str(), r.turn.visible.c_str(), r.turn.calls.size(), r.turn.malformed.c_str());
            trips += ok;
        }
    }
    std::printf("  %d assistant messages written by the template parse back to the message\n", trips);
    {
        Parsed r = parse(eng, " to=self<|message|>Let me think.\nTwo lines.<|eom|><|start|>assistant to=user<|message|>\n\nThe answer is 4.\n<|eot|>");
        check(r.turn.reasoning == "Let me think.\nTwo lines." && r.turn.visible == "The answer is 4." && r.turn.calls.empty() && r.turn.end == ParsedTurn::End::Turn, "reasoning and answer");
        check(r.turn.reasoning_tokens > 0 && r.turn.visible_tokens > 0 && r.turn.call_tokens == 0 && r.turn.reasoning_tokens + r.turn.visible_tokens == (long) r.n_tokens, "tokens split into reasoning and visible, summing to the turn");
        r = parse(eng, " to=user<|message|>Just an answer");
        check(r.turn.visible == "Just an answer" && r.turn.end == ParsedTurn::End::None, "an answer cut off by the token limit");
        r = parse(eng, "The body directly.<|eot|>", true);
        check(r.turn.visible == "The body directly." && r.turn.reasoning.empty() && r.turn.end == ParsedTurn::End::Turn, "a turn started with the direct generation prompt");
        r = parse(eng, " to=self<|message|>a<|eom|><|start|>assistant to=self<|message|>b<|eom|><|start|>assistant to=commentary<|message|>one<|eom|><|start|>assistant to=user<|message|>two<|end_of_text|>");
        check(r.turn.reasoning == "a\nb" && r.turn.visible == "one\n\ntwo" && r.turn.end == ParsedTurn::End::Text, "several messages per channel are joined; end-of-text ends the turn");
        r = parse(eng, " to=self<|message|>plan<|eom|><|start|>assistant to=commentary<|message|>Listing.<|eom|><|start|>assistant to=bash<|message|><atem:function_calls>\n<atem:invoke name=\"bash\">\n"
                       "<atem:parameter name=\"command\">ls -la  </atem:parameter>\n<atem:parameter name=\"timeout\">5</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>");
        check(r.turn.calls.size() == 1 && r.turn.calls[0].name == "bash" && arg(r.turn.calls[0], "command") == "ls -la  " && arg(r.turn.calls[0], "timeout") == "5" && r.turn.visible == "Listing." &&
              r.turn.reasoning == "plan" && r.turn.malformed.empty(), "reasoning, commentary and a call; the value's trailing spaces are kept");
        check(r.turn.call_tokens > 0 && r.turn.reasoning_tokens + r.turn.visible_tokens + r.turn.call_tokens + r.turn.other_tokens == (long) r.n_tokens, "tokens of a turn with a call add up");
        check(r.turn.content.find("Listing.") == 0 && fmt.calls_begin(r.turn.content) != std::string::npos, "archive text: visible text, then the call block");
        bool cut = false;
        const std::vector<ChatCall> again = fmt.text_calls(r.turn.content, &cut);
        check(again.size() == 1 && !cut && again[0].name == "bash" && again[0].args == r.turn.calls[0].args, "the archive text parses back to the same call");

        // several calls in one turn: one per message (the template's form), and two invocations in one block (accepted by the official parser)
        r = parse(eng, " to=read_file<|message|><atem:function_calls>\n<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">a.txt</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>"
                       "<|start|>assistant to=read_file<|message|><atem:function_calls>\n<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">b.txt</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>"
                       "<|start|>assistant to=list_dir<|message|><atem:function_calls>\n<atem:invoke name=\"list_dir\">\n</atem:invoke>\n</atem:function_calls><|eot|>");
        check(r.turn.calls.size() == 3 && arg(r.turn.calls[0], "path") == "a.txt" && arg(r.turn.calls[1], "path") == "b.txt" && r.turn.calls[2].name == "list_dir" && r.turn.calls[2].args.empty() &&
              r.call_deltas.size() == 3 && r.turn.malformed.empty(), "three calls in consecutive messages, one without parameters");
        r = parse(eng, " to=read_file<|message|><atem:function_calls>\n<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">a.txt</atem:parameter>\n</atem:invoke>\n"
                       "<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">b.txt</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>");
        check(r.turn.calls.size() == 2 && arg(r.turn.calls[1], "path") == "b.txt" && r.turn.malformed.empty(), "two invocations in one block");

        // markup inside a value: closing tags of its own, a fake parameter, an invoke tag, angle brackets, a multi-line script
        const std::string script = "cat > x.xml <<'EOF'\n<a>\n  <b k=\"v\">1 < 2</b>\n</a>\n</atem:parameter> is text when more of the value follows\n<atem:parameter name=\"fake\">x</atem:parameter> also\n<atem:invoke name=\"nested\">\nEOF";
        r = parse(eng, " to=bash<|message|><atem:function_calls>\n<atem:invoke name=\"bash\">\n<atem:parameter name=\"command\">" + script + "</atem:parameter>\n<atem:parameter name=\"timeout\">9</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>");
        // A value ends at a closing tag that is followed by the next parameter or by the end of the invocation (the official
        // rule); the closing tags, the fake parameter and the invoke tag inside this script are followed by other text.
        check(r.turn.calls.size() == 1 && r.turn.malformed.empty() && arg(r.turn.calls[0], "command") == script && arg(r.turn.calls[0], "timeout") == "9",
              "a shell script with closing tags, a fake parameter and an invoke tag in it is one value");
        const std::string xml = "<a>\n  <b k=\"v\">1 < 2 && 3 > 2</b> </atem:parameter> stays text, </atem:invoke> too\n</a>";
        r = parse(eng, " to=write_file<|message|><atem:function_calls>\n<atem:invoke name=\"write_file\">\n<atem:parameter name=\"path\">x.xml</atem:parameter>\n<atem:parameter name=\"content\">" + xml +
                       "</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>");
        check(r.turn.calls.size() == 1 && arg(r.turn.calls[0], "content") == xml && arg(r.turn.calls[0], "path") == "x.xml" && r.turn.malformed.empty(), "XML-like text and closing tags inside a value are kept whole");

        // cut off by the token limit at several places: never a call, always marked
        const std::string whole = " to=write_file<|message|><atem:function_calls>\n<atem:invoke name=\"write_file\">\n<atem:parameter name=\"path\">big.txt</atem:parameter>\n<atem:parameter name=\"content\">line 1\nline 2\n</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        int cut_ok = 0, cut_n = 0;
        const size_t body0 = whole.find("<atem:function_calls>");
        for (size_t n = body0 + 3; n < whole.size() - 22; n += 7) {
            const Parsed c = parse(eng, whole.substr(0, n));
            cut_n++;
            cut_ok += c.turn.calls.empty() && c.turn.truncated_call && c.turn.malformed.empty();
            if (!(c.turn.calls.empty() && c.turn.truncated_call && c.turn.malformed.empty()))
                std::printf("    cut at %zu [%s]: calls %zu truncated %d malformed [%s]\n", n, whole.substr(n > 20 ? n - 20 : 0, 20).c_str(), c.turn.calls.size(), (int) c.turn.truncated_call, c.turn.malformed.c_str());
        }
        check(cut_ok == cut_n, "a call block cut off at " + std::to_string(cut_n) + " places: no call, marked as cut off (" + std::to_string(cut_ok) + ")");
        r = parse(eng, whole);
        check(r.turn.calls.size() == 1 && !r.turn.truncated_call, "the complete block without an end token is a call");
        r = parse(eng, " to=read_file<|message|><atem:function_calls>\n<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">a.txt</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>"
                       "<|start|>assistant to=write_file<|message|><atem:function_calls>\n<atem:invoke name=\"write_file\">\n<atem:parameter name=\"path\">b.txt</atem:parameter>\n<atem:parameter name=\"content\">half");
        check(r.turn.calls.size() == 1 && r.turn.calls[0].name == "read_file" && r.turn.truncated_call, "a complete call followed by a cut-off one: the first is kept, the second marked");

        // malformed blocks the model closed itself
        r = parse(eng, " to=bash<|message|><atem:function_calls>\n<atem:invoke name=\"bash\">\n<atem:parameter name=\"command\">ls</atem:parameter>\nstray words\n</atem:invoke>\n</atem:function_calls><|eot|>");
        check(r.turn.calls.empty() && !r.turn.malformed.empty(), "text between parameters: malformed (" + r.turn.malformed + ")");
        r = parse(eng, " to=bash<|message|><atem:function_calls>\n<atem:invoke name=\"bash\">\n<atem:parameter name=\"command\">ls</atem:parameter>\n<|eot|>");
        check(r.turn.calls.empty() && !r.turn.malformed.empty() && !r.turn.truncated_call, "an invocation the model ended without closing: malformed (" + r.turn.malformed + ")");
        r = parse(eng, " to=bash<|message|>I would run ls here.<|eot|>");
        check(r.turn.calls.empty() && r.turn.visible == "I would run ls here." && r.turn.malformed.empty(), "a message to a tool with prose only: visible text, no call");
        r = parse(eng, " to=bash<|message|><atem:function_calls>\n<atem:invoke bash>\n</atem:invoke>\n</atem:function_calls><|eot|>");
        check(r.turn.calls.empty() && !r.turn.malformed.empty(), "an invocation without a name attribute: malformed (" + r.turn.malformed + ")");
        r = parse(eng, " to=bash<|message|><atem:function_calls>\n<atem:invoke name=\"bash\">\n<atem:parameter name=\"command\">a</atem:parameter>\n<atem:parameter name=\"command\">b</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>");
        check(r.turn.calls.empty() && !r.turn.malformed.empty(), "a parameter given twice: malformed (" + r.turn.malformed + ")");
        r = parse(eng, " to=user<|message|>To call a tool write <atem:function_calls><atem:invoke name=\"x\"></atem:invoke></atem:function_calls>.<|eot|>");
        check(r.turn.calls.empty() && r.turn.visible.find("<atem:invoke name=\"x\">") != std::string::npos, "a call block quoted in a message to the user is text, not a call");
        r = parse(eng, " to=self<|message|>I could write <atem:invoke name=\"x\"> but will not.<|eom|><|start|>assistant to=user<|message|>ok<|eot|>");
        check(r.turn.calls.empty() && r.turn.visible == "ok", "a call tag inside reasoning is reasoning");

        // text that splits inside characters
        const std::string jp = "日本語の応答です。絵文字 🎌 と記号 ≠ を含みます。";
        r = parse(eng, " to=self<|message|>" + jp + "<|eom|><|start|>assistant to=user<|message|>" + jp + "<|eot|>");
        check(r.turn.reasoning == jp && r.turn.visible == jp && r.utf8_ok && r.reasoning_deltas == jp && r.visible_deltas == jp, "every delta is whole UTF-8 and the deltas add up to the text");
    }

    std::printf("4. argument typing\n");
    {
        const std::string schema = R"({"type":"object","properties":{"s":{"type":"string"},"i":{"type":"integer"},"n":{"type":"number"},"b":{"type":"boolean"},
            "a":{"type":"array"},"o":{"type":"object"},"sn":{"type":["string","null"]},"in":{"anyOf":[{"type":"integer"},{"type":"null"}]},"u":{}}})";
        ChatCall c;
        c.name = "t";
        c.args = {{"s", " 12 "}, {"i", " 42\n"}, {"n", "1.5e3"}, {"b", "True"}, {"a", "[1, \"x\"]"}, {"o", "{\"k\": null}"}, {"sn", "null"}, {"in", "null"}, {"u", "{\"raw\": 1}"}, {"extra", "7"}};
        const nlohmann::json j = nlohmann::json::parse(chat_arguments_json(c, schema));
        check(j["s"] == " 12 " && j["i"] == 42 && j["n"] == 1500.0 && j["b"] == true && j["a"] == nlohmann::json::array({1, "x"}) && j["o"] == nlohmann::json({{"k", nullptr}}) &&
              j["sn"].is_null() && j["in"].is_null() && j["u"] == "{\"raw\": 1}" && j["extra"] == "7", "values typed by the declared schema: " + j.dump());
        c.args = {{"i", "seven"}, {"n", "+.5"}, {"b", "yes"}, {"a", "not json"}};
        const nlohmann::json k = nlohmann::json::parse(chat_arguments_json(c, schema));
        check(k["i"] == "seven" && k["n"] == 0.5 && k["b"] == "yes" && k["a"] == "not json", "values that do not read as the declared type stay text: " + k.dump());
        const ChatCall h = chat_call_from_json("t", R"({"s":"x y","i":3,"f":2.5,"b":false,"z":null,"a":[1,{"k":"v"}],"o":{"p":[true]}})");
        check(arg(h, "s") == "x y" && arg(h, "i") == "3" && arg(h, "f") == "2.5" && arg(h, "b") == "false" && arg(h, "z") == "null" && arg(h, "a") == "[1, {\"k\": \"v\"}]" && arg(h, "o") == "{\"p\": [true]}",
              "typed values written as the template writes them");
    }

    if (argc > 3) {
        std::printf("5. the old model's format\n");
        EngineConfig oc;
        oc.model_path = argv[3];
        oc.n_seq_max = 2;
        Engine old(oc);
        const ChatFormat & q = old.chat();
        check(std::string(q.family()) == "chatml" && q.has_think_block() && q.think_close() == "</think>", "the old file selects chatml (" + old.architecture() + ")");
        check(old.default_sampling().temperature == 0.0f && old.default_sampling().top_p == 1.0f && old.default_sampling().top_k == 64, "sampling defaults unchanged: greedy, top_p 1, top_k 64");
        const std::string a = "<|im_start|>user\nhi<|im_end|>\n";
        check(old.tokenize(a, true, true) == old.tokenize(a, false, true), "tokenize(add_special) adds nothing for the old vocabulary");
        check(q.user_message("hi") == a && q.generation_prompt("low") == "<|im_start|>assistant\n<think>\n" && q.generation_prompt("off") == "<|im_start|>assistant\n<think>\n\n</think>\n\n" &&
              q.generation_prompt_direct() == q.generation_prompt("off") && q.after_turn(true) == "\n" && q.after_turn(false) == "<|im_end|>\n", "fragments are the old literals");
        const std::string gen = "Short thought.\n</think>\n\nI will read it.\n\n<tool_call>\n<function=read_file>\n<parameter=path>\na.txt\n</parameter>\n</function>\n</tool_call>";
        const std::vector<Token> toks = old.tokenize(gen, false, true);
        const ParsedTurn t = q.parse_turn(toks, false);
        check(t.reasoning_closed && t.reasoning == "Short thought.\n" && t.visible == "I will read it." && t.calls.size() == 1 && t.calls[0].name == "read_file" && arg(t.calls[0], "path") == "a.txt" &&
              t.raw == gen && t.reasoning_tokens > 0 && t.reasoning_tokens + t.visible_tokens + t.call_tokens == (long) toks.size(), "think block, prose and a call of the old syntax");
        auto sp = q.stream(false);
        std::string rs, vs;
        size_t nc = 0;
        auto take = [&](const std::vector<ChatStreamParser::Delta> & ds) {
            for (const auto & d : ds) { if (d.kind == ChatStreamParser::Delta::Reasoning) rs += d.text; else if (d.kind == ChatStreamParser::Delta::Visible) vs += d.text; else nc++; }
        };
        for (Token k : toks) take(sp->feed(k));
        take(sp->finish());
        check(rs == "Short thought.\n" && strip(vs) == "I will read it." && nc == 1, "the same turn as a stream");
    }

    std::printf("%s: %d checks passed, %d failed\n", g_fail ? "FAILED" : "ALL PASSED", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
