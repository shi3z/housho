// Chat format of a model family: how a conversation becomes the text a model is given, and how the tokens it
// generates become reasoning, visible text and tool calls.
//
// Two implementations, selected by the model file's `general.architecture` (make_chat_format):
//
//   "chatml"  the old model (qwen4exp): ChatML turns, a `<think>` block, `<tool_call><function=..><parameter=..>`
//             calls, results as `<tool_response>` blocks in a user turn. Every string is the one the agent runtime
//             wrote before this layer existed; tests/agent_prompt_golden.cpp proves it byte for byte.
//   "muse"    Muse Glimmer 1.5: the text-only subset of the model's own Jinja template (GGUF key
//             `tokenizer.chat_template`), written out in C++: `<|start|>role[ to=recipient]<|message|>...` with
//             `<|eom|>` between messages of one speaker and `<|eot|>` at the end of a turn, reasoning as a message to
//             `self`, tool calls as `<atem:function_calls>` blocks addressed to the tool, results as
//             `<tool_output>` in a `tool` turn. tests/chat_format_test.cpp compares the rendering with the template
//             run by jinja2, and the parser with the rules of the official server.
//
// The interface has two levels. Fragments (system_message, user_message, generation_prompt, tool_results, ...) are
// what the agent runtime appends to a context that already holds the conversation: it never renders a conversation
// twice. render() builds a whole conversation from messages (the server's OpenAI-style endpoint, tests).
#pragma once

#include "housho/types.h"

#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace housho {

// What a format needs from the tokenizer.
struct ChatVocab {
    std::function<std::string(Token, bool render_special)> piece;
    std::function<Token(const std::string &)> id_of;             // a control token by its text; -1 when absent
};

struct ChatToolParam {
    std::string name, type, description;
    bool required = true;
};

// A tool as it is declared to the model. Either `params` (the agent runtime's tools: an object schema with one
// described property per parameter) or `parameters_json` (a JSON schema given by a client, as text) is used.
struct ChatTool {
    std::string name, description;
    std::vector<ChatToolParam> params;
    std::string parameters_json;
};

struct ChatCall {
    std::string name;
    std::vector<std::pair<std::string, std::string>> args;       // in the order written; values verbatim
    std::string id;                                              // history only (OpenAI tool_call id)
};

struct ChatMessage {
    std::string role;                    // system | developer | user | assistant | tool
    std::string content;
    std::string reasoning;               // assistant
    std::vector<ChatCall> calls;         // assistant
    std::string name, tool_call_id;      // tool: the tool's name, or the id of the call it answers
};

struct ChatSystem {
    std::string instructions;            // the caller's system text
    std::vector<ChatTool> tools;
    // Reasoning setting: "" (the family's default), off, low, medium, high, xhigh.
    //   chatml: low and xhigh add the model's effort sentence, the others add nothing (as before).
    //   muse:   the template's `Reasoning strength: 8 / 32 / 256 / 512.` line for low / medium / high / xhigh;
    //           "" is the template's default (xhigh); off has no equivalent in the template and renders as low.
    std::string reasoning;
    std::string current_date;            // muse: "Current date: <this>." when not empty (YYYY-MM-DD)
    std::string response_schema_json;    // muse: JSON schema the final answer must follow (response_format), or ""
};

// One generated assistant turn, parsed.
struct ParsedTurn {
    std::string raw;                     // the tokens as text, control tokens written out
    std::string reasoning;               // private reasoning (chatml: the think block; muse: messages to `self`)
    std::string visible;                 // text for the user (muse: `commentary` and `user` messages)
    std::string content;                 // what the runtime archives and parses again later: visible text and calls
    std::vector<ChatCall> calls;         // complete calls, in order
    bool truncated_call = false;         // a call was cut off before its end: it is not in `calls`
    std::string malformed;               // not empty: a call block that does not follow the syntax (it is not in `calls`)
    bool reasoning_closed = false;       // chatml: the think block was closed
    size_t reasoning_chars = 0;          // chatml: characters before the closing tag
    // Tokens by what they were. Framing tokens of a message (header, end token) count with that message, so the
    // four add up to the turn's tokens. chatml: reasoning = up to and including the tag that closes the think block.
    long reasoning_tokens = 0, visible_tokens = 0, call_tokens = 0, other_tokens = 0;
    enum class End { None, Turn, Text } end = End::None;         // an end-of-turn token, the end-of-text token, or neither
};

// Incremental view of a turn while it is generated.
class ChatStreamParser {
public:
    struct Delta {
        enum Kind { Reasoning, Visible, Call } kind;
        std::string text;                // Reasoning, Visible: the next piece of text
        ChatCall call;                   // Call: one complete call (delivered when its message ends)
    };
    virtual ~ChatStreamParser() = default;
    virtual std::vector<Delta> feed(Token t) = 0;
    virtual std::vector<Delta> finish() = 0;                     // no more tokens: what was held back, calls of an unfinished message
    virtual const ParsedTurn & turn() const = 0;                 // complete after finish()
};

class ChatFormat {
public:
    virtual ~ChatFormat() = default;
    virtual const char * family() const = 0;                     // "chatml" or "muse"

    // ---- fragments
    // The start of a sequence: the system turn (muse: preceded by the begin-of-text token as text).
    virtual std::string system_message(const ChatSystem & s) const = 0;
    virtual std::string user_open() const = 0;                   // user_message(t) == user_open() + user_text(t) + user_close()
    virtual std::string user_text(const std::string & text) const = 0;   // caller text as it may stand inside a message
    virtual std::string user_close() const = 0;
    std::string user_message(const std::string & text) const { return user_open() + user_text(text) + user_close(); }
    // A finished assistant answer written into the history by the runtime (not generated).
    virtual std::string assistant_message(const std::string & content) const = 0;
    virtual bool is_assistant_message(const std::string & fragment) const = 0;   // the fragment starts with one
    // What the model continues from. `reasoning` is the reasoning setting (see ChatSystem).
    virtual std::string generation_prompt(const std::string & reasoning) const = 0;
    // The same for an answer without deliberation (chatml: an empty think block; muse: the header of a message to
    // the user, so the model writes the answer body directly).
    virtual std::string generation_prompt_direct() const = 0;
    // What follows a generated turn before the next message: after one the model ended itself, or after one that
    // was cut off (the end token the model did not write).
    virtual std::string after_turn(bool model_ended) const = 0;
    // Results of the calls of one turn, in order, and further text for the model (messages from other agents,
    // runtime notices) after them. `extra_results` are results that belong to no call (name empty).
    struct ToolResult {
        std::string name, output;
    };
    virtual std::string tool_results(const std::vector<ToolResult> & results, const std::string & more_text) const = 0;
    // A runtime notice added to what is pending for the model (see AgentConfig::stall_append).
    virtual std::string append_notice(const std::string & pending, const std::string & notice) const = 0;

    // ---- reasoning controls of the old runtime
    // True when reasoning is a block the runtime can close by appending text (chatml). The thinking budgets, the
    // forced close and the dropping of deliberation exist only then; for muse they are off (reasoning is set by
    // the Reasoning strength line of the system message).
    virtual bool has_think_block() const = 0;
    virtual std::string think_close() const = 0;                 // "</think>" or ""

    // ---- generated text
    // `tokens`: what was generated, without the end token when the model ended the turn. `direct`: the turn was
    // started with generation_prompt_direct().
    virtual ParsedTurn parse_turn(const std::vector<Token> & tokens, bool direct = false) const = 0;
    virtual std::unique_ptr<ChatStreamParser> stream(bool direct = false) const = 0;
    // Calls in archived text (ParsedTurn::content); where they start (npos: none).
    virtual std::vector<ChatCall> text_calls(const std::string & content, bool * truncated) const = 0;
    virtual size_t calls_begin(const std::string & content) const = 0;
    // Control tokens that end a generation, by text; and those that must never end one.
    virtual std::vector<std::string> stop_tokens() const = 0;

    // ---- a whole conversation (server endpoint, tests). `sys` gives tools and reasoning; a leading system or
    // developer message of `messages` becomes its instructions.
    virtual std::string render(const std::vector<ChatMessage> & messages, const ChatSystem & sys, bool add_generation_prompt) const = 0;
};

// By `general.architecture`: "muse-glimmer" -> muse, anything else -> chatml.
std::unique_ptr<ChatFormat> make_chat_format(const std::string & architecture, ChatVocab vocab);

// ---- helpers shared by the server and the tests
// A call's arguments as a JSON object, typed by the tool's parameter schema the way the official server does it
// (strings stay verbatim; booleans, null, numbers, arrays and objects are read as JSON where the schema asks for
// them). `parameters_json`: the tool's schema ("" or without properties: every value is a string).
std::string chat_arguments_json(const ChatCall & call, const std::string & parameters_json);
// The other direction, for a call in the history: a JSON object of arguments as the values the template prints
// (strings verbatim, true / false / null, numbers as written, arrays and objects as JSON).
ChatCall chat_call_from_json(const std::string & name, const std::string & arguments_json);
// JSON text the way Python's json.dumps(x, ensure_ascii=False) prints it (the template's `tojson`): ", " and ": "
// separators, key order kept.
std::string chat_json_dumps(const std::string & json_text);
// Today's date as the Muse template prints it (YYYY-MM-DD, local time). HOUSHO_CHAT_DATE overrides it (tests;
// "none": no date line).
std::string chat_today();
// The tool's parameter schema as JSON text (from `params` when `parameters_json` is empty).
std::string chat_tool_schema(const ChatTool & t);

}  // namespace housho
