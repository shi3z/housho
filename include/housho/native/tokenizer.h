// Tokenizer and chat template of the model, implemented from the vocabulary in the model
// file: byte-level BPE ("gpt2") with the "qwen35" pre-tokenizer, i.e. the split pattern of
// the model's tokenizer.json:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|
//    ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// matched by a hand-written matcher (no regex engine). No text normalization is applied.
//
// Per model, selected by `tokenizer.ggml.pre` (the qwen35 path is unchanged by the other):
//   qwen35     the pattern above; merges always run; no BOS
//   inkling2   (Muse Glimmer) the o200k-style pattern of that model's tokenizer.json (see split_o200k); a piece that is
//              itself a token is emitted without running the merges ("ignore_merges"); the vocabulary asks for a BOS
//              token (`tokenizer.ggml.add_bos_token`): encode() adds it only when the caller says that the text
//              starts a sequence, because callers tokenize a sequence in fragments
#pragma once

#include "housho/native/gguf.h"

#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace housho::native {

class Tokenizer {
  public:
    explicit Tokenizer(const Gguf & g);

    // parse_special: control tokens written in the text (<|im_start|> ...) become their
    // ids; otherwise they are tokenized as plain text. User-defined tokens always match.
    // sequence_start: the text is the beginning of a sequence; the BOS token is put in front if the vocabulary asks
    // for one (add_bos()). No effect for a vocabulary without BOS.
    std::vector<int32_t> encode(std::string_view text, bool parse_special = true, bool sequence_start = false) const;
    // The bytes of the tokens. Special tokens are written as their text when render_special.
    std::string decode(const std::vector<int32_t> & ids, bool render_special = true) const;
    std::string piece(int32_t id, bool render_special = true) const;

    int32_t id_of(const std::string & special) const; // -1 when absent
    int32_t eos() const { return eos_; }
    int32_t bos() const { return bos_; }
    bool add_bos() const { return add_bos_; }    // a sequence of this vocabulary starts with bos()
    int n_vocab() const { return (int) text_.size(); }
    bool is_special(int32_t id) const { return type_[id] != 1; }

    // The pre-tokenizer alone (for tests): the pieces of a text without special tokens.
    static std::vector<std::string_view> split(std::string_view text);          // qwen35
    static std::vector<std::string_view> split_o200k(std::string_view text);    // inkling2

  private:
    void bpe(std::string_view piece, std::vector<int32_t> & out) const;
    std::vector<std::string> text_;   // token text as stored (byte-level alphabet)
    std::vector<std::string> bytes_;  // decoded bytes of each ordinary token
    std::vector<uint8_t> type_;
    std::unordered_map<std::string, int32_t> id_;
    std::unordered_map<std::string, int32_t> rank_; // "left right" -> merge rank
    std::vector<std::pair<std::string, int32_t>> special_control_, special_user_; // longest first
    int32_t eos_ = -1, bos_ = -1;
    bool add_bos_ = false, o200k_ = false, ignore_merges_ = false;
    mutable std::unordered_map<std::string, std::vector<int32_t>> cache_; // guarded by cache_mu_: encode may run on any thread
    mutable std::mutex cache_mu_;
};

// ---- chat template (the template of the model file, implemented directly)

struct ToolCall {
    std::string name;
    // argument name -> value as the template prints it: a string argument verbatim, any
    // other value as JSON text
    std::vector<std::pair<std::string, std::string>> arguments;
};

struct ChatMessage {
    std::string role; // system | developer | user | assistant | tool
    std::string content;
    std::string reasoning_content; // assistant
    std::vector<ToolCall> tool_calls;
};

struct ChatOptions {
    // Each tool as JSON text exactly as it is to appear in the prompt (the template prints
    // `tool | tojson`: json.dumps(tool, ensure_ascii=False) in the original tokenizer).
    std::vector<std::string> tools_json;
    bool add_generation_prompt = true;
    int enable_thinking = -1;    // -1 undefined, 0 false, 1 true
    int preserve_thinking = -1;  // -1 undefined, 0 false, 1 true
    std::string reasoning_effort; // "" (default xhigh), xhigh, high, medium, low
};

// Throws std::runtime_error where the template raises an exception.
std::string render_chat(const std::vector<ChatMessage> & messages, const ChatOptions & o = {});

} // namespace housho::native
