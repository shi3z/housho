// The model HOUSHO loads when none is named, and the defaults that follow from a model family where the runtime has
// to choose one (docs/default-model-switch.md).
//
// Default model since 2026-12-25: Muse Glimmer 1.5 30B, the official INT4 weights stored as Q4_K
// (general.architecture = muse-glimmer). Order of precedence: --model <gguf>, then the environment variable
// HOUSHO_MODEL, then $HOME/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf.
// The earlier model (Qwen hybrid, general.architecture = qwen4exp) is selected by naming its file in either way;
// the backend, the chat format, the sampling and the reasoning default are chosen from the file's architecture, not
// from this header.
#pragma once

#include <cstdlib>
#include <string>

namespace housho {

inline const char * default_model_file() { return "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"; }

inline std::string default_model_path() {
    const char * e = std::getenv("HOUSHO_MODEL");
    if (e && *e) return e;
    const char * h = std::getenv("HOME");
    return std::string(h && *h ? h : ".") + "/models/muse/gguf/" + default_model_file();
}

// Context per sequence of housho-serve when --ctx-per-seq is not given. Muse Glimmer: 65,536 positions, what its
// agent runs were measured with (docs/muse-glimmer-status.md 4.7). Any other architecture: 32,768, as before.
inline int default_ctx_per_seq(const std::string & architecture) { return architecture == "muse-glimmer" ? 65536 : 32768; }

// Context budget of an agent session that names none (tokens before the runtime compacts the context).
//   chatml family (the earlier model): 12,000, as before.
//   Muse Glimmer: 48,000 when a sequence can hold it with room for a turn (n_ctx_seq >= 65,536, the default above),
//   otherwise 12,000. From development measurements, not a controlled pair: with 8 agents the share of wall time
//   spent on evaluating prompt rows again was 25 % at 12,000 and 7-8 % at 48,000 (docs/muse-glimmer-status.md 4.7).
inline int default_context_budget(const std::string & chat_family, int n_ctx_seq) {
    if (chat_family == "chatml") return 12000;
    return n_ctx_seq >= 65536 ? 48000 : 12000;
}

}  // namespace housho
