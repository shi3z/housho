// Scripted engine for CPU tests of the scheduler, the agent runtime and the chat formats (library housho_rt_mock).
//
// It is housho::Engine with the model's real tokenizer (read from the GGUF metadata; no weights are touched) and no
// model: what a sequence "generates" is the text a test's callback returns for the text evaluated so far. Every
// token a sequence was given is recorded, so a test can read back exactly what prompts the runtime built.
// No GPU, no CUDA: the tests that use it run while the GPU is busy.
#pragma once

#include "housho/types.h"

#include <functional>
#include <string>
#include <vector>

namespace housho::mock {

// Called on the scheduler thread when a sequence starts generating: `prompt` is everything the sequence has
// evaluated (special tokens rendered). The returned text is tokenized with special-token parsing and generated token
// by token, followed by `end` (an end-of-generation token of the model, e.g. "<|im_end|>") unless `end` is empty.
struct Reply {
    std::string text;
    std::string end;
};
void set_script(std::function<Reply(const std::string & prompt)> fn);

// Memory model (off unless HOUSHO_MOCK_KV_POSITIONS=<n> is set when the engine is made): the "GPU" holds n positions;
// a sequence takes as many as it has evaluated (no sharing between copies). With HOUSHO_MOCK_KV_HOST=1 there is a
// host tier: Engine::evict() sends a sequence there, a pass or prefetch() brings it back, and a pass that needs room
// sends away the sequences used longest ago that are not in it (as the native engine does). Without a host tier a
// pass that does not fit returns 1 (KV full). HOUSHO_MOCK_RESTORE_MS: time a pass loses per sequence it has to bring
// back itself.
struct TierCounters {
    long evictions = 0;          // Engine::evict() calls that moved a sequence
    long auto_evictions = 0;     // sequences a pass or a prefetch pushed out to make room
    long restores = 0;           // sequences brought back (prefetch or pass)
    long step_restores = 0;      //   of them by the pass that needed them (the pass waits: a stall)
    long restores_soon = 0;      //   of them within HOUSHO_MOCK_SOON_MS (500) of leaving
    long positions_moved = 0;    // both directions
    long kv_full = 0;            // passes refused
};
TierCounters tier_counters();
void reset_tier_counters();

// One record per sequence that is released (and per live sequence when the engine is destroyed), in that order:
// the full text the sequence evaluated and generated.
std::vector<std::string> take_records();

}  // namespace housho::mock
