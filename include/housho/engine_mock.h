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

// One record per sequence that is released (and per live sequence when the engine is destroyed), in that order:
// the full text the sequence evaluated and generated.
std::vector<std::string> take_records();

}  // namespace housho::mock
