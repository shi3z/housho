// The loop from real chat traffic to long-term memory and back:
// record (chat messages -> EpisodicLog) -> consolidate (sleep: failed-then-succeeded commands -> notes) -> recall (notes or raw log).
#pragma once
#include "housho/brain.h"
#include "housho/episodic.h"
#include "housho/chat_format.h"
#include <functional>
#include <set>
#include <string>
#include <vector>

namespace housho {

// Appends the messages not seen before. Success and failure come only from a command's exit status, never from what the model says.
// Exit status of a command's output as the harness reports it, with failures a pipe hid. -1: not a command result.
int command_status(const std::string & tool_output);
int record_chat(EpisodicLog & log, const std::string & uid, const std::string & sid, const std::string & model,
                const std::vector<ChatMessage> & msgs, std::set<uint64_t> & seen);

// Which notes a session was given, so that consolidate() can score them by how its commands went afterwards.
void record_recall(EpisodicLog & log, const std::string & uid, const std::string & sid, const std::vector<std::string> & ids);

using MemoryLlm = std::function<std::string(const std::string & system, const std::string & user)>;
struct ConsolidateReport { int episodes = 0, written = 0, reinforced = 0, rejected = 0, helped = 0, failed = 0; };
// Every session with a failed command followed by a successful one of the same program becomes (or reinforces) a note.
ConsolidateReport consolidate(EpisodicLog & log, BrainVault & vault, const std::string & uid, const MemoryLlm & llm);

struct Recall { std::string text; std::vector<std::string> ids; std::string ranking; };
// mode "notes": the vault; "rawlog": the episodic log itself (the control). Nothing relevant: empty text.
Recall recall(BrainVault & vault, EpisodicLog & log, const std::string & uid, const std::string & sid, const std::string & mode,
              const std::string & query, int budget_tokens, const std::set<std::string> & already,
              const std::function<int(const std::string &)> & count_tokens);

}
