// Agent runtime: agents are threads of the same process that share one Scheduler (and so one model instance),
// one MemoryStore and one tool box. An agent owns a logical context, never a model.
//
// Context discipline. Everything an agent sees or writes is archived in the MemoryStore as it happens. The active
// context is bounded: when it passes `context_budget` tokens the agent starts a new context that holds the shared
// system prefix (served from a parked snapshot), a working-memory block (objective, notes, pinned segments) and
// the most recent turns. Older turns stay reachable through the memory tools by address.
#pragma once

#include "housho/memory.h"
#include "housho/scheduler.h"

#include <atomic>
#include <condition_variable>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace housho {

using AgentId = int32_t;
using ToolArgs = std::map<std::string, std::string>;

class Runtime;
class Agent;

struct ToolParam {
    std::string name, type, description;
    bool required = true;
};

struct Tool {
    std::string name, description;
    std::vector<ToolParam> params;
    std::function<std::string(const ToolArgs &, Agent &)> fn;
};

struct AgentConfig {
    std::string role;                    // appended to the shared system prompt (keep it identical across agents
                                         // that should share a prefix snapshot)
    int   context_budget = 12000;        // tokens; 0 = never compact (conventional long-context agent)
    int   keep_recent    = 3000;         // tokens of recent turns carried over verbatim at compaction
    int   max_turns      = 80;
    int   max_tokens     = 3000;         // per turn
    float temperature    = 0.0f;
    std::string reasoning = "low";       // "off", "low", "medium", "xhigh" (the model's reasoning effort)
    bool  memory_tools   = true;         // mem_* tools and archive hints
    bool  engramer       = false;        // address prediction from access history
    bool  can_spawn      = true;
    bool  fork_parent    = false;        // subagent starts as a fork of the parent's context, not from the prefix
    int   tool_output_chars = 6000;      // longer tool output is cut in context; the full text stays in memory
    int   priority       = 0;
    bool  persistent     = false;        // after its final answer the agent waits for Runtime::ask instead of ending
};

struct AgentResult {
    std::string text;                    // final answer
    std::string status;                  // "done", "max_turns", "cancelled", "error: ..."
    int turns = 0, tool_calls = 0, compactions = 0, mem_calls = 0, subagents = 0;
    long generated_tokens = 0, prompt_tokens = 0, cached_tokens = 0;
    double wall_s = 0, tool_s = 0, mem_s = 0, llm_s = 0;
};

struct RuntimeConfig {
    std::string workspace;               // directory the file tools and the sandbox work in
    std::string sandbox_image;           // docker image for the `run` tool; empty disables `run`
    int run_timeout_s = 120;
};

// Learns which archived addresses get read after which queries, and proposes addresses for a new query.
// A proposal is a hint to look at an address, never evidence about its content.
class AddressPredictor {
public:
    void observe(const std::string & query, Addr addr);
    std::vector<std::pair<Addr, float>> predict(const std::string & query, int k) const;
    size_t keys() const;
    uint64_t proposals = 0, proposals_used = 0;   // bookkeeping for the ablation: proposed vs. then read
private:
    mutable std::mutex mu_;
    std::map<std::string, std::map<Addr, float>> table_;       // term or bigram -> address -> weight
};

class Agent {
public:
    AgentId id() const { return id_; }
    AgentId parent() const { return parent_; }
    Runtime & runtime() { return rt_; }
    const AgentConfig & config() const { return cfg_; }
    std::set<Addr> & pins() { return pins_; }
    std::string & notes() { return notes_; }
    AgentResult & result() { return res_; }
    Addr last_search_cause = 0;
    std::string last_query;              // for the address predictor
    std::set<Addr> proposed;

private:
    friend class Runtime;
    Agent(Runtime & rt, AgentId id, AgentId parent, const AgentConfig & cfg) : rt_(rt), id_(id), parent_(parent), cfg_(cfg) {}
    void run(const std::string & task, CtxId fork_from);
    void compact(const std::string & task);

    Runtime & rt_;
    AgentId id_, parent_;
    AgentConfig cfg_;
    CtxId ctx_ = -1;
    std::set<Addr> pins_;
    std::string notes_;                  // the agent's own working notes (mem_write kind=plan/decision land here too)
    std::vector<std::pair<Addr, int>> turns_;   // archived turn addresses with their token counts, oldest first
    AgentResult res_;
    std::atomic<bool> cancel_{false};
    std::thread th_;
    std::string inbox_;
    std::mutex inbox_mu_;
    std::promise<AgentResult> done_;
    std::shared_future<AgentResult> fut_;
    std::condition_variable cv_;         // with inbox_mu_: the next request of a persistent agent
    std::string next_task_;
    bool has_next_ = false, closing_ = false;
};

class Runtime {
public:
    Runtime(Scheduler & sched, MemoryStore & mem, const RuntimeConfig & cfg);
    ~Runtime();

    // Starts an agent on its own thread. parent = 0 for a top-level agent.
    AgentId spawn(AgentId parent, const std::string & task, const AgentConfig & cfg);
    AgentResult join(AgentId id);                                      // result of the request in progress
    // Persistent agents: give the next request in the same conversation and wait for its answer. Counters in the
    // result are cumulative over the agent's life.
    AgentResult ask(AgentId id, const std::string & text);
    void close(AgentId id);
    void cancel(AgentId id);
    void send(AgentId to, AgentId from, const std::string & text);     // delivered at the recipient's next turn

    void add_tool(Tool t);
    std::string system_prompt(const AgentConfig & cfg) const;          // the shared prefix text

    Scheduler & sched() { return sched_; }
    MemoryStore & mem() { return mem_; }
    AddressPredictor & predictor() { return predictor_; }
    const RuntimeConfig & config() const { return cfg_; }

    // sandboxed shell in the workspace; returns exit status and combined output
    std::pair<int, std::string> shell(const std::string & command, int timeout_s);
    std::string resolve(const std::string & path) const;               // workspace-confined absolute path, or ""

private:
    friend class Agent;
    void builtin_tools();
    const Tool * find_tool(const std::string & name, const AgentConfig & cfg) const;

    Scheduler & sched_;
    MemoryStore & mem_;
    RuntimeConfig cfg_;
    AddressPredictor predictor_;
    std::vector<Tool> tools_;
    std::mutex mu_;
    std::map<AgentId, std::unique_ptr<Agent>> agents_;
    std::atomic<AgentId> next_id_{1};
    std::string container_;              // sandbox container name, started lazily
    std::mutex sandbox_mu_;
};

}  // namespace housho
