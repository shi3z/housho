// Agent control blocks on top of the native GPU engine: which agents decode in the next
// step, whose recurrent state stays on the GPU, whose is moved to pinned host memory and
// whose is brought back ahead of time.
//
// The scheduler is event driven. Agents change state through the calls below (made by the
// runtime when a tool starts or returns, a child finishes, ...); nothing is ever asked of
// the model to find out whether an agent can run.
//
// Recurrent state policy:
//   RUNNING, READY                      state on the GPU (READY agents beyond the batch
//                                       are prefetched, most urgent first)
//   WAIT_IO, WAIT_CHILD, SUSPENDED      state stays on the GPU for at least `evict_after`
//                                       seconds; after that it goes to pinned host memory,
//                                       asynchronously, when a buffer is needed
//   waiting with a known wake-up time   brought back `prefetch_ahead` seconds before it
//   WAIT_CHILD                          brought back when its last child is about to end
//                                       (the runtime announces it with expect_wake)
// When buffers run out the engine itself evicts the least recently used state, so the
// policy is an optimization, not a correctness requirement.
#pragma once

#include "housho/native/cuda/model.h"

#include <vector>

namespace housho::native::cuda {

enum class AgentState { FREE, READY, RUNNING, WAIT_IO, WAIT_CHILD, SUSPENDED };

struct Acb {
    AgentState state = AgentState::FREE;
    int parent = -1;
    int children_running = 0;
    int priority = 0;          // larger runs first
    double since = 0;          // time of the last state change
    double wake_at = -1;       // expected time of the next READY, < 0: unknown
    double ready_since = 0;
    long generated = 0;
    int32_t next_token = 0;    // input of the agent's next step
};

struct SchedulerPolicy {
    double evict_after = 2.0;     // seconds of waiting before a state leaves the GPU
    double prefetch_ahead = 0.25; // seconds before an expected wake-up
    int keep_free = 0;            // state buffers kept free for wake-ups and forks
    bool proactive = true;        // false: no evictions or prefetches by the scheduler
    // More READY agents than state buffers: agents whose state is on the GPU keep running;
    // one that has waited `quantum` seconds without its state replaces the resident that
    // ran longest, at most `swaps_per_step` per step (each swap moves two states over PCIe).
    double quantum = 2.0;
    int swaps_per_step = 2;
    bool resident_first = true;   // false: plain round robin (thrashes when READY > buffers)
};

struct SchedulerStats {
    long steps = 0, tokens = 0;
    long proactive_evictions = 0, prefetches = 0;
    long stalls = 0; // agents scheduled while their state was not on the GPU (reloaded inside step)
};

class AgentScheduler {
  public:
    AgentScheduler(QwenGpu & gpu, int n_agents, int batch, SchedulerPolicy p = {});

    int spawn(int32_t first_token, double now, int priority = 0);     // a new sequence; -1 when no slot is free
    int fork(int parent, double now);                                  // child shares context and state snapshot
    void finish(int id, double now);                                   // releases the slot; wakes a parent waiting for its last child
    void wait_io(int id, double now, double expected_seconds = -1);    // RUNNING/READY -> WAIT_IO
    void wait_child(int id, double now);                               // -> WAIT_CHILD until its children finish
    void suspend(int id, double now);
    void wake(int id, double now);                                     // WAIT_* / SUSPENDED -> READY
    void expect_wake(int id, double at) { acb_[id].wake_at = at; }
    void set_next_token(int id, int32_t t) { acb_[id].next_token = t; }

    // One step: chooses up to `batch` READY agents (priority, then longest ready), applies
    // the state policy, decodes one token for each. Returns the agents that ran; `out`
    // receives their greedy next tokens. Empty when nothing is READY.
    std::vector<int> step(double now, std::vector<int32_t> * out);

    const Acb & acb(int id) const { return acb_[id]; }
    int count(AgentState s) const;
    int resident() const;
    const SchedulerStats & stats() const { return stats_; }

  private:
    void set(int id, AgentState s, double now);
    QwenGpu & gpu_;
    int batch_;
    SchedulerPolicy p_;
    std::vector<Acb> acb_;
    SchedulerStats stats_;
};

} // namespace housho::native::cuda
