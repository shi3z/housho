#include "housho/native/cuda/agents.h"

#include <algorithm>
#include <stdexcept>

namespace housho::native::cuda {

AgentScheduler::AgentScheduler(QwenGpu & gpu, int n_agents, int batch, SchedulerPolicy p) : gpu_(gpu), batch_(batch), p_(p), acb_(n_agents) {}

void AgentScheduler::set(int id, AgentState s, double now) {
    Acb & a = acb_[id];
    a.state = s;
    a.since = now;
    if (s == AgentState::READY) a.ready_since = now, a.wake_at = -1;
}

int AgentScheduler::count(AgentState s) const {
    int n = 0;
    for (const Acb & a : acb_) n += a.state == s;
    return n;
}

int AgentScheduler::resident() const {
    int n = 0;
    for (size_t i = 0; i < acb_.size(); ++i) n += acb_[i].state != AgentState::FREE && gpu_.resident((int) i);
    return n;
}

int AgentScheduler::spawn(int32_t first_token, double now, int priority) {
    for (size_t i = 0; i < acb_.size(); ++i)
        if (acb_[i].state == AgentState::FREE) {
            acb_[i] = Acb();
            acb_[i].priority = priority;
            acb_[i].next_token = first_token;
            set((int) i, AgentState::READY, now);
            return (int) i;
        }
    return -1;
}

int AgentScheduler::fork(int parent, double now) {
    for (size_t i = 0; i < acb_.size(); ++i)
        if (acb_[i].state == AgentState::FREE) {
            gpu_.fork(parent, (int) i);
            acb_[i] = Acb();
            acb_[i].parent = parent;
            acb_[i].priority = acb_[parent].priority;
            acb_[i].next_token = acb_[parent].next_token;
            ++acb_[parent].children_running;
            set((int) i, AgentState::READY, now);
            return (int) i;
        }
    return -1;
}

void AgentScheduler::finish(int id, double now) {
    Acb & a = acb_[id];
    if (a.state == AgentState::FREE) return;
    const int parent = a.parent;
    gpu_.release(id);
    a = Acb();
    if (parent >= 0 && acb_[parent].state != AgentState::FREE) {
        Acb & pa = acb_[parent];
        if (--pa.children_running == 0 && pa.state == AgentState::WAIT_CHILD) set(parent, AgentState::READY, now);
    }
}

void AgentScheduler::wait_io(int id, double now, double expected_seconds) {
    set(id, AgentState::WAIT_IO, now);
    acb_[id].wake_at = expected_seconds >= 0 ? now + expected_seconds : -1;
}

void AgentScheduler::wait_child(int id, double now) {
    if (acb_[id].children_running == 0) return; // nothing to wait for
    set(id, AgentState::WAIT_CHILD, now);
}

void AgentScheduler::suspend(int id, double now) { set(id, AgentState::SUSPENDED, now); }

void AgentScheduler::wake(int id, double now) {
    const AgentState s = acb_[id].state;
    if (s == AgentState::WAIT_IO || s == AgentState::WAIT_CHILD || s == AgentState::SUSPENDED) set(id, AgentState::READY, now);
}

std::vector<int> AgentScheduler::step(double now, std::vector<int32_t> * out) {
    // READY agents by priority, then by waiting time. A parent whose children all wait on
    // it would be RUNNING/READY itself; agents others wait for carry a higher priority set
    // by the runtime (critical path).
    std::vector<int> ready;
    for (size_t i = 0; i < acb_.size(); ++i)
        if (acb_[i].state == AgentState::READY || acb_[i].state == AgentState::RUNNING) ready.push_back((int) i);
    std::stable_sort(ready.begin(), ready.end(), [&](int a, int b) {
        if (acb_[a].priority != acb_[b].priority) return acb_[a].priority > acb_[b].priority;
        return acb_[a].ready_since < acb_[b].ready_since;
    });
    std::vector<int> run(ready.begin(), ready.begin() + std::min<size_t>(ready.size(), (size_t) batch_));
    if (run.empty()) return run;
    for (int id : run) stats_.stalls += gpu_.on_host(id);

    if (p_.proactive) {
        // 1. states of agents that have waited long enough leave the GPU, unless a wake-up is near
        for (size_t i = 0; i < acb_.size(); ++i) {
            const Acb & a = acb_[i];
            const bool waiting = a.state == AgentState::WAIT_IO || a.state == AgentState::WAIT_CHILD || a.state == AgentState::SUSPENDED;
            if (!waiting || !gpu_.resident((int) i)) continue;
            const bool wake_soon = a.wake_at >= 0 && a.wake_at - now < p_.evict_after;
            if (now - a.since >= p_.evict_after && !wake_soon && gpu_.state_buffers_free() < p_.low_water) {
                gpu_.evict((int) i);
                ++stats_.proactive_evictions;
            }
        }
        // 2. bring back what will run next: READY agents that did not fit this step, then
        //    waiting agents whose wake-up is due, most urgent first, while buffers are free
        std::vector<std::pair<double, int>> want;
        for (size_t k = run.size(); k < ready.size(); ++k)
            if (gpu_.on_host(ready[k])) want.emplace_back(-1.0 + 1e-6 * (double) k, ready[k]);
        for (size_t i = 0; i < acb_.size(); ++i) {
            const Acb & a = acb_[i];
            const bool waiting = a.state == AgentState::WAIT_IO || a.state == AgentState::WAIT_CHILD || a.state == AgentState::SUSPENDED;
            if (waiting && gpu_.on_host((int) i) && a.wake_at >= 0 && a.wake_at - now <= p_.prefetch_ahead) want.emplace_back(a.wake_at - now, (int) i);
        }
        std::sort(want.begin(), want.end());
        // buffers this step still needs for its own batch
        int need = 0;
        for (int id : run) need += !gpu_.resident(id);
        for (const auto & w : want) {
            if (gpu_.state_buffers_free() - need <= p_.keep_free) break;
            gpu_.prefetch(w.second);
            ++stats_.prefetches;
        }
    }

    std::vector<int32_t> tokens(run.size());
    for (size_t i = 0; i < run.size(); ++i) {
        tokens[i] = acb_[run[i]].next_token;
        acb_[run[i]].state = AgentState::RUNNING;
    }
    std::vector<int32_t> next;
    gpu_.step(tokens, run, &next);
    for (size_t i = 0; i < run.size(); ++i) {
        Acb & a = acb_[run[i]];
        a.next_token = next[i];
        ++a.generated;
        a.ready_since = now; // round robin among equals
    }
    ++stats_.steps;
    stats_.tokens += (long) run.size();
    if (out) *out = next;
    return run;
}

} // namespace housho::native::cuda
