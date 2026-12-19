// Many logical agents on the native engine: running and dormant agents, virtual recurrent
// state, measured throughput.
//
// Each agent evaluates a prompt, then alternates between generating a burst of tokens
// (greedy) and waiting for a simulated tool for a wall-clock time. Wake-ups are timer
// events; the model is never used to poll. An agent that reaches the context limit ends
// and a new one starts in its slot.
//
//   native_cuda_agent_bench model.gguf prompt.tokens --agents 1,16,64,128,256 [--batch 128]
//       [--state-bufs 128] [--seconds 60] [--burst 64] [--wait 8] [--prompt 32] [--context 768]
//       [--policy lru|timed|pressure] [--known 0.5] [--fork]
#include "housho/native/cuda/agents.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <queue>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace housho::native;
using namespace housho::native::cuda;

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static std::string gpu_status() {
    std::string out;
    if (FILE * p = popen("nvidia-smi --query-gpu=temperature.gpu,power.draw,memory.used,clocks_throttle_reasons.active --format=csv,noheader", "r")) {
        char buf[256];
        if (fgets(buf, sizeof(buf), p)) out = buf;
        pclose(p);
    }
    while (!out.empty() && (out.back() == '\n' || out.back() == ' ')) out.pop_back();
    return out;
}

int main(int argc, char ** argv) {
    if (argc < 3) return 2;
    std::vector<int> agent_counts = {64};
    int batch = 128, bufs = 128, prompt = 32, context = 768, burst = 64;
    double seconds = 60, wait_mean = 8, known = 0.5;
    std::string policy = "pressure";
    bool fork = false;
    for (int a = 3; a < argc; ++a) {
        const std::string s = argv[a];
        if (s == "--agents") {
            agent_counts.clear();
            std::string v = argv[++a];
            for (size_t p = 0; p < v.size();) {
                size_t q = v.find(',', p);
                if (q == std::string::npos) q = v.size();
                agent_counts.push_back(atoi(v.substr(p, q - p).c_str()));
                p = q + 1;
            }
        } else if (s == "--batch") batch = atoi(argv[++a]);
        else if (s == "--state-bufs") bufs = atoi(argv[++a]);
        else if (s == "--seconds") seconds = atof(argv[++a]);
        else if (s == "--burst") burst = atoi(argv[++a]);
        else if (s == "--wait") wait_mean = atof(argv[++a]);
        else if (s == "--prompt") prompt = atoi(argv[++a]);
        else if (s == "--context") context = atoi(argv[++a]);
        else if (s == "--policy") policy = argv[++a];
        else if (s == "--known") known = atof(argv[++a]);
        else if (s == "--fork") fork = true;
    }
    std::vector<int32_t> toks;
    {
        std::ifstream f(argv[2]);
        int32_t t;
        while (f >> t) toks.push_back(t);
    }
    const int max_agents = *std::max_element(agent_counts.begin(), agent_counts.end());
    Gguf g(argv[1]);
    EngineOptions o;
    o.n_slots = max_agents + (fork ? 1 : 0);
    o.max_tokens = std::min(batch, o.n_slots);
    o.n_state_bufs = std::min(std::max(bufs, o.max_tokens), o.n_slots);
    o.max_positions = context + 64;
    o.kv_pages = o.n_slots * ((context + 63) / 64 + 1);
    QwenGpu gpu(g, o);
    printf("engine: %d logical agents, %d tokens per step, %d state buffers on the GPU (%.1f MiB each, %s matrices), context limit %d, loaded in %.0f s\n%s", o.n_slots,
           o.max_tokens, o.n_state_bufs, gpu.state_bytes() / 1048576.0, gpu.state_is_f16() ? "float16" : "float32", context, gpu.load_seconds, gpu.vram().table().c_str());
    printf("workload: prompt %d tokens%s, bursts of %d..%d generated tokens, tool waits exponential with mean %.1f s (%.0f%% announce their duration), policy %s, %.0f s per row\n",
           prompt, fork ? " (shared, forked from one evaluation)" : " (per agent)", burst / 2, burst * 3 / 2, wait_mean, known * 100, policy.c_str(), seconds);
    printf("GPU before: %s\n\n", gpu_status().c_str());
    printf("%7s | %8s %8s %8s %8s | %9s %9s | %7s %7s %7s %7s | %9s %9s %9s | %8s %8s | %s\n", "agents", "running", "ready", "waiting", "on GPU", "tok/s", "gen tok/s",
           "evict", "reload", "stall", "copies", "d2h MiB/s", "h2d MiB/s", "rows MiB/s", "p50 ms", "p95 ms", "GPU after (C, W, MiB, throttle)");

    for (int N : agent_counts) {
        SchedulerPolicy pol;
        pol.proactive = policy != "lru";
        pol.resident_first = policy != "roundrobin";
        if (policy == "roundrobin") pol.proactive = false;
        AgentScheduler sched(gpu, o.n_slots, o.max_tokens, pol);
        std::mt19937 rng(1234 + N);
        std::exponential_distribution<double> wait_d(1.0 / wait_mean);
        std::uniform_int_distribution<int> burst_d(burst / 2, burst * 3 / 2);
        std::uniform_real_distribution<double> u01(0, 1);
        struct Ag {
            int fed = 0;        // prompt tokens fed so far
            int offset = 0;     // start of its prompt in the token file
            int left = 0;       // tokens left in the current burst
            bool alive = false;
        };
        std::vector<Ag> ag(o.n_slots);
        using Timer = std::pair<double, int>;
        std::priority_queue<Timer, std::vector<Timer>, std::greater<Timer>> timers;
        const StateStats s0 = gpu.state_stats();
        const size_t rows0 = gpu.h2d_input_bytes;
        int root = -1;
        double t = now();
        if (fork) {
            // one evaluation of the common prompt; every agent is a fork of it
            root = sched.spawn(toks[0], t);
            for (int p = 0; p < prompt; ++p) {
                sched.set_next_token(root, toks[p]);
                sched.step(now(), nullptr);
            }
            sched.suspend(root, now());
        }
        auto start_agent = [&](double tn) {
            int id;
            if (fork) {
                id = sched.fork(root, tn);
                if (id < 0) return;
                ag[id] = Ag();
                ag[id].fed = prompt;
                sched.set_next_token(id, toks[(prompt + id * 7) % toks.size()]); // agents diverge at once
            } else {
                id = sched.spawn(0, tn);
                if (id < 0) return;
                ag[id] = Ag();
                ag[id].offset = (int) ((size_t) id * 131 % (toks.size() - prompt - 1));
                sched.set_next_token(id, toks[ag[id].offset]);
            }
            ag[id].alive = true;
            ag[id].left = burst_d(rng);
        };
        for (int i = 0; i < N; ++i) start_agent(t);
        const double t_start = now();
        double sum_run = 0, sum_ready = 0, sum_wait = 0, sum_res = 0;
        long steps = 0, tokens = 0, generated = 0, restarts = 0;
        std::vector<double> lat;
        std::vector<int32_t> next;
        while ((t = now()) - t_start < seconds) {
            while (!timers.empty() && timers.top().first <= t) {
                const int id = timers.top().second;
                timers.pop();
                if (ag[id].alive) sched.wake(id, t), ag[id].left = burst_d(rng);
            }
            const double ts = now();
            const std::vector<int> ran = sched.step(ts, &next);
            if (ran.empty()) {
                // nothing can run: sleep until the next tool returns (no polling of the model)
                const double until = timers.empty() ? ts + 0.01 : timers.top().first;
                std::this_thread::sleep_for(std::chrono::duration<double>(std::max(0.0, std::min(until - now(), 0.05))));
                continue;
            }
            const double te = now();
            lat.push_back(te - ts);
            ++steps, tokens += (long) ran.size();
            sum_run += (double) ran.size();
            sum_ready += sched.count(AgentState::READY) + sched.count(AgentState::RUNNING) - (double) ran.size();
            sum_wait += sched.count(AgentState::WAIT_IO);
            sum_res += sched.resident();
            for (size_t i = 0; i < ran.size(); ++i) {
                const int id = ran[i];
                Ag & a = ag[id];
                if (a.fed < prompt) {
                    // prompt evaluation: teacher forced
                    ++a.fed;
                    if (a.fed < prompt) sched.set_next_token(id, toks[a.offset + a.fed]);
                    continue;
                }
                ++generated;
                if (gpu.position(id) >= context - 1) {
                    sched.finish(id, te);
                    a.alive = false;
                    ++restarts;
                    start_agent(te);
                    continue;
                }
                if (--a.left <= 0) {
                    const double w = wait_d(rng);
                    sched.wait_io(id, te, u01(rng) < known ? w : -1);
                    timers.emplace(te + w, id);
                }
            }
        }
        gpu.synchronize();
        const double el = now() - t_start;
        const StateStats s1 = gpu.state_stats();
        std::sort(lat.begin(), lat.end());
        const double mib = 1048576.0;
        printf("%7d | %8.1f %8.1f %8.1f %8.1f | %9.1f %9.1f | %7ld %7ld %7ld %7ld | %9.1f %9.1f %9.1f | %8.1f %8.1f | %s\n", N, sum_run / std::max(1L, steps),
               sum_ready / std::max(1L, steps), sum_wait / std::max(1L, steps), sum_res / std::max(1L, steps), tokens / el, generated / el, s1.evictions - s0.evictions,
               s1.reloads - s0.reloads, sched.stats().stalls, s1.private_copies - s0.private_copies, (s1.bytes_d2h - s0.bytes_d2h) / mib / el,
               (s1.bytes_h2d - s0.bytes_h2d) / mib / el, (gpu.h2d_input_bytes - rows0) / mib / el, lat.empty() ? 0 : lat[lat.size() / 2] * 1e3,
               lat.empty() ? 0 : lat[lat.size() * 95 / 100] * 1e3, gpu_status().c_str());
        fflush(stdout);
        for (int i = 0; i < o.n_slots; ++i)
            if (sched.acb(i).state != AgentState::FREE) gpu.release(i);
        gpu.synchronize();
    }
    printf("\npinned host memory allocated for evicted states: %.2f GiB\n", gpu.state_stats().host_pinned_bytes / 1073741824.0);
    return 0;
}
