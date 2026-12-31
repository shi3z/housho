// Sleep Mode Controller (7-state preemptible autonomous background learning daemon):
//   States: ACTIVE | IDLE | REFLECTING | RUMINATING | MEDITATING | DREAMING | VALIDATING
//
// Invariants:
//   - Shares the existing Scheduler (NEVER loads a second copy of model weights).
//   - User request arrival IMMEDIATELY preempts any active background inference (sched.cancel(bg_ctx))
//     and transitions to ACTIVE so user latency is never degraded.
//   - Hard resource budgets: VRAM ratio, KV pool ratio, max tokens/run, max wall seconds/run,
//     daily token cap, GPU utilization/power cap (via GpuMonitor).
//   - Anti-self-ingestion: all background logs carry origin="background" and are skipped by learning scans.
//   - Async post-session reflection queue so user replies never block waiting for reflection.
#pragma once

#include "housho/brain.h"
#include "housho/episodic.h"
#include "housho/scheduler.h"
#include "housho/skills.h"
#include "housho/telemetry.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace housho {

enum class SleepState : uint8_t {
    Active,
    Idle,
    Reflecting,
    Ruminating,
    Meditating,
    Dreaming,
    Validating
};

const char * to_string(SleepState s);

struct SleepConfig {
    bool enabled = false;                // master toggle (default OFF)
    double reflect_idle_s = 60.0;        // 60s idle -> Reflect
    double ruminate_idle_s = 300.0;      // 5m idle -> Ruminate
    double meditate_idle_s = 900.0;      // 15m idle -> Meditate
    double dream_idle_s = 1800.0;        // 30m idle -> Dream
    double validate_idle_s = 3600.0;     // 60m idle -> Validate
    // Resource caps (checked before and during background cycles)
    double max_vram_ratio = 0.85;
    double max_kv_ratio = 0.70;
    double max_gpu_util_pct = 50.0;      // yield if another process is using >50% GPU
    double max_gpu_power_w = 260.0;
    int    max_tokens_per_run = 800;
    double max_run_seconds = 30.0;
    long   max_daily_tokens = 20000;
    int    max_dreams_per_sleep = 2;     // per-sleep-session cap (reset on wake/user request)
    int    poll_interval_ms = 200;
};

struct AsyncReflectJob {
    std::string user_id = "default";
    std::string session_id;
    std::string project;
    std::string hardware;
    std::string model;
    std::string transcript_summary;
};

struct SleepTelemetry {
    SleepState state = SleepState::Idle;
    bool enabled = false;
    bool paused = false;
    int  active_user_requests = 0;
    double idle_s = 0.0;
    uint64_t reflect_runs = 0, ruminate_runs = 0, meditate_runs = 0, dream_runs = 0, validate_runs = 0;
    uint64_t preemptions = 0;
    double last_preempt_ms = 0.0;
    long reflect_tokens = 0;
    long bg_tokens_total = 0;
    long bg_tokens_today = 0;
    double bg_inference_s = 0.0;
    size_t pending_reflect_jobs = 0;
    std::string last_action;
    std::string last_skip_reason;
};

class SleepController {
public:
    using BgRunner = std::function<long(SleepState phase, const std::atomic<bool> & cancel, std::string * summary)>;

    SleepController(Scheduler * sched, GpuMonitor * gpu, SleepConfig cfg = {});
    ~SleepController();

    void start(BgRunner runner);
    void stop();

    // Called at start/end of EVERY user request (/v1/chat/completions or /v1/sessions) for instant preemption.
    void on_user_request_start();
    void on_user_request_end();

    // Register currently active background Scheduler context so on_user_request_start() cancels it immediately.
    void set_active_bg_ctx(CtxId ctx);

    // Async reflect queue (non-blocking for user responses)
    void enqueue_reflect(AsyncReflectJob job);
    bool pop_reflect(AsyncReflectJob * out);
    void record_reflect_tokens(long n);

    // Manual commands (/sleep, /wake)
    void force_sleep(SleepState target = SleepState::Idle);
    void force_wake();

    // Budget check helper (checks GPU util/power/VRAM/KV/daily cap)
    bool within_budget(std::string * reason = nullptr) const;

    SleepState state() const { return state_.load(); }
    bool cancelled() const { return cancel_bg_.load(); }
    SleepTelemetry telemetry() const;
    const SleepConfig & config() const { return cfg_; }

private:
    void loop();
    void maybe_reset_daily_budget();

    Scheduler * sched_ = nullptr;
    GpuMonitor * gpu_ = nullptr;
    SleepConfig cfg_;
    BgRunner runner_;

    std::atomic<bool> running_{false};
    std::atomic<bool> paused_{false};
    std::atomic<bool> cancel_bg_{false};
    std::atomic<SleepState> state_{SleepState::Idle};
    std::atomic<int> active_users_{0};
    std::atomic<CtxId> active_bg_ctx_{-1};
    std::atomic<int64_t> last_user_ms_{0};

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::thread th_;
    std::deque<AsyncReflectJob> reflect_q_;
    SleepState forced_phase_ = SleepState::Idle;
    bool has_forced_phase_ = false;
    int64_t last_run_ms_[7] = {};
    int64_t budget_day_ = 0;
    int64_t kv_total_ = 0;

    // Telemetry counters (guarded by mu_ or atomic)
    uint64_t reflect_runs_ = 0, ruminate_runs_ = 0, meditate_runs_ = 0, dream_runs_ = 0, validate_runs_ = 0;
    int dreams_this_sleep_ = 0;
    uint64_t preemptions_ = 0;
    double last_preempt_ms_ = 0.0;
    long reflect_tokens_ = 0, bg_tokens_total_ = 0, bg_tokens_today_ = 0;
    double bg_inference_s_ = 0.0;
    std::string last_action_, last_skip_reason_;
};

}  // namespace housho
