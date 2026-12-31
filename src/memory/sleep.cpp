#include "housho/sleep.h"

#include <algorithm>
#include <chrono>

namespace housho {

namespace {

int64_t sl_now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

int64_t utc_day() { return sl_now_ms() / (86400LL * 1000LL); }

}  // namespace

const char * to_string(SleepState s) {
    switch (s) {
        case SleepState::Active:     return "ACTIVE";
        case SleepState::Idle:       return "IDLE";
        case SleepState::Reflecting: return "REFLECTING";
        case SleepState::Ruminating: return "RUMINATING";
        case SleepState::Meditating: return "MEDITATING";
        case SleepState::Dreaming:   return "DREAMING";
        case SleepState::Validating: return "VALIDATING";
    }
    return "IDLE";
}

SleepController::SleepController(Scheduler * sched, GpuMonitor * gpu, SleepConfig cfg)
    : sched_(sched), gpu_(gpu), cfg_(cfg) {
    last_user_ms_.store(sl_now_ms());
    budget_day_ = utc_day();
    if (sched_) kv_total_ = sched_->stats().kv_free;
}

SleepController::~SleepController() { stop(); }

void SleepController::start(BgRunner runner) {
    if (running_.exchange(true)) return;
    runner_ = std::move(runner);
    th_ = std::thread([this] { loop(); });
}

void SleepController::stop() {
    if (!running_.exchange(false)) return;
    cancel_bg_.store(true);
    const CtxId c = active_bg_ctx_.load();
    if (c >= 0 && sched_) sched_->cancel(c);
    cv_.notify_all();
    if (th_.joinable()) th_.join();
}

void SleepController::on_user_request_start() {
    const auto t0 = std::chrono::steady_clock::now();
    const int n = active_users_.fetch_add(1) + 1;
    last_user_ms_.store(sl_now_ms());
    const SleepState prev = state_.load();
    if (prev != SleepState::Active && prev != SleepState::Idle) {
        cancel_bg_.store(true);
        const CtxId c = active_bg_ctx_.load();
        if (c >= 0 && sched_) sched_->cancel(c);
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        dreams_this_sleep_ = 0;
        if (prev != SleepState::Active && prev != SleepState::Idle) {
            preemptions_++;
            last_preempt_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            last_action_ = std::string("preempted ") + to_string(prev) + " for user request";
        }
    }
    if (n > 0) state_.store(SleepState::Active);
    cv_.notify_all();
}

void SleepController::on_user_request_end() {
    last_user_ms_.store(sl_now_ms());
    if (active_users_.fetch_sub(1) <= 1) {
        active_users_.store(0);
        if (state_.load() == SleepState::Active) state_.store(SleepState::Idle);
        cv_.notify_all();
    }
}

void SleepController::set_active_bg_ctx(CtxId ctx) {
    active_bg_ctx_.store(ctx);
    if (ctx >= 0 && cancel_bg_.load() && sched_) sched_->cancel(ctx);
}

void SleepController::enqueue_reflect(AsyncReflectJob job) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (reflect_q_.size() < 64) reflect_q_.push_back(std::move(job));
    }
    cv_.notify_all();
}

bool SleepController::pop_reflect(AsyncReflectJob * out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (reflect_q_.empty()) return false;
    if (out) *out = std::move(reflect_q_.front());
    reflect_q_.pop_front();
    return true;
}

void SleepController::record_reflect_tokens(long n) {
    std::lock_guard<std::mutex> lk(mu_);
    reflect_tokens_ += n;
}

void SleepController::force_sleep(SleepState target) {
    paused_.store(false);
    cancel_bg_.store(false);
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (target != SleepState::Active && target != SleepState::Idle) {
            forced_phase_ = target;
            has_forced_phase_ = true;
        }
    }
    cv_.notify_all();
}

void SleepController::force_wake() {
    paused_.store(true);
    cancel_bg_.store(true);
    const CtxId c = active_bg_ctx_.load();
    if (c >= 0 && sched_) sched_->cancel(c);
    if (active_users_.load() == 0) state_.store(SleepState::Idle);
    {
        std::lock_guard<std::mutex> lk(mu_);
        dreams_this_sleep_ = 0;
        has_forced_phase_ = false;
        last_action_ = "woken by /wake";
    }
    cv_.notify_all();
}

void SleepController::maybe_reset_daily_budget() {
    const int64_t today = utc_day();
    if (today != budget_day_) {
        budget_day_ = today;
        bg_tokens_today_ = 0;
    }
}

bool SleepController::within_budget(std::string * reason) const {
    if (active_users_.load() > 0) {
        if (reason) *reason = "user request active";
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (bg_tokens_today_ >= cfg_.max_daily_tokens) {
            if (reason) *reason = "daily background token cap reached";
            return false;
        }
    }
    if (gpu_) {
        const GpuMemory g = gpu_->read();
        if (g.total > 0 && (double) g.used / (double) g.total > cfg_.max_vram_ratio) {
            if (reason) *reason = "GPU VRAM usage above budget";
            return false;
        }
        if ((double) g.util_percent > cfg_.max_gpu_util_pct) {
            if (reason) *reason = "GPU utilization above budget (shared workload)";
            return false;
        }
        if (g.power_mw / 1000.0 > cfg_.max_gpu_power_w) {
            if (reason) *reason = "GPU power above budget";
            return false;
        }
    }
    if (sched_ && kv_total_ > 0) {
        const Stats st = sched_->stats();
        const int64_t kv_used = std::max<int64_t>(0, kv_total_ - st.kv_free);
        if ((double) kv_used / (double) kv_total_ > cfg_.max_kv_ratio) {
            if (reason) *reason = "KV cache usage above budget";
            return false;
        }
    }
    return true;
}

SleepTelemetry SleepController::telemetry() const {
    std::lock_guard<std::mutex> lk(mu_);
    SleepTelemetry t;
    t.state = state_.load();
    t.enabled = cfg_.enabled;
    t.paused = paused_.load();
    t.active_user_requests = active_users_.load();
    t.idle_s = t.active_user_requests > 0 ? 0.0 : std::max(0.0, (double) (sl_now_ms() - last_user_ms_.load()) / 1000.0);
    t.reflect_runs = reflect_runs_;
    t.ruminate_runs = ruminate_runs_;
    t.meditate_runs = meditate_runs_;
    t.dream_runs = dream_runs_;
    t.validate_runs = validate_runs_;
    t.preemptions = preemptions_;
    t.last_preempt_ms = last_preempt_ms_;
    t.reflect_tokens = reflect_tokens_;
    t.bg_tokens_total = bg_tokens_total_;
    t.bg_tokens_today = bg_tokens_today_;
    t.bg_inference_s = bg_inference_s_;
    t.pending_reflect_jobs = reflect_q_.size();
    t.last_action = last_action_;
    t.last_skip_reason = last_skip_reason_;
    return t;
}

void SleepController::loop() {
    while (running_.load()) {
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait_for(lk, std::chrono::milliseconds(std::max(10, cfg_.poll_interval_ms)), [this] {
                return !running_.load() || has_forced_phase_ || !reflect_q_.empty();
            });
        }
        if (!running_.load()) break;
        if (!cfg_.enabled || paused_.load() || active_users_.load() > 0) continue;

        SleepState next_phase = SleepState::Idle;
        bool forced = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            maybe_reset_daily_budget();
            const int64_t now = sl_now_ms();
            const double idle_s = (double) (now - last_user_ms_.load()) / 1000.0;
            if (has_forced_phase_) {
                next_phase = forced_phase_;
                has_forced_phase_ = false;
                forced = true;
            } else if (!reflect_q_.empty()) {
                next_phase = SleepState::Reflecting;
            } else {
                auto due = [&](SleepState st, double thresh_s) {
                    const int idx = (int) st;
                    return idle_s >= thresh_s && (double) (now - last_run_ms_[idx]) / 1000.0 >= thresh_s;
                };
                if (due(SleepState::Reflecting, cfg_.reflect_idle_s)) next_phase = SleepState::Reflecting;
                else if (due(SleepState::Ruminating, cfg_.ruminate_idle_s)) next_phase = SleepState::Ruminating;
                else if (due(SleepState::Meditating, cfg_.meditate_idle_s)) next_phase = SleepState::Meditating;
                else if (due(SleepState::Dreaming, cfg_.dream_idle_s) &&
                         (cfg_.max_dreams_per_sleep <= 0 || dreams_this_sleep_ < cfg_.max_dreams_per_sleep)) next_phase = SleepState::Dreaming;
                else if (due(SleepState::Validating, cfg_.validate_idle_s)) next_phase = SleepState::Validating;
            }
        }
        if (next_phase == SleepState::Idle) continue;

        std::string skip;
        if (!forced && !within_budget(&skip)) {
            std::lock_guard<std::mutex> lk(mu_);
            last_skip_reason_ = skip;
            continue;
        }

        cancel_bg_.store(false);
        state_.store(next_phase);
        const auto t0 = std::chrono::steady_clock::now();
        long toks = 0;
        std::string summary;
        try {
            if (runner_) toks = runner_(next_phase, cancel_bg_, &summary);
        } catch (const std::exception & e) {
            summary = std::string("error: ") + e.what();
        }
        active_bg_ctx_.store(-1);
        const double dur_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        {
            std::lock_guard<std::mutex> lk(mu_);
            last_run_ms_[(int) next_phase] = sl_now_ms();
            bg_tokens_total_ += toks;
            bg_tokens_today_ += toks;
            bg_inference_s_ += dur_s;
            if (next_phase == SleepState::Reflecting) { reflect_runs_++; reflect_tokens_ += toks; }
            else if (next_phase == SleepState::Ruminating) ruminate_runs_++;
            else if (next_phase == SleepState::Meditating) meditate_runs_++;
            else if (next_phase == SleepState::Dreaming) { dream_runs_++; dreams_this_sleep_++; }
            else if (next_phase == SleepState::Validating) validate_runs_++;
            last_action_ = std::string(to_string(next_phase)) + ": " + (summary.empty() ? "ok" : summary);
            last_skip_reason_.clear();
        }
        if (active_users_.load() == 0) state_.store(SleepState::Idle);
    }
}

}  // namespace housho
