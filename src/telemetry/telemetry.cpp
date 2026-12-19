#include "housho/telemetry.h"

#include <nvml.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>

namespace housho {

GpuMonitor::GpuMonitor(int device) {
    if (nvmlInit_v2() != NVML_SUCCESS) return;
    nvmlDevice_t d;
    if (nvmlDeviceGetHandleByIndex_v2(device, &d) != NVML_SUCCESS) return;
    dev_ = d;
    ok_ = true;
}

GpuMonitor::~GpuMonitor() {
    run_ = false;
    if (th_.joinable()) th_.join();
    stop_log();
    if (ok_) nvmlShutdown();
}

GpuMemory GpuMonitor::read() const {
    GpuMemory m;
    if (!ok_) return m;
    nvmlDevice_t d = (nvmlDevice_t) dev_;
    nvmlMemory_t mem;
    if (nvmlDeviceGetMemoryInfo(d, &mem) == NVML_SUCCESS) {
        m.total = mem.total;
        m.used = mem.used;
    }
    nvmlUtilization_t u;
    if (nvmlDeviceGetUtilizationRates(d, &u) == NVML_SUCCESS) {
        m.util_percent = u.gpu;
        m.mem_util_percent = u.memory;
    }
    unsigned v = 0;
    if (nvmlDeviceGetTemperature(d, NVML_TEMPERATURE_GPU, &v) == NVML_SUCCESS) m.temperature_c = v;
    if (nvmlDeviceGetClockInfo(d, NVML_CLOCK_SM, &v) == NVML_SUCCESS) m.sm_clock_mhz = v;
    if (nvmlDeviceGetClockInfo(d, NVML_CLOCK_MEM, &v) == NVML_SUCCESS) m.mem_clock_mhz = v;
    if (nvmlDeviceGetPowerUsage(d, &v) == NVML_SUCCESS) m.power_mw = v;
    unsigned long long reasons = 0;
    if (nvmlDeviceGetCurrentClocksThrottleReasons(d, &reasons) == NVML_SUCCESS) {
        m.throttle_reasons = reasons;
        m.throttled = (reasons & ~(unsigned long long) nvmlClocksThrottleReasonGpuIdle) != 0;
    }
    unsigned n = 64;
    nvmlProcessInfo_t procs[64];
    if (nvmlDeviceGetComputeRunningProcesses_v3(d, &n, procs) == NVML_SUCCESS) {
        const unsigned pid = (unsigned) getpid();
        for (unsigned i = 0; i < n; ++i) {
            if (procs[i].pid == pid) m.process_used = procs[i].usedGpuMemory;
        }
    }
    return m;
}

void GpuMonitor::start(int period_ms) {
    if (!ok_ || run_) return;
    run_ = true;
    th_ = std::thread([this, period_ms] {
        while (run_) {
            GpuMemory m = read();
            uint64_t p = peak_.load();
            while (m.process_used > p && !peak_.compare_exchange_weak(p, m.process_used)) {}
            util_sum_ += m.util_percent;
            util_n_ += 1;
            throttled_n_ += m.throttled ? 1 : 0;
            if (m.temperature_c > max_temp_.load()) max_temp_ = m.temperature_c;
            if (m.sm_clock_mhz && (min_clock_.load() == 0 || m.sm_clock_mhz < min_clock_.load())) min_clock_ = m.sm_clock_mhz;
            std::this_thread::sleep_for(std::chrono::milliseconds(period_ms));
        }
    });
}

std::string throttle_reason_names(unsigned long long mask) {
    static const struct { unsigned long long bit; const char * name; } R[] = {
        {nvmlClocksThrottleReasonApplicationsClocksSetting, "app_clocks"}, {nvmlClocksThrottleReasonSwPowerCap, "sw_power_cap"},
        {nvmlClocksThrottleReasonHwSlowdown, "hw_slowdown"},              {nvmlClocksThrottleReasonSyncBoost, "sync_boost"},
        {nvmlClocksThrottleReasonSwThermalSlowdown, "sw_thermal"},        {nvmlClocksThrottleReasonHwThermalSlowdown, "hw_thermal"},
        {nvmlClocksThrottleReasonHwPowerBrakeSlowdown, "hw_power_brake"}, {nvmlClocksThrottleReasonDisplayClockSetting, "display_clock"},
    };
    std::string out;
    for (const auto & r : R) {
        if (mask & r.bit) out += (out.empty() ? "" : "|") + std::string(r.name);
    }
    return out.empty() ? "none" : out;
}

void GpuMonitor::start_log(const std::string & csv_path, int period_ms, std::function<uint64_t()> tokens) {
    if (!ok_ || log_run_) return;
    log_run_ = true;
    log_th_ = std::thread([this, csv_path, period_ms, tokens] {
        FILE * f = fopen(csv_path.c_str(), "w");
        if (!f) return;
        fprintf(f, "t_s,temp_c,sm_clock_mhz,mem_clock_mhz,power_w,gpu_util,mem_util,throttle,vram_used_mib,vram_process_mib,tok_s\n");
        const auto t0 = std::chrono::steady_clock::now();
        auto next = t0;
        uint64_t last_tok = tokens ? tokens() : 0;
        double last_t = 0;
        while (log_run_) {
            next += std::chrono::milliseconds(period_ms);
            std::this_thread::sleep_until(next);
            const GpuMemory m = read();
            const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const uint64_t tok = tokens ? tokens() : 0;
            fprintf(f, "%.3f,%u,%u,%u,%.1f,%u,%u,%s,%.0f,%.0f,%.1f\n", t, m.temperature_c, m.sm_clock_mhz, m.mem_clock_mhz, m.power_mw / 1000.0, m.util_percent,
                    m.mem_util_percent, throttle_reason_names(m.throttle_reasons).c_str(), m.used / 1048576.0, m.process_used / 1048576.0,
                    (double) (tok - last_tok) / std::max(1e-6, t - last_t));
            last_tok = tok;
            last_t = t;
        }
        fclose(f);
    });
}

void GpuMonitor::stop_log() {
    log_run_ = false;
    if (log_th_.joinable()) log_th_.join();
}

void GpuMonitor::reset_peak() {
    peak_ = 0;
    util_sum_ = 0;
    util_n_ = 0;
    throttled_n_ = 0;
    max_temp_ = 0;
    min_clock_ = 0;
}

double GpuMonitor::throttled_fraction() const {
    const uint64_t n = util_n_.load();
    return n ? (double) throttled_n_.load() / n : 0.0;
}

double GpuMonitor::mean_util() const {
    const uint64_t n = util_n_.load();
    return n ? (double) util_sum_.load() / n : 0.0;
}

double percentile(std::vector<float> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const double x = p * (v.size() - 1);
    const size_t i = (size_t) x;
    const double f = x - i;
    return i + 1 < v.size() ? v[i] * (1 - f) + v[i + 1] * f : v[i];
}

}  // namespace housho
