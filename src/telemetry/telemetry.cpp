#include "housho/telemetry.h"

#include <nvml.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>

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
    if (nvmlDeviceGetUtilizationRates(d, &u) == NVML_SUCCESS) m.util_percent = u.gpu;
    unsigned v = 0;
    if (nvmlDeviceGetTemperature(d, NVML_TEMPERATURE_GPU, &v) == NVML_SUCCESS) m.temperature_c = v;
    if (nvmlDeviceGetClockInfo(d, NVML_CLOCK_SM, &v) == NVML_SUCCESS) m.sm_clock_mhz = v;
    unsigned long long reasons = 0;
    if (nvmlDeviceGetCurrentClocksThrottleReasons(d, &reasons) == NVML_SUCCESS) {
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
