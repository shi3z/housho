// Telemetry: GPU memory through NVML, sampled by a background thread, and small helpers for latency statistics.
#pragma once

#include <atomic>
#include <cstdint>
#include <thread>
#include <vector>

namespace housho {

// Device-wide numbers as NVML reports them. `process_used` is this process only (0 when NVML cannot attribute it).
struct GpuMemory {
    uint64_t total = 0, used = 0, process_used = 0;
    unsigned util_percent = 0;
};

class GpuMonitor {
public:
    explicit GpuMonitor(int device = 0);
    ~GpuMonitor();
    bool ok() const { return ok_; }
    GpuMemory read() const;

    // peak tracking: a thread polls every `period_ms`
    void start(int period_ms = 50);
    void reset_peak();
    uint64_t peak_process_used() const { return peak_.load(); }
    double mean_util() const;

private:
    bool ok_ = false;
    void * dev_ = nullptr;
    std::thread th_;
    std::atomic<bool> run_{false};
    std::atomic<uint64_t> peak_{0};
    std::atomic<uint64_t> util_sum_{0}, util_n_{0};
};

double percentile(std::vector<float> v, double p);

}  // namespace housho
