// Telemetry: GPU memory through NVML, sampled by a background thread, and small helpers for latency statistics.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <thread>
#include <vector>

namespace housho {

// Device-wide numbers as NVML reports them. `process_used` is this process only (0 when NVML cannot attribute it).
struct GpuMemory {
    uint64_t total = 0, used = 0, process_used = 0;
    unsigned util_percent = 0;
    unsigned temperature_c = 0;
    unsigned sm_clock_mhz = 0;
    bool     throttled = false;      // any clock throttle reason active (thermal or power)
    unsigned mem_clock_mhz = 0;
    unsigned power_mw = 0;
    unsigned mem_util_percent = 0;   // share of time the memory controller was busy (NVML "memory utilization")
    unsigned long long throttle_reasons = 0;   // NVML bit mask, see throttle_reason_names()
};

// "sw_thermal|sw_power" etc. for an NVML clocks-throttle-reasons mask; "none" for 0 or idle only.
std::string throttle_reason_names(unsigned long long mask);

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
    // since the last reset_peak(): hottest reading, slowest SM clock, share of samples with a throttle reason active
    unsigned max_temperature() const { return max_temp_.load(); }
    unsigned min_sm_clock() const { return min_clock_.load(); }
    double throttled_fraction() const;

    // Time series: one CSV row every `period_ms` with temperature, SM and memory clock, power, throttle reasons,
    // memory in use and, when `tokens` is given, the decode throughput since the previous row (tokens() must
    // return a monotonically increasing count of generated tokens). Stops with stop_log() or the destructor.
    void start_log(const std::string & csv_path, int period_ms = 200, std::function<uint64_t()> tokens = nullptr);
    void stop_log();

private:
    bool ok_ = false;
    void * dev_ = nullptr;
    std::thread th_;
    std::atomic<bool> run_{false};
    std::atomic<uint64_t> peak_{0};
    std::atomic<uint64_t> util_sum_{0}, util_n_{0}, throttled_n_{0};
    std::atomic<unsigned> max_temp_{0}, min_clock_{0};
    std::thread log_th_;
    std::atomic<bool> log_run_{false};
};

double percentile(std::vector<float> v, double p);

}  // namespace housho
