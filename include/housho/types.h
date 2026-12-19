// Common types of the HOUSHO runtime.
#pragma once

#include <chrono>
#include <cstdint>
#include <vector>

namespace housho {

using Token = int32_t;
using CtxId = int32_t;   // logical execution context (an agent's sequence, or a parked prefix snapshot)

using Clock = std::chrono::steady_clock;

inline double seconds_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

}  // namespace housho
