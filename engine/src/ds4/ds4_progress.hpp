#pragma once
#include <atomic>
#include <cstdint>

namespace ds4_progress {
// A whole number of tag rings keeps slot, staging parity and split halves
// consecutive. The gap only makes GPU self-answer throttling conservative.
constexpr uint64_t lane_period = 0xffffff00ull;
constexpr unsigned wire(uint64_t generation) {
    return generation ? unsigned((generation - 1) % lane_period + 1) : 0;
}
inline bool retired(const std::atomic<uint64_t>& service, uint64_t target) {
    return service.load(std::memory_order_acquire) >= target;
}

}  // namespace ds4_progress
