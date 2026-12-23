#pragma once

// TLLX_LIVE_launch_free=1: while a conversation writes, the thread that launches on a GPU keeps off the CPU lane's CPUs.
//
// The lane's workers are pinned and spin between a round's calls, so their CPUs never look idle. The launch threads may
// run anywhere on their GPU's node. When one wakes, Linux looks for an idle CPU, but on a node this busy it cuts that
// search short (SIS_UTIL) and often leaves the thread where it ran last: behind a lane worker, both waiting in turns.
// Twenty-one one-second samples on the 2 x 14-core box (Dec 23, 2026, writing): GPU 0's launch thread waited 52 ms a
// second for a CPU while CPUs beside the lane's were free. This names those CPUs and keeps the thread on them.

#include <algorithm>
#include <cstddef>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

namespace ds4_launch {

// `node`'s CPUs that no lane worker is pinned to, in order. Fewer than `threads` of them: none (two launch threads on
// one CPU would be worse than where the kernel puts them).
inline std::vector<int> free_cpus(const std::vector<int>& node, const std::vector<std::vector<int>>& lane, int threads) {
    std::vector<int> v;
    for (int c : node) {
        bool taken = false;
        for (const auto& l : lane) taken = taken || std::find(l.begin(), l.end(), c) != l.end();
        if (!taken) v.push_back(c);
    }
    if ((int) v.size() < std::max(1, threads)) v.clear();
    return v;
}

#if defined(__linux__)
// One thread's two places: where it was when first moved, and the CPUs named for it.
class Place {
    cpu_set_t home_, away_;
    pthread_t th_{};
    bool set_ = false, moved_ = false;

public:
    // false: no CPUs named, or the thread's own are not to be read - move() then does nothing
    bool init(pthread_t th, const std::vector<int>& cpus) {
        set_ = moved_ = false;
        if (cpus.empty() || pthread_getaffinity_np(th, sizeof home_, &home_) != 0) return false;
        CPU_ZERO(&away_);
        int n = 0;
        for (int c : cpus)
            if (c >= 0 && c < CPU_SETSIZE && CPU_ISSET(c, &home_)) CPU_SET(c, &away_), ++n;
        th_ = th;
        return set_ = n > 0;
    }
    // A call that changes nothing costs a compare. Any thread may make it.
    void move(bool away) {
        if (!set_ || away == moved_) return;
        if (pthread_setaffinity_np(th_, sizeof home_, away ? &away_ : &home_) == 0) moved_ = away;
    }
    bool moved() const { return moved_; }
};
#endif

}  // namespace ds4_launch
