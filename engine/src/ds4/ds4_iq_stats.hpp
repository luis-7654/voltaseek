#pragma once
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <type_traits>

// Decode only. Each pool runs every ticket once. Each ticket has one writer;
// the service thread reads the records only after all pool joins.
namespace ds4_iq_stats {
inline bool selected(int every) {
    if (!every) return false;
    static thread_local uint32_t seed = 0x4ab983f1;
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return seed % every == 0; // avoid locking sampling to a fixed layer
}
inline long long ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
enum Phase { XQ, GU, HQ, DOWN, SUM, SKIP };
struct alignas(64) Ticket {
    long long start, ready, end;
    Phase phase;
    void begin(Phase p) { phase = p; start = ns(); }
    void run() { ready = ns(); }
    void done() { end = ns(); }
};
struct Totals {
    long long work[5]{}, wait[5]{};
    int jobs = 0;
    void add(const Ticket& t) {
        if (t.phase == SKIP) return;
        ++jobs;
        work[t.phase] += t.end - t.ready;
        wait[t.phase] += t.ready - t.start;
    }
};
struct Sample {
    std::vector<Ticket> records;
    int nodes, stride;
    bool detail = false;
    int hist[9]{}, singles = 0, sums = 0, gu = 0, down = 0;
    bool packed = false;
    void width(int n) { if (n > 0) ++hist[n < 8 ? n : 8]; }
    double enter, leave;
    void reserve_rows(int nh, int n) {
        nodes = nh;
        stride = n;
        records.resize((size_t) nh * n);
    }
    Ticket* row(int x) { return records.data() + (size_t) x * stride; }
    void report(int layer, int slots, int ne, double start, double stop) {
        if (!nodes) {
            std::fprintf(stderr, "ds4: iq_uncovered layer=%d slots=%d\n", layer, slots);
            return;
        }
        // Wall times appear once. Worker intervals overlap and include scheduling delays.
        std::fprintf(stderr, "ds4: iq_wall layer=%d slots=%d ne=%d nodes=%d prep_us=%.3f pool_us=%.3f post_us=%.3f\n",
                     layer, slots, ne, nodes, (enter-start)*1e3, (leave-enter)*1e3, (stop-leave)*1e3);
        if (detail)
            std::fprintf(stderr, "ds4: lane_iq layer=%d nt1_8=%d,%d,%d,%d,%d,%d,%d,%d gu=%d down=%d packed=%d singles=%d sum=%d\n",
                         layer, hist[1], hist[2], hist[3], hist[4], hist[5], hist[6], hist[7], hist[8],
                         gu, down, (int) packed, singles, sums);
        for (int x = 0; x < nodes; ++x) {
            Totals t;
            for (int j = 0; j < stride; ++j) t.add(row(x)[j]);
            if (detail) std::fprintf(stderr, "ds4: lane_sum node=%d sum_ns=%lld wait_sum_ns=%lld\n", x, t.work[SUM], t.wait[SUM]);
            std::fprintf(stderr, "ds4: iq_node node=%d jobs=%d xq_ns=%lld gu_ns=%lld hq_ns=%lld down_ns=%lld "
                         "wait_x_ns=%lld wait_gu_ns=%lld wait_h_ns=%lld\n", x, t.jobs, t.work[XQ], t.work[GU],
                         t.work[HQ], t.work[DOWN], t.wait[GU], t.wait[HQ], t.wait[DOWN]);
        }
    }
};
} // namespace ds4_iq_stats
