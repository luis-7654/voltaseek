// src/ds4/ds4_lane_bands.hpp - the row bands of a GGUF CPU-lane call (cpu_experts_iq): which rows ticket j computes.
//
// A call of ne experts runs its gate / up tickets, then its down tickets; an expert's down waits for all of its gate / up
// rows.  With one band size for every expert the call ends on whichever worker drew the last whole band, and a third of
// the lane's workers share a core with another one: those take about twice as long.  TLLX_LIVE_lane_tail=1 cuts only the
// last expert of a call finely - bands that shrink with the rows left, so every worker runs dry at about the same time -
// and the experts before it coarsely, where a late band is hidden behind the next expert's work.  Every row is its own
// sum whatever band it is in: the same bits.  Pure host arithmetic (tests/ds4_lane_bands_test.cpp).
#pragma once

#include <algorithm>
#include <vector>

namespace maya::ds4 {

struct LaneBands {
    static constexpr int kMax = 1280;   // bands an expert and node (5120 rows by 4)
    int ne = 0, rows = 0;
    int n[2] = {0, 0};                  // bands of an expert before the last [0], of the last [1]
    short at[2][kMax + 1];              // band b is rows [at[b], at[b + 1])

    std::vector<int> counts;
    int jobs() const { return !counts.empty() ? (int) plan.size() : ne > 0 ? (ne - 1) * n[0] + n[1] : 0; }
    int bands(int pos) const { return counts.empty() ? n[pos == ne - 1] : counts[pos]; }
    struct Job {
        int pos, r0, r1;   // the expert's place in the call's order, its rows on a node
    };
    std::vector<Job> plan;
    Job job(int j) const {
        if (!counts.empty()) return plan[j];
        const int w = (ne - 1) * n[0];
        const int k = j >= w, pos = k ? ne - 1 : j / n[0], b = k ? j - w : j - pos * n[0];
        return {pos, at[k][b], at[k][b + 1]};
    }

    // bands of `step` rows, the last one what is left (step raised where it would take more than kMax)
    void even(int k, int step) {
        step = std::max({1, step, (rows + kMax - 1) / kMax});
        int c = 0;
        for (int r = 0; r < rows; r += step) at[k][c++] = (short) r;
        at[k][c] = (short) rows;
        n[k] = c;
    }
    // bands of 1 / (1.25 threads) of the rows left, a multiple of unit in [lo, hi]
    void shrinking(int k, int threads, int unit, int lo, int hi) {
        lo = std::max(lo, (rows + kMax - 1) / kMax);
        lo = (lo + unit - 1) / unit * unit;
        const int share = std::max(1, threads + threads / 4);
        int c = 0;
        for (int r = 0; r < rows;) {
            at[k][c++] = (short) r;
            r += std::max(lo, std::min(hi, (rows - r) / share / unit * unit));
        }
        at[k][c] = (short) rows;
        n[k] = c;
    }
};

// as before: every expert in bands of `step` rows
inline void lane_bands_even(LaneBands& b, int ne, int rows, int step) {
    b.counts.clear();
    b.ne = ne;
    b.rows = rows;
    b.even(0, step);
    b.even(1, step);
}
// TLLX_LIVE_lane_tail: gate / up bands (unit 4) or down bands (unit 8) of a call of ne experts on `threads` a node
inline void lane_bands_tail(LaneBands& b, int ne, int rows, int threads, bool down) {
    b.counts.clear();
    b.ne = ne;
    b.rows = rows;
    b.even(0, ne <= 2 ? 64 : down ? 128 : 96);
    if (down) b.shrinking(1, threads, 8, 16, 128);
    else b.shrinking(1, threads, 4, 8, 96);
}

// Broadwell ns / 256 weights, one core (docs/data/2026-12-23-cpu-rows, rows/neighbour.txt for IQ1_S).
// Extrapolate the second token's increment at larger widths. Aim for 30 us, taper the last expert to 8 us.
inline void lane_bands_cost(LaneBands& b, int type, int cols, int threads, bool down, const int* nt) {
    const int unit = down ? 8 : 4;
    int one, two;
    switch (type) {
        case 16: one = down ? 231 : 234; two = down ? 312 : 337; break;
        case 17: one = down ? 275 : 272; two = down ? 311 : 330; break;
        case 22: one = down ? 249 : 250; two = down ? 299 : 312; break;
        case 19: one = 215; two = 300; break;   // second token estimated as for XXS
        default: return;
    }
    b.plan.clear();
    b.counts.resize(b.ne);
    for (int p = 0; p < b.ne; ++p) {
        const int cost = (one + (two - one) * (nt[p] - 1)) * (cols / 256) * (down ? 1 : 2);
        auto rows = [&](int us) { return std::max(unit, us * 10000 / std::max(1, cost) / unit * unit); };
        const int hi = std::min(down ? 128 : 96, rows(30)), lo = std::min(hi, rows(8));
        const int start = (int) b.plan.size();
        for (int r = 0; r < b.rows;) {
            const int share = (b.rows - r) / std::max(1, threads + threads / 4) / unit * unit;
            const int step = p + 1 == b.ne ? std::max(lo, std::min(hi, share)) : hi;
            const int end = std::min(b.rows, r + step);
            b.plan.push_back({p, r, end});
            r = end;
        }
        b.counts[p] = (int) b.plan.size() - start;
    }
}

inline bool lane_cost_check() {
    const int nt[] = {8, 1, 3};
    LaneBands b;
    for (int type : {16, 17, 19, 22})
        for (int n : {1, 3})
            for (int rows : {7, 1152, 2560, 5120}) {
                lane_bands_even(b, n, rows, 64);
                auto run = [&] {
                    std::vector<int> out(n * rows);
                    for (int j = 0; j < b.jobs(); ++j) {
                        auto t = b.job(j);
                        for (int r = t.r0; r < t.r1; ++r) out[t.pos * rows + r] += r + nt[t.pos];
                    }
                    return out;
                };
                const auto ref = run();
                lane_bands_cost(b, type, rows >= 2560 ? 2304 : 5120, 19, rows >= 2560, nt);
                int j = 0;
                for (int p = 0; p < n; ++p)
                    for (int k = 0; k < b.bands(p); ++k) {
                        if (j >= b.jobs()) return false;
                        const auto t = b.job(j++);
                        if (t.pos != p || t.r0 < 0 || t.r1 <= t.r0 || t.r1 > rows) return false;
                    }
                if (j != b.jobs() || ref != run()) return false;
            }
    return true;
}

}   // namespace maya::ds4
