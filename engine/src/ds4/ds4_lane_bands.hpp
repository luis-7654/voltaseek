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

namespace maya::ds4 {

struct LaneBands {
    static constexpr int kMax = 1280;   // bands an expert and node (5120 rows by 4)
    int ne = 0, rows = 0;
    int n[2] = {0, 0};                  // bands of an expert before the last [0], of the last [1]
    short at[2][kMax + 1];              // band b is rows [at[b], at[b + 1])

    int jobs() const { return ne > 0 ? (ne - 1) * n[0] + n[1] : 0; }
    int bands(int pos) const { return n[pos == ne - 1]; }
    struct Job {
        int pos, r0, r1;   // the expert's place in the call's order, its rows on a node
    };
    Job job(int j) const {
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
    b.ne = ne;
    b.rows = rows;
    b.even(0, step);
    b.even(1, step);
}
// TLLX_LIVE_lane_tail: gate / up bands (unit 4) or down bands (unit 8) of a call of ne experts on `threads` a node
inline void lane_bands_tail(LaneBands& b, int ne, int rows, int threads, bool down) {
    b.ne = ne;
    b.rows = rows;
    b.even(0, ne <= 2 ? 64 : down ? 128 : 96);
    if (down) b.shrinking(1, threads, 8, 16, 128);
    else b.shrinking(1, threads, 4, 8, 96);
}

}   // namespace maya::ds4
