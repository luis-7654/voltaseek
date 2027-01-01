// src/ds4/ds4_multi_attn.hpp - maya-ds4 --parallel, DS4_MULTI_ATTN: a multi step's attention for all its rows in one
// launch a step instead of one a conversation.  A run is one conversation's consecutive rows (a decoded token, a verify
// window, a drafter block); attn_core gives each run the window buffer alone (its ring's win rows, then its own rows),
// here every run has its block of one shared buffer, side by side, so one launch serves all the rows, each reading its
// own run's block.  The layout and the launches' spans alone, no model and no GPU (tests/ds4_multi_attn_plan_test.cpp).
#pragma once

#include <algorithm>
#include <cstdint>

namespace maya::ds4 {

constexpr int kMaRows = 48;   // a multi step's rows at most (kWin)

struct MaRun {
    int seq = 0, r0 = 0, n = 0;   // the conversation, its first row, its rows
    int64_t p0 = 0;               // its first row's position (row r0 + i at p0 + i)
    int e0 = 0;                   // its block's first row in the shared buffer: win ring rows, then its n rows
};

struct MaPlan {
    int nrun = 0, T = 0, rows = 0;   // the runs, the step's rows, the shared buffer's rows in use
    // The full verification window owns candidate counts, ring backups and compressor snapshots.
    // Q, KV and the shared attention buffer start at zero even for the second half.
    int first_row = 0, first_run = 0;
    int original(int row) const { return first_row + row; }
    int snapshot(int run_index) const { return first_run + run_index; }
    MaRun run[kMaRows];
    int row_run[kMaRows] = {};   // row t's run
    int pos[kMaRows] = {};       // row t's position: its run's p0 + its index in the run (attn_core's p0 + t)
    int dst[kMaRows] = {};       // row t's own KV row in the shared buffer (its block's row win + its index)
    // row t's window rows in the shared buffer (sparse_attn's AttnRows win0 / nwin): attn_core's for the row, moved to
    // its run's block
    int win0[kMaRows] = {}, nwin[kMaRows] = {};
};

// the plan of a step's T rows - row t conversation rseq[t] at position rpos[t], a run each conversation's consecutive
// rows - for a window of `win` rows.  A drafter block's rows (mtp) see the ring's rows as they lie (the first
// min(win, p0)) and their block through the selection.  false: T not 1 .. kMaRows, win < 1, or a conversation in two
// runs (its rows apart: one run's ring writes would then come before the other's reads)
inline bool ma_plan(const int* rseq, const int64_t* rpos, int T, int win, bool mtp, MaPlan& p) {
    p = MaPlan{};
    if (T < 1 || T > kMaRows || win < 1) return false;
    p.T = T;
    int e = 0;
    for (int t = 0; t < T;) {
        int u = t + 1;
        while (u < T && rseq[u] == rseq[t]) ++u;
        for (int k = 0; k < p.nrun; ++k)
            if (p.run[k].seq == rseq[t]) return false;
        MaRun& r = p.run[p.nrun];
        r.seq = rseq[t];
        r.r0 = t;
        r.n = u - t;
        r.p0 = rpos[t];
        r.e0 = e;
        for (int i = 0; i < r.n; ++i) {
            const int row = t + i;
            p.row_run[row] = p.nrun;
            p.pos[row] = (int) (r.p0 + i);
            p.dst[row] = e + win + i;
            if (mtp) {
                p.win0[row] = e;
                p.nwin[row] = (int) std::min<int64_t>(win, r.p0);
            } else {   // (attn_core: ext row of position max(0, p - win + 1), up to the row's own)
                const int first = (int) std::max<int64_t>(win - r.p0, i + 1);
                p.win0[row] = e + first;
                p.nwin[row] = win + i - first + 1;
            }
        }
        e += win + r.n;
        ++p.nrun;
        t = u;
    }
    p.rows = e;
    return true;
}

// Exactly three independent runs, cut at either boundary. Plan only the two-run half.
// The same immutable layout serves both ranks and every layer of this step.
inline bool ma_triple(const int* seq, const int64_t* pos, int rows, int cut, int win, MaPlan& p) {
    if (rows < 3 || rows > kMaRows || cut <= 0 || cut >= rows || seq[cut] == seq[cut - 1]) return false;
    const bool second = seq[0] == seq[cut - 1];
    const int first = second ? cut : 0, n = second ? rows - cut : cut;
    if (seq[first] == seq[first + n - 1]) return false;  // ordinary pair
    if (!ma_plan(seq + first, pos + first, n, win, false, p) || p.nrun != 2) return false;
    const int single = second ? seq[0] : seq[cut];
    if (single == p.run[0].seq || single == p.run[1].seq) return false;
    for (int t = second ? 0 : cut; t < (second ? cut : rows); ++t)
        if (seq[t] != single) return false;
    p.first_row = first;
    p.first_run = second ? 1 : 0;
    return true;
}

// Generalized multi-run half planner (Wave 20): plans side 0 ([0, cut)) or side 1 ([cut, rows))
// whenever that half holds >= 2 independent runs and no conversation crosses `cut`.
inline bool ma_half(const int* seq, const int64_t* pos, int rows, int cut, int win, int side, MaPlan& p) {
    if (rows < 3 || rows > kMaRows || cut <= 0 || cut >= rows || seq[cut] == seq[cut - 1]) return false;
    const int first = side ? cut : 0, n = side ? rows - cut : cut;
    if (!ma_plan(seq + first, pos + first, n, win, false, p) || p.nrun < 2) return false;
    const int o_lo = side ? 0 : cut, o_hi = side ? cut : rows;
    for (int t = o_lo; t < o_hi; ++t)
        for (int k = 0; k < p.nrun; ++k)
            if (seq[t] == p.run[k].seq) return false;
    p.first_row = first;
    int prior_runs = 0;
    if (side) {
        prior_runs = 1;
        for (int i = 1; i < cut; ++i) prior_runs += seq[i] != seq[i - 1];
    }
    p.first_run = prior_runs;
    return true;
}

// the shared buffer's rows a step of up to kMaRows rows can take (each row a run of its own)
constexpr int ma_rows_max(int win) { return kMaRows * (win + 1); }
constexpr int ma_rows_cap(int win, int cap, int seqs = 0) {
    return seqs > 0 ? std::min(cap, seqs) * win + cap : cap * (win + 1);
}

// a sparse-attention launch's runs: run0 .. run0 + nrun - 1, rows r0 .. r0 + n - 1, all of class cls
struct MaSpan {
    int run0 = 0, nrun = 0, r0 = 0, n = 0, cls = 0;
};

// the step's runs in launches: consecutive runs of the same class (cls[k], run k's) together while their rows fit in
// max_rows; class 0 (the kernels attn_core runs for that run take no shared launch), and a run longer than max_rows,
// a launch a run (class 0).  Returns the spans (at most p.nrun)
inline int ma_spans(const MaPlan& p, const int* cls, int max_rows, MaSpan* out) {
    int ns = 0;
    for (int k = 0; k < p.nrun; ++k) {
        const MaRun& r = p.run[k];
        if (ns > 0) {
            MaSpan& b = out[ns - 1];
            if (cls[k] != 0 && b.cls == cls[k] && b.n + r.n <= max_rows) {
                ++b.nrun;
                b.n += r.n;
                continue;
            }
        }
        MaSpan& s = out[ns++];
        s.run0 = k;
        s.nrun = 1;
        s.r0 = r.r0;
        s.n = r.n;
        s.cls = r.n <= max_rows ? cls[k] : 0;
    }
    return ns;
}

}  // namespace maya::ds4
