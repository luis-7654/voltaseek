// Measured verification cost for full DSpark groups (MAYA_DS4_VERIFY_COST).
//
// plan_verify() in ds4_full_draft.hpp prices a layout as "seven fixed rows plus
// the trunk rows". That ratio came from two windows on Dec 20. This model keeps
// it only as a prior and learns the shared round time in milliseconds from the
// rounds the engine actually runs, separately for two and three slots and for
// each pair of pipeline halves (the split the engine derives from the layout).
//
// Nothing here looks at a proposal or a draw. A plan is chosen from earlier
// rounds only, before DSpark samples, so the verifier's rule stays exact.
#pragma once

#include "ds4_full_draft.hpp"
#include "ds4_lane_pipe.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace maya::ds4 {

// The rows of each pipeline half for one layout, as the engine cuts it: the
// two-slot window at its run boundary, the three-slot window at the most even
// run boundary after the optional balance swap (ds4_lane_pipe::VerifyOrder).
struct VerifySplit {
    int a = 0, b = 0;
    int rows() const { return a + b; }
};

inline VerifySplit verify_split(const FullDraft* runs, int n, bool balance) {
    VerifySplit s;
    if (n < 2 || n > 3) return s;
    int lengths[3], seq[16];
    for (int i = 0; i < n; ++i) lengths[i] = runs[i].rows;
    if (balance && n == 3 && lengths[1] > lengths[0] && lengths[1] > lengths[2]) std::swap(lengths[0], lengths[1]);
    int rows = 0;
    for (int i = 0; i < n; ++i) rows += lengths[i];
    if (rows < 2 || rows > 16) return s;
    for (int i = 0, t = 0; i < n; ++i)
        for (int j = 0; j < lengths[i]; ++j) seq[t++] = i;
    const int cut = n == 2 ? lengths[0] : ds4_lane_pipe::cut_multi(rows, seq);
    s.a = cut;
    s.b = rows - cut;
    return s;
}

struct VerifyCost {
    // Priors from the full/adaptive comparison on 660e176 (docs/data/2026-12-20-dspark-full):
    // two thinking slots 82.8 ms at ~6 trunk rows and 119.1 ms at 12, three slots 98.3 ms at
    // ~7.65 and 158.4 ms at 16. Rows follow from tokens/round and acceptance in that table.
    // They seed the regression with prior_weight pseudo-rounds and are forgotten as real
    // rounds arrive.
    static constexpr double kPrior[2][2] = {{46.5, 6.05}, {43.2, 7.2}};
    static constexpr int kMax = 16;
    static constexpr double kForget = 0.995;   // per round, regression and cells
    double prior_weight = 8;
    double rate = 0.125;                      // per-cell exponential average
    double explore = 0.06;                    // optimism for little-seen splits, see estimate()

    struct Cell {
        double ms = 0;
        double n = 0;   // decayed count
    };
    struct Fit {
        // ridge regression ms = c0 + c1 * rows + c2 * |a - b|, decayed sufficient statistics
        double xx[3][3] = {}, xy[3] = {};
        double n = 0;
    };
    Cell cell[2][kMax + 1][kMax + 1];
    Fit fit[2];
    long long observed = 0, rejected = 0;

    static int slot_index(int users) { return users == 2 ? 0 : users == 3 ? 1 : -1; }

    double prior(int users, int rows) const {
        const int u = slot_index(users);
        return u < 0 ? 0 : kPrior[u][0] + kPrior[u][1] * rows;
    }

    // Linear model with the prior as a ridge target (prior_weight pseudo-rounds).
    double regress(int users, const VerifySplit& s) const {
        const int u = slot_index(users);
        if (u < 0) return 0;
        const Fit& f = fit[u];
        const double lam = prior_weight;
        double A[3][3], y[3];
        const double p[3] = {kPrior[u][0], kPrior[u][1], 0.0};
        // Ridge on each coefficient towards p, scaled so an intercept and a slope at a
        // typical 12 rows carry similar weight.
        const double scale[3] = {1.0, 144.0, 16.0};
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) A[i][j] = f.xx[i][j];
            A[i][i] += lam * scale[i];
            y[i] = f.xy[i] + lam * scale[i] * p[i];
        }
        double c[3];
        if (!solve3(A, y, c)) return prior(users, s.rows());
        return c[0] + c[1] * s.rows() + c[2] * std::abs(s.a - s.b);
    }

    // Estimated round time. With optimism > 0 the estimate of a split with few
    // observations is lowered by up to `explore`, so a promising alternative is
    // tried a few times. The choice still depends on past rounds only.
    double estimate(int users, const VerifySplit& s, bool optimism = false) const {
        const int u = slot_index(users);
        if (u < 0 || s.a < 0 || s.b < 0 || s.a > kMax || s.b > kMax) return 0;
        const Cell& c = cell[u][s.a][s.b];
        const double reg = regress(users, s);
        const double w = c.n / (c.n + 4.0);
        double est = w * c.ms + (1 - w) * reg;
        if (optimism) est *= 1.0 - explore / std::sqrt(1.0 + c.n);
        return est;
    }

    // One measured round of this split. Values far from the current estimate
    // (a prompt read or a stall in the same round) are clipped, not dropped.
    void observe(int users, const VerifySplit& s, double ms) {
        const int u = slot_index(users);
        if (u < 0 || s.a < 1 || s.b < 1 || s.a > kMax || s.b > kMax || !(ms > 0) || !std::isfinite(ms)) {
            ++rejected;
            return;
        }
        const double ref = estimate(users, s);
        if (ref > 0) {
            const double lo = 0.5 * ref, hi = 2.0 * ref;
            if (ms < lo || ms > hi) ++rejected;
            ms = std::clamp(ms, lo, hi);
        }
        for (auto& row : cell[u])
            for (auto& x : row) x.n *= kForget;
        Cell& c = cell[u][s.a][s.b];
        c.ms = c.n > 0 ? c.ms + (ms - c.ms) * std::max(rate, 1.0 / (c.n + 1.0)) : ms;
        c.n += 1;
        Fit& f = fit[u];
        const double x[3] = {1.0, (double) s.rows(), (double) std::abs(s.a - s.b)};
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) f.xx[i][j] = f.xx[i][j] * kForget + x[i] * x[j];
            f.xy[i] = f.xy[i] * kForget + x[i] * ms;
        }
        f.n = f.n * kForget + 1;
        ++observed;
    }

    double seen(int users, const VerifySplit& s) const {
        const int u = slot_index(users);
        return u < 0 || s.a > kMax || s.b > kMax ? 0 : cell[u][s.a][s.b].n;
    }

  private:
    static bool solve3(double A[3][3], double y[3], double out[3]) {
        double m[3][4];
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) m[i][j] = A[i][j];
            m[i][3] = y[i];
        }
        for (int c = 0; c < 3; ++c) {
            int p = c;
            for (int r = c + 1; r < 3; ++r)
                if (std::abs(m[r][c]) > std::abs(m[p][c])) p = r;
            if (std::abs(m[p][c]) < 1e-12) return false;
            for (int k = 0; k < 4; ++k) std::swap(m[c][k], m[p][k]);
            for (int r = 0; r < 3; ++r) {
                if (r == c) continue;
                const double f = m[r][c] / m[c][c];
                for (int k = c; k < 4; ++k) m[r][k] -= f * m[c][k];
            }
        }
        for (int i = 0; i < 3; ++i) out[i] = m[i][3] / m[i][i];
        return true;
    }
};

// The measured variant of plan_verify. Same candidates, same probes, same
// layout rules. The score is the product of the per-slot rates (expected
// tokens per estimated round time), which weights proportional changes of
// every slot equally. `fair_loss` additionally rejects a plan in which any
// slot's predicted rate falls more than that fraction below its rate in the
// complete layout. Returns true when the planner chose an optimistic estimate
// over the best plain one (an exploration round).
struct VerifyPlanInfo {
    bool planned = false, explored = false;
    VerifySplit split;
};

inline VerifyPlanInfo plan_verify_measured(FullDraft* runs, const VerifyHistory* const* history, int n, int block,
                                           int win, unsigned turn, const VerifyCost& cost, bool balance,
                                           double fair_loss) {
    VerifyPlanInfo info;
    if ((n != 2 && n != 3) || block != VerifyHistory::width || win != 16) return info;
    for (int i = 0; i < n; ++i)
        if (runs[i].count != block) return info;
    int options = 1;
    for (int i = 0; i < n; ++i) if (!history[i]->probe()) options *= 4;
    info.split = verify_split(runs, n, balance);
    if (options == 1) return info;
    // Per-slot rates of the complete layout, the fairness reference.
    double full_rate[3] = {};
    {
        const double ms = cost.estimate(n, info.split);
        for (int i = 0; i < n; ++i) full_rate[i] = ms > 0 ? history[i]->expected(runs[i].rows) / ms : 0;
    }
    FullDraft candidate[3], best[3], best_plain[3];
    double high = 0, high_plain = 0;
    for (int code = 0; code < options; ++code) {
        int c = code;
        for (int i = 0; i < n; ++i) {
            candidate[i] = runs[i];
            if (!history[i]->probe()) {
                candidate[i].count -= c % 4;
                c /= 4;
            }
        }
        if (!draft_layout(candidate, n, block, win, turn)) continue;
        const VerifySplit sp = verify_split(candidate, n, balance);
        const double ms = cost.estimate(n, sp), opt = cost.estimate(n, sp, true);
        if (!(ms > 0) || !(opt > 0)) continue;
        bool fair = true;
        double score = 1, plain = 1;
        for (int i = 0; i < n; ++i) {
            const double e = history[i]->expected(candidate[i].rows);
            if (fair_loss > 0 && e / ms < (1.0 - fair_loss) * full_rate[i]) fair = false;
            score *= e / opt;
            plain *= e / ms;
        }
        if (!fair) continue;
        // Strictly greater: the complete layout (code 0) wins ties.
        if (score > high) {
            high = score;
            std::copy_n(candidate, n, best);
        }
        if (plain > high_plain) {
            high_plain = plain;
            std::copy_n(candidate, n, best_plain);
        }
    }
    if (high <= 0) return info;
    info.explored = false;
    for (int i = 0; i < n; ++i) info.explored = info.explored || best[i].count != best_plain[i].count;
    std::copy_n(best, n, runs);
    info.planned = true;
    info.split = verify_split(runs, n, balance);
    return info;
}
}  // namespace maya::ds4
