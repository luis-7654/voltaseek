// How much of each full DSpark block two or three users verify, from the drafter's own confidence (MAYA_DS4_VERIFY_CONF).
//
// The confidence of position k reads the drafter's hidden row and the token before the proposal, never the proposal
// itself (confidence_kernel). A request goes on while the chance that its whole prefix up to k is accepted stays at or
// above a threshold fixed before the round. Whether position k is verified thus follows from what came before its draw,
// so the verifier's rule stays exact: a position left out is drawn from the target by the row before it, as always.
//
// The threshold is what one more row has to earn: the tokens per ms of the last rounds times the ms a row takes. A
// round counts for it eight rounds later. Proposals behind a miss are drawn again from the same random numbers within
// the next four rounds, and through the cut they had a say in how long their round took. By then the threshold must not
// know them.
#pragma once

#include <algorithm>
#include <cmath>
#include <utility>

namespace maya::ds4 {

struct ConfVerify {
    static constexpr int width = 5, kBins = 8;

    // The chance of a proposal by its confidence, thinking and answering apart. What a bin has seen shifts the
    // confidence; until then it counts as it is.
    struct Bin {
        double n = 0, hit = 0, conf = 0;
    };
    Bin bins[2][kBins];
    static constexpr double kPrior = 24, kForget = 0.9995;

    static int bin(double c) {
        constexpr double edge[kBins - 1] = {0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.97};
        int b = 0;
        while (b < kBins - 1 && c >= edge[b]) ++b;
        return b;
    }
    double chance(bool think, double c) const {
        if (!(c > 0)) return 0;   // (a NaN too)
        c = std::min(c, 1.0);
        const Bin& b = bins[think][bin(c)];
        return std::clamp(c + (b.hit - b.conf) / (b.n + kPrior), 0.01, 0.995);
    }

    // Round times by rows and the tokens they gave, for two and three users: ms = c0 + c1 * rows, drawn towards what
    // Dec 22 measured (2 users 97 ms at 9.8 rows, 3 users 126 ms at 13.8).
    struct Rounds {
        double n = 0, x = 0, y = 0, xx = 0, xy = 0;   // decayed sums
        double tok = 0, ms = 0;
    };
    Rounds seen[2];
    struct Round {
        int users = 0, rows = 0, tokens = 0;
        double ms = 0;
    };
    static constexpr int kLate = 8;   // (every user advances by a token or more a round, a block has five)
    Round late[kLate];
    long long rounds = 0;
    static constexpr double kBase[2] = {34, 36}, kRow[2] = {6.4, 6.6}, kRate[2] = {0.062, 0.069};

    static int index(int users) { return users == 2 ? 0 : users == 3 ? 1 : -1; }
    // (the base c0 a fixed share of the fit: rows and base are told apart by the spread of the rows alone)
    double row_ms(int users) const {
        const int u = index(users);
        if (u < 0) return 0;
        const Rounds& r = seen[u];
        constexpr double w = 40, x0 = 10, sxx0 = 6;   // the prior: 40 rounds around ten rows
        const double y0 = kBase[u] + kRow[u] * x0;
        const double n = r.n + w, mx = (r.x + w * x0) / n, my = (r.y + w * y0) / n;
        const double xx = r.xx + w * (x0 * x0 + sxx0) - n * mx * mx;
        const double xy = r.xy + w * (x0 * y0 + kRow[u] * sxx0) - n * mx * my;
        return xx > 0 ? std::clamp(xy / xx, 0.5 * kRow[u], 1.6 * kRow[u]) : kRow[u];
    }
    double rate(int users) const {   // tokens per ms, all users together
        const int u = index(users);
        return u < 0 ? 0 : (seen[u].tok + 2000 * kRate[u]) / (seen[u].ms + 2000);
    }
    double need(int users) const { return std::clamp(rate(users) * row_ms(users), 0.15, 0.75); }

    // The proposals to verify, at least one. `fixed` > 0 replaces the threshold.
    int choose(int users, bool think, const float* conf, int count, double fixed = 0) const {
        const double least = fixed > 0 ? fixed : need(users);
        double reach = 1;
        int k = 0;
        while (k < count) {
            reach *= chance(think, conf[k]);
            if (reach < least) break;
            ++k;
        }
        return std::max(1, k);
    }

    // `kept` of the `count` verified proposals were accepted. The first miss is the last position that says anything.
    void observe(bool think, const float* conf, int count, int kept) {
        for (int k = 0; k < count && k <= kept; ++k) {
            if (!(conf[k] >= 0 && conf[k] <= 1)) return;
            Bin& b = bins[think][bin(conf[k])];
            b.n = b.n * kForget + 1;
            b.hit = b.hit * kForget + (k < kept);
            b.conf = b.conf * kForget + conf[k];
        }
    }
    void round(int users, int rows, int tokens, double ms) {
        const int u = index(users);
        if (u < 0 || rows < users || tokens < 0 || !(ms > 0) || !std::isfinite(ms)) return;
        const double usual = kBase[u] + kRow[u] * rows;
        Round q{users, rows, tokens, std::clamp(ms, 0.5 * usual, 1.6 * usual)};   // (a stall of the disk, a prompt)
        std::swap(q, late[rounds++ % kLate]);
        if (index(q.users) < 0) return;
        Rounds& r = seen[index(q.users)];
        constexpr double f = 0.99;
        r.n = r.n * f + 1, r.x = r.x * f + q.rows, r.y = r.y * f + q.ms;
        r.xx = r.xx * f + (double) q.rows * q.rows, r.xy = r.xy * f + q.rows * q.ms;
        r.tok = r.tok * f + q.tokens, r.ms = r.ms * f + q.ms;
    }
};

// A separate clock for each group size. Shrink the slope, not the intercept:
// a faster fixed part must not make long windows look artificially cheap.
struct LiveVerify {
    ConfVerify confidence;
    ConfVerify::Rounds r;
    ConfVerify::Round pending[ConfVerify::kLate];
    long long rounds = 0, trimmed = 0;

    double row_ms(bool fast = false) const {
        const double prior = fast ? 1.5 : 3.7, weight = fast ? 12.0 : 24.0;   // legacy (81.4-44.5)/(16-6); fast=unsplit
        const double lo = fast ? 0.25 : 0.5;
        if (!r.n) return prior;
        const double xx = r.xx - r.x * r.x / r.n, xy = r.xy - r.x * r.y / r.n;
        return std::clamp((xy + weight * prior) / (xx + weight), lo, 10.0);
    }
    double need(int users, bool fast = false) const {
        const double rate = users == 1 ? .089 : users == 2 ? .095 : users == 3 ? .113 : .113 + 0.015 * (users - 3);
        const double floor = fast ? .10 : .15;
        return std::clamp(row_ms(fast) * (r.tok + 800 * rate) / (r.ms + 800), floor, .75);
    }
    int choose(int users, bool think, const float* conf, int count, double fixed = 0, bool fast = false) {
        const int n = confidence.choose(users, think, conf, count, fixed > 0 ? fixed : need(users, fast));
        trimmed += count - n;
        return n;
    }
    void round(int users, int rows, int tokens, double ms, bool fast = false) {
        if (rows < users || tokens < users || !(ms > 0) || !std::isfinite(ms)) return;
        const double typical = r.n >= 8 ? std::max(5., (r.y - row_ms(fast) * r.x) / r.n + row_ms(fast) * rows)
                                         : (fast ? 20.0 + 1.5 * rows : 24.0 + 3.7 * rows);
        ConfVerify::Round q{users, rows, tokens, std::clamp(ms, .5 * typical, 2 * typical)};
        std::swap(q, pending[rounds++ % ConfVerify::kLate]);
        if (!q.users) return;
        constexpr double f = .99;
        r.n = r.n * f + 1, r.x = r.x * f + q.rows, r.y = r.y * f + q.ms;
        r.xx = r.xx * f + q.rows * q.rows, r.xy = r.xy * f + q.rows * q.ms;
        r.tok = r.tok * f + q.tokens, r.ms = r.ms * f + q.ms;
    }
    static bool check() {
        LiveVerify a;
        const float c[] = {.99f, .99f, .1f, 1.f, 1.f};
        if (a.choose(1, false, c, 5) != 2 || a.choose(1, false, c, 1) != 1) return false;
        for (int i = 0; i < 400; ++i) {
            const int rows = 2 + i % 5;
            a.round(1, rows, 3, 25 + 2.5 * rows);
            if (i < ConfVerify::kLate && a.r.n) return false;
        }
        return std::abs(a.row_ms() - 2.5) < .2 &&
               a.choose(1, false, c, 5, .4) == a.confidence.choose(2, false, c, 5, .4);
    }
};

}  // namespace maya::ds4
