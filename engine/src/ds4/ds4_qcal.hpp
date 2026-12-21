// Calibrated DSpark proposal temperature (MAYA_DS4_DSPARK_QCAL).
//
// Speculative sampling keeps every token distributed exactly as the target's
// own draw for ANY proposal distribution q, as long as q is fixed before the
// proposal is drawn and the stored q is the one it was drawn from. The rate at
// which a proposal at one position is kept is the overlap
//
//     alpha(q) = sum_x min(p(x), q(x)),
//
// p being the target's distribution after the request's own chain (penalties,
// bias, top_k, top_p, min_p, temperature). The drafter draws through the same
// chain at temperature T * s. Its truncation (top_k, top_p, min_p) works on the
// raw logits, so the kept list does not depend on s, and q at another scale s'
// follows from the stored list alone: q_s'(i) ~ q_s(i) ^ (s / s').
//
// So every verified row yields alpha for every candidate scale without an extra
// draw: the candidates are compared on the same contexts, no exploration round
// is needed. Only rows up to and including the first rejection enter. Their
// contexts consist of accepted proposals, which depend on random numbers before
// the next round's counter, so the next round's choice never depends on a draw
// it will reuse. Choices use past rounds only and are made before drawing.
#pragma once

#include "maya/kernels/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <tuple>

namespace maya::ds4 {

constexpr int kQcalK = 9;
constexpr float kQcalScales[kQcalK] = {0.6f, 0.7f, 0.8f, 0.9f, 1.0f, 1.12f, 1.25f, 1.4f, 1.6f};
constexpr int kQcalPos = 8;   // positions 0..7 tracked, later ones share the last

struct QcalRow {
    int pos = 0;
    double alpha[kQcalK] = {};
};

// q's kept list redistributed from scale s0 to s (same ids, same order).
inline int qcal_rescale(const maya::kernels::SpecList& q, double s0, double s, double* out) {
    const int n = std::clamp(q.n, 0, 64);
    if (n == 0 || !(s0 > 0) || !(s > 0)) return 0;
    const double r = s0 / s;
    double top = -std::numeric_limits<double>::infinity();
    double lg[64];
    for (int i = 0; i < n; ++i) {
        lg[i] = q.p[i] > 0 ? std::log(q.p[i]) : -std::numeric_limits<double>::infinity();
        top = std::max(top, lg[i]);
    }
    if (!std::isfinite(top)) return 0;
    double z = 0;
    for (int i = 0; i < n; ++i) {
        out[i] = std::isfinite(lg[i]) ? std::exp(r * (lg[i] - top)) : 0.0;
        z += out[i];
    }
    for (int i = 0; i < n; ++i) out[i] /= z;
    return n;
}

// alpha for every candidate scale: p is the target's kept list (probabilities
// over its ids, zero elsewhere), q the proposal's list stored at scale s0.
inline bool qcal_alpha(const maya::kernels::SpecList& p, const maya::kernels::SpecList& q, double s0,
                       double* alpha) {
    const int np = std::clamp(p.n, 0, 64), nq = std::clamp(q.n, 0, 64);
    if (np == 0 || nq == 0 || !(s0 > 0)) return false;
    double pm[64];   // p at q's ids
    for (int i = 0; i < nq; ++i) {
        pm[i] = 0;
        for (int j = 0; j < np; ++j)
            if (p.ids[j] == q.ids[i]) {
                pm[i] = p.p[j];
                break;
            }
    }
    double qs[64];
    for (int k = 0; k < kQcalK; ++k) {
        if (qcal_rescale(q, s0, (double) kQcalScales[k], qs) != nq) return false;
        double a = 0;
        for (int i = 0; i < nq; ++i) a += std::min(pm[i], qs[i]);
        alpha[k] = std::min(1.0, a);
    }
    return true;
}

// The rows of one verified run that may enter: those with a stored q, up to
// and including the first rejection (prefix = proposals kept by the exact rule).
inline int qcal_rows(int prefix, int q_rows) { return std::max(0, std::min(prefix + 1, q_rows)); }

struct QCal {
    double alpha[kQcalPos][kQcalK] = {};
    double n[kQcalPos] = {};
    double rate = 1.0 / 64;
    long long rows = 0;

    static int slot(int pos) { return std::clamp(pos, 0, kQcalPos - 1); }

    void observe(const QcalRow& r) {
        const int p = slot(r.pos);
        const double w = std::max(rate, 1.0 / (n[p] + 1.0));
        for (int k = 0; k < kQcalK; ++k) alpha[p][k] += (r.alpha[k] - alpha[p][k]) * w;
        n[p] += 1;
        ++rows;
    }

    // The scale with the highest mean overlap at this position, or 0 (the
    // request's default) until min_obs rows were seen there. Ties keep the
    // scale closest to 1.
    float choose(int pos, double min_obs) const {
        const int p = slot(pos);
        if (n[p] < min_obs) return 0.0f;
        int best = 4;
        for (int k = 0; k < kQcalK; ++k) {
            const double d = alpha[p][k] - alpha[p][best];
            if (d > 1e-12 || (d >= -1e-12 && std::abs(kQcalScales[k] - 1.0f) < std::abs(kQcalScales[best] - 1.0f)))
                best = k;
        }
        return kQcalScales[best];
    }

    void print(const char* what) const {
        for (int p = 0; p < kQcalPos; ++p) {
            if (n[p] < 1) continue;
            int best = 4;
            for (int k = 0; k < kQcalK; ++k) if (alpha[p][k] > alpha[p][best]) best = k;
            std::fprintf(stderr, "ds4: dspark_qcal %s pos=%d rows=%.0f alpha_1=%.4f best_scale=%.2f alpha_best=%.4f\n",
                         what, p, n[p], alpha[p][4], (double) kQcalScales[best], alpha[p][best]);
        }
    }
};
// One estimator per sampling chain (temperature, top_p, top_k, min_p) and phase
// (thinking, answer). Requests with the same chain share what earlier rounds
// measured. Bounded: a 65th chain starts the book afresh.
struct QcalBook {
    using Key = std::tuple<float, float, int, float, bool>;
    std::map<Key, QCal> book;
    QCal& at(float temperature, float top_p, int top_k, float min_p, bool thinking) {
        const Key k{temperature, top_p, top_k, min_p, thinking};
        if (book.size() >= 64 && !book.count(k)) book.clear();
        return book[k];
    }
};

// What a round passes to the drafter's planner. cal null: off. apply false:
// measure only (MAYA_DS4_DSPARK_QCAL=2), the default scale stays.
struct QcalUse {
    QCal* cal = nullptr;
    double min_obs = 64;
    bool apply = false;
};

// Isolate solo thinking trials, including a measurement-only arm.
// The general QCAL setting retains precedence when the two coexist.
inline int solo_qcal_mode(int trial, bool alone, bool thinking, float temperature, int general) {
    if (!(temperature > 0)) return 0;
    if (general) return general;
    return alone && thinking && (trial == 1 || trial == 2) ? trial : 0;
}
}  // namespace maya::ds4
