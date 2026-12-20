// DS4_DRAFT_FAIR: joint point proposals for two or three requests.
// Only verified prefixes commit. No sampling or model state lives here.
#pragma once

#include "maya/spec/draft_policy.hpp"
#include "maya/spec/suffix_drafter.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace ds4_fair {
using Policy = maya::spec::DraftPolicy;
constexpr int limit = Policy::kMaxT;
constexpr double min_share = 0.97;

// Learn the local residual on top of the engine-wide prior. Count a point
// only when all preceding points held. A rejected suffix is unobserved.
struct Bias {
    double error = 0, count = 0;
    double rate(double prior) const { return std::clamp(prior + error / (8 + count), 0.0, 1.0); }
    void observe(double prior, bool held) {
        error = 0.95 * error + double(held) - prior;
        count = 0.95 * count + 1;
    }
};

struct Phase {
    Bias ds[limit], lookup[2][2];  // new lookup vs. extension, first point vs. continuation
    void observe(const Policy& global, const float* confidence, int kept, int added, int accepted, double prior) {
        for (int i = 0; i < kept && i <= accepted; ++i)
            ds[i].observe(global.accept_rate(i, confidence[i]), i < accepted);
        for (int j = 0; j < added && kept + j <= accepted; ++j)
            lookup[kept > 0][j > 0].observe(prior, kept + j < accepted);
    }
};

struct Choice {
    int kept = 0, added = 0, match = 0;
    double expected = 0, reach = 0, prior = 0;
    int32_t points[limit] = {};
};

// At one width only the prefix with the highest expectation matters:
// both objectives increase with its yield and its split cost is unchanged.
struct Menu {
    Choice at[limit + 1] = {};
    int last = 0;
    bool proposed = false;

    void offer(int kept, int added, double expected, double reach, int match = 0,
               double prior = 0, const int32_t* points = nullptr) {
        const int rows = 1 + kept + added;
        Choice& c = at[rows];
        if (expected < c.expected || (expected == c.expected && added >= c.added)) return;
        c.kept = kept;
        c.added = added;
        c.expected = expected;
        c.reach = reach;
        c.match = match;
        c.prior = prior;
        if (added) std::copy_n(points, added, c.points);
        last = std::max(last, rows);
    }

    // Inspect the lookup after every eligible DSpark prefix, including the empty prefix.
    // propose_after is read-only. Slot order cannot consume another request's remaining room.
    void build(const Phase& phase, const Policy& global, const float* confidence, const int* drafts,
               int eligible, int room, const maya::spec::SuffixDrafter* suffix, const Policy* lookup,
               int ext_max, int ext_min, double ext_rate) {
        const int cap = std::clamp(room, 1, limit) - 1;
        double expected = 1, reach = 1;
        for (int k = 0; k <= std::min(cap, eligible); ++k) {
            if (k) {
                reach *= phase.ds[k - 1].rate(global.accept_rate(k - 1, confidence[k - 1]));
                expected += reach;
            }
            offer(k, 0, expected, reach);
            const int space = k ? std::min(cap - k, ext_max) : cap;
            if (!suffix || !lookup || space <= 0) continue;
            int match = 0;
            int32_t points[limit];
            const int count = suffix->propose_after(drafts, k, space, points, k ? ext_min : 0, &match);
            if (!count) continue;
            proposed = true;
            const double prior = k ? ext_rate : lookup->lookup_rate(match);
            double prefix = reach, total = expected;
            for (int j = 0; j < count; ++j) {
                prefix *= phase.lookup[k > 0][j > 0].rate(prior);
                total += prefix;
                offer(k, j + 1, total, prefix, match, prior, points);
            }
        }
    }
};

using Widths = std::array<int, 3>;

// Width of the first pipeline half after VerifyOrder and cut_multi.
inline int split(Widths w, bool balance) {
    if (!w[2]) return w[0];
    if (balance && w[1] > w[0] && w[1] > w[2]) std::swap(w[0], w[1]);
    return w[0] >= w[2] ? w[0] : w[0] + w[1];
}

// The same total width can launch different GPU shapes. Shrink sparse samples
// towards the shared estimate. Discard old shapes when the policy goes cold.
struct Timings {
    struct Sample { double ms = 0, weight = 0, last = 0; };
    Sample samples[Policy::kBands][limit + 1][limit] = {};
    double estimate(const Policy& p, int rows, int cut, double base) const {
        const auto& s = samples[p.context_band()][rows][cut];
        if (!s.weight || p.rounds() - s.last >= 256) return base;
        return (8 * base + s.ms) / (8 + s.weight);
    }
    void observe(const Policy& p, int rows, int cut, double ms) {
        if (!(ms > 0)) return;
        auto& s = samples[p.context_band()][rows][cut];
        if (p.rounds() - s.last >= 256) s = {};
        s.ms = 0.9 * s.ms + std::min(ms, 2 * p.cost_ms(rows));
        s.weight = 0.9 * s.weight + 1;
        s.last = p.rounds();
    }
};

struct Plan {
    Widths width{};
    double total = 0, floor = 0;
    bool probe = false;
    int rows() const { return width[0] + width[1] + width[2]; }
};

// At most C(16, 3) = 560 allocations. First find peak aggregate throughput,
// then maximize the slowest slot among allocations within 3% of that peak.
// Rotate exact ties. Keep the existing high-confidence cold-size probes.
inline Plan choose(const Menu* menus, int n, int max_rows, const Policy& p, const Timings& timings, bool balance) {
    max_rows = std::min(max_rows, limit);
    if ((n != 2 && n != 3) || max_rows < n) return {};
    double costs[limit + 1] = {};
    for (int t = n; t <= max_rows; ++t) costs[t] = p.plan_ms(t);
    const int first = static_cast<int>(static_cast<long long>(p.rounds()) % n);
    auto visit = [&](auto take) {
        for (int a = 1; a <= menus[0].last && a < max_rows; ++a)
            for (int b = 1; b <= menus[1].last && a + b <= max_rows; ++b)
                for (int c = n == 3; c <= (n == 3 ? menus[2].last : 0) && a + b + c <= max_rows; ++c) {
                    Plan candidate{{a, b, c}};
                    const int rows = candidate.rows();
                    const double ms = timings.estimate(p, rows, split(candidate.width, balance), costs[rows]);
                    double sum = 0, low = limit, reach = 1;
                    for (int i = 0; i < n; ++i) {
                        const Choice& x = menus[i].at[candidate.width[i]];
                        sum += x.expected;
                        low = std::min(low, x.expected);
                        reach = std::min(reach, x.reach);
                    }
                    candidate.total = sum / ms;
                    candidate.floor = low / ms;
                    if (low > 0) take(candidate, reach);
                }
    };
    double peak = 0;
    visit([&](const Plan& x, double) { peak = std::max(peak, x.total); });
    auto better = [&](const Plan& a, const Plan& b) {
        if (a.floor != b.floor) return a.floor > b.floor;
        if (a.total != b.total) return a.total > b.total;
        if (a.rows() != b.rows()) return a.rows() < b.rows();
        for (int j = 0; j < n; ++j) {
            int i = (first + j) % n;
            if (a.width[i] != b.width[i]) return a.width[i] > b.width[i];
        }
        return false;
    };
    Plan best, probes[limit + 1] = {};
    visit([&](const Plan& x, double reach) {
        if (x.total >= peak * min_share && better(x, best)) best = x;
        if (reach >= Policy::kExtTry && better(x, probes[x.rows()])) probes[x.rows()] = x;
    });
    for (int t = best.rows() + 1; t <= max_rows; ++t)
        if (probes[t].total && p.needs_probe(t)) {
            probes[t].probe = true;
            return probes[t];
        }
    return best;
}
}  // namespace ds4_fair
