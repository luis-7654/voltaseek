// One complete DSpark block per eligible request. Decide all lengths before
// drawing. No proposed token or confidence can affect which draws we verify.
#pragma once

#include <algorithm>
#include <cstdint>

namespace maya::ds4 {
struct FullDraft {
    int seq = -1;
    float temperature = 0, top_p = 1, min_p = 0;
    int top_k = 0;
    uint64_t seed = 0, counter = 0;
    int count = 0;    // proposals to verify
    int offset = 0;   // proposal distributions, in drafter order
    int rows = 1;     // trunk [y, drafts ...], possibly without the last draft
    // MAYA_DS4_DSPARK_QCAL: the proposal temperature of each row as a multiple of the request's temperature,
    // decided before the draws (0: the engine's default). Never part of matches(): the target is unchanged.
    static constexpr int kScales = 16;
    float qs[kScales] = {};

    int points = 0;   // copied suffix, after the complete block and before the bonus
    bool batch = false;
    int prefix_rows() const { return count - points; }

    static int available(bool enabled, int block, int limit, int64_t left, int64_t room) {
        if (!enabled || left < block || room <= 1) return 0;
        return (int) std::min<int64_t>(room - 1, limit);
    }
    bool sampled() const { return count && temperature > 0; }
    bool no_bonus() const { return count == rows; }

    // With no bonus row, the last verdict is the next token, even on a hit.
    // Count that hit without appending it twice or advancing the KV twice.
    static int kept(bool compact, int rows, int prefix, int next, const int* ids) {
        return prefix + int(compact && prefix == rows - 1 && next == ids[prefix]);
    }
    int kept(int prefix, int next, const int* ids) const {
        return kept(no_bonus(), rows, prefix, next, ids);
    }
    bool matches(int slot, int n, int size, int win, float temp, float tp, int tk, float mp,
                 uint64_t s, uint64_t pos) const {
        return slot == seq && n == rows && size == count && (count == rows || count + 1 == rows) &&
               points >= 0 && points <= count && (!points || (!no_bonus() && prefix_rows() == 5)) &&
               rows <= win && offset >= 0 && offset <= win - prefix_rows() && temp == temperature && tp == top_p && tk == top_k &&
               mp == min_p && s == seed && pos == counter;
    }
};

// The three five-row DSpark blocks attend in full. Only the independent
// vocabulary projection and Markov chains may drop unused suffixes. A
// packed head row is *not* a q row: q always uses the original stride.
struct TripleHead {
    int start[3] = {};
    int rows = 0;

    static TripleHead plan(const FullDraft* r, int n, int block) {
        TripleHead p;
        if (!r || n != 3 || block != 5) return {};
        for (int i = 0; i < n; ++i) {
            if (r[i].count < 2 || r[i].count > block || r[i].offset != i * block) return {};
            p.start[i] = p.rows;
            p.rows += r[i].count;
        }
        return p.rows < n * block ? p : TripleHead{};
    }
};

// Bound both the DSpark activation rows and its token scratch (one y per run).
// Avoid a singleton tail for e.g. four or seven active slots when possible.
inline int draft_group(int left, int block, int win) {
    if (block < 1 || block > win || left < 1) return 0;
    const int n = std::min({left, 8, win / block, (win + 2) / (block + 1)});
    return n >= 3 && left == n + 1 ? n - 1 : n;
}

inline bool draft_layout(FullDraft* runs, int n, int block, int win, unsigned turn) {
    if (n < 1 || draft_group(n, block, win) != n) return false;
    int used = 0, offset = 0;
    for (int i = 0; i < n; ++i) {
        auto& r = runs[i];
        if (r.count < 0 || r.count > block) return false;
        r.offset = offset;
        if (r.count) offset += block;
        r.rows = std::max(1, r.count);
        used += r.rows;
    }
    // A row at position j already predicts j+1. If all the proposals fit
    // but their bonus rows do not, rotate the extra rows among active slots.
    for (int j = 0; used < win && j < n; ++j) {
        auto& r = runs[(turn % n + j) % n];
        if (r.count) ++r.rows, ++used;
    }
    return used <= win && offset <= win;
}

// Each request keeps separate histories for thinking and answering. A short
// successful window says nothing about the unseen suffix. Never count those
// positions as misses, and periodically measure the complete block again.
struct VerifyHistory {
    static constexpr int width = 5;
    float reach[width] = {1, 1, 1, 1, 1};
    unsigned rounds = 0, saturated = 0;

    void observe(int offered, int kept) {
        if (offered < 2 || offered > width || kept < 0 || kept > offered) return;
        for (int j = 0; j < offered; ++j)
            reach[j] += (float(j < kept) - reach[j]) * 0.125f;
        saturated = offered < width && kept == offered ? saturated + 1 : 0;
        ++rounds;
    }

    bool probe() const { return rounds < 8 || rounds % 16 == 0 || saturated >= 3; }
    // A row earns its place when the prefix reaches it often enough to pay
    // for ~3.7 ms at the group's typical throughput. Keep two for feedback.
    int prefix(int users) const {
        if (probe()) return width;
        const double need = users == 1 ? .33 : users == 2 ? .35 : .42;
        int n = 2;
        while (n < width && reach[n] >= need) ++n;
        return n;
    }
    static bool check_prefix() {
        VerifyHistory hard, easy;
        for (int i = 0; i < 31; ++i) {
            hard.observe(hard.prefix(2), 1);
            easy.observe(5, 5);
        }
        if (hard.prefix(2) != 2 || easy.prefix(3) != width) return false;
        const float unseen = hard.reach[4];
        hard.observe(2, 2);
        return hard.prefix(1) == width && hard.reach[4] == unseen;
    }
    double expected(int rows) const {
        double result = 1;   // first rejection, or the bonus token
        float p = 1;
        for (int j = 0; j < rows - 1; ++j) {
            p = std::min(p, reach[j]);
            result += p;
        }
        return result;
    }
};

// One request, one phase. Price a short window by its fraction of a
// six-row round. Learn the ratio only on greedy runs: the latency of a
// discarded sampled suffix must not influence the next draw. Limit the
// widths so the graph pool can learn them. Require a margin to leave 3+3.
struct SoloVerify {
    VerifyHistory history;
    double ms[6] = {};
    unsigned seen[6] = {};

    int choose(int available, bool greedy) const {
        if (available != VerifyHistory::width || history.probe()) return available;
        int best = 5;
        double rate = history.expected(6) * 1.04;
        for (int n : {3, 2}) {
            double cost = (8.0 + n) / 13.0;
            if (greedy && seen[5] >= 3 && seen[n] >= 3)
                cost = std::clamp(ms[n] / ms[5], 0.55, 1.25);
            const double score = history.expected(n + 1) / cost;
            if (score > rate) best = n, rate = score;
        }
        return best;
    }

    void observe(int offered, int kept, double elapsed) {
        if ((offered != 2 && offered != 3 && offered != 5) || kept < 0 || kept > offered) return;
        history.observe(offered, kept);
        if (!(elapsed > 0 && elapsed < 10000)) return;
        auto& m = ms[offered];
        // Ignore the first encounter (usually a new graph). Winsorize
        // later stalls before folding them into the moving average.
        if (++seen[offered] == 1) return;
        if (seen[offered] == 2) m = elapsed;
        else m += 0.2 * (std::clamp(elapsed, m * 0.7, m * 1.3) - m);
    }
};

// Plan a prefix for the verifier *before* DSpark draws the complete block.
// The product of predicted per-slot rates weights proportional changes equally.
// Seven rows of fixed cost approximate the intercept/slope ratio of the two-
// and three-client full/adaptive measurements. Prefer full on ties. Count the
// actual rotated bonus rows, including a possible 6+5+5 compact window.
inline void plan_verify(FullDraft* runs, const VerifyHistory* const* history,
                        int n, int block, int win, unsigned turn) {
    if ((n != 2 && n != 3) || block != VerifyHistory::width || win != 16) return;
    for (int i = 0; i < n; ++i)
        if (runs[i].count != block) return;   // stops, context limits, spec off
    int options = 1;
    for (int i = 0; i < n; ++i) if (!history[i]->probe()) options *= 4;
    if (options == 1) return;
    FullDraft candidate[3], best[3];
    double high = 0;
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
        int cost = 7;
        for (int i = 0; i < n; ++i) cost += candidate[i].rows;
        double score = 1;
        for (int i = 0; i < n; ++i) score *= history[i]->expected(candidate[i].rows) / cost;
        if (score > high) {
            high = score;
            std::copy_n(candidate, n, best);
        }
    }
    if (high > 0) std::copy_n(best, n, runs);
}
}  // namespace maya::ds4
