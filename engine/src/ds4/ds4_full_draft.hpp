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
               offset >= 0 && offset <= win - count && temp == temperature && tp == top_p && tk == top_k &&
               mp == min_p && s == seed && pos == counter;
    }
};

// Bound both the DSpark activation rows and its token scratch (one y per run).
// Avoid a singleton tail for e.g. four or seven active slots when possible.
inline int draft_group(int left, int block, int win) {
    if (block < 1 || block > win || left < 1) return 0;
    const int n = std::min({left, win / block, (win + 2) / (block + 1)});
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
}  // namespace maya::ds4
