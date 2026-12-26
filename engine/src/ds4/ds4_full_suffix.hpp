#pragma once

#include "maya/spec/suffix_drafter.hpp"
#include <algorithm>
#include <cstdint>
#include <vector>

namespace maya::ds4 {

// For long repeated code, grow only when the committed part of a match
// is strong. Back off after a miss in the copied portion. A rejection
// inside DSpark gives no information about the copy.
struct SoloCopy {
    int limit = 10;

    int cap(int matched, int block) const {
        return std::min(limit, matched >= block + 12 ? 10 : matched >= block + 6 ? 6 : 2);
    }

    void observe(int block, int extra, int accepted) {
        if (extra <= 0 || accepted < block) return;
        const int kept = accepted - block;
        limit = kept >= extra ? std::min(10, limit + 2) : std::clamp(kept + 1, 2, 10);
    }
};

// Find a second continuation whose first difference from the primary
// has at least one successor. A leaf alone cannot beat the correction.
// The two paths use separate attention histories and both pay for y.
inline std::vector<int> solo_alternative(const maya::spec::SuffixDrafter& history,
                                         const std::vector<int>& primary, int room, int window,
                                         int64_t left, int min_match) {
    if (primary.empty() || primary.size() > 15 || left <= 3) return {};
    const int cap = (int) std::min<int64_t>({room - 1, window - 2 - (int) primary.size(), left - 2, 15});
    for (int i = 0; i < (int) primary.size() && i + 1 < cap; ++i) {
        int32_t tail[16];
        const int n = history.propose_after(primary.data(), i, cap - i, tail, std::max(min_match, 6 + i));
        if (n < 2 || tail[0] == primary[i]) continue;
        std::vector<int> other(primary.begin(), primary.begin() + i);
        other.insert(other.end(), tail, tail + n);
        return other;
    }
    return {};
}

// Only continue through an alternative if it independently verified
// every already committed token, including the primary's correction.
inline bool prefer_alternative(const std::vector<int>& primary, int kept, int next,
                               const std::vector<int>& other, int other_kept) {
    return kept >= 0 && kept < (int) primary.size() && other_kept > kept && other_kept <= (int) other.size() &&
           primary[kept] != next && other[kept] == next &&
           std::equal(primary.begin(), primary.begin() + kept, other.begin());
}

// A sampled full block must describe exactly the distribution rows just
// produced for this request. A greedy block never reads those rows.
inline bool valid_full_suffix(int count, int extra, int block, bool sampled, bool has_q, bool same_draw, int q_rows) {
    if (extra <= 0 || count - extra != block || block <= 0) return false;
    return sampled ? has_q && same_draw && q_rows == block : !has_q;
}

// Only extend a complete, already selected DSpark block. A match made up
// entirely of speculative tokens is weak evidence for copying more code.
// Require at least three tokens of committed context before the block.
inline int append_full_suffix(const maya::spec::SuffixDrafter& history, std::vector<int>& drafts, int block,
                              int room, int window, int64_t context_left, int min_match, int max_extra,
                              const SoloCopy* copy = nullptr) {
    // Both serve loops stop writing once the position reaches the context
    // boundary. Leave space for the last, as yet unfed, correction/bonus.
    if (context_left <= 1) return 0;
    const int rows = (int) std::min<int64_t>(std::min(room, window), context_left - 1);
    if (block < 1 || (int) drafts.size() != block || rows <= block + 1 || max_extra <= 0)
        return 0;
    const int cap = std::min(max_extra, rows - 1 - block);
    // This lookup is read-only. Only the serving loop appends committed tokens.
    int32_t tail[16];
    int match = 0;
    int n = history.propose_after(drafts.data(), block, std::min(cap, 16), tail, std::max(min_match, block + 3), &match);
    if (copy) n = std::min(n, copy->cap(match, block));
    drafts.insert(drafts.end(), tail, tail + n);
    return n;
}

inline bool check_group_suffix() {
    maya::spec::SuffixDrafter source(3, 64, 256);
    for (int i = 1; i <= 30; ++i) source.append(i);
    for (int i = 1; i <= 12; ++i) source.append(i);
    for (int free = 0; free <= 8; ++free) {
        std::vector<int> d{13, 14, 15, 16, 17}, ref = d;
        SoloCopy limit;
        const int n = append_full_suffix(source, d, 5, 16, 6 + free, 16, 0, 8, &limit);
        if (n != free || n != append_full_suffix(source, ref, 5, 6 + free, 16, 16, 0, 8) || d != ref)
            return false;
    }
    return true;
}

}  // namespace maya::ds4
