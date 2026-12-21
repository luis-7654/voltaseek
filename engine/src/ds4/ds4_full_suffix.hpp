#pragma once

#include "maya/spec/suffix_drafter.hpp"
#include <algorithm>
#include <cstdint>
#include <vector>

namespace maya::ds4 {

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
                              int room, int window, int64_t context_left, int min_match, int max_extra) {
    // Both serve loops stop writing once the position reaches the context
    // boundary. Leave space for the last, as yet unfed, correction/bonus.
    if (context_left <= 1) return 0;
    const int rows = (int) std::min<int64_t>(std::min(room, window), context_left - 1);
    if (block < 1 || (int) drafts.size() != block || rows <= block + 1 || max_extra <= 0)
        return 0;
    const int cap = std::min(max_extra, rows - 1 - block);
    // This lookup is read-only. Only the serving loop appends committed tokens.
    int32_t tail[16];
    const int n = history.propose_after(drafts.data(), block, std::min(cap, 16), tail, std::max(min_match, block + 3));
    drafts.insert(drafts.end(), tail, tail + n);
    return n;
}

}  // namespace maya::ds4
