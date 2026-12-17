#pragma once

#include <cstddef>
#include <utility>
#include <vector>

// The same plan drives both TP workers. One ordered GPU stream per rank is
// sufficient: the other executor is the existing host lane, not another GPU
// stream spinning on a mailbox while its producer is starved.
namespace ds4_lane_pipe {

struct Half {
    int row, n, snapshot;
    bool continuation;
};

// Keep independent conversations intact. A single conversation has just
// one compressor snapshot, even when its verify window spans both halves.
inline int cut(int rows, const int* seq) {
    if (rows < 2) return 0;
    int boundary = 0;
    if (seq)
        for (int i = 1; i < rows; ++i)
            if (seq[i] != seq[i - 1]) {
                if (boundary) return 0;
                boundary = i;
            }
    return boundary ? boundary : (rows + 1) / 2;
}

inline Half half(int rows, const int* seq, int split, int side) {
    if (!side) return {0, split, 0, false};
    const bool independent = seq && seq[split] != seq[0];
    return {split, rows - split, independent ? 1 : 0, !independent};
}

// Post A0, B0. Finish A0 before A1 and B0 before B1, etc. Both ranks
// issue the same collective order, including the final drain.
template<class Post, class Finish>
bool run(int layers, Post post, Finish finish) {
    for (int l = 0; l < layers; ++l)
        for (int side = 0; side < 2; ++side) {
            if (l && !finish(l - 1, side)) return false;
            if (!post(l, side)) return false;
        }
    return !layers || (finish(layers - 1, 0) && finish(layers - 1, 1));
}

// CPU service sees picks in (expert, row * stride + rank) order after
// filtering. Compare real entry counts, including the per-entry row cap.
struct Sharing {
    long long requests = 0, picks = 0, distinct = 0, shared = 0, entries = 0, split_entries = 0;
    void add(const std::vector<std::pair<int, int>>& sorted, int boundary, int cap) {
        ++requests;
        picks += (long long) sorted.size();
        for (std::size_t i = 0; i < sorted.size();) {
            const int expert = sorted[i].first;
            int a = 0, b = 0;
            do {
                if (sorted[i].second < boundary) ++a;
                else ++b;
            } while (++i < sorted.size() && sorted[i].first == expert);
            ++distinct;
            shared += a && b;
            entries += (a + b + cap - 1) / cap;
            split_entries += (a + cap - 1) / cap + (b + cap - 1) / cap;
        }
    }
};

}  // namespace ds4_lane_pipe
