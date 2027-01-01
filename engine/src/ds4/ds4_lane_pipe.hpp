#pragma once

#include "ds4_progress.hpp"
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

// The same plan drives both TP workers. The default uses one ordered GPU
// stream per rank alongside the host lane. A side stream may consume only
// published requests and must join before reusing its half.
namespace ds4_lane_pipe {

// TLLX_LIVE_tp_balance, also DS4_TP_BALANCE for standalone parity checks.
// Bit 1: PeerPublish (GPU 1 publishes routing requests).
// Bit 2: KvSide (GPU 0 KV chain on st2).
// Bit 4: PeerConsume (GPU 1 consumes CPU-lane answers in win_combine, off GPU 0's slower PCIe link).
// Bit 8: AltConsume (even layers consume on GPU 0, odd layers on GPU 1).
// Bit 16: UnsplitPeer (Wave 10: also apply PeerPublish/PeerConsume/AltConsume on unsplit windows such as solo 6+0).
enum BalanceBits { PeerPublish = 1, KvSide = 2, PeerConsume = 4, AltConsume = 8, UnsplitPeer = 16 };

inline int balance_mode(const char* v) {
    if (!v || *v < '0' || *v > '9') return 0;
    int mode = 0;
    while (*v >= '0' && *v <= '9') {
        mode = mode * 10 + (*v++ - '0');
        if (mode > 31) return 0;
    }
    for (; *v; ++v)
        if (*v != ' ' && *v != '\t' && *v != '\r' && *v != '\n') return 0;
    return mode;
}

// Both workers choose from the same layer metadata. Only the producer moves.
inline bool publishes(int mode, bool split, int rank, unsigned seq, bool same_prior) {
    const bool active = split || (mode & UnsplitPeer);
    return seq != 0 && rank == (active && (mode & PeerPublish) && same_prior ? 1 : 0);
}

// Which TP2 rank waits for and adds the CPU-lane answer before the MoE all-reduce.
inline bool consumes(int mode, bool split, int rank, int layer, unsigned seq) {
    if (seq == 0) return false;
    const bool active = split || (mode & UnsplitPeer);
    if (active && (mode & AltConsume)) return rank == (layer & 1);
    if (active && (mode & PeerConsume)) return rank == 1;
    return rank == 0;
}

inline bool kv_side(int mode, int rank, bool multi_run, bool folded_q, bool scratch_free) {
    return (mode & KvSide) && rank == 0 && !multi_run && !folded_q && scratch_free;
}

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

// A step's runs: one conversation's consecutive rows each (a solo window is one run).
inline int runs(int rows, const int* seq) {
    if (rows < 1) return 0;
    int n = 1;
    if (seq)
        for (int i = 1; i < rows; ++i) n += seq[i] != seq[i - 1];
    return n;
}

// DS4_MULTI_PIPE (off by default): a step of three or more conversations is cut too, at the conversation boundary
// that leaves the two halves the most even (the earlier one on a tie), so each half keeps whole conversations and
// the second half depends on none of the first half's K/V.  0: no boundary (one conversation).
inline int cut_multi(int rows, const int* seq) {
    if (rows < 2 || !seq) return 0;
    int best = 0, gap = rows + 1;
    for (int i = 1; i < rows; ++i)
        if (seq[i] != seq[i - 1]) {
            const int d = i > rows - i ? i - (rows - i) : (rows - i) - i;
            if (d < gap) gap = d, best = i;
        }
    return best;
}

// With three nonempty runs the most even split always isolates a longest
// run. If that run alone is in the middle, neither boundary can do so.
// Swap just the launch descriptors and map verdicts back in request order.
struct VerifyOrder {
    bool swapped = false;
    VerifyOrder(bool balance, int n, int* slots, const int** tokens, int* lengths) {
        if (balance && n == 3 && lengths[1] > lengths[0] && lengths[1] > lengths[2]) {
            std::swap(slots[0], slots[1]);
            std::swap(tokens[0], tokens[1]);
            std::swap(lengths[0], lengths[1]);
            swapped = true;
        }
    }

    int run(int i) const { return swapped && i < 2 ? 1 - i : i; }
};

// The second half's snapshot is the run index of its first row (a verify window's backups are kept per run, in
// row order): 1 for two conversations, as before; a run's own index when the first half holds several.
inline Half half(int rows, const int* seq, int split, int side) {
    if (!side) return {0, split, 0, false};
    const bool independent = seq && seq[split] != seq[split - 1];
    return {split, rows - split, independent ? runs(split, seq) : 0, !independent};
}

// With an early combine, two outputs can be live at once, including across layers.
// Give the inline fallback the same layout so it cannot overwrite its neighbour.
inline int output_row(int split, int side) { return side ? split : 0; }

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

// Two independent halves, one or more conversations per side. Start a combine after its own post.
// The next post hands off after its attention reduction, so the previous
// MoE reduction can overlap routing and experts without crossing another
// collective. Both ranks still see exactly run()'s collective generations.
// Join the residual before reusing the rows. The last B has no successor.
//
// Front (MAYA_DS4_FRONT_SIDE): right after a reduction is queued, the reduced
// side's rows for its next layer are final once it ends. front(l, side) may
// queue that side's next attention front on another stream; it runs beside
// the current post's routing and experts. It never adds a collective.
struct NoFront {
    bool operator()(int, int) const { return true; }
};
template<class Launch, class Combine, class Reduce, class Join, class Front = NoFront>
bool run_overlapped(int layers, Launch launch, Combine combine, Reduce reduce, Join join, Front front = {}) {
    auto post = [&](int l, int b) {
        const bool previous = l > 0 || b != 0;
        if (!launch(l, b, previous)) return false;
        if (previous) {
            const int rl = b ? l : l - 1, rs = 1 - b;
            if (!reduce(rl, rs, true)) return false;
            if (rl + 1 < layers && !front(rl + 1, rs)) return false;
        }
        return combine(l, b);
    };
    auto finish = [&](int l, int b) {
        if (b && l == layers - 1 && !reduce(l, b, false)) return false;
        return join(l, b);
    };
    return run(layers, post, finish);
}

// Only the launch geometry belongs in the cache. Positions, current
// mailbox slots and collective generations come from each new traversal.
struct GraphKey {
    int rows, split, bound, a, b;
    bool multi, spec;
    uint32_t tune;
    // Exact compressor completions on each side and mailbox presence per layer.
    std::vector<uint8_t> layers;

    void layer(int ratio, int64_t pa, int64_t pb, bool mailbox) {
        auto groups = [ratio](int64_t p, int n) {
            return (uint8_t) (ratio > 0 ? (p + n) / ratio - p / ratio : 0);
        };
        layers.push_back(groups(pa, split));
        layers.push_back(groups(pb, rows - split));
        layers.push_back(mailbox);
    }
    bool operator==(const GraphKey& k) const {
        return rows == k.rows && split == k.split && bound == k.bound && a == k.a && b == k.b &&
               multi == k.multi && spec == k.spec && tune == k.tune && layers == k.layers;
    }
};

// A post contains exactly one attention all-reduce. The preceding
// combines stay eager, each consuming one more collective generation.
// Use the actual schedule to derive the arguments for both TP workers.
template<class Prepare>
bool prepare(int layers, unsigned start, Prepare prepare_post) {
    auto post = [&](int l, int side) { return prepare_post(l, side, ++start); };
    auto finish = [&](int, int) { ++start; return true; };
    return run(layers, post, finish);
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

// MAYA_DS4_HALF_SHARE_STATS: the distinct experts each half of a split window
// routes to in one layer and how many of them both halves use, separately for
// VRAM and the CPU lane. A layer's first-half request is remembered with its
// sequence number. The second half counts only against the request issued
// right before it (the same window and layer). This bounds the weight reads a
// grouping across the two halves could save.
struct HalfShare {
    struct Layer {
        unsigned seq = 0;
        std::vector<uint8_t> mark;   // 1: VRAM, 2: CPU lane, for the remembered first half
    };
    long long pairs = 0, vram[2] = {0, 0}, cpu[2] = {0, 0}, vram_both = 0, cpu_both = 0;

    template<class InVram>
    void add(Layer& layer, bool second, unsigned seq, int n_exp, int rows, int k, const int* ids, int stride,
             InVram in_vram) {
        if (n_exp <= 0 || rows <= 0) return;
        std::vector<uint8_t> mine((size_t) n_exp, 0);
        for (int t = 0; t < rows; ++t)
            for (int i = 0; i < k; ++i) {
                const int e = ids[t * stride + i];
                if (e >= 0 && e < n_exp) mine[(size_t) e] = in_vram(e) ? 1 : 2;
            }
        if (!second) {
            layer.seq = seq;
            layer.mark = std::move(mine);
            return;
        }
        const bool paired = layer.seq && ds4_progress::wire(uint64_t(layer.seq) + 1) == seq && (int) layer.mark.size() == n_exp;
        if (!paired) return;
        ++pairs;
        for (int e = 0; e < n_exp; ++e) {
            const uint8_t a = layer.mark[(size_t) e], b = mine[(size_t) e];
            if (a) ++(a == 1 ? vram[0] : cpu[0]);
            if (b) ++(b == 1 ? vram[1] : cpu[1]);
            if (a && b) ++(b == 1 ? vram_both : cpu_both);
        }
        layer.seq = 0;
    }
};

}  // namespace ds4_lane_pipe
