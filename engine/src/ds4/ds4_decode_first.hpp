#pragma once

#include <algorithm>
#include <cstddef>

namespace maya::ds4 {

// Only group cuts within one uninterrupted piece. A different
// conversation may own the very next piece.
inline bool shared_run_continues(bool shared, size_t to_cut, size_t taken, size_t room) {
    return shared && taken == to_cut && taken < room;
}

// Only choose within the active read turn. A new short prompt cannot
// jump a reader that has already given way three times.
struct ReadChoice {
    size_t left;
    unsigned skipped;
    bool before(ReadChoice other) const {
        if (skipped >= 3 || other.skipped >= 3) return skipped > other.skipped;
        return left < other.left;
    }
};

// Only credit decode time already delivered beyond the requested share.
// No borrowing from future rounds, no carry across an idle queue.
struct ShareClock {
    double surplus = 0, queued = 0, last = 0, fraction = 0;
    void begin(int mode, double share, bool waiting) {
        if (!waiting || !mode || share <= 0 || fraction != share) *this = {};
        if (mode != 2) surplus = 0;
        fraction = share;
    }
    void record(double ms) {
        queued += ms;
        last = ms;
    }
    void take(int mode, double decoded, double piece) {
        const double due = piece * fraction / (1.0 - fraction);
        surplus = mode == 2 && due > 0 ? std::clamp(decoded + surplus - due, 0.0, last) : 0;
        queued = last = 0;
    }
};

// A read cannot be preempted inside the piece. Track a decaying upper
// cost per row by context, reuse and size (including restream overhead).
struct ReadBudget {
    double cost[4][2][5] = {};
    static int context(size_t p) { return p < 8192 ? 0 : p < 32768 ? 1 : p < 131072 ? 2 : 3; }
    static int width(size_t q) { return q <= 512 ? 0 : q <= 1024 ? 1 : q <= 2048 ? 2 : q <= 4096 ? 3 : 4; }
    void record(size_t p, bool reused, size_t q, double ms) {
        if (q < 128 || ms <= 0) return;
        double& c = cost[context(p)][reused][width(q)];
        c = std::max(ms / q, c * 0.94);
    }
    double estimate(size_t p, bool reused, size_t q) const {
        const auto& c = cost[context(p)][reused];
        int b = width(q);
        // Conservative bootstrap for unmeasured shapes, then measured
        // wall time with 10% margin. Smaller sizes can cost more per row.
        double rate = c[b];
        if (!rate) {
            rate = (b < 2 ? 2.7 : 1.6) * (1.0 + 0.2 * context(p));
            for (int j = 0; j < 5; ++j) rate = std::max(rate, c[j]);
        }
        return 1.10 * q * rate;
    }
    size_t choose(size_t p, bool reused, size_t remaining, size_t limit, double target) const {
        const size_t cap = std::min(limit, remaining);
        if (estimate(p, reused, cap) <= target) return cap;
        for (size_t q = cap / 64 * 64; q >= 128; q -= 64) {
            if (estimate(p, reused, q) > target) continue;
            const size_t pieces = (remaining + q - 1) / q;
            const size_t even = (remaining + pieces - 1) / pieces;
            if (remaining % q < 512 && even >= 128 && estimate(p, reused, even) <= target) return even;
            return q;
        }
        return std::min<size_t>(cap, 128);   // best effort at the minimum
    }
};

// The interval between two writes includes the next decode round. Reserve
// its recent upper cost separately for each number of active answers.
// The slowest observed sample ages out even when no prompt is waiting.
struct DecodeFirst {
    double round_ms[9] = {};

    void record(size_t answering, double ms) {
        if (!answering || ms <= 0) return;
        auto& upper = round_ms[std::min<size_t>(answering, 8)];
        upper = std::max(ms, 0.9 * upper);
    }

    double budget(size_t answering, double gap_ms) const {
        return std::max(1.0, gap_ms - round_ms[std::min<size_t>(answering, 8)]);
    }

    // Pay back a piece with decode time, even for consecutive short reads.
    // Cap the default debt at one target interval after an expensive miss.
    // Explicit share/round settings still take precedence over the defaults.
    static bool due(int rounds, double decoded_ms, double piece_ms, int min_rounds, double share, double gap_ms) {
        if (share > 0) return rounds > 0 && decoded_ms >= piece_ms * share / (1.0 - share);
        return rounds >= min_rounds && decoded_ms >= std::min(piece_ms, gap_ms);
    }

    template<class Act>
    static bool ready(const Act& a) {
        return !a.reading && !a.done && !a.inflight && !a.held;
    }
};

// Return true when the last token is the input of the next model step.
// In a publication-only turn it stays held, with no second write or
// advance on resume. Check cancellation even for an already held token.
template<class Act, class Stopped, class Emit, class Advance>
bool write_ready(Act& a, bool several, bool publish_only, Stopped stopped, Emit emit, Advance advance) {
    if (a.reading || a.inflight || a.done || (publish_only && a.held)) return false;
    for (;;) {
        if (stopped()) {
            a.finish = "cancel";
            a.done = true;
            return false;
        }
        if (a.held) {
            a.held = false;
            return true;
        }
        emit(a);
        if (a.done) return false;
        if (a.got.empty()) {
            a.held = publish_only;
            return !publish_only;
        }
        advance(a);
        if (!several && !publish_only) return false;
    }
}

}  // namespace maya::ds4
