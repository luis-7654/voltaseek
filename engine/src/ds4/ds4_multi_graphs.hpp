// src/ds4/ds4_multi_graphs.hpp - maya-ds4 --parallel: how a step of several conversations uses the split CUDA graphs
// (DS4_MULTI_GRAPHS / TLLX_LIVE_multi_graphs).  Host bookkeeping only, no model and no GPU
// (tests/ds4_lane_pipe_test.cpp).
//
// A split graph's key holds the step's rows, its cut, both halves' conversations and every layer's compressor
// completions on each side.  A solo window repeats its few shapes; a step of two conversations rarely does, since
// each one's window length and position phase move on their own.  Mode 1 (today's default) captures every new shape
// - about 75-90 ms of host time (host_timing prep_cap, 19.12.2026) for a window that runs once - and evicts a solo
// bucket for it.  Mode 0 runs every multi step's split window eager (the same launches without a graph: the pipeline
// stays, its output is the same).  Mode 2 replays a resident multi bucket, and captures a shape only once it came
// back kSeen times among the last kRecent multi shapes, into a free bucket or the least recently used multi bucket,
// never a solo one; else eager.
#pragma once

#include "ds4_lane_pipe.hpp"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ds4_multi_graphs {

enum Mode : int { kEager = 0, kAlways = 1, kSeen = 2 };

// "0", "1", "2" (trailing blanks allowed); anything else: -1 (not set)
inline int parse(const char* v) {
    if (v == nullptr || v[0] < '0' || v[0] > '2') return -1;
    for (const char* p = v + 1; *p; ++p)
        if (*p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') return -1;
    return v[0] - '0';
}

// the start's mode: DS4_MULTI_GRAPHS (MAYA_DS4_MULTI_GRAPHS first), 1 when unset or invalid
inline int env_mode() {
    const char* v = std::getenv("MAYA_DS4_MULTI_GRAPHS");
    if (v == nullptr) v = std::getenv("DS4_MULTI_GRAPHS");
    const int m = parse(v);
    return m < 0 ? kAlways : m;
}

// the recent multi shapes and how often each came (exact keys, least recently seen replaced)
struct Seen {
    static constexpr int kRecent = 32;
    static constexpr int kSeen = 3;
    struct Entry {
        ds4_lane_pipe::GraphKey key{};
        uint64_t stamp = 0;
        int visits = 0;
    };
    std::array<Entry, kRecent> e{};
    uint64_t clock = 0;
    // this visit counted: true once the shape came kSeen times (this one included)
    bool visit(const ds4_lane_pipe::GraphKey& key) {
        Entry* victim = &e[0];
        for (auto& x : e) {
            if (x.stamp && x.key == key) {
                victim = &x;
                break;
            }
            if (x.stamp < victim->stamp) victim = &x;
        }
        if (!victim->stamp || !(victim->key == key)) {
            *victim = Entry{};
            victim->key = key;
        }
        victim->stamp = ++clock;
        return ++victim->visits >= kSeen;
    }
    void clear() { *this = Seen{}; }
};

// A full solo cache can lose a frequently replayed graph to one rare
// compressor phase. Remember only missed keys, with no CUDA resources.
// A second miss in the last kRecent eligible misses earns one capture.
// Forget it on promotion so a later eviction starts a fresh observation.
struct SoloReuse {
    static constexpr unsigned kRecent = 16;
    std::array<ds4_lane_pipe::GraphKey, kRecent> recent{};
    unsigned next = 0;

    static bool wide(const ds4_lane_pipe::GraphKey& key) {
        return !key.multi && key.rows == 6 && key.split == 3;
    }

    // With HOT, even a half-empty cache can spend more time on a tail
    // capture than it will ever recover. Let the first 3+3 fill normally.
    bool capture(const ds4_lane_pipe::GraphKey& key, bool full, bool hot) {
        return admit(key, full || (hot && !wide(key)));
    }

    // Prefer recycling a narrower solo split when the LRU would discard
    // a recently used 3+3. Keep the existing LRU for ordinary/multi
    // victims and after a phase change. Never reserve a slot permanently.
    template <class Bucket>
    static Bucket* victim(std::vector<Bucket>& pool, uint64_t clock, const Bucket* active) {
        Bucket *old = nullptr, *tail = nullptr;
        for (auto& b : pool) {
            if (&b == active) continue;
            if (!old || b.used < old->used) old = &b;
            if (b.key.split && !b.key.multi && !wide(b.key) && (!tail || b.used < tail->used))
                tail = &b;
        }
        return old && wide(old->key) && clock - old->used < kRecent ? tail : nullptr;
    }

    // A tune reload changes every split key. Reclaim such a bucket before
    // evicting any graph from this generation, even a non-split one.
    template <class Bucket>
    static Bucket* spare(std::vector<Bucket>& pool, uint32_t tune, const Bucket* active) {
        Bucket* old = nullptr;
        for (auto& b : pool) {
            if (&b == active) continue;
            if (b.mem.empty()) return &b;
            if (!old && b.key.split && b.key.tune != tune) old = &b;
        }
        return old;
    }

    bool admit(const ds4_lane_pipe::GraphKey& key, bool full) {
        if (!full || key.multi) return true;
        for (auto& previous : recent) {
            if (previous.rows && previous == key) {
                previous.rows = 0;
                recent[next].rows = 0;
                next = (next + 1) % kRecent;
                return true;
            }
        }
        recent[next] = key;
        next = (next + 1) % kRecent;
        return false;
    }

    void clear() {
        for (auto& key : recent) key.rows = 0;
        next = 0;
    }
};

}  // namespace ds4_multi_graphs
