#pragma once

#include "ds4_lane_pipe.hpp"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <vector>

namespace ds4_trace {

// Fixed wall-clock windows between output flushes, with one counter per
// decoding slot. Start a fresh interval on membership changes. A long pause
// must leave empty windows, never smear the next burst over the gap.
struct SlotWindows {
    using Counts = std::array<long long, 8>;   // --parallel 1..8, zero means idle
    static constexpr int ms = 5000;
    Counts last{}, base{};
    double until = 0;

    template<class Emit>
    void sample(double now, const Counts& current, Emit emit) {
        while (until && now >= until) {
            Counts tokens{};
            for (size_t i = 0; i < last.size(); ++i)
                tokens[i] = last[i] ? last[i] - base[i] : -1;
            emit(tokens);
            base = last;
            until += ms;
        }
        bool changed = false;
        int active = 0;
        for (size_t i = 0; i < last.size(); ++i) {
            if (current[i]) ++active;
            if (!!current[i] != !!last[i] || current[i] < last[i]) changed = true;
        }
        if (changed) {
            base = current;
            until = active > 1 ? now + ms : 0;
        }
        last = current;
    }
};

inline unsigned interval(const char* v) {
    if (!v || *v < '0' || *v > '9') return 0;
    char* end;
    long n = std::strtol(v, &end, 10);
    while (*end == ' ' || *end == '\r' || *end == '\n') ++end;
    return !*end && n > 0 && n <= 1000000 ? unsigned(n) : 0;
}

enum Mark { Post, ArBegin, ArEnd, Route, Experts, Posted, Finish, Ready, Combined, Reduced, Done, Width };
enum WaitKind : unsigned char { NoWait, InlineWait, SideWait, SplitWait, SplitLocal, LateWait };
// Project overlapping work onto the main stream. Each mark before its
// join is hidden. Leave out-of-order marks after the join detectable.
inline double finish_time(WaitKind kind, Mark mark, double finish, double stamp) {
    if (mark == Ready && (kind == NoWait || kind == SplitLocal)) return finish;
    if (mark == Ready && kind == SideWait) return std::max(finish, stamp);
    if ((kind == SplitWait || kind == SplitLocal) && mark >= Ready && mark <= Reduced)
        return std::max(finish, stamp);
    return stamp;
}
inline double ready_time(WaitKind kind, double finish, double ready) {
    return finish_time(kind, Ready, finish, ready);
}
enum Section { Embed, Attention, Routing, Vram, Wait, Combine, Tp, Residual, Head, Gap, Outside, Count };
constexpr const char* names[] = {"embed", "attn", "route", "experts", "wait", "combine", "tp",
                                 "residual", "head", "gap", "outside"};
using Times = std::array<double, Count>;
struct Span { double start, end; Section kind; };

// Attention sub-marks between Post and ArBegin, in stream order. Each one
// closes the interval since the previous mark (the first since Post), and
// ArBegin closes the one after SubOa. A part the layer skips is recorded
// back to back with the next mark and so lasts zero.
enum SubMark { SubEngram, SubHc, SubQa, SubProj, SubWin, SubIdx, SubTopk, SubKv, SubSparse, SubRope, SubOa,
               SubWidth };
// The attention's parts. Together they are exactly `attn`; attn_rest is
// ArEnd..Route (HC post, the wait for the HC side stream, ablation).
enum Part { PartHc, PartProj, PartEngram, PartWin, PartIdx, PartTopk, PartSparse, PartOut, PartRest, PartCount };
constexpr const char* part_names[] = {"attn_hc", "attn_proj", "attn_engram", "attn_win", "attn_idx",
                                      "attn_topk", "attn_sparse", "attn_out", "attn_rest"};
// Q6_K calls inside attn_proj and attn_out: details, not additional time.
enum Detail { DetailQaKv, DetailQb, DetailOa, DetailOb, DetailCount };
constexpr const char* detail_names[] = {"proj_qakv", "proj_qb", "out_oa", "out_ob"};
constexpr Part sub_part[SubWidth + 1] = {PartEngram, PartHc, PartProj, PartProj, PartWin, PartIdx,
                                         PartTopk, PartWin, PartSparse, PartOut, PartOut, PartOut};
constexpr int sub_detail[SubWidth + 1] = {-1, -1, DetailQaKv, DetailQb, -1, -1, -1, -1, -1, -1, DetailOa, DetailOb};
using PartTimes = std::array<double, PartCount>;
using DetailTimes = std::array<double, DetailCount>;

// A zero slot is a dropped pick or an expert outside this rank's VRAM.
// Scratch after k may still hold picks from another layer.
inline int distinct_slots(const unsigned long long* slots, int rows, int k, int stride) {
    std::array<unsigned long long, 16*8> used;
    if (rows < 0 || k < 0 || k > stride || rows * k > int(used.size())) return -1;
    int n = 0;
    for (int r = 0; r < rows; ++r)
        for (int i = 0; i < k; ++i)
            if (auto slot = slots[r*stride+i]) used[n++] = slot;
    std::sort(used.begin(), used.begin()+n);
    return int(std::unique(used.begin(), used.begin()+n) - used.begin());
}

inline bool check_slots() {
    const unsigned long long p[] = {7, 7, 9, 0, 7, 9, 8, 0, 9};
    return distinct_slots(p, 3, 2, 3) == 2 && distinct_slots(p, 1, 2, 3) == 1 &&
           distinct_slots(p, 0, 2, 3) == 0 && distinct_slots(p, 3, 3, 3) == 3;
}

// Sweep the host clocks together. The highest active category owns each
// interval. Simultaneous rank submissions have a bucket of their own.
struct RoundTimes {
    enum Kind { Rest, Rank0, Rank1, Both, HeadSync, Sample, SampleSync, Draft, Cpu,
                ArSubmit, Engram, Tick, Rollback, Seed, DeviceAr, LaneWait, Size };
    struct Edge { double at; Kind kind; int delta; };
    using Edges = std::vector<Edge>;
    using Times = std::array<double, Size>;
    static void add(Edges& v, Kind k, double a, double b) {
        v.push_back({a,k,1});
        v.push_back({b,k,-1});
    }
    static Times partition(Edges& v, double start, double end) {
        std::sort(v.begin(), v.end(), [](const Edge& a, const Edge& b) { return a.at < b.at; });
        Times ms{};
        int active[Size] = {};
        double last = start;
        auto until = [&](double t) {
            if (t <= last) return;
            int k = Size-1;
            while (k && !active[k]) --k;
            if (k == Rank1 && active[Rank0]) k = Both;
            ms[k] += t - last;
            last = t;
        };
        for (auto e : v) {
            if (e.at >= end) break;
            until(e.at);
            active[e.kind] += e.delta;
        }
        until(end);
        return ms;
    }
    static bool check() {
        Edges v;
        add(v, Rank0, 0, 6);
        add(v, Rank1, 2, 5);
        add(v, Engram, 3, 5);
        add(v, Engram, 4, 5);
        add(v, Cpu, 5, 6);
        add(v, SampleSync, 7, 10);
        add(v, LaneWait, 8, 11);
        auto ms = partition(v, 1, 9);
        return ms[Rank0] == 1 && ms[Both] == 1 && ms[Engram] == 2 && ms[Cpu] == 1 &&
               ms[Rest] == 1 && ms[SampleSync] == 1 && ms[LaneWait] == 1;
    }
};

// One ordered stream per TP rank. Times are on the same steady clock (ms).
// Experts is the first event after the publisher. A folded router can still
// be grouping when the lane sees its seq, so use the earlier upper bound.
struct PathHalf {
    struct Card {
        double at[Width]{}, submit[Width]{};
        double eg_start = 0, eg_end = 0;
        bool consumes = false;
    } card[2];
    unsigned seq = 0;
    int publisher = -1;
    bool self = false;
    double seen = 0, answered = 0, previous_free = 0;
    double published() const { return publisher < 0 ? 0 : std::min(seen, card[publisher].at[Experts]); }
};

struct Path {
    int layers = 0;
    bool split = false;
    double end[2]{}, submitted = 0;
    std::vector<PathHalf> halves;  // 2 * layer + side, also for solo

    enum Free { Nothing, Cpu, Exchange, Engram };
    // Track how much earlier each frontier moves. A join keeps the measured
    // work after the later input. The earlier input can catch up but cannot
    // contribute a second saving. This also preserves small clock offsets.
    static double join(double a, double da, double b, double db) {
        return std::max(a, b) - std::max(a - da, b - db);
    }
    double saving(Free what) const {
        double gain[2]{}, host[2]{}, lane = 0;
        double response[2]{}, publication[2]{};  // outstanding A and B
        auto issue = [&](const PathHalf& h, int r, Mark mark) {
            const auto& c = h.card[r];
            if (c.submit[mark])
                gain[r] = join(c.at[mark], gain[r], c.submit[mark], host[r]);
        };
        auto ar = [&](const PathHalf& h, Mark begin, Mark finish) {
            const double a = h.card[0].at[begin], b = h.card[1].at[begin];
            const double delta = join(a, gain[0], b, gain[1]);
            for (int r = 0; r < 2; ++r) {
                gain[r] = delta;
                // Even a free collective needs both inputs.
                if (what == Exchange)
                    gain[r] += std::max(0., h.card[r].at[finish] - std::max(a,b));
            }
        };
        auto post = [&](int il, int side) {
            const auto& h = halves[2 * il + side];
            for (int r = 0; r < 2; ++r) {
                const auto& c = h.card[r];
                issue(h, r, Post);
                if (c.eg_end) {
                    // Only the tail that exhausts this rank's queued work
                    // blocks it. A faster GPU may expose a previously hidden wait.
                    const double release = std::min(c.eg_end, c.at[ArBegin]);
                    const double advance = what == Engram ? host[r] + c.eg_end - c.eg_start : 0;
                    gain[r] = join(c.at[Post], gain[r], release, advance);
                    host[r] = advance;
                }
                issue(h, r, ArBegin);
            }
            ar(h, ArBegin, ArEnd);
            for (int r = 0; r < 2; ++r) issue(h, r, Experts);
            if (h.seq) {
                // Keep service, observation latency and the previous job's
                // post-reply work. Never advance an already busy worker twice.
                const double pub = h.published();
                const double dp = gain[h.publisher];
                publication[side] = dp;
                lane = join(pub, dp, h.previous_free, lane);
                response[side] = what == Cpu ? h.answered - pub + dp : lane;
            }
            for (int r = 0; r < 2; ++r) issue(h, r, Posted);
            return true;
        };
        auto finish = [&](int il, int side) {
            const auto& h = halves[2 * il + side];
            for (int r = 0; r < 2; ++r) {
                const auto& c = h.card[r];
                if (split) issue(h, r, Finish);
                if (h.seq && c.consumes) {
                    // Ready can precede the host reply for GPU self-answers.
                    // Keep the observed wait kernel/flag cost after release.
                    const double need = c.at[split ? Finish : Posted];
                    const double release = h.self ? h.published() : std::min(c.at[Ready], h.answered);
                    const double dr = h.self ? publication[side] :
                        std::max(0., release - (h.answered - response[side]));
                    gain[r] = join(need, gain[r], release, dr);
                }
                issue(h, r, Combined);
            }
            ar(h, Combined, Reduced);
            return true;
        };
        if (split) ds4_lane_pipe::run(layers, post, finish);
        else for (int il = 0; il < layers; ++il) {
            post(il, 0);
            finish(il, 0);
        }
        const double tail = join(end[0], gain[0], end[1], gain[1]);
        return join(std::max(end[0], end[1]), tail, submitted, std::min(host[0], host[1]));
    }
    static bool check() {
        return join(5, 2, 4, 0) == 1 && join(5, 2, 5, 2) == 2 && join(3, 1, 6, 0) == 0;
    }
};

struct Residency {
    unsigned evicted = 0;
    bool seen = false, pending = false, tracked = false;
    int misses = 0, jobs = 0;
    void evict(unsigned at) {
        tracked = pending = true;
        seen = false;
        evicted = at;
        misses = jobs = 0;
    }
    bool recent(unsigned now, unsigned n) const { return tracked && now != evicted && now - evicted <= n; }
    bool first_use(unsigned now, unsigned n) {
        if (seen || !recent(now, n)) return false;
        seen = true;
        return true;
    }
    static bool check() {
        Residency v;
        if (v.recent(1, 3)) return false;
        v.evict(0);
        return !v.recent(0, 3) && v.first_use(1, 3) && !v.first_use(2, 3) && v.recent(3, 3) && !v.recent(4, 3);
    }
};

// Conditional length estimates on one *drawn* proposal chain. Include
// correction/bonus once. Never expose the rejected suffix to QCAL training.
struct BlockEstimate {
    double single = 0, block = 0;
    bool fly = false;
    template<class List>
    static BlockEstimate read(const List* p, const List* q, const int* draft, bool fly) {
        BlockEstimate out{1, 1, fly};
        double independent = 1, joint = 1;
        for (int i = 0; i < 5; ++i) {
            auto mass = [&](const List& row) {
                if (row.n < 1 || row.n > 64) return -1.;
                for (int j = 0; j < row.n; ++j)
                    if (row.ids[j] == draft[i]) return double(row.p[j]);
                return 0.;
            };
            const double a = mass(p[i]), b = mass(q[i]);
            if (!(a >= 0 && a <= 1 && b > 0 && b <= 1)) return {};
            independent *= a >= b ? 1. : a/b;
            joint = std::min(1., (joint*a)/b);
            out.single += independent;
            out.block += joint;
        }
        return out;
    }
    static bool check() {
        struct Row { int n = 1, ids[1]{}; double p[1]{1}; };
        Row p[5], q[5];
        int draft[5]{};
        p[0].p[0] = q[1].p[0] = 0.5;
        auto e = read(p, q, draft, true);
        if (!e.fly || e.single != 3.5 || e.block != 5.5) return false;
        p[0].ids[0] = 1;
        if (read(p, q, draft, false).block != 1) return false;
        q[4].p[0] = 0;
        return !read(p, q, draft, false).single;
    }
};

struct Timeline {
    Times full{}, sync{};
    PartTimes part_full{}, part_sync{};
    DetailTimes detail_full{}, detail_sync{};
    bool parts = false;   // sub-marks given and in stream order
    std::vector<Span> spans;
    // The rank's stream is ordered. Count only the intersection with the
    // host's sync interval, including host time outside the event brackets.
    // `sub` (SubWidth a half, laid out like the halves in t) only splits
    // attn further. Disordered sub-marks drop the parts, never the step.
    bool build(const std::vector<double>& t, int layers, double lo, double hi,
               const std::vector<double>* sub = nullptr, bool single = false) {
        double last = t[0];
        sync[Outside] = hi - lo;
        parts = sub && sub->size() >= size_t(SubWidth * 2 * layers);
        auto add = [&](Section k, double end) {
            if (!(end >= last)) return false;
            full[k] += end - last;
            double a = std::max(last, lo), b = std::min(end, hi);
            if (b > a) {
                spans.push_back({a, b, k});
                sync[k] += b - a;
                sync[Outside] -= b - a;
            }
            last = end;
            return true;
        };
        auto clip = [&](double a, double b) { return std::max(0., std::min(b, hi) - std::max(a, lo)); };
        auto split = [&](int il, int side, const double* m) {
            if (!parts) return;
            const double* s = &(*sub)[SubWidth * (2 * il + side)];
            double from = m[Post];
            for (int k = 0; k <= SubWidth; ++k) {
                const double to = k < SubWidth ? s[k] : m[ArBegin];
                if (!(to >= from) || !(to <= m[ArBegin])) {
                    parts = false;
                    return;
                }
                part_full[sub_part[k]] += to - from;
                part_sync[sub_part[k]] += clip(from, to);
                if (sub_detail[k] >= 0) {
                    detail_full[sub_detail[k]] += to - from;
                    detail_sync[sub_detail[k]] += clip(from, to);
                }
                from = to;
            }
            part_full[PartRest] += m[Route] - m[ArEnd];
            part_sync[PartRest] += clip(m[ArEnd], m[Route]);
        };
        auto post = [&](int il, int side) {
            const double* m = &t[2 + Width * (2 * il + side)];
            if (!(add(Gap, m[Post]) && add(Attention, m[ArBegin]) && add(Tp, m[ArEnd]) &&
                  add(Attention, m[Route]) && add(Routing, m[Experts]) && add(Vram, m[Posted]))) return false;
            split(il, side, m);
            return true;
        };
        auto finish = [&](int il, int side) {
            const double* m = &t[2 + Width * (2 * il + side)];
            return add(Gap, m[Finish]) && add(Wait, m[Ready]) && add(Combine, m[Combined]) &&
                   add(Tp, m[Reduced]) && add(Residual, m[Done]);
        };
        if (!add(Embed, t[1])) return false;
        if (single) {
            // Solo has no split join. Reuse Finish for the optional post-AR wait.
            for (int il = 0; il < layers; ++il) {
                const double* m = &t[2 + Width * 2 * il];
                if (!post(il, 0) || !add(Wait, m[Ready]) || !add(Combine, m[Combined]) ||
                    !add(Tp, m[Reduced]) || !add(Wait, m[Finish]) || !add(Residual, m[Done]))
                    return false;
            }
        } else if (!ds4_lane_pipe::run(layers, post, finish)) return false;
        return add(Gap, t[t.size()-2]) && add(Head, t.back());
    }
};

// Separate from the exclusive host partition. Each rank covers the whole
// sampled stream, including work hidden behind host submission.
struct DeviceTimes {
    int samples = 0;
    double wait[2]{}, ar[2]{};
    void add(const Timeline* t) {
        ++samples;
        for (int i = 0; i < 2; ++i) {
            wait[i] += t[i].full[Wait];
            ar[i] += t[i].full[Tp];
        }
    }
    double mean(double ms) const { return samples ? ms / samples : 0; }
};

inline double peer_overlap(const Timeline& a, const Timeline& b) {
    double ms = 0;
    size_t i = 0, j = 0;
    while (i < a.spans.size() && j < b.spans.size()) {
        auto x = a.spans[i], y = b.spans[j];
        if ((x.kind == Wait && y.kind == Tp) || (y.kind == Wait && x.kind == Tp))
            ms += std::max(0., std::min(x.end, y.end) - std::max(x.start, y.start));
        if (x.end <= y.end) ++i;
        else ++j;
    }
    return ms;
}
}  // namespace ds4_trace
