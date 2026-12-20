#pragma once

#include "ds4_lane_pipe.hpp"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <vector>

namespace ds4_trace {

inline unsigned interval(const char* v) {
    if (!v || *v < '0' || *v > '9') return 0;
    char* end;
    long n = std::strtol(v, &end, 10);
    while (*end == ' ' || *end == '\r' || *end == '\n') ++end;
    return !*end && n > 0 && n <= 1000000 ? unsigned(n) : 0;
}

enum Mark { Post, ArBegin, ArEnd, Route, Experts, Posted, Finish, Ready, Combined, Reduced, Done, Width };
enum WaitKind : unsigned char { NoWait, InlineWait, SideWait };
// Only a side-stream Ready can precede Finish. Count just the wait still exposed
// at the join. Combined stays on the main stream, after the join.
inline double ready_time(WaitKind kind, double finish, double ready) {
    return kind == NoWait ? finish : kind == SideWait ? std::max(finish, ready) : ready;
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
               const std::vector<double>* sub = nullptr) {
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
        return add(Embed, t[1]) && ds4_lane_pipe::run(layers, post, finish) &&
               add(Gap, t[t.size()-2]) && add(Head, t.back());
    }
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
