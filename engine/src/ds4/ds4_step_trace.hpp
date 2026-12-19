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
enum Section { Embed, Attention, Routing, Vram, Wait, Combine, Tp, Residual, Head, Gap, Outside, Count };
constexpr const char* names[] = {"embed", "attn", "route", "experts", "wait", "combine", "tp",
                                 "residual", "head", "gap", "outside"};
using Times = std::array<double, Count>;
struct Span { double start, end; Section kind; };

struct Timeline {
    Times full{}, sync{};
    std::vector<Span> spans;
    // The rank's stream is ordered. Count only the intersection with the
    // host's sync interval, including host time outside the event brackets.
    bool build(const std::vector<double>& t, int layers, double lo, double hi) {
        double last = t[0];
        sync[Outside] = hi - lo;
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
        auto post = [&](int il, int side) {
            const double* m = &t[2 + Width * (2 * il + side)];
            return add(Gap, m[Post]) && add(Attention, m[ArBegin]) && add(Tp, m[ArEnd]) &&
                   add(Attention, m[Route]) && add(Routing, m[Experts]) && add(Vram, m[Posted]);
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
