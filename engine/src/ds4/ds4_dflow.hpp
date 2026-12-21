// src/ds4/ds4_dflow.hpp - decode flow for maya-ds4: on a tensor-parallel pair of GPUs the second GPU computes part of a
// decode step's CPU-lane experts.  It reads them straight out of their pinned RAM copies over its own PCIe link while
// the CPU lane computes the rest.  Here: the host side's arithmetic, without a GPU (tests/ds4_dflow_test.cpp).
// ds4_dflow.cuh pulls them on the device, ds4_model.cu runs both.
//
// Why the second GPU: it waits at every all-reduce for the first one, which also collects the CPU lane's answer, and
// it has the wider PCIe link.  It computes whole experts, not its tensor-parallel share, so a pull is three plain
// matrices and its part joins the second GPU's own sum before the all-reduce: every expert still counts exactly once.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace maya::ds4::dflow {

constexpr int kMaxSlots = 8;    // streamed experts a half takes at most (its staging slots)
constexpr int kMaxParts = 4;    // a RAM copy's NUMA parts at most
constexpr int kSegs = 3 * kMaxParts;   // an expert's pieces: matrix r's part X is piece r * kMaxParts + X
constexpr int kEnt = 16 * 8;    // a half's routing entries: token t's pick i is entry t * 8 + i

/// A half's pull, host-mapped, a ring by the request's seq.  The host writes it before its CPU lane starts and stores
/// seq last.  The device copies the experts into its staging slots, then stores done.
struct Pull {
    unsigned seq;
    unsigned done;
    int n;               // streamed experts, 0: none
    int T;               // the half's tokens
    unsigned long long t_beg, t_end;   // the device's clock (ns) around the copy
    int exp[kMaxSlots];                // slot j's expert: the device matches its own routing by number, so the order
                                       // of a token's picks need not agree with the publisher's
    unsigned long long src[kMaxSlots][kSegs];   // the pieces' device addresses
};

/// A layer's expert as its blob: each matrix's offset in the blob, the bytes of one NUMA part of it, the parts
struct Mats {
    unsigned long long tr[3];
    unsigned long long nb[3];
    int parts;
};

/// Matrix r of `rows` rows of `row_bytes` split over `parts` NUMA parts: a part's bytes, 0 when it cannot be pulled as
/// whole 16-byte words
inline unsigned long long part_bytes(int rows, size_t row_bytes, int parts) {
    if (parts < 1 || parts > kMaxParts || rows <= 0 || rows % parts != 0) return 0;
    const unsigned long long nb = (unsigned long long) (rows / parts) * row_bytes;
    return nb % 16 == 0 ? nb : 0;
}

inline bool mats_ok(const Mats& m, size_t blob) {
    if (m.parts < 1 || m.parts > kMaxParts) return false;
    for (int r = 0; r < 3; ++r)
        if (m.nb[r] == 0 || m.tr[r] % 16 != 0 || m.tr[r] + m.nb[r] * (unsigned long long) m.parts > blob) return false;
    return true;
}

/// Measured costs, per MB of an expert's weights and per half.  The start values are Dec 21 estimates for two
/// E5-2680 v4 and a V100 on PCIe 3.0 x16; decode replaces them with its own times (Ema).
struct Costs {
    double c = 0.047;   // the CPU lane, ms a MB
    double p = 0.095;   // the pull, ms a MB
    double op = 0.05;   // the pull's fixed cost, ms (its launch and the poll)
    double oc = 0.02;   // the CPU lane's fixed cost a call, ms
};

/// The slower lane's time for a half of n CPU-lane experts when m of them stream
inline double half_ms(const Costs& k, double mb, int n, int m) {
    const double cpu = m < n ? k.oc + (n - m) * k.c * mb : 0.0;
    const double flow = m > 0 ? k.op + m * k.p * mb : 0.0;
    return std::max(cpu, flow);
}

/// How many of a half's n CPU-lane experts stream: the most (at most cap) whose slower lane ends within slack ms of the
/// best split.  Fewer than min_n: none.  slack lets the CPU lane drop work that the pipeline hides anyway.
inline int choose(const Costs& k, double mb, int n, int cap, int min_n, double slack) {
    cap = std::min({cap, n, kMaxSlots});
    if (cap <= 0 || n < std::max(1, min_n) || mb <= 0) return 0;
    double best = half_ms(k, mb, n, 0);
    for (int m = 1; m <= cap; ++m) best = std::min(best, half_ms(k, mb, n, m));
    for (int m = cap; m > 0; --m)
        if (half_ms(k, mb, n, m) <= best + std::max(0.0, slack) + 1e-9) return m;
    return 0;
}

/// One distinct CPU-lane expert of a half: its rows and whether its RAM copy can be pulled
struct Cand {
    int e = 0;
    int rows = 0;
    bool ok = false;
};

/// The experts the flow takes, by their place in c: the most rows first, then the lower expert.  Returns how many.
inline int pick(const std::vector<Cand>& c, const Costs& k, double mb, int cap, int min_n, double slack, int* out) {
    int idx[kEnt], ok = 0;
    for (int i = 0; i < (int) c.size() && i < kEnt; ++i)
        if (c[(size_t) i].ok) idx[ok++] = i;
    // (an expert that cannot stream stays the CPU lane's, so it counts there)
    const int m = std::min(ok, choose(k, mb, (int) c.size(), std::min(cap, ok), min_n, slack));
    std::partial_sort(idx, idx + m, idx + ok, [&](int a, int b) {
        const Cand &x = c[(size_t) a], &y = c[(size_t) b];
        return x.rows != y.rows ? x.rows > y.rows : x.e < y.e;
    });
    for (int j = 0; j < m; ++j) out[j] = idx[j];
    return m;
}

/// A half's CPU-lane picks (expert, entry t * 8 + i), sorted by expert: the experts the flow takes leave picks (the
/// others keep their order) and go into P - their numbers, their pieces' addresses, n.  src(e, r, X) is the
/// device address of expert e's matrix r part X, 0 when the second GPU cannot read it (that expert stays the CPU
/// lane's).  P.seq stays the caller's, who stores it last.  Returns the experts taken, *rows their entries.
template <class Src>
int take(Pull& P, std::vector<std::pair<int, int>>& picks, int T, int parts, const Costs& k, double mb, int cap,
         int min_n, double slack, Src src, int* rows = nullptr) {
    P.n = 0;
    P.T = T;
    for (int j = 0; j < kMaxSlots; ++j) P.exp[j] = -1;
    if (rows != nullptr) *rows = 0;
    if (cap <= 0 || picks.empty() || parts < 1 || parts > kMaxParts) return 0;
    std::vector<Cand> cand;
    std::vector<std::pair<size_t, size_t>> at;   // an expert's picks [first, last)
    for (size_t a = 0; a < picks.size();) {
        size_t b = a;
        while (b < picks.size() && picks[b].first == picks[a].first) ++b;
        Cand c;
        c.e = picks[a].first;
        c.rows = (int) (b - a);
        c.ok = true;
        for (int r = 0; r < 3 && c.ok; ++r)
            for (int X = 0; X < parts && c.ok; ++X) c.ok = src(c.e, r, X) != 0;
        cand.push_back(c);
        at.push_back({a, b});
        a = b;
    }
    int out[kMaxSlots];
    const int m = pick(cand, k, mb, cap, min_n, slack, out);
    if (m == 0) return 0;
    std::vector<char> gone(picks.size(), 0);
    int nr = 0;
    for (int j = 0; j < m; ++j) {
        const int e = cand[(size_t) out[j]].e;
        P.exp[j] = e;
        for (int r = 0; r < 3; ++r)
            for (int X = 0; X < parts; ++X) P.src[j][r * kMaxParts + X] = src(e, r, X);
        for (size_t q = at[(size_t) out[j]].first; q < at[(size_t) out[j]].second; ++q) {
            gone[q] = 1;
            ++nr;
        }
    }
    size_t w = 0;
    for (size_t q = 0; q < picks.size(); ++q)
        if (!gone[q]) picks[w++] = picks[q];
    picks.resize(w);
    P.n = m;
    if (rows != nullptr) *rows = nr;
    return m;
}

/// A running mean that starts at its first sample
struct Ema {
    double v = 0;
    long long n = 0;
    void add(double x, double a = 0.05) {
        if (!(x > 0)) return;
        v = n++ == 0 ? x : v + a * (x - v);
    }
};

}  // namespace maya::ds4::dflow
