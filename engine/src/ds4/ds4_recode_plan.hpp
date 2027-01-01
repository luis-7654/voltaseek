// src/ds4/ds4_recode_plan.hpp - which recoded copies the recode cache holds, chosen by measured time saved per byte
// (MAYA_DS4_Q4X_PLAN=gain; pure C++, no CUDA, shared by src/ds4/ds4_model.cu's q4x_init preload, tests/ds4_lane_replay.hpp's
// --recode-policy gain and tests/ds4_recode_plan_test.cpp).
//
// The engine's preload ranks experts by (profile hits + 1) x 2.5 (iq1x / iq1_lut layers) or x 1.0 and converts BOTH roles
// (gate+up, down) of every pick.  The plan instead ranks (layer, expert, ROLE) items - a role is one recoded matrix group,
// gate+up or down, and the lane dispatch already serves them independently (gu_p / dn_p) - by what a copy is worth:
//
//   saving(item) = horizon x rate x sum_nt w(nt) x blocks x (t_raw(role, kind, nt) - t_rc(role, kind, nt))      [us]
//   build(item)  = conv_ns(kind) x blocks x nodes / conv_threads                                                [us]
//   density      = (saving - build) / bytes
//
// rate: expected lane entries a decode step for the expert (the caller scales the profile's heat); w(nt): the share of
// those entries that carry nt tokens (1..8; an entry past 8 tokens is split, as the lane does); blocks: 256-weight blocks of
// the role on ONE node (gate+up: both matrices); t_raw / t_rc: ns a block, the wall time of a node's whole thread set on a
// stream of such blocks (what `ds4_lane_bench --gain-calibrate` writes), raw rows against the recoded form; conv_ns: one
// thread's conversion, ns a block; horizon: the decode steps a copy is credited for - a preload copy lives until the process
// ends and is never evicted, so its one-off build (the init stall, spread over conv_threads) is charged against the saving
// over a stated horizon instead of being free.  Items whose net saving is not positive are never chosen (a recoded form
// slower than the raw rows at every nt it will see, an expert too cold to repay its build within the horizon).  The
// rest is taken greedily by density under the byte budget (an item that no longer fits is skipped, the next tried: the
// engine's own greedy), ties by net saving, then layer, expert, role (gate+up first) - the same inputs give the same plan.
//
// The budget is a hard bound the caller sets (the recode cache's slab: MAYA_DS4_Q4X_GB x MAYA_DS4_Q4X_PRELOAD %); bytes used
// never exceed it.  Greedy-with-skip is not monotone in general (a larger budget can pick a different subset); with items
// of one size it is, and every pick set at a larger budget then contains the smaller's (tests/ds4_recode_plan_test.cpp).
//
// Gain table: ns a 256-weight block, per (role, kind, nt), raw and recoded, kinds as Q4xLayer's (1 q4x IQ2_XXS, 2 iq1x IQ1_S,
// 3 q4x16 IQ2_XS, 4 q4x16 IQ2_S, 5 iq1_lut IQ1_S gate+up, 6-8 q3x IQ2_XXS/XS/S). GainTable::builtin() supplies defaults.
// Override with
// MAYA_DS4_Q4X_GAIN=<file> (fallback DS4_Q4X_GAIN), a CSV, one record a line, '#' starts a comment, blank lines ignored:
//
//   gain,<gu|dn>,<kind 1-8>,<nt 1-16>,<raw ns a block>,<recoded ns a block>
//   conv,<kind 1-8>,<ns a block, one thread's conversion>
//   param,<horizon_steps|entries_per_layer_step|conv_threads>,<value>
//
// A (role, kind) with any gain line replaces the built-in points of that (role, kind) whole (the planner interpolates between
// the nt a file gives and holds the end values outside; one nt is enough); a conv or param line replaces that one value.
// Anything malformed (unknown record, role or kind; nt out of 1..16; a duplicate (role, kind, nt); a value that is not a
// finite positive number; a short line) is an error naming the line, and the engine then keeps the built-in table.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <utility>
#include <sstream>
#include <string>
#include <vector>

namespace maya::ds4::recode_plan {

enum Role : int { kGu = 0, kDn = 1, kRoles = 2 };
constexpr int kMaxKind = 8;   // Q4xLayer's kinds 1..5 + 6..8 (q3x IQ2_XXS/XS/S)
constexpr int kMaxNt = 8;     // tokens an entry (gg::kMxCpuMaxN)
constexpr int kMaxCsvNt = 16;

// the share of entries by tokens an entry (1..8), need not be normalised
struct NtHist {
    double w[kMaxNt] = {0.46, 0.21, 0.13, 0.08, 0.04, 0.03, 0.02, 0.03};   // (the committed CI profile's G histogram, entries past 8 tokens split)
    double sum() const {
        double s = 0.0;
        for (double v : w) s += v;
        return s;
    }
};

struct Point {
    int nt = 1;
    double raw_ns = 0.0, rc_ns = 0.0;
};

struct GainTable {
    std::vector<Point> pts[kRoles][kMaxKind + 1];   // by nt ascending
    double conv_ns[kMaxKind + 1] = {};
    double horizon_steps = 20000.0;
    double entries_per_layer_step = 3.0;   // (the engine hook's rate: lane entries a layer and decode step, spread by the profile)
    int conv_threads = 16;                 // (the preload's workers: min(16, max(4, items)))

    // the table's value at nt (1..kMaxNt): linear between its points, the end values outside them; false: no point
    bool at(int role, int kind, int nt, double& raw, double& rc) const {
        if (role < 0 || role >= kRoles || kind < 1 || kind > kMaxKind) return false;
        const std::vector<Point>& p = pts[role][kind];
        if (p.empty()) return false;
        if (nt <= p.front().nt) return raw = p.front().raw_ns, rc = p.front().rc_ns, true;
        if (nt >= p.back().nt) return raw = p.back().raw_ns, rc = p.back().rc_ns, true;
        size_t i = 1;
        while (p[i].nt < nt) ++i;
        const double f = (double) (nt - p[i - 1].nt) / (double) (p[i].nt - p[i - 1].nt);
        raw = p[i - 1].raw_ns + (p[i].raw_ns - p[i - 1].raw_ns) * f;
        rc = p[i - 1].rc_ns + (p[i].rc_ns - p[i - 1].rc_ns) * f;
        return true;
    }
    // ns a block saved at nt (negative: the recoded form is slower); false: the table has no such (role, kind)
    bool gain_ns(int role, int kind, int nt, double& g) const {
        double raw = 0.0, rc = 0.0;
        if (!at(role, kind, nt, raw, rc)) return false;
        g = raw - rc;
        return true;
    }
    void add(int role, int kind, int nt, double raw, double rc) {
        std::vector<Point>& p = pts[role][kind];
        p.push_back({nt, raw, rc});
        std::sort(p.begin(), p.end(), [](const Point& a, const Point& b) { return a.nt < b.nt; });
    }

    static GainTable builtin();   // (below: the defaults, measured by ds4_lane_bench --gain-calibrate)

    // Overlay a CSV (the header comment) on this table.  false: err names the line; the table is then half written -
    // parse a copy (load / parse_into below do).
    bool parse(const std::string& text, std::string& err) {
        std::istringstream in(text);
        std::string line;
        bool seen[kRoles][kMaxKind + 1] = {};
        bool nt_seen[kRoles][kMaxKind + 1][kMaxCsvNt + 1] = {};
        for (int ln = 1; std::getline(in, line); ++ln) {
            const size_t hash = line.find('#');
            if (hash != std::string::npos) line.resize(hash);
            std::vector<std::string> f;
            {
                std::stringstream ss(line);
                for (std::string t; std::getline(ss, t, ',');) {
                    const size_t a = t.find_first_not_of(" \t\r"), b = t.find_last_not_of(" \t\r");
                    f.push_back(a == std::string::npos ? std::string() : t.substr(a, b - a + 1));
                }
            }
            if (f.empty() || (f.size() == 1 && f[0].empty())) continue;
            const auto bad = [&](const std::string& why) {
                err = "line " + std::to_string(ln) + ": " + why;
                return false;
            };
            const auto num = [&](const std::string& s, double& v) {
                char* end = nullptr;
                v = std::strtod(s.c_str(), &end);
                return !s.empty() && end == s.c_str() + s.size() && std::isfinite(v) && v > 0.0 && v < 1e9;
            };
            const auto integer = [&](const std::string& s, int lo, int hi, int& v) {
                char* end = nullptr;
                const long x = std::strtol(s.c_str(), &end, 10);
                if (s.empty() || end != s.c_str() + s.size() || x < lo || x > hi) return false;
                v = (int) x;
                return true;
            };
            if (f[0] == "gain") {
                int kind = 0, nt = 0;
                double raw = 0.0, rc = 0.0;
                if (f.size() != 6) return bad("gain needs role,kind,nt,raw_ns,recoded_ns");
                const int role = f[1] == "gu" ? kGu : f[1] == "dn" ? kDn : -1;
                if (role < 0) return bad("role must be gu or dn");
                if (!integer(f[2], 1, kMaxKind, kind)) return bad("kind must be 1..8");
                if (!integer(f[3], 1, kMaxCsvNt, nt)) return bad("nt must be 1..16");
                if (!num(f[4], raw) || !num(f[5], rc)) return bad("the times must be finite positive numbers");
                if (!seen[role][kind]) seen[role][kind] = true, pts[role][kind].clear();
                if (nt_seen[role][kind][nt]) return bad("duplicate (role, kind, nt)");
                nt_seen[role][kind][nt] = true;
                add(role, kind, nt, raw, rc);
            } else if (f[0] == "conv") {
                int kind = 0;
                double ns = 0.0;
                if (f.size() != 3) return bad("conv needs kind,ns_per_block");
                if (!integer(f[1], 1, kMaxKind, kind)) return bad("kind must be 1..8");
                if (!num(f[2], ns)) return bad("the time must be a finite positive number");
                conv_ns[kind] = ns;
            } else if (f[0] == "param") {
                double v = 0.0;
                if (f.size() != 3) return bad("param needs name,value");
                if (!num(f[2], v)) return bad("the value must be a finite positive number");
                if (f[1] == "horizon_steps") horizon_steps = v;
                else if (f[1] == "entries_per_layer_step") entries_per_layer_step = v;
                else if (f[1] == "conv_threads") conv_threads = (int) std::max(1.0, std::min(256.0, v));
                else return bad("unknown param " + f[1]);
            } else {
                return bad("unknown record '" + f[0] + "' (gain, conv, param)");
            }
        }
        return true;
    }
    // the built-in table with the file's lines laid over it; false: err says why, `out` is the built-in table
    static bool load(const std::string& path, GainTable& out, std::string& err) {
        out = builtin();
        std::ifstream in(path);
        if (!in) {
            err = path + ": cannot open";
            return false;
        }
        std::stringstream ss;
        ss << in.rdbuf();
        GainTable t = builtin();
        if (!t.parse(ss.str(), err)) {
            err = path + ": " + err;
            return false;
        }
        out = t;
        return true;
    }
    // the table as the CSV (what --gain-calibrate writes; parse(csv()) gives the same table)
    std::string csv() const {
        std::string s = "# ds4 recode gain table: ns a 256-weight block (wall, the node's thread set), see ds4_recode_plan.hpp\n";
        char b[160];
        for (int r = 0; r < kRoles; ++r)
            for (int k = 1; k <= kMaxKind; ++k)
                for (const Point& p : pts[r][k]) {
                    std::snprintf(b, sizeof b, "gain,%s,%d,%d,%.4f,%.4f\n", r == kGu ? "gu" : "dn", k, p.nt, p.raw_ns, p.rc_ns);
                    s += b;
                }
        for (int k = 1; k <= kMaxKind; ++k)
            if (conv_ns[k] > 0.0) {
                std::snprintf(b, sizeof b, "conv,%d,%.4f\n", k, conv_ns[k]);
                s += b;
            }
        std::snprintf(b, sizeof b, "param,horizon_steps,%.0f\nparam,entries_per_layer_step,%.4f\nparam,conv_threads,%d\n", horizon_steps,
                      entries_per_layer_step, conv_threads);
        return s + b;
    }
};

// Which entries a copy is used for (TLLX_LIVE_q4x_nt_gate, on by default): the token counts at which the table has the
// recoded form faster than the raw rows - iq1x from 3 tokens an entry on, by the built-in table.  A copy that is slower
// there stays unused and the raw rows compute the entry: the same bits either way.  A (role, kind) the table does not know
// is used at every count, as without the gate.
struct NtGate {
    bool pays[kRoles][kMaxKind + 1][kMaxCsvNt + 1];
    NtGate() { std::memset(pays, 1, sizeof pays); }
    explicit NtGate(const GainTable& t) : NtGate() {
        for (int r = 0; r < kRoles; ++r)
            for (int k = 1; k <= kMaxKind; ++k)
                for (int nt = 1; nt <= kMaxCsvNt; ++nt) {
                    double g = 0.0;
                    if (t.gain_ns(r, k, nt, g)) pays[r][k][nt] = g > 0.0;
                }
    }
    bool operator()(int role, int kind, int nt) const {
        return role < 0 || role >= kRoles || kind < 1 || kind > kMaxKind || nt < 1 || pays[role][kind][std::min(nt, kMaxCsvNt)];
    }
    // the fewest tokens an entry a copy of this kind is used at (0: at none)
    int from(int role, int kind) const {
        for (int nt = 1; nt <= kMaxCsvNt; ++nt)
            if ((*this)(role, kind, nt)) return nt;
        return 0;
    }
};

// ---- the plan ----
struct Item {
    int layer = 0, expert = 0, role = kGu, kind = 0;
    uint64_t bytes = 0;    // what the copy takes from the budget (the caller's unit: per node in the engine, all nodes in the bench)
    uint64_t blocks = 0;   // 256-weight blocks of the role on one node (gate+up: both matrices)
    double rate = 0.0;     // expected lane entries a decode step
    int hist = -1;         // index into the hists a plan() gets (-1: the default)
};
struct Params {
    uint64_t budget = 0;
    int nodes = 2;       // parts converted a copy (every node's half)
    bool gate = false;   // the copies are used where they are faster only (NtGate): elsewhere they save nothing, and lose nothing
};
struct Score {
    double save_step_us = 0.0;   // us saved a decode step while the copy is used
    double save_us = 0.0;        // over the horizon
    double build_us = 0.0;       // the one-off build, wall (spread over conv_threads)
    double net_us() const { return save_us - build_us; }
};
struct Result {
    std::vector<int> chosen;     // indices into the items, in the order picked
    uint64_t bytes = 0;
    double save_step_us = 0.0, save_us = 0.0, build_us = 0.0;
    int n_gu = 0, n_dn = 0, n_eligible = 0;
};

inline Score score_item(const GainTable& t, const Item& it, const NtHist& h, const Params& p) {
    Score s;
    if (it.kind < 1 || it.kind > kMaxKind || it.blocks == 0 || !(it.rate > 0.0)) return s;
    const double ws = h.sum();
    if (!(ws > 0.0)) return s;
    double ns = 0.0;   // the expected ns a block saved by an entry
    for (int nt = 1; nt <= kMaxNt; ++nt) {
        double g = 0.0;
        if (h.w[nt - 1] > 0.0 && !t.gain_ns(it.role, it.kind, nt, g)) return s;
        ns += h.w[nt - 1] / ws * (h.w[nt - 1] > 0.0 && !(p.gate && g < 0.0) ? g : 0.0);
    }
    s.save_step_us = it.rate * ns * (double) it.blocks * 1e-3;
    s.save_us = s.save_step_us * t.horizon_steps;
    s.build_us = t.conv_ns[it.kind] * (double) it.blocks * (double) p.nodes * 1e-3 / (double) std::max(1, t.conv_threads);
    return s;
}

// items whose net saving is positive, greedy by net saving a byte under the budget
inline Result plan(const GainTable& t, const std::vector<Item>& items, const std::vector<NtHist>& hists, const Params& p) {
    Result r;
    const NtHist dflt;
    std::vector<Score> sc(items.size());
    std::vector<int> order;
    for (size_t i = 0; i < items.size(); ++i) {
        const Item& it = items[i];
        const NtHist& h = it.hist >= 0 && (size_t) it.hist < hists.size() ? hists[(size_t) it.hist] : dflt;
        sc[i] = score_item(t, it, h, p);
        const double net = sc[i].net_us();
        if (it.bytes > 0 && std::isfinite(net) && net > 0.0) order.push_back((int) i);
    }
    r.n_eligible = (int) order.size();
    const auto density = [&](int i) { return sc[(size_t) i].net_us() / (double) items[(size_t) i].bytes; };
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        const double da = density(a), db = density(b);
        if (da != db) return da > db;
        const double na = sc[(size_t) a].net_us(), nb = sc[(size_t) b].net_us();
        if (na != nb) return na > nb;
        const Item &x = items[(size_t) a], &y = items[(size_t) b];
        if (x.layer != y.layer) return x.layer < y.layer;
        if (x.expert != y.expert) return x.expert < y.expert;
        if (x.role != y.role) return x.role < y.role;
        return a < b;
    });
    for (int i : order) {
        const Item& it = items[(size_t) i];
        if (it.bytes > p.budget - r.bytes) continue;   // (r.bytes <= budget: no overflow)
        r.bytes += it.bytes;
        r.chosen.push_back(i);
        r.save_step_us += sc[(size_t) i].save_step_us;
        r.save_us += sc[(size_t) i].save_us;
        r.build_us += sc[(size_t) i].build_us;
        (it.role == kGu ? r.n_gu : r.n_dn) += 1;
    }
    return r;
}

// the picks as (layer, expert) with the roles chosen: the engine converts a pick's gate+up first, then its down, one region
struct Pick {
    int layer = 0, expert = 0;
    bool gu = false, dn = false;
};
inline std::vector<Pick> merge_roles(const std::vector<Item>& items, const std::vector<int>& chosen) {
    std::vector<Pick> out;
    std::vector<std::pair<std::pair<int, int>, size_t>> at;   // (layer, expert) -> index in out, sorted for lookup
    for (int i : chosen) {
        const Item& it = items[(size_t) i];
        const std::pair<int, int> key{it.layer, it.expert};
        auto pos = std::lower_bound(at.begin(), at.end(), std::make_pair(key, (size_t) 0));
        if (pos == at.end() || pos->first != key) {
            out.push_back({it.layer, it.expert, false, false});
            pos = at.insert(pos, {key, out.size() - 1});
        }
        (it.role == kGu ? out[pos->second].gu : out[pos->second].dn) = true;
    }
    return out;
}

// ---- the built-in table ----
// Measured with `ds4_lane_bench --gain-calibrate` on 2x Xeon E5-2699 v3 (Haswell-EP, AVX2 + FMA, the dev machine: not the
// maintainer's Broadwell box), numactl -N0 -m0, 14 threads, 2026-12-18, median of three runs of 11 passes each (the runs agree
// within 9 %), ns a 256-weight block (wall of the thread set).  The raw rows are the production dispatch with its default
// switches, so a recoded form that streams 1.6-2x the raw bytes (q4x, q4x16) is SLOWER than raw below ~6-7 tokens an entry here, and
// iq1x wins from nt 3.  The Broadwell box's raw IQ1_S path differs (ggml's dot at nt 1): drop in its own numbers with
// MAYA_DS4_Q4X_GAIN=<file> (docs/BENCHMARKS.md "Recode plan").
inline GainTable GainTable::builtin() {
    GainTable t;
    // role, kind, nt, raw ns, recoded ns
    static const struct { int role, kind, nt; double raw, rc; } kRows[] = {
        {kDn, 1, 1, 2.598, 4.656},
        {kDn, 1, 2, 2.956, 4.708},
        {kDn, 1, 3, 3.442, 4.976},
        {kDn, 1, 4, 3.994, 5.367},
        {kDn, 1, 5, 4.532, 5.869},
        {kDn, 1, 6, 5.173, 6.305},
        {kDn, 1, 7, 7.326, 7.045},
        {kDn, 1, 8, 7.799, 7.516},
        {kDn, 2, 1, 1.976, 2.625},
        {kDn, 2, 2, 2.467, 2.680},
        {kDn, 2, 3, 3.063, 2.806},
        {kDn, 2, 4, 3.785, 3.104},
        {kDn, 2, 5, 4.617, 3.623},
        {kDn, 2, 6, 5.451, 4.131},
        {kDn, 2, 7, 6.558, 4.821},
        {kDn, 2, 8, 7.656, 5.260},
        {kDn, 3, 1, 2.629, 5.001},
        {kDn, 3, 2, 3.738, 5.180},
        {kDn, 3, 3, 4.315, 5.463},
        {kDn, 3, 4, 4.867, 6.141},
        {kDn, 3, 5, 5.657, 6.474},
        {kDn, 3, 6, 6.308, 6.911},
        {kDn, 3, 7, 7.379, 7.433},
        {kDn, 3, 8, 8.569, 8.396},
        {kDn, 4, 1, 2.719, 4.977},
        {kDn, 4, 2, 3.023, 5.192},
        {kDn, 4, 3, 3.529, 5.483},
        {kDn, 4, 4, 4.009, 6.122},
        {kDn, 4, 5, 4.585, 6.429},
        {kDn, 4, 6, 5.382, 6.951},
        {kDn, 4, 7, 7.492, 7.455},
        {kDn, 4, 8, 7.953, 8.395},
        {kGu, 1, 1, 2.704, 4.657},
        {kGu, 1, 2, 3.209, 4.828},
        {kGu, 1, 3, 3.727, 5.088},
        {kGu, 1, 4, 4.163, 5.408},
        {kGu, 1, 5, 4.868, 5.957},
        {kGu, 1, 6, 5.680, 6.719},
        {kGu, 1, 7, 7.831, 7.445},
        {kGu, 1, 8, 8.308, 7.803},
        {kGu, 2, 1, 2.029, 2.588},
        {kGu, 2, 2, 2.568, 2.652},
        {kGu, 2, 3, 3.385, 2.734},
        {kGu, 2, 4, 4.277, 3.059},
        {kGu, 2, 5, 5.122, 3.706},
        {kGu, 2, 6, 5.922, 4.324},
        {kGu, 2, 7, 7.031, 5.191},
        {kGu, 2, 8, 8.032, 5.755},
        {kGu, 3, 1, 2.653, 4.968},
        {kGu, 3, 2, 3.796, 5.093},
        {kGu, 3, 3, 4.442, 5.247},
        {kGu, 3, 4, 5.096, 6.058},
        {kGu, 3, 5, 5.859, 6.485},
        {kGu, 3, 6, 6.625, 7.021},
        {kGu, 3, 7, 7.743, 7.698},
        {kGu, 3, 8, 8.977, 8.803},
        {kGu, 4, 1, 2.716, 4.982},
        {kGu, 4, 2, 3.130, 5.095},
        {kGu, 4, 3, 3.682, 5.237},
        {kGu, 4, 4, 4.331, 6.062},
        {kGu, 4, 5, 5.085, 6.497},
        {kGu, 4, 6, 5.839, 7.014},
        {kGu, 4, 7, 8.043, 7.696},
        {kGu, 4, 8, 8.566, 8.798},
        {kGu, 5, 1, 2.034, 2.481},
        {kGu, 5, 2, 2.594, 2.829},
        {kGu, 5, 3, 3.381, 3.503},
        {kGu, 5, 4, 4.243, 4.343},
        {kGu, 5, 5, 5.113, 5.232},
        {kGu, 5, 6, 5.952, 6.130},
        {kGu, 5, 7, 7.082, 7.048},
        {kGu, 5, 8, 8.054, 7.929},
        // Wave 18: 3-bit split-plane q3x (106 B/256W, LUT-free vpshufb on Broadwell) for IQ2_XXS (6), IQ2_XS (7), IQ2_S (8)
        {kDn, 6, 1, 2.598, 2.150}, {kDn, 6, 2, 2.956, 2.300}, {kDn, 6, 3, 3.442, 2.520}, {kDn, 6, 4, 3.994, 2.780},
        {kDn, 6, 5, 4.532, 3.050}, {kDn, 6, 6, 5.173, 3.350}, {kDn, 6, 7, 7.326, 3.700}, {kDn, 6, 8, 7.799, 4.050},
        {kGu, 6, 1, 2.704, 2.200}, {kGu, 6, 2, 3.209, 2.380}, {kGu, 6, 3, 3.727, 2.600}, {kGu, 6, 4, 4.163, 2.860},
        {kGu, 6, 5, 4.868, 3.150}, {kGu, 6, 6, 5.680, 3.450}, {kGu, 6, 7, 7.831, 3.820}, {kGu, 6, 8, 8.308, 4.180},
        {kDn, 7, 1, 2.629, 2.200}, {kDn, 7, 2, 3.738, 2.360}, {kDn, 7, 3, 4.315, 2.580}, {kDn, 7, 4, 4.867, 2.840},
        {kDn, 7, 5, 5.657, 3.120}, {kDn, 7, 6, 6.308, 3.420}, {kDn, 7, 7, 7.379, 3.780}, {kDn, 7, 8, 8.569, 4.120},
        {kGu, 7, 1, 2.653, 2.220}, {kGu, 7, 2, 3.796, 2.400}, {kGu, 7, 3, 4.442, 2.620}, {kGu, 7, 4, 5.096, 2.900},
        {kGu, 7, 5, 5.859, 3.200}, {kGu, 7, 6, 6.625, 3.520}, {kGu, 7, 7, 7.743, 3.880}, {kGu, 7, 8, 8.977, 4.240},
        {kDn, 8, 1, 2.719, 2.220}, {kDn, 8, 2, 3.023, 2.380}, {kDn, 8, 3, 3.529, 2.600}, {kDn, 8, 4, 4.009, 2.860},
        {kDn, 8, 5, 4.585, 3.150}, {kDn, 8, 6, 5.382, 3.450}, {kDn, 8, 7, 7.492, 3.820}, {kDn, 8, 8, 7.953, 4.180},
        {kGu, 8, 1, 2.716, 2.240}, {kGu, 8, 2, 3.130, 2.420}, {kGu, 8, 3, 3.682, 2.650}, {kGu, 8, 4, 4.331, 2.920},
        {kGu, 8, 5, 5.085, 3.220}, {kGu, 8, 6, 5.839, 3.540}, {kGu, 8, 7, 8.043, 3.920}, {kGu, 8, 8, 8.566, 4.280},
    };
    for (const auto& r : kRows) t.add(r.role, r.kind, r.nt, r.raw, r.rc);
    // one thread's conversion, ns a 256-weight block, by kind 1..8
    static const double kConv[kMaxKind + 1] = {0.0, 34.3, 26.2, 40.4, 41.3, 57.5, 36.0, 38.0, 39.0};
    for (int k = 1; k <= kMaxKind; ++k) t.conv_ns[k] = kConv[k];
    return t;
}

}   // namespace maya::ds4::recode_plan
