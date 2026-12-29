// tests/ds4_recode_plan_test.cpp - src/ds4/ds4_recode_plan.hpp (MAYA_DS4_Q4X_PLAN=gain): the plan's scoring and its greedy under
// the byte budget, the gain table's CSV (valid and invalid), and a copy of the engine hook's glue (ds4_model.cu q4x_init's
// preload: candidates from layers, the plan's picks as regions of the slab) checked against the plain greedy it replaces.
// CPU only, no model, no GPU.
#include "../src/ds4/ds4_recode_plan.hpp"
#include "../src/ds4/ds4_room.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace rp = maya::ds4::recode_plan;

namespace {

int g_failed = 0;
#define CHECK(c)                                                                \
    do {                                                                        \
        if (!(c)) {                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);   \
            ++g_failed;                                                         \
        }                                                                       \
    } while (0)

struct Lcg {
    uint64_t s;
    explicit Lcg(uint64_t seed) : s(seed * 6364136223846793005ull + 1442695040888963407ull) {}
    uint64_t next() { return (s = s * 6364136223846793005ull + 1442695040888963407ull) >> 17; }
    uint64_t below(uint64_t n) { return next() % n; }
    double u() { return (double) (next() & 0xffffff) / (double) 0x1000000; }
};

// a table with round numbers: kind 2 gu loses 1 ns at nt 1 and wins 4 from nt 2, kind 1 dn never wins, kind 3 dn always wins; one thread's conversion 100 ns
rp::GainTable make_table() {
    rp::GainTable t;
    for (int nt = 1; nt <= 8; ++nt) {
        t.add(rp::kGu, 2, nt, 10.0 + nt, nt == 1 ? 12.0 : 6.0 + nt);   // nt 1: -1 ns, then +4
        t.add(rp::kDn, 1, nt, 10.0, 14.0);                              // always slower
        t.add(rp::kDn, 3, nt, 10.0, 7.0);                               // +3
    }
    t.conv_ns[1] = t.conv_ns[2] = t.conv_ns[3] = 100.0;
    t.horizon_steps = 1000.0, t.conv_threads = 4;
    return t;
}
rp::NtHist hist_of(std::initializer_list<double> w) {
    rp::NtHist h;
    std::fill(h.w, h.w + rp::kMaxNt, 0.0);
    int i = 0;
    for (double v : w) h.w[i++] = v;
    return h;
}

void test_score() {
    const rp::GainTable t = make_table();
    rp::Params p;
    p.nodes = 2;
    rp::Item it;
    it.role = rp::kDn, it.kind = 3, it.bytes = 1000, it.blocks = 1000, it.rate = 0.5;
    // 3 ns saved a block, 1000 blocks, 0.5 entries a step: 1.5 us a step; x 1000 steps; build 100 ns x 1000 x 2 nodes / 4 threads = 50 us
    const rp::Score s = rp::score_item(t, it, hist_of({1.0, 1.0}), p);
    CHECK(std::fabs(s.save_step_us - 1.5) < 1e-9);
    CHECK(std::fabs(s.save_us - 1500.0) < 1e-6);
    CHECK(std::fabs(s.build_us - 50.0) < 1e-9);
    CHECK(std::fabs(s.net_us() - 1450.0) < 1e-6);
    // the histogram weighs the nt: kind 2 gu saves -1 ns at nt 1, +4 ns after: all of the weight on nt 1 loses, half and half gains
    it.role = rp::kGu, it.kind = 2;
    CHECK(rp::score_item(t, it, hist_of({1.0}), p).save_us < 0.0);
    CHECK(std::fabs(rp::score_item(t, it, hist_of({1.0, 1.0}), p).save_step_us - 0.5 * (0.5 * (-1.0) + 0.5 * 4.0) * 1000 * 1e-3) < 1e-9);
    // a zero rate, no blocks, an empty histogram, a kind the table lacks: nothing saved
    it.rate = 0.0;
    CHECK(rp::score_item(t, it, hist_of({1.0, 1.0}), p).save_us == 0.0);
    it.rate = 0.5, it.blocks = 0;
    CHECK(rp::score_item(t, it, hist_of({1.0, 1.0}), p).save_us == 0.0);
    it.blocks = 1000;
    CHECK(rp::score_item(t, it, hist_of({}), p).save_us == 0.0);
    it.kind = 4;
    CHECK(rp::score_item(t, it, hist_of({1.0, 1.0}), p).save_us == 0.0);
    // the same table's weights outside the table's nt (an nt the file did not give) hold the end value
    double raw = 0, rc = 0;
    rp::GainTable u;
    u.add(rp::kGu, 2, 2, 10.0, 8.0), u.add(rp::kGu, 2, 4, 20.0, 12.0);
    CHECK(u.at(rp::kGu, 2, 1, raw, rc) && raw == 10.0 && rc == 8.0);
    CHECK(u.at(rp::kGu, 2, 3, raw, rc) && std::fabs(raw - 15.0) < 1e-12 && std::fabs(rc - 10.0) < 1e-12);
    CHECK(u.at(rp::kGu, 2, 8, raw, rc) && raw == 20.0 && rc == 12.0);
    CHECK(!u.at(rp::kDn, 2, 3, raw, rc) && !u.at(rp::kGu, 0, 3, raw, rc) && !u.at(rp::kGu, rp::kMaxKind + 1, 3, raw, rc) && !u.at(2, 2, 3, raw, rc));
}

// items: n experts of 3 layers, both roles (kinds 2 gu, 3 dn), bytes by role, heat falling with the expert's index
std::vector<rp::Item> make_items(int layers, int experts, uint64_t gu_b, uint64_t dn_b, bool uniform, uint64_t seed) {
    Lcg r(seed);
    std::vector<rp::Item> v;
    for (int l = 0; l < layers; ++l)
        for (int e = 0; e < experts; ++e) {
            const double rate = 0.8 / (1.0 + e) * (0.5 + r.u());
            rp::Item g, d;
            g.layer = d.layer = l, g.expert = d.expert = e;
            g.role = rp::kGu, g.kind = 2, g.bytes = uniform ? gu_b : gu_b / 2 + r.below(gu_b), g.blocks = 4000, g.rate = rate;
            d.role = rp::kDn, d.kind = 3, d.bytes = uniform ? dn_b : dn_b / 2 + r.below(dn_b), d.blocks = 2000, d.rate = rate;
            v.push_back(g), v.push_back(d);
        }
    return v;
}
std::vector<std::tuple<int, int, int>> keys(const std::vector<rp::Item>& items, const rp::Result& r) {
    std::vector<std::tuple<int, int, int>> k;
    for (int i : r.chosen) k.push_back({items[(size_t) i].layer, items[(size_t) i].expert, items[(size_t) i].role});
    return k;
}

void test_budget() {
    const rp::GainTable t = make_table();
    const std::vector<rp::NtHist> hists = {hist_of({1.0, 2.0, 2.0, 1.0})};
    for (int uniform = 0; uniform < 2; ++uniform) {
        std::vector<rp::Item> items = make_items(3, 20, 1000, uniform ? 1000 : 700, uniform != 0, 5u + (uint64_t) uniform);
        for (rp::Item& it : items) it.hist = 0;
        rp::Params p;
        uint64_t all = 0;
        for (const rp::Item& it : items) all += it.bytes;
        rp::Result prev;
        uint64_t last_bytes = 0;
        std::vector<std::tuple<int, int, int>> prev_keys;
        double prev_save = -1.0;
        for (uint64_t budget = 0; budget <= all + 50; budget += 137) {
            p.budget = budget;
            const rp::Result r = rp::plan(t, items, hists, p);
            uint64_t sum = 0;
            for (int i : r.chosen) sum += items[(size_t) i].bytes;
            CHECK(sum == r.bytes);       // (the bytes it reports are the picks')
            CHECK(r.bytes <= budget);    // (never above the budget)
            std::set<int> uniq(r.chosen.begin(), r.chosen.end());
            CHECK(uniq.size() == r.chosen.size());
            // the budget is used: no eligible item that still fits was left out
            std::set<int> in(r.chosen.begin(), r.chosen.end());
            for (size_t i = 0; i < items.size(); ++i)
                if (!in.count((int) i) && rp::score_item(t, items[i], hists[0], p).net_us() > 0.0)
                    CHECK(items[i].bytes > budget - r.bytes);
            if (uniform) {   // (one size: the picks at a budget are a prefix of the picks at a larger one)
                const auto k = keys(items, r);
                CHECK(k.size() >= prev_keys.size() && std::equal(prev_keys.begin(), prev_keys.end(), k.begin()));
                prev_keys = k;
                CHECK(r.save_us >= prev_save);
                prev_save = r.save_us;
            }
            CHECK(r.bytes >= last_bytes || !uniform);
            last_bytes = r.bytes;
        }
        // the budget hit exactly: the first picks' bytes as the budget take them all and nothing else of that size class
        p.budget = all;
        const rp::Result full = rp::plan(t, items, hists, p);
        int eligible = 0;
        for (const rp::Item& it : items) eligible += rp::score_item(t, it, hists[0], p).net_us() > 0.0;
        CHECK((int) full.chosen.size() == eligible && full.n_eligible == eligible);   // (a budget for everything: every paying item)
    }
}

void test_exact_budget() {
    const rp::GainTable t = make_table();
    std::vector<rp::Item> items;
    for (int e = 0; e < 4; ++e) {
        rp::Item g;
        g.layer = 0, g.expert = e, g.role = rp::kGu, g.kind = 2, g.bytes = 100 + (uint64_t) e, g.blocks = 1000, g.rate = 1.0 / (1 + e);
        items.push_back(g);
    }
    const std::vector<rp::NtHist> hists;   // (the default histogram)
    rp::Params p;
    uint64_t all = 0;
    for (const rp::Item& it : items) all += it.bytes;
    p.budget = all;
    CHECK(rp::plan(t, items, hists, p).bytes == all);        // (exactly the budget)
    p.budget = all - 1;
    const rp::Result r = rp::plan(t, items, hists, p);
    CHECK(r.bytes <= all - 1 && r.chosen.size() < 4);
    p.budget = 0;
    CHECK(rp::plan(t, items, hists, p).chosen.empty());
    p.budget = 99;
    CHECK(rp::plan(t, items, hists, p).chosen.empty());      // (no item fits)
    items.push_back(items[0]);
    items.back().bytes = 0;
    p.budget = all;
    for (int i : rp::plan(t, items, hists, p).chosen) CHECK(items[(size_t) i].bytes > 0);   // (a copy of no bytes is no copy)
}

void test_roles() {
    const std::vector<rp::NtHist> hists;
    rp::Params p;
    p.budget = ~(uint64_t) 0 >> 2;
    auto one = [&](const rp::GainTable& t, int role, int kind) {
        rp::Item it;
        it.role = role, it.kind = kind, it.bytes = 10, it.blocks = 1000, it.rate = 1.0;
        return rp::plan(t, {it}, hists, p).chosen.size();
    };
    rp::GainTable t = make_table();
    CHECK(one(t, rp::kGu, 2) == 1);   // (gate+up pays, with the default histogram)
    CHECK(one(t, rp::kDn, 1) == 0);   // (the 4-bit down copy that is slower than raw: never)
    CHECK(one(t, rp::kDn, 3) == 1);
    CHECK(one(t, rp::kGu, 3) == 0);   // (the table has no gate+up point for kind 3)
    // one expert, both roles: the paying role is picked alone, in either direction
    rp::Item g, d;
    g.role = rp::kGu, g.kind = 2, d.role = rp::kDn, d.kind = 1;
    g.bytes = d.bytes = 10, g.blocks = d.blocks = 1000, g.rate = d.rate = 1.0;
    rp::Result r = rp::plan(t, {g, d}, hists, p);
    CHECK(r.chosen.size() == 1 && r.n_gu == 1 && r.n_dn == 0);
    d.kind = 3;
    r = rp::plan(t, {g, d}, hists, p);
    CHECK(r.chosen.size() == 2 && r.n_gu == 1 && r.n_dn == 1);
    const std::vector<rp::Pick> picks = rp::merge_roles({g, d}, r.chosen);
    CHECK(picks.size() == 1 && picks[0].gu && picks[0].dn);
    g.expert = 1, d.expert = 0;   // (two experts: one with gate+up only, one with down only)
    rp::Item d1 = d;
    d1.expert = 1, d1.kind = 1;
    r = rp::plan(t, {g, d, d1}, hists, p);   // g: expert 1 gu; d: expert 0 dn; d1: expert 1 dn (never)
    const std::vector<rp::Pick> pk = rp::merge_roles({g, d, d1}, r.chosen);
    CHECK(pk.size() == 2);
    for (const rp::Pick& x : pk) CHECK(x.expert == 0 ? (!x.gu && x.dn) : (x.expert == 1 && x.gu && !x.dn));
    // a cold expert does not repay its build within the horizon; the same expert hotter does
    rp::Item c = g;
    c.expert = 0, c.rate = 1e-9;
    CHECK(rp::plan(t, {c}, hists, p).chosen.empty());
    c.rate = 0.1;
    CHECK(rp::plan(t, {c}, hists, p).chosen.size() == 1);
    // a negative or zero rate and a bad kind
    c.rate = -1.0;
    CHECK(rp::plan(t, {c}, hists, p).chosen.empty());
    c.rate = 1.0, c.kind = 0;
    CHECK(rp::plan(t, {c}, hists, p).chosen.empty());
    c.kind = 9;
    CHECK(rp::plan(t, {c}, hists, p).chosen.empty());
}

void test_ties() {
    const rp::GainTable t = make_table();
    const std::vector<rp::NtHist> hists;
    std::vector<rp::Item> items;
    for (int l = 0; l < 3; ++l)
        for (int e = 0; e < 5; ++e)
            for (int role = 0; role < 2; ++role) {
                rp::Item it;
                it.layer = l, it.expert = e, it.role = role, it.kind = role == rp::kGu ? 2 : 3;
                it.bytes = 100, it.blocks = 1000, it.rate = 1.0;   // (the same score for every gate+up, and for every down)
                items.push_back(it);
            }
    rp::Params p;
    p.budget = 750;
    const auto base = keys(items, rp::plan(t, items, hists, p));
    CHECK(!base.empty());
    Lcg r(77);
    for (int round = 0; round < 20; ++round) {   // (the input order never changes the plan)
        std::vector<rp::Item> sh = items;
        for (size_t i = sh.size() - 1; i > 0; --i) std::swap(sh[i], sh[r.below(i + 1)]);
        CHECK(keys(sh, rp::plan(t, sh, hists, p)) == base);
    }
    // within one density: lower layer, then expert, then role (gate+up before down)
    for (size_t i = 1; i < base.size(); ++i) {
        const auto &a = base[i - 1], &b = base[i];
        const double da = std::get<2>(a) == rp::kGu ? 1.0 : 0.0, db = std::get<2>(b) == rp::kGu ? 1.0 : 0.0;
        if (da == db) CHECK(std::make_tuple(std::get<0>(a), std::get<1>(a)) < std::make_tuple(std::get<0>(b), std::get<1>(b)));
    }
    CHECK(rp::plan(t, items, hists, p).chosen == rp::plan(t, items, hists, p).chosen);   // (twice: the same)
}

void test_csv() {
    // the built-in table: every role/kind the engine meets has points and a conversion cost
    const rp::GainTable b = rp::GainTable::builtin();
    for (int k = 1; k <= rp::kMaxKind; ++k) {
        CHECK(b.conv_ns[k] > 0.0);
        CHECK(!b.pts[rp::kGu][k].empty());
        CHECK(k == 5 || !b.pts[rp::kDn][k].empty() || k == 2);
        for (int r = 0; r < rp::kRoles; ++r)
            for (const rp::Point& pt : b.pts[r][k]) CHECK(pt.nt >= 1 && pt.nt <= rp::kMaxNt && pt.raw_ns > 0.0 && pt.rc_ns > 0.0);
    }
    // a round trip
    rp::GainTable t;
    std::string err;
    CHECK(t.parse(b.csv(), err));
    CHECK(t.csv() == b.csv());
    // a partial file lays over the built-in table: that (role, kind) replaced whole, the rest kept
    rp::GainTable o = b;
    const std::string text =
        "# a comment\n\n  gain , gu , 2 , 1 , 3.5 , 2.5   # trailing comment\r\ngain,gu,2,4,6.5,3.5\nconv,2,77.5\nparam,horizon_steps,500\nparam,conv_threads,3\nparam,entries_per_layer_step,2.5\n";
    CHECK(o.parse(text, err));
    CHECK(o.pts[rp::kGu][2].size() == 2 && o.pts[rp::kGu][2][0].nt == 1 && o.pts[rp::kGu][2][1].nt == 4);
    CHECK(o.pts[rp::kGu][1] .size() == b.pts[rp::kGu][1].size());
    CHECK(o.conv_ns[2] == 77.5 && o.conv_ns[1] == b.conv_ns[1]);
    CHECK(o.horizon_steps == 500.0 && o.conv_threads == 3 && o.entries_per_layer_step == 2.5);
    double raw = 0, rc = 0;
    CHECK(o.at(rp::kGu, 2, 2, raw, rc) && std::fabs(raw - 3.5 - 3.0 / 3.0) < 1e-12);   // (nt 2: a third of the way from 3.5 to 6.5)
    // invalid files: each names its line
    const char* bad[] = {
        "gain,gu,2,1,3.5\n",                      // short
        "gain,gu,2,1,3.5,2.5,9\n",                // long
        "gain,up,2,1,3.5,2.5\n",                  // role
        "gain,gu,0,1,3.5,2.5\n",                  // kind 0
        "gain,gu,9,1,3.5,2.5\n",                  // kind 9 (out of range)
        "gain,gu,2,0,3.5,2.5\n",                  // nt 0
        "gain,gu,2,17,3.5,2.5\n",                 // nt 17
        "gain,gu,2,1,-3.5,2.5\n",                 // negative
        "gain,gu,2,1,0,2.5\n",                    // zero
        "gain,gu,2,1,nan,2.5\n",                  // nan
        "gain,gu,2,1,inf,2.5\n",                  // inf
        "gain,gu,2,1,3.5x,2.5\n",                 // not a number
        "gain,gu,2,1,,2.5\n",                     // empty field
        "gain,gu,2,1.5,3.5,2.5\n",                // fractional nt
        "gain,gu,2,1,3.5,2.5\ngain,gu,2,1,3,2\n", // duplicate
        "conv,2\n",                               // short
        "conv,2,-1\n",
        "conv,9,10\n",
        "param,horizon_steps\n",
        "param,horizon_steps,0\n",
        "param,speed,3\n",
        "frob,1,2,3\n",
        "gain,gu,2,1,3.5,2.5\ngarbage\n",
    };
    for (const char* s : bad) {
        rp::GainTable x = b;
        err.clear();
        CHECK(!x.parse(s, err));
        CHECK(err.rfind("line ", 0) == 0);
    }
    err.clear();
    rp::GainTable x = b;
    CHECK(!x.parse("gain,gu,2,1,3.5,2.5\ngarbage\n", err) && err.rfind("line 2:", 0) == 0);
    // load(): a missing file keeps the built-in table; a bad file too; a good one is laid over it
    rp::GainTable l;
    CHECK(!rp::GainTable::load("/nonexistent/dir/gain.csv", l, err) && l.csv() == b.csv());
    const std::string path = "ds4_recode_plan_test_gain.csv";
    {
        std::ofstream f(path);
        f << "gain,gu,2,1,3.5,2.5\n" << "gain,gu,2,x,1,1\n";
    }
    CHECK(!rp::GainTable::load(path, l, err) && l.csv() == b.csv() && err.find(path) == 0 && err.find("line 2") != std::string::npos);
    {
        std::ofstream f(path);
        f << "gain,gu,2,1,3.5,2.5\n" << "param,horizon_steps,123\n";
    }
    CHECK(rp::GainTable::load(path, l, err) && l.horizon_steps == 123.0 && l.pts[rp::kGu][2].size() == 1);
    std::remove(path.c_str());
}

// ---- a copy of the engine hook (ds4_model.cu q4x_init's preload, MAYA_DS4_Q4X_PLAN=gain) over fake layers ----
struct FakeLayer {
    int il = 0, n_exp = 0;
    int gu_kind = 0, dn_kind = 0;
    uint64_t gu_half = 0, dn_half = 0;
    std::vector<uint32_t> prof;
    std::vector<int> ram;   // -1: not in RAM
};
struct PreItem {
    double score = 0;
    int il = 0, e = 0;
    uint64_t off = 0;
    bool gu = true, dn = true;
};
// the engine's plain preload (the loop that ran before the switch), per layer's counts
std::vector<PreItem> preload_prof(const std::vector<FakeLayer>& L, uint64_t cap, uint64_t& off) {
    std::vector<PreItem> cand, chosen;
    for (const FakeLayer& l : L) {
        if (!l.gu_kind && !l.dn_kind) continue;
        const double w = (l.gu_kind == 2 || l.gu_kind == 5 || l.dn_kind == 2) ? 2.5 : 1.0;
        for (int e = 0; e < l.n_exp; ++e) {
            if (l.ram[(size_t) e] < 0) continue;
            cand.push_back({((double) l.prof[(size_t) e] + 1.0) * w, l.il, e, 0, true, true});
        }
    }
    std::sort(cand.begin(), cand.end(), [](const PreItem& a, const PreItem& b) { return a.score > b.score; });
    for (PreItem& it : cand) {
        const FakeLayer& l = L[(size_t) it.il];
        const uint64_t need = (l.gu_kind ? 2 * l.gu_half : 0) + (l.dn_kind ? l.dn_half : 0);
        if (need == 0 || off + need > cap) continue;
        it.off = off;
        off += need;
        chosen.push_back(it);
    }
    return chosen;
}
// the plan's preload: items from the same candidates, the picks as regions of the slab (gate+up first, then down)
std::vector<PreItem> preload_plan(const std::vector<FakeLayer>& L, uint64_t cap, uint64_t& off, const rp::GainTable& table, int nodes,
                                  rp::Result* res) {
    std::vector<rp::Item> items;
    for (const FakeLayer& l : L) {
        if (!l.gu_kind && !l.dn_kind) continue;
        double tot = 0.0;
        for (int e = 0; e < l.n_exp; ++e) tot += l.ram[(size_t) e] < 0 ? 0.0 : (double) l.prof[(size_t) e] + 1.0;
        for (int e = 0; e < l.n_exp; ++e) {
            if (l.ram[(size_t) e] < 0) continue;
            const double rate = table.entries_per_layer_step * ((double) l.prof[(size_t) e] + 1.0) / tot;
            if (l.gu_kind) items.push_back({l.il, e, rp::kGu, l.gu_kind, 2 * l.gu_half, 2 * l.gu_half / 64, rate, -1});
            if (l.dn_kind) items.push_back({l.il, e, rp::kDn, l.dn_kind, l.dn_half, l.dn_half / 64, rate, -1});
        }
    }
    rp::Params p;
    p.budget = cap - off, p.nodes = nodes;
    const rp::Result r = rp::plan(table, items, {}, p);
    if (res != nullptr) *res = r;
    std::vector<PreItem> chosen;
    for (const rp::Pick& pk : rp::merge_roles(items, r.chosen)) {
        const FakeLayer& l = L[(size_t) pk.layer];
        PreItem it;
        it.il = pk.layer, it.e = pk.expert, it.gu = pk.gu, it.dn = pk.dn, it.off = off;
        off += (pk.gu ? 2 * l.gu_half : 0) + (pk.dn ? l.dn_half : 0);
        chosen.push_back(it);
    }
    return chosen;
}

void test_hook() {
    Lcg r(31);
    std::vector<FakeLayer> L;
    for (int il = 0; il < 6; ++il) {
        FakeLayer l;
        l.il = il, l.n_exp = 40;
        l.gu_kind = il < 4 ? 2 : 0, l.dn_kind = il < 5 ? 1 : 0;
        l.gu_half = 256 * (20 + (uint64_t) il), l.dn_half = 256 * (30 + (uint64_t) il);
        for (int e = 0; e < l.n_exp; ++e) {
            l.prof.push_back((uint32_t) (r.below(1000) / (1 + (uint64_t) e)));
            l.ram.push_back(r.below(5) ? e : -1);
        }
        L.push_back(l);
    }
    const uint64_t cap = 256 * 4000;
    // the engine's own greedy: every pick both roles, regions packed in pick order inside the cap
    uint64_t off0 = 0;
    const std::vector<PreItem> a = preload_prof(L, cap, off0);
    CHECK(!a.empty() && off0 <= cap);
    // the plan: the same cap, roles separately, regions packed and disjoint, never beyond the cap
    for (int pass = 0; pass < 2; ++pass) {
        rp::GainTable t = make_table();
        t.pts[rp::kDn][1].clear();   // (pass 1: the q4x down copies pay too)
        for (int nt = 1; nt <= 8; ++nt) t.add(rp::kDn, 1, nt, 10.0, pass ? 7.0 : 14.0);
        uint64_t off = 0;
        rp::Result res;
        const std::vector<PreItem> b = preload_plan(L, cap, off, t, 2, &res);
        CHECK(!b.empty() && off <= cap);
        uint64_t end = 0;
        std::set<std::pair<int, int>> seen;
        for (const PreItem& it : b) {
            const FakeLayer& l = L[(size_t) it.il];
            CHECK(it.gu || it.dn);
            CHECK(!it.gu || l.gu_kind);          // (a role only where the layer has a kind for it)
            CHECK(!it.dn || l.dn_kind);
            CHECK(l.ram[(size_t) it.e] >= 0);    // (only RAM experts)
            CHECK(it.off >= end);                // (regions in order, disjoint)
            end = it.off + (it.gu ? 2 * l.gu_half : 0) + (it.dn ? l.dn_half : 0);
            CHECK(end <= cap);
            CHECK(seen.insert({it.il, it.e}).second);   // (one region an expert)
        }
        CHECK(end == off);
        CHECK(res.bytes == off);
        size_t gu = 0, dn = 0;
        for (const PreItem& it : b) gu += it.gu, dn += it.dn;
        CHECK((int) gu == res.n_gu && (int) dn == res.n_dn);
        if (pass == 0) CHECK(dn == 0);   // (down copies slower than raw: none)
        if (pass == 1) CHECK(dn > 0);
        // the plan with an already used part of the slab (q4x_off > 0) keeps to the cap too
        uint64_t off2 = 256 * 123;
        preload_plan(L, cap, off2, t, 2, nullptr);
        CHECK(off2 <= cap);
        // the plan twice: the same
        uint64_t off3 = 0;
        const std::vector<PreItem> c = preload_plan(L, cap, off3, t, 2, nullptr);
        CHECK(c.size() == b.size());
        for (size_t i = 0; i < c.size() && i < b.size(); ++i) CHECK(c[i].il == b[i].il && c[i].e == b[i].e && c[i].gu == b[i].gu && c[i].dn == b[i].dn && c[i].off == b[i].off);
    }
}

// TLLX_LIVE_q4x_nt_gate: which entries a copy serves, and the plan's saving when the copies stay unused where they lose
void test_gate() {
    const rp::NtGate g(rp::GainTable::builtin());
    for (int role : {rp::kGu, rp::kDn}) {   // (iq1x: from 3 tokens an entry on; q4x: from 7 - by the built-in times)
        for (int nt = 1; nt <= 16; ++nt) {
            CHECK(g(role, 2, nt) == (nt >= 3));
            CHECK(g(role, 1, nt) == (nt >= 7));
        }
        CHECK(g.from(role, 2) == 3 && g.from(role, 1) == 7);
    }
    CHECK(!g(rp::kGu, 5, 1) && !g(rp::kGu, 5, 6) && g(rp::kGu, 5, 7));
    CHECK(g(rp::kDn, 5, 1));   // (not in the table: as without the gate)
    for (int k : {6, 7, 8})
        for (int role : {rp::kGu, rp::kDn}) {
            CHECK(g.from(role, k) == 1);
            for (int nt = 1; nt <= 16; ++nt) CHECK(g(role, k, nt));
        }
    CHECK(g(rp::kGu, 0, 1) && g(rp::kGu, 9, 1) && g(7, 2, 1) && g(rp::kGu, 2, 0) && g(rp::kGu, 2, 99));   // (outside: no gate)
    const rp::NtGate open;
    for (int nt = 1; nt <= 16; ++nt) CHECK(open(rp::kGu, 2, nt) && open(rp::kDn, 1, nt));
    // this box's own times: iq1x wins from 2 tokens, its down never
    rp::GainTable t;
    std::string err;
    t = rp::GainTable::builtin();
    CHECK(t.parse("gain,gu,2,1,2.0,2.5\ngain,gu,2,2,2.5,2.4\ngain,dn,2,4,3.0,3.0\n", err));
    const rp::NtGate own(t);
    CHECK(!own(rp::kGu, 2, 1) && own(rp::kGu, 2, 2) && own(rp::kGu, 2, 16) && own.from(rp::kDn, 2) == 0);
    // kind 2 gate+up: -1 ns at one token, +4 after.  Gated, the entries of one token cost nothing
    const rp::GainTable m = make_table();
    rp::Item it;
    it.role = rp::kGu, it.kind = 2, it.bytes = 1000, it.blocks = 1000, it.rate = 1.0;
    rp::Params p;
    CHECK(std::fabs(rp::score_item(m, it, hist_of({3.0, 1.0}), p).save_step_us - 0.25) < 1e-9);
    p.gate = true;
    CHECK(std::fabs(rp::score_item(m, it, hist_of({3.0, 1.0}), p).save_step_us - 1.0) < 1e-9);
    CHECK(rp::score_item(m, it, hist_of({1.0}), p).save_us == 0.0);
}

// MAYA_DS4_Q4X_SKIP_ROOM: the preload's own ranking against the prompts' room's (ds4_room.hpp) on a model of this shape -
// 43 layers of 384 experts, the 40 hottest of each in VRAM, heat falling with the rank
void test_skip_room() {
    constexpr int NL = 43, NE = 384, kStatic = 40;
    Lcg r(77);
    std::vector<std::vector<double>> heat(NL, std::vector<double>(NE));
    std::vector<ds4_room::Want> want;
    for (int l = 0; l < NL; ++l) {
        double sum = 0;
        for (int e = 0; e < NE; ++e) sum += heat[(size_t) l][(size_t) e] = std::pow(1.0 + e, -1.1) * (0.9 + 0.2 * r.u());
        for (int e = 0; e < NE; ++e) heat[(size_t) l][(size_t) e] *= 512.0 / sum;   // (the engine's starting heat: 512 a layer)
        for (int e = kStatic; e < NE; ++e) want.push_back({(float) heat[(size_t) l][(size_t) e], l, e});
    }
    const size_t room[2] = {(size_t) 370 << 20, (size_t) 370 << 20};
    const auto plan = ds4_room::pack(want, room, [](int, int) { return (size_t) 1 << 20; });
    CHECK(plan.size() == 370);
    const std::vector<char> in = ds4_room::marks(plan, NL, NE);
    CHECK((size_t) std::count(in.begin(), in.end(), 1) == plan.size());
    for (const ds4_room::Put& p : plan) CHECK(in[(size_t) p.layer * NE + (size_t) p.expert] == 1);
    // the 137 hottest left on the CPU: nearly all of them the room's, unless its own are left out
    const auto preload = [&](bool skip) {
        std::vector<std::pair<double, int>> c;
        for (int l = 0; l < NL; ++l)
            for (int e = kStatic; e < NE; ++e)
                if (!skip || !in[(size_t) l * NE + (size_t) e]) c.push_back({-heat[(size_t) l][(size_t) e], l * NE + e});
        std::sort(c.begin(), c.end());
        c.resize(137);
        int hidden = 0;
        for (const auto& x : c) hidden += in[(size_t) x.second];
        return hidden;
    };
    CHECK(preload(false) == 137);
    CHECK(preload(true) == 0);
    // out of range entries are left alone
    CHECK(ds4_room::marks({{-1, 0, {}}, {0, 9, {}}, {2, 0, {}}, {1, 3, {}}}, 2, 4) == std::vector<char>({0, 0, 0, 0, 0, 0, 0, 1}));
}

}  // namespace

int main() {
    test_score();
    test_budget();
    test_exact_budget();
    test_roles();
    test_ties();
    test_csv();
    test_hook();
    test_gate();
    test_skip_room();
    if (g_failed) {
        std::fprintf(stderr, "ds4_recode_plan_test: %d check(s) failed\n", g_failed);
        return 1;
    }
    std::puts("ds4_recode_plan_test: ok");
    return 0;
}
