// Host-only checks for DS4_DRAFT_FAIR. The GPU bit check is separate.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../src/ds4/ds4_fair.hpp"
#include "../src/ds4/ds4_lane_pipe.hpp"

#include <cassert>
#include <cstdio>
#include <random>

namespace {
using namespace ds4_fair;

Policy warm() {
    Policy p(limit);
    for (int rows = 2; rows <= limit; ++rows)
        for (int j = 0; j < 4; ++j) p.observe_cost(rows, 60 + rows);
    return p;
}

void check_splits() {
    for (int a = 1; a < limit; ++a)
        for (int b = 1; a + b <= limit; ++b)
            for (int c = 0; a + b + c <= limit; ++c)
                for (bool balance : {false, true}) {
                    int ids[]{2, 0, 1}, lengths[]{a, b, c}, seq[limit], n = 0;
                    const int* ptr[3]{};
                    ds4_lane_pipe::VerifyOrder order(balance, c ? 3 : 2, ids, ptr, lengths);
                    for (int i = 0; i < 3; ++i)
                        for (int j = 0; j < lengths[i]; ++j) seq[n++] = ids[i];
                    assert(split({a, b, c}, balance) == ds4_lane_pipe::cut_multi(n, seq));
                }
}

void check_learning() {
    Policy p(limit);
    Phase first, second;
    const float conf[] = {.75f, .5f, .25f};
    for (int t = 0; t < 16; ++t) first.observe(p, conf, 3, 2, 1, .9);
    assert(first.ds[0].rate(.75) > .75 && first.ds[1].rate(.5) < .5);
    assert(first.ds[2].count == 0 && first.lookup[1][0].count == 0);
    assert(second.ds[1].rate(.5) == .5);
    first.observe(p, conf, 1, 3, 1, .9);
    assert(first.lookup[1][0].rate(.9) < .9 && first.lookup[1][1].count == 0);
    first.observe(p, nullptr, 0, 3, 2, .8);
    assert(first.lookup[0][0].rate(.8) > .8 && first.lookup[0][1].count > 1);
    assert(second.lookup[0][0].count == 0);
}

void check_suffix() {
    Policy p = warm();
    Phase phase;
    maya::spec::SuffixDrafter suffix(3, 16, 64);
    for (int token : {5, 6, 7, 8, 9, 0, 5, 6}) suffix.append(token);
    const int ds[] = {7, 20, 21};
    const float conf[] = {.95f, .2f, .2f};
    Menu menus[3];
    for (int i = 0; i < 2; ++i)
        menus[i].build(phase, p, conf, ds, 2, 2, nullptr, nullptr, 0, 0, 0);
    menus[2].build(phase, p, conf, ds, 3, 6, &suffix, &p, 2, 3, .9);
    const Choice& x = menus[2].at[4];
    assert(x.kept == 1 && x.added == 2 && x.points[0] == 8 && x.points[1] == 9);
    assert(x.match == 3 && menus[2].proposed && suffix.size() == 8 && suffix.last_match() == 0);
    const Plan all = choose(menus, 3, 8, p, Timings{}, true);
    assert((all.width == Widths{2, 2, 4}));
    std::swap(menus[0], menus[2]);
    assert((choose(menus, 3, 8, p, Timings{}, true).width == Widths{4, 2, 2}));
    Menu disabled;
    disabled.build(phase, p, conf, ds, 3, 6, &suffix, &p, 0, 0, .9);
    assert(!disabled.proposed && !disabled.at[4].added);
    suffix.append(7);
    Menu no_draft;
    no_draft.build(phase, p, nullptr, nullptr, 0, 2, &suffix, &p, 0, 0, .9);
    assert(no_draft.last == 2 && no_draft.at[2].added == 1 && no_draft.at[2].points[0] == 8);
}

void check_floor() {
    auto p = warm();
    Menu menus[3];
    for (Menu& m : menus) m.offer(0, 0, 1, 1);
    menus[0].offer(1, 0, 1.95, .95);
    menus[0].offer(2, 0, 2.75, .80);
    menus[1].offer(1, 0, 1.75, .75);
    // At 4 rows the greedy plan gives 3+1. Giving up 0.05 of 3.75 buys a higher floor.
    Timings timings;
    const auto plan = choose(menus, 2, 4, p, timings, false);
    assert((plan.width == Widths{2, 2, 0}) && !plan.probe);
    menus[1] = Menu{};
    menus[1].offer(0, 0, 1, 1);
    menus[1].offer(1, 0, 1.1, .1);
    assert((choose(menus, 2, 4, p, timings, false).width == Widths{3, 1, 0}));
    for (auto& m : menus) m = menus[1];
    for (auto& m : menus) m.offer(1, 0, 1.75, .75);
    for (int i = 0; i < 3; ++i) {
        const auto tied = choose(menus, 3, 4, p, timings, false);
        assert(tied.width[i] == 2);
        p.observe_cost(4, 64);
    }
    // Cold costs may call for a high-probability probe. Never probe an unreached tail.
    Policy cold(limit);
    for (int i = 0; i < 4; ++i) cold.observe_cost(3, 60);
    cold.observe_cost(4, 120);
    assert(choose(menus, 3, 4, cold, timings, false).probe);
    for (auto& m : menus) m.at[2].reach = .4;
    assert(!choose(menus, 3, 4, cold, timings, false).probe);
    // A slow 1+3 step must not penalize 2+2 or survive a context change.
    for (int i = 0; i < 10; ++i) timings.observe(p, 4, 1, 110);
    assert(timings.estimate(p, 4, 1, 64) > 80 && timings.estimate(p, 4, 2, 64) == 64);
    p.set_context(70000);
    assert(timings.estimate(p, 4, 1, 64) == 64);
    p.set_context(10);
    for (int i = 0; i < 256; ++i) p.observe_cost(4, 64);
    assert(timings.estimate(p, 4, 1, 64) == 64);
}

// Independent brute-force oracle for the constrained objective, including
// slots with no drafts, short remaining contexts and all window caps.
void check_allocations() {
    const auto p = warm();
    std::mt19937 rng(20261220);
    Timings timings;
    for (int cycle = 0; cycle < 3000; ++cycle) {
        const int n = 2 + cycle % 2, cap = n + int(rng() % (limit - n + 1));
        Menu m[3];
        for (int i = 0; i < n; ++i) {
            double q = 1, expected = 1;
            const int len = int(rng() % limit);
            m[i].offer(0, 0, 1, 1);
            for (int j = 1; j <= len; ++j) {
                q *= (rng() % 101) / 100.0;
                expected += q;
                m[i].offer(j, 0, expected, q);
            }
        }
        const Plan got = choose(m, n, cap, p, timings, true);
        assert(!got.probe && got.rows() <= cap);
        double peak = 0, low = 0;
        for (int pass = 0; pass < 2; ++pass)
            for (int t = n; t <= cap; ++t)
                for (int a = 1; a <= std::min(t - 1, m[0].last); ++a)
                    for (int b = 1; b <= std::min(t - a, m[1].last); ++b) {
                        const int c = t - a - b;
                        if ((n == 3) != (c > 0) || c > m[2].last) continue;
                        const double x = m[0].at[a].expected, y = m[1].at[b].expected, z = m[2].at[c].expected;
                        const double sum = (x + y + z) / p.plan_ms(t);
                        if (!pass) peak = std::max(peak, sum);
                        else if (sum >= peak * .97) low = std::max(low, std::min({x, y, c ? z : 16.}) / p.plan_ms(t));
                    }
        assert(got.total >= peak * .97 && got.floor == low);
        for (int i = 0; i < n; ++i) assert(got.width[i] >= 1 && got.width[i] <= m[i].last);
    }
}
}  // namespace

int main() {
    check_splits();
    check_learning();
    check_suffix();
    check_floor();
    check_allocations();
    std::puts("ds4_fair_test: ok");
}
