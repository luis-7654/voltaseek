// MAYA_DS4_VERIFY_COST: the measured verification cost and its planner. No GPU.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../src/ds4/ds4_verify_cost.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>

using namespace maya::ds4;

static FullDraft full_run(int i) { return {(i + 1) % 3, .7f, .9f, .01f, 20, 77u + i, 100u + i, 5}; }

static void check_split() {
    FullDraft r[3];
    for (int i = 0; i < 3; ++i) r[i].rows = 6 - (i > 0);
    VerifySplit s = verify_split(r, 3, false);
    assert(s.a == 6 && s.b == 10);
    r[0].rows = 5, r[1].rows = 6, r[2].rows = 5;
    s = verify_split(r, 3, false);   // boundaries 5 (5|11) and 11 (11|5): the earlier on a tie
    assert(s.a == 5 && s.b == 11);
    s = verify_split(r, 3, true);    // balance swaps the longest middle run to the front
    assert(s.a == 6 && s.b == 10);
    r[0].rows = 4, r[1].rows = 6;
    s = verify_split(r, 2, true);
    assert(s.a == 4 && s.b == 6);
    assert(verify_split(r, 1, true).a == 0);
}

static void check_prior_and_learning() {
    VerifyCost c;
    // No rounds: the ridge target alone, i.e. the published intercept and slope.
    assert(std::abs(c.estimate(2, {6, 6}) - (46.5 + 6.05 * 12)) < 1e-6);
    assert(std::abs(c.estimate(3, {6, 10}) - (43.2 + 7.2 * 16)) < 1e-6);
    // A different true cost is learned from rounds alone.
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> ra(3, 6), rb(3, 10);
    auto truth = [](int users, VerifySplit s) {
        return (users == 2 ? 30.0 : 40.0) + 5.0 * s.rows() + 1.5 * std::abs(s.a - s.b);
    };
    for (int k = 0; k < 4000; ++k) {
        const int users = 2 + (k & 1);
        const VerifySplit s{ra(rng), users == 2 ? ra(rng) : rb(rng)};
        std::normal_distribution<double> noise(0.0, 2.0);
        c.observe(users, s, truth(users, s) + noise(rng));
    }
    for (int a = 3; a <= 6; ++a)
        for (int b = 3; b <= 10; ++b) {
            const int users = b <= 6 && (a + b) % 2 ? 2 : 3;
            const double e = c.estimate(users, {a, b}), t = truth(users, {a, b});
            assert(std::abs(e - t) < 0.03 * t);
        }
    // An outlier (a prompt read in the same round) moves the cell by a clipped amount only.
    const double before = c.estimate(2, {6, 6});
    c.observe(2, {6, 6}, 50 * before);
    assert(c.estimate(2, {6, 6}) < 1.3 * before && c.rejected >= 1);
    // Optimism only lowers estimates and fades with observations.
    VerifyCost fresh;
    assert(fresh.estimate(2, {5, 5}, true) < fresh.estimate(2, {5, 5}));
    for (int k = 0; k < 50; ++k) fresh.observe(2, {5, 5}, 100);
    const double gap = 1 - fresh.estimate(2, {5, 5}, true) / fresh.estimate(2, {5, 5});
    assert(gap > 0 && gap < 0.01);
    // Invalid observations are refused.
    const long long seen = fresh.observed;
    fresh.observe(4, {5, 5}, 100);
    fresh.observe(2, {0, 5}, 100);
    fresh.observe(2, {5, 5}, -1);
    fresh.observe(2, {5, 5}, NAN);
    assert(fresh.observed == seen);
}

// With measured costs proportional to (7 + rows), the measured planner picks a
// plan whose static score equals the static planner's best.
static void check_static_equivalence() {
    VerifyCost c;
    c.prior_weight = 1e-9;
    c.explore = 0;
    FullDraft probe[3];
    for (int users : {2, 3})
        for (int k = 0; k < 6000; ++k) {
            const int a = 3 + k % 4, b = users == 2 ? 3 + (k / 4) % 4 : 3 + (k / 4) % 10;
            if (a + b > 16) continue;
            c.observe(users, {a, b}, 3.0 * (7 + a + b));
        }
    (void) probe;
    VerifyHistory easy, hard, mid, fresh;
    for (int i = 0; i < 31; ++i) {
        easy.observe(5, 5);
        hard.observe(5, 1);
        mid.observe(5, i % 3 + 1);
    }
    const VerifyHistory* pool[] = {&easy, &hard, &mid, &fresh};
    auto static_score = [](const FullDraft* r, const VerifyHistory* const* h, int n) {
        int cost = 7;
        for (int i = 0; i < n; ++i) cost += r[i].rows;
        double s = 1;
        for (int i = 0; i < n; ++i) s *= h[i]->expected(r[i].rows) / cost;
        return s;
    };
    int compared = 0;
    for (int n : {2, 3})
        for (int code = 0; code < (n == 3 ? 64 : 16); ++code)
            for (unsigned turn = 0; turn < 3; ++turn) {
                const VerifyHistory* h[3];
                FullDraft a[3], b[3];
                int x = code;
                for (int i = 0; i < n; ++i, x /= 4) {
                    h[i] = pool[x % 4];
                    a[i] = b[i] = full_run(i);
                }
                assert(draft_layout(a, n, 5, 16, turn) && draft_layout(b, n, 5, 16, turn));
                plan_verify(a, h, n, 5, 16, turn);
                plan_verify_measured(b, h, n, 5, 16, turn, c, false, 0);
                const double sa = static_score(a, h, n), sb = static_score(b, h, n);
                assert(std::abs(sa - sb) <= 1e-9 * sa);
                for (int i = 0; i < n; ++i) {
                    assert(b[i].count >= 2 && b[i].count <= 5 && b[i].offset == i * 5);
                    if (h[i] == &fresh) assert(b[i].count == 5);
                }
                ++compared;
            }
    assert(compared == 3 * (16 + 64));
}

static void check_fairness_and_determinism() {
    VerifyCost c;
    VerifyHistory easy, hard;
    for (int i = 0; i < 31; ++i) easy.observe(5, 5), hard.observe(5, 1);
    const VerifyHistory* h[3] = {&hard, &easy, &hard};
    for (double fair : {0.0, 0.02, 0.1, 1.0})
        for (unsigned turn = 0; turn < 3; ++turn) {
            FullDraft r[3], again[3], full[3];
            for (int i = 0; i < 3; ++i) r[i] = full_run(i);
            assert(draft_layout(r, 3, 5, 16, turn));
            std::copy_n(r, 3, again);
            std::copy_n(r, 3, full);
            const auto info = plan_verify_measured(r, h, 3, 5, 16, turn, c, true, fair);
            plan_verify_measured(again, h, 3, 5, 16, turn, c, true, fair);
            const double ms = c.estimate(3, info.split), msf = c.estimate(3, verify_split(full, 3, true));
            for (int i = 0; i < 3; ++i) {
                assert(r[i].count == again[i].count && r[i].rows == again[i].rows);
                if (fair > 0)
                    assert(h[i]->expected(r[i].rows) / ms >= (1 - fair) * h[i]->expected(full[i].rows) / msf - 1e-12);
            }
        }
    // A probing slot keeps its complete block, and a group with a short run is not replanned.
    VerifyHistory fresh;
    const VerifyHistory* hp[2] = {&hard, &fresh};
    FullDraft r[2] = {full_run(0), full_run(1)};
    assert(draft_layout(r, 2, 5, 16, 0));
    plan_verify_measured(r, hp, 2, 5, 16, 0, c, false, 0);
    assert(r[1].count == 5);
    FullDraft tail[2] = {full_run(0), full_run(1)};
    tail[0].count = 3;
    assert(draft_layout(tail, 2, 5, 16, 0));
    const auto info = plan_verify_measured(tail, hp, 2, 5, 16, 0, c, false, 0);
    assert(!info.planned && tail[0].count == 3 && tail[1].count == 5);
}

int main() {
    check_split();
    check_prior_and_learning();
    check_static_equivalence();
    check_fairness_and_determinism();
    std::puts("ds4_verify_cost_test: ok");
}
