// MAYA_DS4_VERIFY_CONF: how far two and three users verify a block, and that the choice leaves the output exact. No GPU.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../src/ds4/ds4_conf_verify.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>

using namespace maya::ds4;

static void check_threshold() {
    ConfVerify c;
    // Nothing seen: the published row time and rate alone.
    assert(std::abs(c.row_ms(2) - 6.4) < 1e-9 && std::abs(c.row_ms(3) - 6.6) < 1e-9);
    assert(std::abs(c.need(3) - 0.069 * 6.6) < 1e-9);
    assert(c.row_ms(1) == 0 && c.row_ms(4) == 0);
    // Rounds with another cost and rate move both.
    for (int i = 0; i < 4000; ++i) {
        const int rows = 6 + i % 9;
        c.round(3, rows, rows / 2, 30 + 8.0 * rows);
    }
    assert(std::abs(c.row_ms(3) - 8.0) < 0.6);
    assert(std::abs(c.row_ms(2) - 6.4) < 1e-9);
    // A stall is clipped, nonsense is ignored.
    const double before = c.row_ms(3);
    c.round(3, 9, 4, 5000);
    assert(std::abs(c.row_ms(3) - before) < 0.5);
    c.round(3, 9, 4, NAN), c.round(3, 9, 4, -1), c.round(5, 9, 4, 100), c.round(3, 1, 4, 100);
    assert(c.rounds == 4001);
    // A round moves the threshold eight rounds later, not before.
    ConfVerify d;
    const double start = d.need(2);
    for (int i = 0; i < ConfVerify::kLate; ++i) {
        d.round(2, 4, 2, 90);
        assert(d.need(2) == start);
    }
    d.round(2, 4, 2, 90);
    assert(d.need(2) != start);
}

static void check_choice() {
    ConfVerify c;
    const float sure[5] = {.99f, .99f, .99f, .99f, .99f}, weak[5] = {.99f, .30f, .99f, .99f, .99f};
    const float none[5] = {.05f, .99f, .99f, .99f, .99f}, bad[5] = {NAN, .99f, .99f, .99f, .99f};
    assert(c.choose(3, true, sure, 5) == 5);
    assert(c.choose(3, true, weak, 5) == 1);
    assert(c.choose(3, true, none, 5) == 1);   // always one
    assert(c.choose(3, true, bad, 5) == 1);
    assert(c.choose(3, true, weak, 5, 0.2) == 5);
    assert(c.choose(3, true, weak, 5, 0.9) == 1);
    // What was seen corrects a drafter that is too sure of itself, for its own phase only.
    for (int i = 0; i < 3000; ++i) c.observe(true, sure, 1, i % 2);
    assert(std::abs(c.chance(true, .99) - .5) < .02);
    assert(std::abs(c.chance(false, .99) - .99) < 1e-6);
    // The first miss is the last position that counts.
    ConfVerify d;
    d.observe(false, sure, 5, 2);
    double n = 0, hit = 0;
    for (const auto& b : d.bins[0]) n += b.n, hit += b.hit;
    assert(std::abs(n - 3) < .01 && std::abs(hit - 2) < .01);   // (older ones fade a little)
}

// Two positions over a small vocabulary. The confidence of position 1 depends on token 0, as in the engine. Verified or
// not, both tokens must follow the target exactly.
static void check_exact() {
    constexpr int V = 4;
    const double p0[V] = {.40, .30, .20, .10}, q0[V] = {.25, .25, .25, .25};
    const double p1[V][V] = {{.7, .1, .1, .1}, {.1, .2, .3, .4}, {.25, .25, .25, .25}, {.05, .05, .1, .8}};
    const double q1[V][V] = {{.4, .3, .2, .1}, {.4, .3, .2, .1}, {.1, .2, .3, .4}, {.1, .1, .1, .7}};
    const float after[V] = {.95f, .20f, .60f, .10f};   // position 1's confidence by token 0
    std::mt19937_64 rng(11);
    std::uniform_real_distribution<double> U(0, 1);
    auto draw = [&](const double* p) {
        double u = U(rng);
        for (int i = 0; i < V - 1; ++i)
            if ((u -= p[i]) < 0) return i;
        return V - 1;
    };
    auto check = [&](const double* p, const double* q, int d, bool& kept) {   // the verifier's rule
        kept = U(rng) * q[d] < p[d];
        if (kept) return d;
        double r[V], s = 0;
        for (int i = 0; i < V; ++i) s += r[i] = std::max(0.0, p[i] - q[i]);
        for (double& x : r) x /= s;
        return draw(r);
    };
    ConfVerify c;
    long long seen[V][V] = {};
    int verified[3] = {};
    constexpr int N = 2000000;
    for (int i = 0; i < N; ++i) {
        const int d0 = draw(q0), d1 = draw(q1[d0]);
        const float conf[5] = {.9f, after[d0], 0, 0, 0};
        const int k = c.choose(2, false, conf, 2);
        ++verified[k];
        bool kept0 = false, kept1 = false;
        const int t0 = check(p0, q0, d0, kept0);
        int t1;
        if (kept0 && k == 2) t1 = check(p1[t0], q1[t0], d1, kept1);
        else t1 = draw(p1[t0]);   // (the bonus row, or the next round)
        ++seen[t0][t1];
        c.observe(false, conf, k, kept0 ? 1 + (k == 2 && kept1) : 0);
    }
    assert(verified[1] > N / 10 && verified[2] > N / 10);
    for (int a = 0; a < V; ++a)
        for (int b = 0; b < V; ++b) {
            const double p = p0[a] * p1[a][b], se = std::sqrt(p * (1 - p) / N);
            assert(std::abs((double) seen[a][b] / N - p) < 5 * se);
        }
}

int main() {
    assert(LiveVerify::check());
    // Wave 20: LiveVerify fast prior (verify_conf=2) + users=4..8 scaling.
    {
        LiveVerify lv;
        assert(std::abs(lv.row_ms(true) - 1.5) < 1e-9);
        assert(lv.need(6, true) >= 0.10 && lv.need(6, true) <= 0.75);
        for (int i = 0; i < 60; ++i) lv.round(6, 20 + (i % 10), 18, 28.0 + 1.1 * (20 + (i % 10)), true);
        assert(std::abs(lv.row_ms(true) - 1.1) < 0.25);
        assert(lv.need(8, true) >= 0.10 && lv.need(8, true) <= 0.75);
    }
    check_threshold();
    check_choice();
    check_exact();
    std::puts("ok");
}
