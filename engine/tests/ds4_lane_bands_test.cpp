// tests/ds4_lane_bands_test.cpp - the CPU lane's row bands (src/ds4/ds4_lane_bands.hpp): every row of every expert in
// exactly one ticket, the even bands ticket for ticket what j / GB and j % GB gave, and the engine's flow order (gate /
// up, h, down with its waits) run on two real pools with both cuts, the results equal.
#include "../src/ds4/ds4_lane_bands.hpp"
#include "../src/ds4/ds4_pool.hpp"

#include <atomic>
#include <cstdio>
#include <functional>
#include <vector>

using namespace maya::ds4;

#define CHECK(x)                                                      \
    do {                                                              \
        if (!(x)) {                                                   \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); \
            return 1;                                                 \
        }                                                             \
    } while (0)

static int covers(const LaneBands& b, int unit) {
    std::vector<int> seen((size_t) b.ne * b.rows, 0);
    int last = 0;
    for (int j = 0; j < b.jobs(); ++j) {
        const auto t = b.job(j);
        CHECK(t.pos >= last && t.pos < b.ne && t.r0 >= 0 && t.r1 > t.r0 && t.r1 <= b.rows);
        CHECK(t.r0 % unit == 0 && (t.r1 % unit == 0 || t.r1 == b.rows));
        last = t.pos;
        for (int r = t.r0; r < t.r1; ++r) ++seen[(size_t) t.pos * b.rows + r];
    }
    for (int s : seen) CHECK(s == 1);
    int n = 0;
    for (int p = 0; p < b.ne; ++p) n += b.bands(p);
    CHECK(n == b.jobs());
    return 0;
}

// the engine's flow (cpu_experts_iq's make_job) with integer sums for the kernels
static int flow(Pool* const* pools, int nh, int ne, int ffh, int eh, const LaneBands& G, const LaneBands& D,
                std::vector<long long>& out) {
    struct alignas(64) Cnt {
        std::atomic<int> gu{0}, q{0};
    };
    std::vector<Cnt> fc((size_t) ne);
    std::vector<long long> h((size_t) ne * nh * ffh, 0), hs((size_t) ne, 0);
    out.assign((size_t) ne * nh * eh, 0);
    std::atomic<int> bad{0};
    const int J0 = G.jobs(), J2 = D.jobs();
    std::function<void(int)> f[2];
    for (int X = 0; X < nh; ++X)
        f[X] = [&, X](int j) {
            if (j < J0) {
                const auto t = G.job(j);
                for (int r = t.r0; r < t.r1; ++r) h[((size_t) t.pos * nh + X) * ffh + r] = (t.pos + 3LL) * (X * ffh + r) + 1;
                fc[(size_t) t.pos].gu.fetch_add(1, std::memory_order_release);
                return;
            }
            j -= J0;
            if (j < ne) {
                if (X != 0) return;
                while (fc[(size_t) j].gu.load(std::memory_order_acquire) < nh * G.bands(j)) cpu_relax();
                long long s = 0;
                for (int r = 0; r < nh * ffh; ++r) s += h[(size_t) j * nh * ffh + r];
                hs[(size_t) j] = s;
                fc[(size_t) j].q.store(1, std::memory_order_release);
                return;
            }
            const auto t = D.job(j - ne);
            while (fc[(size_t) t.pos].q.load(std::memory_order_acquire) < 1) cpu_relax();
            if (hs[(size_t) t.pos] == 0) bad.store(1);
            for (int r = t.r0; r < t.r1; ++r) out[((size_t) t.pos * nh + X) * eh + r] += hs[(size_t) t.pos] * (X * eh + r + 1);
        };
    for (int X = 0; X < nh; ++X) pools[X]->start(J0 + ne + J2, f[X]);
    pools[0]->help();
    for (int X = 0; X < nh; ++X) pools[X]->wait();
    CHECK(bad.load() == 0);
    return 0;
}

int main() {
    CHECK(lane_cost_check());
    static LaneBands g, d, g1, d1;
    for (int ne = 1; ne <= 16; ++ne)
        for (int rows : {8, 64, 576, 1024, 1152, 1280, 2304, 2560, 5120}) {
            for (int step : {4, 8, 16, 24, 64, 96}) {
                lane_bands_even(g, ne, rows, step);
                if (covers(g, 4)) return 1;
                const int GB = (rows + step - 1) / step;
                CHECK(g.jobs() == ne * GB);
                for (int j = 0; j < g.jobs(); ++j) {
                    const auto t = g.job(j);
                    CHECK(t.pos == j / GB && t.r0 == (j % GB) * step && t.r1 == std::min(rows, t.r0 + step));
                }
            }
            for (int thr : {1, 2, 7, 14, 19, 26, 64}) {
                lane_bands_tail(g, ne, rows, thr, false);
                lane_bands_tail(d, ne, rows, thr, true);
                if (covers(g, 4) || covers(d, 8)) return 1;
                for (int b = 1; b < g.n[1]; ++b)   // (never a larger band after a smaller one)
                    CHECK(g.at[1][b + 1] - g.at[1][b] <= g.at[1][b] - g.at[1][b - 1]);
            }
        }
    Pool a(3), b(3);
    Pool* pools[2] = {&a, &b};
    std::vector<long long> want, got;
    for (int it = 0; it < 400; ++it) {
        const int ne = 1 + it % 9, nh = 1 + it % 2;
        lane_bands_even(g, ne, 1152, 64);
        lane_bands_even(d, ne, 2560, 64);
        if (flow(pools, nh, ne, 1152, 2560, g, d, want)) return 1;
        lane_bands_tail(g1, ne, 1152, 19, false);
        lane_bands_tail(d1, ne, 2560, 19, true);
        if (flow(pools, nh, ne, 1152, 2560, g1, d1, got)) return 1;
        CHECK(want == got);
        const int nt[] = {8, 6, 4, 3, 2, 1, 1, 1, 1};
        lane_bands_cost(g1, 16, 5120, 19, false, nt);
        lane_bands_cost(d1, 22, 2304, 19, true, nt);
        if (covers(g1, 4) || covers(d1, 8) || flow(pools, nh, ne, 1152, 2560, g1, d1, got)) return 1;
        CHECK(want == got);
    }
    std::printf("lane bands: ok (one expert on 19 threads: %d gate / up, %d down bands; 64 rows: 18, 40)\n",
                (lane_bands_tail(g, 1, 1152, 19, false), g.jobs()), (lane_bands_tail(d, 1, 2560, 19, true), d.jobs()));
    return 0;
}
