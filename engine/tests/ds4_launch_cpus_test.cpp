// tests/ds4_launch_cpus_test.cpp - TLLX_LIVE_launch_free (src/ds4/ds4_launch_cpus.hpp): which CPUs are free of the
// lane, and a thread moved there and back.
#include "../src/ds4/ds4_launch_cpus.hpp"

#include <atomic>
#include <cstdio>
#include <thread>

#define CHECK(x)                                                      \
    do {                                                              \
        if (!(x)) {                                                   \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); \
            return 1;                                                 \
        }                                                             \
    } while (0)

int main() {
    using V = std::vector<int>;
    using ds4_launch::free_cpus;
    // the production box: 14 cores a socket, the engine on 0-12,28-35 and 14-26,42-49, 19 lane threads each
    V n0, n1;
    std::vector<V> lane(2);
    for (int c = 0; c < 13; ++c) n0.push_back(c), n1.push_back(14 + c), lane[0].push_back(c), lane[1].push_back(14 + c);
    for (int c = 28; c < 36; ++c) n0.push_back(c), n1.push_back(14 + c);
    for (int c = 28; c < 34; ++c) lane[0].push_back(c), lane[1].push_back(14 + c);
    CHECK((free_cpus(n0, lane, 1) == V{34, 35}));
    CHECK((free_cpus(n1, lane, 1) == V{48, 49}));
    CHECK((free_cpus(n0, lane, 2) == V{34, 35}));
    CHECK(free_cpus(n0, lane, 3).empty());   // (more launch threads than free CPUs: left alone)
    CHECK(free_cpus(lane[0], lane, 1).empty());
    CHECK(free_cpus({}, lane, 1).empty());
    CHECK(free_cpus(n0, {}, 1) == n0);
#if defined(__linux__)
    cpu_set_t start;
    CHECK(sched_getaffinity(0, sizeof start, &start) == 0);
    int last = -1;
    for (int c = 0; c < CPU_SETSIZE; ++c)
        if (CPU_ISSET(c, &start)) last = c;
    std::atomic<int> want{0};   // (1: report the CPUs, 2: end)
    std::atomic<bool> ready{false};
    cpu_set_t seen;
    std::thread th([&] {
        for (int w; (w = want.load()) != 2;)
            if (w == 1) {
                sched_getaffinity(0, sizeof seen, &seen);
                want.store(0);
                ready.store(true);
            } else
                std::this_thread::yield();
    });
    auto look = [&] {
        ready.store(false);
        want.store(1);
        while (!ready.load()) std::this_thread::yield();
        return seen;
    };
    int rc = [&] {
        ds4_launch::Place p;
        p.move(true);   // (not set up: nothing)
        CHECK(!p.moved());
        CHECK(!p.init(th.native_handle(), {}));
        CHECK(!p.init(th.native_handle(), {CPU_SETSIZE + 1, -1}));
        CHECK(p.init(th.native_handle(), {last, CPU_SETSIZE + 1}));
        cpu_set_t now = look();
        CHECK(CPU_EQUAL(&now, &start));
        for (int k = 0; k < 3; ++k) {
            p.move(true);
            p.move(true);
            now = look();
            CHECK(p.moved() && CPU_COUNT(&now) == 1 && CPU_ISSET(last, &now));
            p.move(false);
            now = look();
            CHECK(!p.moved() && CPU_EQUAL(&now, &start));
        }
        return 0;
    }();
    want.store(2);
    th.join();
    if (rc) return rc;
#endif
    std::puts("ds4_launch_cpus_test: ok");
    return 0;
}
