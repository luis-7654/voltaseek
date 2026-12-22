// Parsing, and that a scope gives the thread back exactly as it found it.
#include "../src/ds4/ds4_near.hpp"

#include <algorithm>
#include <cstdio>
#include <thread>

static int fails = 0;
#define EXPECT(x) do { if (!(x)) { std::printf("line %d: %s\n", __LINE__, #x); ++fails; } } while (0)

int main() {
    using namespace ds4_near;
    EXPECT(cpulist("") == std::vector<int>{});
    EXPECT(cpulist("3") == std::vector<int>{3});
    EXPECT((cpulist("0-2,14,28-29\n") == std::vector<int>{0, 1, 2, 14, 28, 29}));
    EXPECT(cpulist("5-2") == std::vector<int>{});
    EXPECT((cpulist("1,2-") == std::vector<int>{1}));
    EXPECT(cpulist("x") == std::vector<int>{});
    EXPECT(bits(nullptr) == 0 && bits("") == 0 && bits("0") == 0 && bits("8") == 0 && bits("12") == 0 && bits("-1") == 0);
    EXPECT(bits("1") == Context && bits("3\n") == (Context | Mailbox) && bits("7") == 7);
#if defined(__linux__)
    const auto cpus = [] {
        cpu_set_t s;
        CPU_ZERO(&s);
        std::vector<int> v;
        if (sched_getaffinity(0, sizeof s, &s) == 0)
            for (int c = 0; c < CPU_SETSIZE; ++c)
                if (CPU_ISSET(c, &s)) v.push_back(c);
        return v;
    };
    struct Policy {
        int mode = -1;
        unsigned long mask[16] = {};
        bool known = false;
        Policy() { known = syscall(SYS_get_mempolicy, &mode, mask, 1024ul, nullptr, 0) == 0; }
        bool operator==(const Policy& o) const {
            return known == o.known && (!known || (mode == o.mode && !std::memcmp(mask, o.mask, sizeof mask)));
        }
    };
    const auto before = cpus();
    const Policy policy;
    for (int node : {-1, 0, 1, 77}) {
        std::vector<int> in, child;
        bool moved = false;
        {
            const Scope s(node);
            moved = s.moved();
            in = cpus();
            if (s.prefers()) {
                const Policy p;
                EXPECT(p.mode == 1 && p.mask[node / 64] == 1ul << (node % 64));
            }
            std::thread([&] { child = cpus(); }).join();
        }
        EXPECT(cpus() == before);
        EXPECT(Policy() == policy);
        EXPECT(child == in);
        if (!moved) EXPECT(in == before);
        const auto of = node_cpus(node);
        for (int c : in)
            if (moved) EXPECT(std::find(of.begin(), of.end(), c) != of.end());
        EXPECT(moved == (node >= 0 && [&] {
            for (int c : of)
                if (std::find(before.begin(), before.end(), c) != before.end()) return true;
            return false;
        }()));
        std::printf("node %d: %zu of %zu CPUs, moved %d\n", node, in.size(), before.size(), int(moved));
    }
    std::thread([&] {   // (for good, but only this thread)
        if (stay(0)) EXPECT(cpus().size() <= before.size());
    }).join();
    EXPECT(cpus() == before);
#endif
    std::printf(fails ? "FAILED %d\n" : "ok\n", fails);
    return fails != 0;
}
