#ifdef NDEBUG
#undef NDEBUG
#endif
#include "ds4_lane_bench.hpp"

#include <cassert>

int main() {
    ds4_lane_bench::Request r;
    auto ok = [&](const char* line, int slots = 1) {
        return ds4_lane_bench::parse(line, slots, 100, 256, r);
    };
    assert(ok("SOLO 0 2 -1 0,99"));
    assert(!r.pair && r.ids.size() == 2 && r.ids.back() == 99);
    assert(ok("SOLO 16 239 0.30 1", 2));
    assert(!ok("SOLO 2 240 0.3 1"));
    assert(ok("PAIR 2 128 0 0,7", 2) && r.pair);
    assert(!ok("PAIR 2 128 0 0,7"));
    assert(!ok("PAIR 2 129 0 0,7", 2));
    assert(!ok("PAIR 2 48 0.3 1", 2));
    for (auto line : {"SOLO 1 48 0 1", "SOLO 17 48 0 1", "SOLO 2 1 0 1",
                      "SOLO 2 48 -0.5 1", "SOLO 2 48 nan 1", "SOLO 2 48 1.1 1",
                      "SOLO 2 48 0 100", "SOLO 2 48 0 -1", "SOLO 2 48 0 1,",
                      "SOLO 2 48 0 1,,2", "SOLO 2 48 0 1 foo", "SOLO 2 48 0 999999999999",
                      "SOLO 2 48 0", "bogus", ""})
        assert(!ok(line));
}
