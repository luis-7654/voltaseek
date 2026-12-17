#include "ds4_lane_pipe.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define REQUIRE(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)
namespace lp = ds4_lane_pipe;

// Simulate the ring crossing during one window. Each side needs the
// previous layer's output and the preceding rows' K/V at this layer.
static void schedule(int layers) {
    int pending[2] = {-1, -1}, done[2] = {-1, -1}, kv[2] = {-1, -1};
    int slots[64] = {}, high = 0, outstanding = 0, issued = 0, joined = 0;
    auto post = [&](int l, int b) {
        REQUIRE(pending[b] == -1 && done[b] == l - 1);
        REQUIRE(!b || kv[0] == l);
        REQUIRE(issued == l * 2 + b);
        int& slot = slots[(61 + issued) % 64];
        REQUIRE(!slot);
        slot = ++issued;
        pending[b] = l;
        kv[b] = l;
        high = std::max(high, ++outstanding);
        return true;
    };
    auto finish = [&](int l, int b) {
        REQUIRE(pending[b] == l && joined == l * 2 + b);
        int& slot = slots[(61 + joined) % 64];
        REQUIRE(slot == joined + 1);
        slot = 0;
        ++joined;
        pending[b] = -1;
        done[b] = l;
        --outstanding;
        return true;
    };
    REQUIRE(lp::run(layers, post, finish));
    REQUIRE(high == 2 && !outstanding && joined == 2 * layers);
    REQUIRE(done[0] == layers - 1 && done[1] == layers - 1);
}

int main() {
    REQUIRE(lp::cut(1, nullptr) == 0);
    int three[] = {1, 2, 3};
    REQUIRE(lp::cut(3, three) == 0);
    for (int rows = 2; rows <= 16; ++rows) {
        for (int boundary = 0; boundary < rows; ++boundary) {
            int seq[16] = {};
            for (int t = 0; t < rows; ++t) seq[t] = boundary && t >= boundary ? 0 : 1;
            const int cut = lp::cut(rows, seq);
            REQUIRE(cut == (boundary ? boundary : lp::cut(rows, nullptr)));
            const auto a = lp::half(rows, seq, cut, 0), b = lp::half(rows, seq, cut, 1);
            REQUIRE(a.n && b.n && !a.row && b.row == a.n && a.n + b.n == rows);
            REQUIRE(!a.snapshot && !a.continuation);
            REQUIRE(b.snapshot == !!boundary && b.continuation == !boundary);
        }
    }
    for (int n : {1, 2, 40, 64}) schedule(n);
    for (int fail = 0; fail < 160; ++fail) {
        int calls = 0;
        auto event = [&](int, int) { return calls++ != fail; };
        REQUIRE(!lp::run(40, event, event));
        REQUIRE(calls == fail + 1);
    }
    std::mt19937 rng(1701);
    for (int n = 0; n < 1000; ++n) {
        std::vector<std::pair<int, int>> sorted;
        int left[8] = {}, right[8] = {};
        const int boundary = 1 + (int)(rng() % 15);
        for (int t = 0; t < 16; ++t)
            for (int e = 0; e < 8; ++e)
                if (n && rng() % 3) {
                    sorted.emplace_back(e, 8 * t + e);
                    ++(t < boundary ? left : right)[e];
                }
        std::sort(sorted.begin(), sorted.end());
        lp::Sharing s;
        s.add(sorted, boundary * 8, 8);
        int shared = 0, distinct = 0, entries = 0, split = 0;
        for (int e = 0; e < 8; ++e) {
            shared += left[e] && right[e];
            distinct += left[e] || right[e];
            entries += (left[e] + right[e] + 7) / 8;
            split += (left[e] + 7) / 8 + (right[e] + 7) / 8;
        }
        REQUIRE(s.requests == 1 && s.picks == (long long) sorted.size());
        REQUIRE(s.shared == shared && s.distinct == distinct);
        REQUIRE(s.entries == entries && s.split_entries == split);
    }
}
