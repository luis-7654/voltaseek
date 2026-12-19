// w5kv: DS4_LADDER's pure logic (ds4_marks.hpp ladder_victim / ladder_rung) - checks and a simulation.
// A conversation grows by agent turns (tool results, answers) to ~300K tokens; each turn's prompt continues the state in
// place and keeps a rung at its start (ladder_rung), the server's shared start (13K) and the tail point (16 before the
// prompt's end) as marks too; the cap is MAYA_DS4_RESTORE_POINTS.  Then a rewrite d tokens before the end (a client
// that changed its history there) goes back to the latest point at or before the change: the tokens read again are
// end - point.  Compared with the LRU victim (mark_victim, as before).
// g++ -O2 -std=c++17 -I src/ds4 tests/w5kv_ladder_test.cpp -o /tmp/w5kv_ladder_test && /tmp/w5kv_ladder_test
#include "ds4_marks.hpp"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>

using namespace maya::ds4;

struct Conv {
    std::vector<MarkUse> mk;
    uint64_t clock = 0;
    int cap;
    bool ladder;
    void mark(int64_t at, bool shared) {
        for (auto& x : mk)
            if (x.pos == at) {
                x.shared = x.shared || shared;
                x.used = ++clock;
                return;
            }
        if ((int) mk.size() >= cap) {
            const int lv = ladder ? ladder_victim(mk, at) : -1;
            mk.erase(mk.begin() + (lv >= 0 ? lv : mark_victim(mk)));
        }
        mk.push_back({at, shared, ++clock});
    }
    std::vector<int64_t> positions() const {
        std::vector<int64_t> v;
        for (auto& x : mk) v.push_back(x.pos);
        return v;
    }
};

int main() {
    // unit checks
    {
        std::vector<MarkUse> v{{13000, true, 1}, {50000, false, 2}, {52000, false, 3}, {200000, false, 4}, {290000, false, 5}};
        // end 300000: 52000 sits 2K after 50000 far from the end - it (or 50000) gives way; never the shared or newest
        const int k = ladder_victim(v, 300000);
        assert(k == 1 || k == 2);
        std::vector<MarkUse> s{{13000, true, 1}, {290000, false, 2}};
        assert(ladder_victim(s, 300000) == -1);   // (only the shared and the newest: none - LRU decides)
        assert(ladder_rung({13000, 290000}, 296000, 299000, 4096) == 296000);
        assert(ladder_rung({13000, 294000}, 296000, 299000, 4096) == -1);
        assert(ladder_rung({}, 3000, 299000, 4096) == -1);
        assert(ladder_rung({}, 5000, 5001, 4096) == -1);   // (short of the prompt's last token)
        std::printf("unit checks: ok\n");
    }
    for (int cap : {4, 8, 12, 16})
        for (int ladder = 0; ladder <= 1; ++ladder) {
            std::mt19937_64 rng(7);
            Conv c{{}, 0, cap, ladder == 1};
            int64_t pos = 13000;
            c.mark(13000, true);   // the shared start
            std::uniform_int_distribution<int> turn(300, 5000), ans(50, 1500);
            while (pos < 300000) {
                const int64_t from = pos;   // the state continued in place
                const int64_t total = from + turn(rng);
                if (ladder) {
                    const int64_t r = ladder_rung(c.positions(), from, total, 4096);
                    if (r > 0) c.mark(r, false);
                }
                c.mark(total - 16, false);   // the tail point (MAYA_DS4_RESTORE_TAIL=16)
                pos = total + ans(rng);      // the answer's tokens
            }
            // the three checkpoints: the prompt's end, the position before it, and the anchor (here: the shared start)
            std::vector<int64_t> pts = c.positions();
            double sum[4] = {0, 0, 0, 0};
            const int64_t depths[4] = {2000, 20000, 100000, 250000};
            for (int di = 0; di < 4; ++di) {
                for (int t = 0; t < 1000; ++t) {
                    const int64_t at = pos - depths[di] + (int64_t) (rng() % 1000);
                    int64_t best = 0;
                    for (int64_t p : pts)
                        if (p <= at && p > best) best = p;
                    sum[di] += (double) (pos - best);
                }
            }
            std::printf("cap %2d %-6s marks:", cap, ladder ? "ladder" : "LRU");
            std::sort(pts.begin(), pts.end());
            for (int64_t p : pts) std::printf(" %lldK", (long long) (p / 1000));
            std::printf("\n          tokens read again after a rewrite 2K/20K/100K/250K before the end: %.0fK %.0fK %.0fK %.0fK\n",
                        sum[0] / 1000 / 1000, sum[1] / 1000 / 1000, sum[2] / 1000 / 1000, sum[3] / 1000 / 1000);
        }
    return 0;
}
