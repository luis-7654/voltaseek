#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include "ds4_lane_replay.hpp"

using namespace maya::ds4::replay;

int main() {
    PLayer p;
    p.calls = 1;
    p.H = {500, 500, 0};
    LayerRun lr;
    lr.p = &p;
    lr.P = 2;
    lr.perm = {0, 1};
    lr.K.set({1});
    lr.G.set({1});
    lr.R.set({0, 998, 0, 0, 2});
    for (int seed = 0; seed < 32; ++seed) {
        int count[2] = {}, repeats = 0, prev = -1;
        const Seq seq = generate({lr}, seed, 100, 1);
        for (const auto& step : seq.steps) {
            const int r = step.front().ents.front().rank;
            assert(r == 0 || r == 1);
            ++count[r];
            repeats += r == prev;
            prev = r;
        }
        assert(count[0] >= 45 && count[1] >= 45 && repeats <= 10);
    }

    // Two layers share a tiny weight pool. Check logical heat and actual distances independently.
    p.H.assign(32, 1);
    lr.R.set({300, 900, 2800, 5968, 32});
    const Seq seq = generate({lr, lr}, 7, 10000, 1);
    int last[2][32] = {}, hist[2][5] = {}, step = 0;
    for (const auto& calls : seq.steps) {
        ++step;
        for (const auto& cp : calls) {
            int& prev = last[cp.layer][cp.ents.front().rank];
            const int d = step - prev;
            ++hist[cp.layer][!prev ? 4 : d == 1 ? 0 : d <= 4 ? 1 : d <= 16 ? 2 : 3];
            prev = step;
        }
    }
    for (auto& h : hist) {
        assert(h[4] == 32);
        const int expected[] = {300, 900, 2800, 5968};
        for (int b = 0; b < 4; ++b) assert(std::abs(h[b] - expected[b]) < 200);
    }
}
