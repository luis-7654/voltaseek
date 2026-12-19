// CPU-Test für Slotadressen und die Gruppenschleife. Keine CUDA-Emulation.
#include "ds4_moe_skinny.hpp"
#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

using namespace maya::ds4::moe_skinny;
using Values = std::array<float, 32>;

static Values run(const std::array<std::vector<int>, 24>& groups, int rows, bool compact) {
    Values h{}, q{}, result{};
    const int ne = compact ? 1 : 4;
    auto visit = [&](auto fn) {
        for (const auto& group : groups)
            for (int m = 0; m < (int)group.size(); m += ne)
                for (int j = m; j < m + ne && j < (int)group.size(); ++j) fn(group[j]);
    };
    visit([&](int e) { h[e] = std::fma(0.35f, e + 1.f, -1.5f); });
    for (int y = 0; y < rows * (compact ? 6 : 8); ++y) {
        int e = compact ? slot(y) : y;
        q.at(e) = h.at(e);
    }
    visit([&](int e) { result[e] = std::fma(q[e], 0.13f, e + 1.f); });
    return result;
}

int main() {
    std::mt19937 rng(1754);
    for (int rows = 1; rows <= 8; ++rows)
        for (int ff : {768, 1024, 1536, 2304})
            for (int k = 1; k <= 8; ++k) {
                assert(!use(false, rows, k, 5120, ff));
                assert(!use(true, rows, k, 4096, ff));
                assert(use(true, rows, k, 5120, ff) ==
                       (rows >= 2 && rows <= 4 && k == 6 && (ff == 768 || ff == 1536)));
            }
    for (int rows : {2, 3, 4}) {
        for (int y = 0; y < rows * 6; ++y) assert(slot(y) == y + 2 * (y / 6));
        for (int trial = 0; trial < 4096; ++trial) {
            std::array<std::vector<int>, 24> groups;
            for (int t = 0; t < rows; ++t)
                for (int i = 0; i < 6; ++i) {
                    if (trial == 0 || (trial > 2 && rng() % 3 == 0)) continue;
                    int g = trial == 1 ? i : trial == 2 ? 6*t+i : rng() % 24;
                    groups[g].push_back(t*8+i);
                }
            const auto a = run(groups, rows, false), b = run(groups, rows, true);
            assert(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
        }
    }
}
