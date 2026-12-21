// maya-ds4's decode flow (src/ds4/ds4_dflow.hpp): which of a half's CPU-lane experts the second GPU takes, and the pull
// it reads them from.  Host code only, no GPU.
#include "../src/ds4/ds4_dflow.hpp"

#include <cstdio>
#include <map>
#include <random>
#include <set>

namespace flow = maya::ds4::dflow;
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

namespace {
constexpr int kFf = 2304, kDim = 5120;

// ggml's bytes a row of n weights: a scale and the packed codes per 256-weight block
size_t row_bytes(const char* type, int n) {
    const std::string t = type;
    const size_t block = t == "iq1_s" ? 50 : t == "iq2_xxs" ? 66 : t == "iq2_xs" ? 74 : 82;   // (iq2_s)
    return (size_t) (n / 256) * block;
}

flow::Mats mats(const char* gu, const char* dn, int parts, size_t* blob) {
    flow::Mats m;
    m.parts = parts;
    const size_t rows[3] = {(size_t) kFf, (size_t) kFf, (size_t) kDim};
    const size_t rb[3] = {row_bytes(gu, kDim), row_bytes(gu, kDim), row_bytes(dn, kFf)};
    size_t off = 0;
    for (int r = 0; r < 3; ++r) {
        m.tr[r] = off;
        m.nb[r] = flow::part_bytes((int) rows[r], rb[r], parts);
        off = (off + rows[r] * rb[r] + 255) & ~(size_t) 255;
    }
    *blob = off;
    return m;
}
}  // namespace

int main() {
    // the expert formats of UD-IQ1_M, split over two NUMA parts, go over as whole 16-byte words
    for (const char* gu : {"iq1_s", "iq2_xxs", "iq2_xs", "iq2_s"})
        for (const char* dn : {"iq1_s", "iq2_xxs", "iq2_xs", "iq2_s"})
            for (int parts : {1, 2, 4}) {
                size_t blob = 0;
                const flow::Mats m = mats(gu, dn, parts, &blob);
                CHECK(flow::mats_ok(m, blob));
                CHECK(!flow::mats_ok(m, blob - 256));
                for (int r = 0; r < 3; ++r) CHECK(m.nb[r] % 16 == 0 && m.nb[r] > 0);
            }
    CHECK(flow::part_bytes(3, 32, 2) == 0);    // rows do not split
    CHECK(flow::part_bytes(2, 10, 2) == 0);    // 10 bytes a part: no whole words
    CHECK(flow::part_bytes(4, 8, 2) == 16);
    CHECK(flow::part_bytes(0, 16, 1) == 0);
    CHECK(flow::part_bytes(16, 16, 5) == 0);   // more parts than a copy has
    CHECK(flow::kEnt == 128 && flow::kSegs == 12);

    // the split: about two experts on the CPU lane take as long as one pull (IQ1_S / IQ2 at ~8.6 MB)
    const flow::Costs k;
    const double mb = 8.6;
    CHECK(flow::choose(k, mb, 1, 4, 1, 0.0) == 0);     // one expert: the CPU lane alone is faster
    CHECK(flow::choose(k, mb, 2, 4, 1, 0.0) == 0);
    CHECK(flow::choose(k, mb, 2, 4, 1, 0.1) == 1);     // a tie within the slack spares the CPU lane
    CHECK(flow::choose(k, mb, 2, 4, 3, 0.1) == 0);     // below the minimum
    CHECK(flow::choose(k, mb, 3, 4, 2, 0.0) == 1);
    CHECK(flow::choose(k, mb, 6, 4, 2, 0.1) == 2);
    CHECK(flow::choose(k, mb, 6, 1, 2, 0.1) == 1);     // the cap
    CHECK(flow::choose(k, mb, 6, 0, 2, 0.1) == 0);
    CHECK(flow::choose(k, 0.0, 6, 4, 2, 0.1) == 0);
    // never past the best split by more than the slack, never over the cap or the experts
    for (int n = 0; n <= 40; ++n)
        for (int cap = 0; cap <= flow::kMaxSlots; ++cap)
            for (double slack : {0.0, 0.1, 0.5}) {
                const int m = flow::choose(k, mb, n, cap, 1, slack);
                CHECK(m >= 0 && m <= cap && m <= n);
                double best = flow::half_ms(k, mb, n, 0);
                for (int j = 1; j <= std::min(cap, n); ++j) best = std::min(best, flow::half_ms(k, mb, n, j));
                CHECK(flow::half_ms(k, mb, n, m) <= best + slack + 1e-9);
            }

    // which experts: the most rows first, then the lower one; one that cannot be read stays the CPU lane's but counts
    {
        std::vector<flow::Cand> c{{10, 1, true}, {11, 3, true}, {12, 3, true}, {13, 2, true}, {14, 1, true}, {15, 4, false}};
        int out[flow::kMaxSlots];
        CHECK(flow::pick(c, k, mb, 8, 2, 0.1, out) == 2);
        CHECK(out[0] == 1 && out[1] == 2);
        for (auto& x : c) x.ok = false;
        CHECK(flow::pick(c, k, mb, 8, 2, 0.1, out) == 0);
        c[4].ok = true;
        CHECK(flow::pick(c, k, mb, 8, 2, 0.1, out) == 1 && out[0] == 4);
    }

    // random halves: every pick ends in exactly one place - the pull (its expert's slot, that expert's pieces) or the
    // CPU lane's list in the old order; no expert is split between the two
    std::mt19937 rng(7);
    for (int round = 0; round < 20000; ++round) {
        const int T = 1 + (int) (rng() % 16), K = 6;
        const int parts = 1 << (rng() % 3), experts = 4 + (int) (rng() % 60);
        const double sl = (double) (rng() % 4) / 10.0;
        const int cap = (int) (rng() % 9), min_n = 1 + (int) (rng() % 4);
        std::set<int> dead;   // no RAM copy the GPU can read
        for (int e = 0; e < experts; ++e)
            if (rng() % 8 == 0) dead.insert(e);
        std::vector<std::pair<int, int>> picks;
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < K; ++i)
                if (rng() % 7 == 0) picks.push_back({(int) (rng() % (unsigned) experts), t * 8 + i});
        std::sort(picks.begin(), picks.end());
        const auto before = picks;
        const auto addr = [&](int e, int r, int X) {
            return dead.count(e) ? 0ull : 0x100000000ull + (unsigned long long) ((e * 3 + r) * 4 + X) * 4096ull;
        };
        flow::Pull P;
        P.n = -7;
        int rows = -1;
        const int m = flow::take(P, picks, T, parts, k, mb, cap, min_n, sl, addr, &rows);
        CHECK(P.n == m && P.T == T && m <= cap && m <= flow::kMaxSlots);
        std::map<int, int> slot;   // expert -> its slot
        for (int j = 0; j < flow::kMaxSlots; ++j) {
            CHECK((P.exp[j] >= 0) == (j < m));
            if (j >= m) continue;
            const int e = P.exp[j];
            CHECK(!dead.count(e) && !slot.count(e));
            slot[e] = j;
            for (int r = 0; r < 3; ++r)
                for (int X = 0; X < parts; ++X) CHECK(P.src[j][r * flow::kMaxParts + X] == addr(e, r, X));
        }
        std::vector<std::pair<int, int>> rest;
        int in_pull = 0;
        for (const auto& pk : before) {
            if (slot.count(pk.first)) ++in_pull;
            else rest.push_back(pk);
        }
        CHECK(in_pull == rows && (m == 0) == (in_pull == 0));
        CHECK(rest == picks);
    }

    // the costs start at the first sample, then follow
    flow::Ema a;
    a.add(-1.0);
    a.add(0.0);
    CHECK(a.n == 0);
    a.add(2.0);
    CHECK(a.v == 2.0);
    for (int i = 0; i < 500; ++i) a.add(1.0);
    CHECK(a.v > 0.999 && a.v < 1.001);
    std::puts("ds4_dflow: ok");
    return 0;
}
