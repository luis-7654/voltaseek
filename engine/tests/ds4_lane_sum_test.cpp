// tests/ds4_lane_sum_test.cpp - TLLX_LIVE_lane_sum: the CPU lane's weighted sum of a token's picks (gg::lane_sum_rows)
// bit for bit against the plain FP32 loop serve_lane had - whole rows, any band, any alignment, through the caches and
// past them - and as cpu_experts_iq runs it: the last tickets of a two-node batch, each behind its node's down tickets,
// the pools stealing from each other.  No model, no GPU.
//   ds4_lane_sum_test [--bench]
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../src/ds4/ds4_gguf_cpu.hpp"
#include "../src/ds4/ds4_pool.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <vector>

namespace gg = maya::ds4::gguf;
using maya::ds4::Pool;

namespace {
constexpr int D = 5120, kPicks = 8, kWin = 16, kBand = 256;

// serve_lane's loop, each operation rounded on its own whatever this file is built with
void plain(float* o, const float* const* y, const float* w, int n) {
    for (int e = 0; e < D; ++e) {
        volatile float acc = 0.0f;
        for (int q = 0; q < n; ++q) {
            const volatile float p = w[q] * y[q][e];
            acc = acc + p;
        }
        o[e] = acc;
    }
}
struct Rows {   // slots of D floats: values of every size, signed zeros, denormals
    std::vector<float> v;
    explicit Rows(int slots, std::mt19937& rng) : v((size_t) slots * D) {
        std::normal_distribution<float> N(0.0f, 1.0f);
        for (size_t i = 0; i < v.size(); ++i)
            v[i] = i % 97 == 5 ? 0.0f : i % 89 == 3 ? -0.0f : i % 211 == 7 ? 1e-40f * N(rng) : i % 61 == 2 ? 1e6f * N(rng) : N(rng);
    }
};

void test_rows() {
    std::mt19937 rng(12);
    Rows y(kPicks, rng);
    std::uniform_real_distribution<float> W(0.0f, 1.5f);
    std::vector<float> want(D), room(D + 64);
    for (int n = 1; n <= kPicks; ++n)
        for (int off = 0; off < 16; ++off)   // (Resp's parts lie 16 bytes past a cache line)
            for (int stream = 0; stream < 2; ++stream) {
                const float* yp[kPicks];
                float w[kPicks];
                for (int q = 0; q < n; ++q) yp[q] = y.v.data() + (size_t) q * D, w[q] = W(rng);
                plain(want.data(), yp, w, n);
                float* o = room.data() + 16 + off;
                std::fill(room.begin(), room.end(), 7.0f);
                for (int e = 0; e < D;) {   // (bands of any length)
                    const int to = std::min(D, e + 1 + (int) (rng() % 700));
                    gg::lane_sum_rows(o, yp, w, n, e, to, stream != 0);
                    e = to;
                }
                assert(std::memcmp(o, want.data(), D * sizeof(float)) == 0);
                for (int g = 1; g <= 16; ++g) assert(o[-g] == 7.0f && o[D - 1 + g] == 7.0f);
            }
}

// a request's slots on two nodes: `down` tickets write each node's half of every slot's row, the sum's tickets follow
struct Flow {
    static constexpr int NH = 2, Eh = D / NH;
    std::unique_ptr<Pool> pool[NH];
    explicit Flow(int threads) {
        for (auto& p : pool) p.reset(new Pool(threads, std::vector<int>{}));
        std::vector<Pool*> all{pool[0].get(), pool[1].get()};
        for (auto& p : pool) p->set_siblings(all);
    }
    void run(int slots, const std::vector<float>& src, std::vector<float>& y, const std::vector<std::vector<int>>& of,
             const std::vector<float>& w, const std::vector<float*>& part, bool sum, bool stream) {
        constexpr int RD = 64;
        const int J2 = slots * (Eh / RD), J3 = sum ? Eh / kBand : 0;
        struct alignas(64) Done { std::atomic<int> v{0}; } done[NH];
        std::function<void(int)> f[NH];
        for (int X = 0; X < NH; ++X)
            f[X] = [&, X](int j) {
                if (j < J2) {
                    const size_t at = (size_t) (j / (Eh / RD)) * D + (size_t) X * Eh + (size_t) (j % (Eh / RD)) * RD;
                    std::memcpy(y.data() + at, src.data() + at, RD * sizeof(float));
                    done[X].v.fetch_add(1, std::memory_order_release);
                    return;
                }
                while (done[X].v.load(std::memory_order_acquire) < J2) std::this_thread::yield();
                for (size_t t = 0; t < of.size(); ++t) {
                    const float* yp[kPicks];
                    float wp[kPicks];
                    int n = 0;
                    for (int sl : of[t]) yp[n] = y.data() + (size_t) sl * D, wp[n++] = w[(size_t) sl];
                    const int b0 = X * Eh + (j - J2) * kBand;
                    if (n > 0) gg::lane_sum_rows(part[t], yp, wp, n, b0, b0 + kBand, stream);
                }
            };
        for (int X = 0; X < NH; ++X) pool[X]->start(J2 + J3, f[X]);
        pool[0]->help();
        for (auto& p : pool) p->wait();
    }
};
void test_flow(bool bench) {
    std::mt19937 rng(77);
    Flow flow(3);
    std::vector<float> want(D);
    for (int steal : {0, 1}) {
        Pool::lane_steal().store(steal);
        for (int run = 0; run < 150; ++run) {
            const int T = 1 + (int) (rng() % kWin), slots = std::min(T * 6, 1 + (int) (rng() % 30));
            Rows src(slots, rng);
            std::vector<float> y(src.v.size(), 0.0f), w((size_t) slots), room((size_t) T * 8192 + 64, 3.0f);
            std::vector<std::vector<int>> of((size_t) T);
            for (int sl = 0; sl < slots; ++sl) {
                int t = (int) (rng() % (unsigned) T);
                while (of[(size_t) t].size() >= 6) t = (t + 1) % T;
                of[(size_t) t].push_back(sl);
                w[(size_t) sl] = 0.01f + 0.001f * (float) (rng() % 900);
            }
            std::vector<float*> part;
            for (int t = 0; t < T; ++t) part.push_back(room.data() + 4 + (size_t) t * 8192);
            flow.run(slots, src.v, y, of, w, part, true, run % 2 != 0);
            for (int t = 0; t < T; ++t) {
                const float* yp[kPicks];
                float wp[kPicks];
                int n = 0;
                for (int sl : of[(size_t) t]) yp[n] = src.v.data() + (size_t) sl * D, wp[n++] = w[(size_t) sl];
                if (n > 0) {
                    plain(want.data(), yp, wp, n);
                    assert(std::memcmp(part[(size_t) t], want.data(), D * sizeof(float)) == 0);
                } else assert(part[(size_t) t][0] == 3.0f);   // (a token without a slot: its part untouched)
            }
        }
    }
    Pool::lane_steal().store(0);
    if (!bench) return;
    for (const auto& c : {std::pair<int, int>{1, 1}, {3, 2}, {8, 6}, {12, 12}, {24, 16}}) {
        const int slots = c.first, T = c.second;
        Rows src(slots, rng);
        std::vector<float> y(src.v.size()), w((size_t) slots, 0.3f), room((size_t) T * 8192 + 64);
        std::vector<std::vector<int>> of((size_t) T);
        for (int sl = 0; sl < slots; ++sl) of[(size_t) (sl % T)].push_back(sl);
        std::vector<float*> part;
        for (int t = 0; t < T; ++t) part.push_back(room.data() + 4 + (size_t) t * 8192);
        double us[4] = {};
        const int reps = 1500;
        for (int r = 0; r < reps; ++r)
            for (int m = 0; m < 4; ++m) {   // (down alone; down, then one thread; the sum's tickets; them past the caches)
                const auto t0 = std::chrono::steady_clock::now();
                flow.run(slots, src.v, y, of, w, part, m >= 2, m == 3);
                for (int t = 0; m == 1 && t < T; ++t) {
                    const float* yp[kPicks];
                    float wp[kPicks];
                    int n = 0;
                    for (int sl : of[(size_t) t]) yp[n] = y.data() + (size_t) sl * D, wp[n++] = w[(size_t) sl];
                    gg::lane_sum_rows(part[(size_t) t], yp, wp, n, 0, D, false);
                }
                us[m] += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
            }
        std::printf("%2d slots, %2d rows: over the down tickets' %5.1f us: one thread +%5.1f, tickets +%5.1f, streamed +%5.1f\n",
                    slots, T, us[0], us[1] - us[0], us[2] - us[0], us[3] - us[0]);
    }
}
}  // namespace

int main(int argc, char** argv) {
    test_rows();
    test_flow(argc > 1 && std::strcmp(argv[1], "--bench") == 0);
    std::printf("ds4_lane_sum_test: the plain loop's bits\n");
    return 0;
}
