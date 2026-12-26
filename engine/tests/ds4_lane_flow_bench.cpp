// tests/ds4_lane_flow_bench.cpp - whole CPU-lane calls as the engine's cpu_experts_iq runs them (DS4_LANE_XQ, the flow
// tickets, one pool a NUMA node, the caller helping node 0's), on synthetic weights: the row bands and the Q8_K
// activations against each other in one process, taking turns, every call's output compared bit for bit.
//
//   ds4_lane_flow_bench --cpus0 0,1,..  --cpus1 14,15,..  [--seconds 20] [--experts 24] [--ne 1,2,3,4,6] [--gap-us 300]
//                       [--spin-us 20000]
//
// The first CPU of --cpus0 is the caller's.  Arms: `wave` MAYA_DS4_LANE_WAVE=1's bands (production), `small`
// TLLX_LIVE_lane_small=24,64, `tail` TLLX_LIVE_lane_tail; `+q` with TLLX_LIVE_q8k_fast,
// `+one` with TLLX_LIVE_rows_few, `+wide` with TLLX_LIVE_rows_wide too (--nt 5 .. 8).  After each call the answer's
// weighted sum as the service thread does it, one row a token, once by the caller and once over the pools: `sum`.  Set the kernels' switches
// (MAYA_DS4_IQ1_PF, MAYA_DS4_IQ2_FAST, ...) as the engine has them.  No model, no GPU.
#include "../src/ds4/ds4_gguf_cpu.hpp"
#include "../src/ds4/ds4_lane_bands.hpp"
#include "../src/ds4/ds4_lane_wave.hpp"
#include "../src/ds4/ds4_pool.hpp"

#include "ggml-cpu.h"
#include "ggml.h"

#include <sched.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace maya::ds4;
namespace gg = maya::ds4::gguf;

static constexpr int E = 5120, FF = 2304, kMaxNe = 12, kMaxNt = 8;

static double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static std::vector<int> ints(const char* s) {
    std::vector<int> v;
    for (const char* p = s; *p;) {
        char* e = nullptr;
        v.push_back((int) std::strtol(p, &e, 10));
        p = *e == ',' ? e + 1 : e;
        if (e == p && *p) break;
    }
    return v;
}

int main(int argc, char** argv) {
    std::vector<int> cpus[2], nes = {1, 2, 3, 4, 6};
    double seconds = 20, gap = 300;
    int n_exp = 24, spin = 20000, nt = 1, pause_n = 1;
    bool wave8 = false;
    for (int i = 1; i < argc;) {
        const std::string a = argv[i];
        if (a == "--wave8") { wave8 = true; ++i; continue; }
        if (i + 1 >= argc) break;
        if (a == "--cpus0") cpus[0] = ints(argv[i + 1]);
        else if (a == "--cpus1") cpus[1] = ints(argv[i + 1]);
        else if (a == "--ne") nes = ints(argv[i + 1]);
        else if (a == "--nt") nt = std::clamp(std::atoi(argv[i + 1]), 1, kMaxNt);
        else if (a == "--pause") pause_n = std::clamp(std::atoi(argv[i + 1]), 1, 256);
        else if (a == "--seconds") seconds = std::atof(argv[i + 1]);
        else if (a == "--experts") n_exp = std::max(kMaxNe, std::atoi(argv[i + 1]));
        else if (a == "--gap-us") gap = std::atof(argv[i + 1]);
        else if (a == "--spin-us") spin = std::atoi(argv[i + 1]);
        i += 2;
    }
    Pool::lane_pause().store(pause_n, std::memory_order_relaxed);
    const int NH = cpus[1].empty() ? 1 : 2;
    if (cpus[0].size() < 2) return std::fprintf(stderr, "--cpus0 a,b,.. [--cpus1 ..]\n"), 2;
    for (int n : nes)
        if (n < 1 || n > kMaxNe) return std::fprintf(stderr, "--ne: 1 .. %d\n", kMaxNe), 2;
    const int FFh = FF / NH, Eh = E / NH;
    ggml_cpu_init();
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpus[0][0], &set);
    if (sched_setaffinity(0, sizeof set, &set) != 0) return std::perror("affinity"), 2;
    std::unique_ptr<Pool> pools[2];
    for (int X = 0; X < NH; ++X) {
        std::vector<int> c(cpus[X].begin() + (X == 0), cpus[X].end());
        pools[X] = std::make_unique<Pool>((int) c.size(), c, spin);
    }
    struct Pair {
        int gu, dn;
        gg::IqCpu f;
        std::vector<uint8_t*> part[2];
    };
    std::vector<Pair> pairs = {{GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_XXS, {}, {}}, {GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_XS, {}, {}},
                               {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, {}, {}}, {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_S, {}, {}}};
    for (Pair& p : pairs) {
        std::string err;
        if (!gg::iq_cpu_fmt(p.gu, p.dn, E, FF, p.f, err)) return std::fprintf(stderr, "%s\n", err.c_str()), 2;
        gg::iq_cpu_prepare_rows(p.gu);
        gg::iq_cpu_prepare_rows(p.dn);
        const size_t gb = p.f.gu_row * FFh, bytes = 2 * gb + p.f.d_row * Eh;
        for (int X = 0; X < NH; ++X) {   // (touched first by node X's own workers: its memory)
            p.part[X].assign((size_t) n_exp, nullptr);
            pools[X]->start(n_exp, *new std::function<void(int)>([&, X](int e) {
                uint8_t* b = (uint8_t*) std::aligned_alloc(4096, (bytes + 4095) / 4096 * 4096);
                std::mt19937 r((unsigned) (e * 8 + X + p.gu * 1000 + p.dn));
                for (size_t i = 0; i + 4 <= bytes; i += 4) {
                    const uint32_t v = r();
                    std::memcpy(b + i, &v, 4);
                }
                const auto scales = [&](uint8_t* m, size_t row, int rows, int type, int n) {   // (a block starts with its F16 scale)
                    const size_t blk = ggml_row_size((ggml_type) type, 256);
                    for (int q = 0; q < rows; ++q)
                        for (int k = 0; k < n / 256; ++k) {
                            const uint16_t d = (uint16_t) (0x0c00 + (r() & 0x3ff));
                            std::memcpy(m + (size_t) q * row + (size_t) k * blk, &d, 2);
                        }
                };
                scales(b, p.f.gu_row, 2 * FFh, p.gu, E);
                scales(b + 2 * gb, p.f.d_row, Eh, p.dn, FF);
                p.part[X][(size_t) e] = b;
            }));
            if (X == 0 && NH == 1) pools[0]->help();
            pools[X]->wait();
        }
    }
    struct Arm {
        const char* name;
        int bands, q8k, one, f2;
    };
    std::vector<Arm> arms;
    if (wave8) {
        arms = {{"wave", 0, 0, 0, 0},
                {"tail+q", 2, 1, 0, 0},
                {"tail+q+one", 2, 1, 1, 0},
                {"tail+q+f2", 2, 1, 0, 1},
                {"tail+q+one+f2", 2, 1, 1, 1}};
    } else {
        arms = {{"wave", 0, 0, 0, 0},
                {"small", 1, 0, 0, 0},
                {"tail+q", 2, 1, 0, 0},
                {"wave+one", 0, 0, 1, 0},
                {"tail+q+one", 2, 1, 1, 0}};
        if (nt > 4) arms.push_back({"tail+q+one+wide", 2, 1, 2, 0});
    }
    const int kArms = (int) arms.size();
    std::mt19937 rng(7);
    std::normal_distribution<float> nd;
    const size_t max_rows = (size_t) kMaxNe * (size_t) nt;
    std::vector<float> x(max_rows * E), h(max_rows * FF), y(max_rows * E), want;
    for (float& v : x) v = nd(rng);
    std::vector<uint8_t> xq(max_rows * E * 4), hq(max_rows * E * 4);
    struct alignas(64) Cnt {
        std::atomic<int> gu, q;
    } fc[kMaxNe];
    std::atomic<int> xf[kMaxNe];
    static LaneBands G, D;
    const int T = pools[0]->size();
    const auto call = [&](const Pair& p, int ne, const int* ex, const Arm& a) {
        const double t0 = now_us();
        if (a.bands == 2) {
            lane_bands_tail(G, ne, FFh, T, false);
            lane_bands_tail(D, ne, Eh, T, true);
        } else {
            const bool s = a.bands == 1 && ne <= 2;
            lane_bands_even(G, ne, FFh, s ? 24 : lane_row_block(FFh, ne, T, 0, 8, true, 4, 96));
            lane_bands_even(D, ne, Eh, s ? 64 : lane_row_block(Eh, ne, T, 0, 8, true, 8, 96));
        }
        for (int e = 0; e < ne; ++e) fc[e].gu.store(0), fc[e].q.store(0), xf[e].store(0);
        const int J0 = G.jobs(), J2 = D.jobs();
        std::function<void(int)> f[2];
        for (int X = 0; X < NH; ++X)
            f[X] = [&, X](int j) {
                if (j < ne) {   // (nt tokens an expert, each its own row)
                    if (X != 0) return;
                    for (int t = 0; t < nt; ++t) {
                        const size_t idx = (size_t) j * nt + (size_t) t;
                        gg::iq_cpu_quant(p.f.gu_act, x.data() + idx * E, E, xq.data() + idx * E * 4);
                    }
                    xf[j].store(1, std::memory_order_release);
                    return;
                }
                j -= ne;
                if (j < J0) {
                    const auto b = G.job(j);
                    while (xf[b.pos].load(std::memory_order_acquire) == 0) cpu_relax();
                    const void* ap[kMaxNt];
                    float* hp[kMaxNt];
                    for (int t = 0; t < nt; ++t) {
                        const size_t idx = (size_t) b.pos * nt + (size_t) t;
                        ap[t] = xq.data() + idx * E * 4;
                        hp[t] = h.data() + idx * FF + (size_t) X * FFh;
                    }
                    const uint8_t* m = p.part[X][(size_t) ex[b.pos]];
                    gg::iq_cpu_gate_up(p.f, m, m + p.f.gu_row * FFh, ap, nt, hp, b.r0, b.r1, 10.f);
                    fc[b.pos].gu.fetch_add(1, std::memory_order_release);
                    return;
                }
                j -= J0;
                if (j < ne) {
                    if (X != 0) return;
                    while (fc[j].gu.load(std::memory_order_acquire) < NH * G.bands(j)) cpu_relax();
                    for (int t = 0; t < nt; ++t) {
                        const size_t idx = (size_t) j * nt + (size_t) t;
                        gg::iq_cpu_quant(p.f.d_act, h.data() + idx * FF, FF, hq.data() + idx * E * 4);
                    }
                    fc[j].q.store(1, std::memory_order_release);
                    return;
                }
                const auto b = D.job(j - ne);
                while (fc[b.pos].q.load(std::memory_order_acquire) == 0) cpu_relax();
                const void* hp[kMaxNt];
                float* yp[kMaxNt];
                for (int t = 0; t < nt; ++t) {
                    const size_t idx = (size_t) b.pos * nt + (size_t) t;
                    hp[t] = hq.data() + idx * E * 4;
                    yp[t] = y.data() + idx * E + (size_t) X * Eh;
                }
                gg::iq_cpu_down(p.f, p.part[X][(size_t) ex[b.pos]] + 2 * p.f.gu_row * FFh, hp, nt, yp, b.r0, b.r1);
            };
        for (int X = 0; X < NH; ++X) pools[X]->start(ne + J0 + ne + J2, f[X]);
        pools[0]->help();
        for (int X = 0; X < NH; ++X) pools[X]->wait();
        return now_us() - t0;
    };
    // the answer: every expert's row is one token's here (o = 0 + w y), or all of them one token's (o += w y in order)
    std::vector<float> ans((size_t) kMaxNe * E), ans2((size_t) kMaxNe * E);
    const auto add = [&](float* o, int ne, bool one, int r0, int r1) {
        for (int e = 0; e < ne; ++e) {
            float* t = o + (size_t) (one ? 0 : e) * E;
            const float* v = y.data() + (size_t) e * nt * E;
            const float w = .1f + .05f * (float) e;
            if (e == 0 || !one)
                for (int r = r0; r < r1; ++r) t[r] = 0.f;
            for (int r = r0; r < r1; ++r) t[r] += w * v[r];
        }
    };
    std::vector<std::vector<double>> sums(nes.size() * 2);
    std::vector<std::vector<double>> us(nes.size() * (size_t) kArms);
    std::vector<int> order((size_t) kArms);
    int next = 0;
    long long calls = 0;
    for (int i = 0; i < kArms; ++i) order[(size_t) i] = i;
    const double end = now_us() + seconds * 1e6;
    for (int round = 0; now_us() < end; ++round)
        for (size_t n = 0; n < nes.size() && now_us() < end; ++n) {
            const Pair& p = pairs[(size_t) round % pairs.size()];
            std::shuffle(order.begin(), order.end(), rng);
            want.clear();
            int base[kMaxNe];
            for (int e = 0; e < nes[n]; ++e) base[e] = next++ % n_exp;
            for (int k = 0; k < kArms; ++k) {
                const Arm& a = arms[(size_t) order[(size_t) k]];
                gg::iq_cpu_live_set("q8k_fast", a.q8k);
                gg::iq_cpu_live_set("rows_few", a.one > 0);
                gg::iq_cpu_live_set("rows_wide", a.one > 1);
                gg::iq_cpu_live_set("iq2_fast2", a.f2);
                // (another arm's experts first, so none finds its own in the caches)
                int other[kMaxNe];
                for (int e = 0; e < nes[n]; ++e) other[e] = (base[e] + n_exp / 2) % n_exp;
                call(pairs[(size_t) (round + 1) % pairs.size()], nes[n], other, a);
                for (const double t = now_us() + gap; now_us() < t;) cpu_relax();
                const double t = call(p, nes[n], base, a);
                if (round >= 4) us[n * (size_t) kArms + (size_t) order[(size_t) k]].push_back(t);
                {   // (the outputs still lie in the workers' caches: serial or over the pools, taking turns)
                    const bool one = round & 1, par = (round / 2 + k) & 1;
                    const double s0 = now_us();
                    if (!par) add(ans.data(), nes[n], one, 0, E);
                    else {
                        constexpr int B = 320;
                        std::function<void(int)> f[2];
                        for (int X = 0; X < NH; ++X) f[X] = [&, X](int j) { add(ans2.data(), nes[n], one, X * Eh + j * B, X * Eh + (j + 1) * B); };
                        for (int X = 0; X < NH; ++X) pools[X]->start(Eh / B, f[X]);
                        pools[0]->help();
                        for (int X = 0; X < NH; ++X) pools[X]->wait();
                    }
                    const double s1 = now_us() - s0;
                    if (round >= 4) sums[n * 2 + (size_t) par].push_back(s1);
                    if (par) {
                        add(ans.data(), nes[n], one, 0, E);
                        if (std::memcmp(ans.data(), ans2.data(), (size_t) (one ? 1 : nes[n]) * E * 4) != 0)
                            return std::fprintf(stderr, "FAIL: the sums differ\n"), 3;
                    }
                }
                ++calls;
                const size_t y_len = (size_t) nes[n] * (size_t) nt * E;
                if (want.empty()) want.assign(y.begin(), y.begin() + (ptrdiff_t) y_len);
                else if (std::memcmp(want.data(), y.data(), want.size() * 4) != 0)
                    return std::fprintf(stderr, "FAIL: %s differs (%d experts, nt=%d)\n", a.name, nes[n], nt), 3;
                for (const double t1 = now_us() + gap; now_us() < t1;) cpu_relax();
            }
        }
    std::printf("%d + %d threads (nt=%d, pause=%d), %lld calls, every arm the same bits; us a call: median (mean)\nexperts",
                T, NH > 1 ? pools[1]->size() - 1 : 0, nt, pause_n, calls);
    for (const Arm& a : arms) std::printf(" %16s", a.name);
    std::printf("\n");
    for (size_t n = 0; n < nes.size(); ++n) {
        std::printf("%7d", nes[n]);
        double m0 = 0;
        for (int k = 0; k < kArms; ++k) {
            auto& v = us[n * (size_t) kArms + (size_t) k];
            if (v.empty()) continue;
            std::sort(v.begin(), v.end());
            double s = 0;
            for (double t : v) s += t;
            const double m = v[v.size() / 2];
            if (k == 0) m0 = m;
            std::printf("  %5.0f %+5.1f%% (%.0f)", m, 100 * (m / m0 - 1), s / (double) v.size());
        }
        for (int k = 0; k < 2; ++k) {
            auto& v = sums[n * 2 + (size_t) k];
            std::sort(v.begin(), v.end());
            std::printf("  %s %.1f", k ? "over the pools" : "| sum: caller", v.empty() ? 0. : v[v.size() / 2]);
        }
        std::printf("\n");
    }
    return 0;
}
