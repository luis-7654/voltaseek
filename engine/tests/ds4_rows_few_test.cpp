// tests/ds4_rows_few_test.cpp - the CPU lane's rows for one to four tokens (TLLX_LIVE_rows_few) and for five and more
// (TLLX_LIVE_rows_wide, the IQ2 types), src/kernels/cpu/iq_few.cpp, through the engine's own calls: iq_cpu_down against ggml-cpu's dot and iq_cpu_gate_up against the rows without the switch, bit
// for bit - IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S; DeepSeek-V4.1-Flash's geometry and smaller ones, row ranges, any weight bits,
// activations of every size.  --bench [experts]: ns a block with the switch off and on, by tokens (weights past the caches).
// --wide <type> [ms]: the same for five to sixteen tokens and rows_wide, in 32-row jobs, the two taking turns (medians) -
// against the rows production takes (its CPU switches set).
// --hold <type> <tokens> <0|1> <seconds>: one arm alone, over and over - for two processes on one core's two threads.
#include "../src/ds4/ds4_gguf_cpu.hpp"
#include "../src/ds4/ds4_lane_bands.hpp"

#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace gg = maya::ds4::gguf;
static std::mt19937 rng(20261223);

static std::vector<uint8_t> weights(int type, int n, int rows) {
    const size_t rb = ggml_row_size((ggml_type) type, n), bb = ggml_type_size((ggml_type) type);
    std::vector<uint8_t> w(rb * (size_t) rows);
    for (size_t i = 0; i + 4 <= w.size(); i += 4) {
        const uint32_t v = rng();
        std::memcpy(&w[i], &v, 4);
    }
    for (size_t o = 0; o < w.size(); o += bb) {   // (every block starts with its F16 scale; a few subnormal or negative)
        const float s = (o / bb) % 97 == 5 ? 2e-7f : (o / bb) % 89 == 3 ? -0.01f : 0.0005f + 0.02f * (float) (rng() % 1000) / 1000.f;
        const ggml_fp16_t d = ggml_fp32_to_fp16(s);
        std::memcpy(&w[o], &d, 2);
    }
    return w;
}

// Production dot lengths, odd band tail and offset, plus the single-pick
// epilogue and skip_size. Each token has an independent NT=1 reference.
static int check_nt(int type) {
    constexpr int E = 5120, FF = 2304, rows = 97, tokens = 8;
    gg::IqCpu f;
    std::string err;
    if (!gg::iq_cpu_fmt(type, type, E, FF, f, err)) return 1;
    const auto gate = weights(type, E, rows), up = weights(type, E, rows), down = weights(type, FF, rows);
    std::vector<float> x(E);
    std::vector<uint8_t> a(tokens * E * 4), h(tokens * FF * 4);
    const void *ap[tokens], *hp[tokens];
    std::normal_distribution<float> nd;
    for (int t = 0; t < tokens; ++t) {
        for (auto& v : x) v = nd(rng) * (t == 0 ? 1e-20f : t == 1 ? 300.f : 1.f);
        if (t == 3) std::fill_n(x.begin(), 256, 0.f);
        auto* ax = a.data() + t * E * 4;
        auto* hx = h.data() + t * FF * 4;
        gg::iq_cpu_quant(f.gu_act, x.data(), E, ax);
        gg::iq_cpu_quant(f.d_act, x.data(), FF, hx);
        gg::lane_pack_qs(ax, E / 256, 0, E / 256);
        gg::lane_pack_qs(hx, FF / 256, 0, FF / 256);
        ap[t] = ax;
        hp[t] = hx;
    }
    float gu[tokens][rows]{}, dn[tokens][rows]{}, sum[tokens][rows]{}, norm[tokens]{};
    const float weight = -.3721f;
    gg::iq_cpu_live_set("rows_few", 0);
    gg::iq_cpu_live_set("rows_wide", 0);
    for (int t = 0; t < tokens; ++t) {
        float *g = gu[t], *d = dn[t];
        gg::iq_cpu_gate_up(f, gate.data(), up.data(), ap + t, 1, &g, 1, rows, 10.f);
        gg::iq_cpu_down(f, down.data(), hp + t, 1, &d, 1, rows);
        const float* src = d;
        gg::lane_sum_rows(sum[t], &src, &weight, 1, 0, rows, false);
        gg::lane_size_rows(d, rows, 1, norm + t);
    }
    for (int mode = 0; mode < 8; ++mode) {
        f.lane = {bool(mode & 1), bool(mode & 2)};
        gg::iq_cpu_live_set("rows_few", mode >> 2);
        gg::iq_cpu_live_set("rows_wide", mode >> 2);
        for (int nt = 1; nt <= tokens; ++nt) {
            float g[tokens][rows]{}, d[tokens][rows]{}, single[tokens][rows]{}, sizes[tokens]{};
            float *gp[tokens], *dp[tokens];
            for (int t = 0; t < nt; ++t) gp[t] = g[t], dp[t] = d[t];
            for (bool is_down : {false, true}) {
                maya::ds4::LaneBands b;
                maya::ds4::lane_bands_even(b, 1, rows - 1, 32);
                maya::ds4::lane_bands_cost(b, type, is_down ? FF : E, 19, is_down, &nt);
                for (int j = b.jobs(); j-- > 0;) {
                    auto band = b.job(j);
                    const int lo = 1 + band.r0, hi = 1 + band.r1;
                    if (!is_down) gg::iq_cpu_gate_up(f, gate.data(), up.data(), ap, nt, gp, lo, hi, 10.f);
                    else {
                        gg::iq_cpu_down(f, down.data(), hp, nt, dp, lo, hi);
                        for (int t = 0; t < nt; ++t)
                            gg::lane_single_band(single[t], lo, d[t] + lo, weight, hi - lo, false, false);
                    }
                }
            }
            gg::lane_size_rows(d[0], rows, nt, sizes);
            for (int t = 0; t < nt; ++t)
                if (std::memcmp(gu[t], g[t], sizeof g[t]) || std::memcmp(dn[t], d[t], sizeof d[t]) ||
                    std::memcmp(single[t], sum[t], sizeof sum[t]) || std::memcmp(norm + t, sizes + t, sizeof(float)))
                    return std::printf("FAIL NT=1 comparison type=%d mode=%d NT=%d token=%d\n", type, mode, nt, t), 1;
        }
    }
    return 0;
}

static int check(int tg, int td, int E, int FF, int nt) {
    gg::IqCpu f;
    std::string err;
    if (!gg::iq_cpu_fmt(tg, td, E, FF, f, err)) return std::printf("FAIL: %s\n", err.c_str()), 1;
    const auto gate = weights(tg, E, FF), up = weights(tg, E, FF), down = weights(td, FF, E);
    std::normal_distribution<float> nd;
    std::vector<float> x((size_t) E), h((size_t) FF);
    std::vector<uint8_t> a(f.act_bytes * (size_t) nt), q(f.h_bytes * (size_t) nt);
    std::vector<const void*> ap((size_t) nt), hp((size_t) nt);
    int bad = 0;
    for (int it = 0; it < 6; ++it) {
        for (int t = 0; t < nt; ++t) {
            const float s = it == 0 ? 1e-20f : it == 1 ? 300.f : 1.f + (float) t;
            for (float& v : x) v = nd(rng) * s;
            for (float& v : h) v = nd(rng) * s;
            if (it == 3 && t == 0) std::fill(x.begin(), x.begin() + 256, 0.f), std::fill(h.begin(), h.begin() + 256, 0.f);
            ap[(size_t) t] = a.data() + f.act_bytes * (size_t) t;
            hp[(size_t) t] = q.data() + f.h_bytes * (size_t) t;
            gg::iq_cpu_quant(f.gu_act, x.data(), E, a.data() + f.act_bytes * (size_t) t);
            gg::iq_cpu_quant(f.d_act, h.data(), FF, q.data() + f.h_bytes * (size_t) t);
        }
        const int g0 = it % 3 == 0 ? 0 : (int) (rng() % 40), g1 = it % 3 == 0 ? FF : g0 + 1 + (int) (rng() % (unsigned) (FF - g0));
        const int d0 = it % 3 == 0 ? 0 : (int) (rng() % 40), d1 = it % 3 == 0 ? E : d0 + 1 + (int) (rng() % (unsigned) (E - d0));
        std::vector<float> y[2], z[2];
        for (int on = 0; on < 2; ++on) {
            gg::iq_cpu_live_set("rows_few", on);
            gg::iq_cpu_live_set("rows_wide", on);
            y[on].assign((size_t) nt * FF, -7.f);
            z[on].assign((size_t) nt * E, -7.f);
            std::vector<float*> yp, zp;
            for (int t = 0; t < nt; ++t) yp.push_back(y[on].data() + (size_t) t * FF), zp.push_back(z[on].data() + (size_t) t * E);
            gg::iq_cpu_gate_up(f, gate.data(), up.data(), ap.data(), nt, yp.data(), g0, g1, it & 1 ? 10.f : 0.f);
            gg::iq_cpu_down(f, down.data(), hp.data(), nt, zp.data(), d0, d1);
        }
        if (std::memcmp(y[0].data(), y[1].data(), y[0].size() * 4) != 0) ++bad;
        if (std::memcmp(z[0].data(), z[1].data(), z[0].size() * 4) != 0) ++bad;
        for (int t = 0; t < nt; ++t)
            for (int r = d0; r < d1; ++r) {
                float v = 0;
                ggml_get_type_traits_cpu((ggml_type) td)->vec_dot(FF, &v, 0, down.data() + (size_t) r * f.d_row, 0, hp[(size_t) t], 0, 1);
                bad += std::memcmp(&v, &z[1][(size_t) t * E + r], 4) != 0;
            }
    }
    if (bad) std::printf("FAIL: gate / up type %d, down type %d, %d x %d, %d tokens: %d differ\n", tg, td, E, FF, nt, bad);
    return bad;
}

static int hold(int t, int nt, int on, double seconds) {
    gg::IqCpu f;
    std::string err;
    if (nt < 1 || nt > 4 || !gg::iq_cpu_fmt(t, t, 5120, 2304, f, err)) return std::printf("--hold: %s\n", err.c_str()), 2;
    const auto g = weights(t, 5120, 2304 * 4), d = weights(t, 2304, 5120 * 2);
    std::vector<float> x(5120), y(4 * 5120);
    std::normal_distribution<float> nd;
    std::vector<uint8_t> a(4 * f.act_bytes);
    const void* ap[4];
    float* yp[4];
    for (int k = 0; k < 4; ++k) {
        for (float& v : x) v = nd(rng);
        ap[k] = a.data() + (size_t) k * f.act_bytes;
        yp[k] = y.data() + (size_t) k * 5120;
        gg::iq_cpu_quant(f.gu_act, x.data(), 5120, a.data() + (size_t) k * f.act_bytes);
    }
    gg::iq_cpu_live_set("rows_few", on);
    std::vector<double> u[2];
    using C = std::chrono::steady_clock;
    for (const auto end = C::now() + std::chrono::duration<double>(seconds); C::now() < end;)
        for (int e = 0; e < 2; ++e) {
            const auto t0 = C::now();
            gg::iq_cpu_gate_up(f, g.data() + (size_t) e * 4608 * f.gu_row, g.data() + ((size_t) e * 4608 + 2304) * f.gu_row, ap, nt, yp, 0, 2304, 10.f);
            const auto t1 = C::now();
            gg::iq_cpu_down(f, d.data() + (size_t) e * 5120 * f.d_row, ap, nt, yp, 0, 5120);
            const auto t2 = C::now();
            u[0].push_back(std::chrono::duration<double, std::nano>(t1 - t0).count() / 4608 / 20);
            u[1].push_back(std::chrono::duration<double, std::nano>(t2 - t1).count() / 5120 / 9);
        }
    for (auto& v : u) std::sort(v.begin(), v.end());
    std::printf("hold type %d tokens %d on %d: gate / up %.2f down %.2f ns a block\n", t, nt, on, u[0][u[0].size() / 2], u[1][u[1].size() / 2]);
    return 0;
}

static int wide(int type, double ms) {
    gg::IqCpu f;
    std::string err;
    if (!gg::iq_cpu_fmt(type, type, 5120, 2304, f, err)) return std::printf("--wide: %s\n", err.c_str()), 2;
    constexpr int kExp = 3, kNt = 16, kRows = 32;
    const auto g = weights(type, 5120, 4608 * kExp), d = weights(type, 2304, 5120 * kExp);
    std::vector<float> x(5120), y((size_t) kNt * 5120);
    std::normal_distribution<float> nd;
    std::vector<uint8_t> a(kNt * f.act_bytes), h(kNt * f.h_bytes);
    const void *ap[kNt], *hp[kNt];
    float* yp[kNt];
    for (int k = 0; k < kNt; ++k) {
        for (float& v : x) v = nd(rng);
        ap[k] = a.data() + (size_t) k * f.act_bytes, hp[k] = h.data() + (size_t) k * f.h_bytes, yp[k] = y.data() + (size_t) k * 5120;
        gg::iq_cpu_quant(f.gu_act, x.data(), 5120, a.data() + (size_t) k * f.act_bytes);
        gg::iq_cpu_quant(f.d_act, x.data(), 2304, h.data() + (size_t) k * f.h_bytes);
    }
    using C = std::chrono::steady_clock;
    const auto ns = [](C::duration t) { return std::chrono::duration<double, std::nano>(t).count(); };
    gg::iq_cpu_live_set("rows_few", 1);
    for (int nt : {5, 6, 7, 8, 9, 10, 12, 14, 16}) {
        std::vector<double> u[2][2];
        const auto end = C::now() + std::chrono::duration<double, std::milli>(ms);
        for (int r = 0; r < 20 || C::now() < end; ++r)
            for (int k = 0; k < 2; ++k) {
                const int on = (k + r) & 1, e = r % kExp, g0 = r * kRows % 2304, d0 = r * kRows % 5120;
                gg::iq_cpu_live_set("rows_wide", on);
                const auto t0 = C::now();
                gg::iq_cpu_gate_up(f, g.data() + (size_t) e * 4608 * f.gu_row, g.data() + ((size_t) e * 4608 + 2304) * f.gu_row, ap, nt, yp, g0, g0 + kRows, 10.f);
                const auto t1 = C::now();
                gg::iq_cpu_down(f, d.data() + (size_t) e * 5120 * f.d_row, hp, nt, yp, d0, d0 + kRows);
                const auto t2 = C::now();
                if (r >= 4) u[0][on].push_back(ns(t1 - t0) / (2 * kRows * 20)), u[1][on].push_back(ns(t2 - t1) / (kRows * 9));
            }
        double m[2][2];
        for (int w = 0; w < 2; ++w)
            for (int on = 0; on < 2; ++on) std::sort(u[w][on].begin(), u[w][on].end()), m[w][on] = u[w][on][u[w][on].size() / 2];
        std::printf("  type %2d, %2d tokens: gate / up %5.1f -> %5.1f ns a block (%+.1f %%), down %5.1f -> %5.1f (%+.1f %%)\n", type, nt, m[0][0], m[0][1],
                    100 * (m[0][1] / m[0][0] - 1), m[1][0], m[1][1], 100 * (m[1][1] / m[1][0] - 1));
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc >= 3 && std::strcmp(argv[1], "--wide") == 0) {
        for (const char* e : {"MAYA_DS4_IQ2_FAST", "MAYA_DS4_IQ2_SELECTIVE", "MAYA_IQ2S_V1", "MAYA_DS4_IQ1_PF", "MAYA_IQ1S_MULTI"}) setenv(e, "1", 0);
        ggml_cpu_init();
        return wide(std::atoi(argv[2]), argc > 3 ? std::atof(argv[3]) : 400);
    }
    setenv("MAYA_DS4_ROWS_FEW_NT", "4", 1);   // (the engine's own: by type, none for IQ1_S)
    ggml_cpu_init();
    if (argc == 6 && std::strcmp(argv[1], "--hold") == 0) return hold(std::atoi(argv[2]), std::atoi(argv[3]), std::atoi(argv[4]), std::atof(argv[5]));
#if defined(__x86_64__) && defined(__GNUC__)
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c") &&
        (!gg::lane_rows_check({true}) || !gg::lane_rows_check({false, true}) || !gg::lane_rows_check({true, true}))) return std::printf("FAIL: packed IQ rows\n"), 1;
#endif
    const int types[] = {GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S};
    if (!gg::iq_cpu_live_set("rows_few", 0)) return std::printf("FAIL: no rows_few switch\n"), 1;
    int bad = 0;
    if (!gg::iq_cpu_live_set("rows_wide", 0)) return std::printf("FAIL: no rows_wide switch\n"), 1;
#if defined(__x86_64__) && defined(__GNUC__)
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c"))
        for (int t : types) bad += check_nt(t);
#endif
    for (int nt = 1; nt <= 17; ++nt) {   // (5 on: rows_wide; 9 and 17: two and three passes)
        for (int t : types)
            for (int u : types) bad += check(t, u, 1024, 512, nt);
        if (nt <= 9 || nt == 16)
            for (int t : types) bad += check(t, t, 5120, 2304, nt);
    }
    if (bad) return 1;
    std::printf("rows for a few tokens: ggml's bits\n");
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        const int ne = argc > 2 ? std::max(1, std::atoi(argv[2])) : 3;
        for (int t : types) {
            gg::IqCpu f;
            std::string err;
            gg::iq_cpu_fmt(t, t, 5120, 2304, f, err);
            const auto g = weights(t, 5120, 2304 * 2 * ne), d = weights(t, 2304, 5120 * ne);
            std::vector<float> x(5120), y(4 * 5120);
            std::normal_distribution<float> nd;
            std::vector<uint8_t> a(4 * f.act_bytes);
            const void* ap[4];
            float* yp[4];
            for (int k = 0; k < 4; ++k) {
                for (float& v : x) v = nd(rng);
                ap[k] = a.data() + (size_t) k * f.act_bytes;
                yp[k] = y.data() + (size_t) k * 5120;
                gg::iq_cpu_quant(f.gu_act, x.data(), 5120, a.data() + (size_t) k * f.act_bytes);
            }
            for (int nt = 1; nt <= 4; ++nt) {
                double best[2][2] = {{1e30, 1e30}, {1e30, 1e30}};
                for (int rep = 0; rep < 7; ++rep)
                    for (int on = 0; on < 2; ++on) {
                        gg::iq_cpu_live_set("rows_few", on);
                        const auto t0 = std::chrono::steady_clock::now();
                        for (int e = 0; e < ne; ++e)
                            gg::iq_cpu_gate_up(f, g.data() + (size_t) e * 4608 * f.gu_row, g.data() + ((size_t) e * 4608 + 2304) * f.gu_row, ap, nt, yp, 0, 2304, 10.f);
                        const auto t1 = std::chrono::steady_clock::now();
                        for (int e = 0; e < ne; ++e) gg::iq_cpu_down(f, d.data() + (size_t) e * 5120 * f.d_row, ap, nt, yp, 0, 5120);
                        const auto t2 = std::chrono::steady_clock::now();
                        best[0][on] = std::min(best[0][on], std::chrono::duration<double, std::nano>(t1 - t0).count() / ne / 4608 / 20);
                        best[1][on] = std::min(best[1][on], std::chrono::duration<double, std::nano>(t2 - t1).count() / ne / 5120 / 9);
                    }
                std::printf("  type %2d, %d tokens: gate / up %.2f -> %.2f ns a block (%+.1f %%), down %.2f -> %.2f (%+.1f %%)\n", t, nt, best[0][0], best[0][1],
                            100 * (best[0][1] / best[0][0] - 1), best[1][0], best[1][1], 100 * (best[1][1] / best[1][0] - 1));
            }
        }
    }
    return 0;
}
