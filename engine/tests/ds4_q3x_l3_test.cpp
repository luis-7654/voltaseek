// CPU only. Compare the public recodes to ggml's raw dot, including the
// NUMA-local row offsets, odd tails and mixed gate/down types.
#include "../src/ds4/ds4_wave17_hooks.hpp"
#include "../src/ds4/ds4_w15.hpp"
#include "ggml-cpu.h"
#include "ggml.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace gg = maya::ds4::gguf;
namespace w15 = maya::ds4::w15;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)

static std::mt19937 rng(1703);
static constexpr int E = 768, FF = 512, G = FF / 2, D = E / 2, N = 8;
using Bytes = std::vector<uint8_t>;

static Bytes weights(ggml_type type, int rows, int n) {
    const size_t rb = ggml_row_size(type, n), bb = ggml_type_size(type);
    Bytes v(rb * rows);
    for (auto& x : v) x = (uint8_t) rng();
    std::memset(v.data() + rb, 255, rb);
    std::memset(v.data() + rb * 2, 0, rb);
    for (size_t i = 0; i < v.size(); i += bb) {
        ggml_fp16_t d = ggml_fp32_to_fp16(i % 11 ? 0.00015f * (1 + rng() % 9) : -2.e-7f);
        std::memcpy(v.data() + i, &d, 2);
    }
    // Exercise every possible sequence of eight signs at a fixed
    // position in a 32-weight chunk. Use rows inside the tested range
    // so the direct ggml comparison covers the dots as well as recoding.
    if (type == GGML_TYPE_IQ2_S) {
        CHECK(rows >= 12);
        for (int r = 0; r < 8; ++r) {
            auto* signs = v.data() + (r + 3) * rb + 2 + 32;
            std::memset(signs, 0, 32);
            for (int c = 0; c < 8; ++c)
                for (int j = 0; j < 32; ++j)
                    if ((32 * r + j) & (128 >> c)) signs[4 * c + j / 8] |= uint8_t(1 << (j % 8));
        }
    }
    return v;
}

// Negating -128 as a signed byte wraps. Use -64 as a reference and
// double its dot. Place the exceptional value at the end of each pass.
static void check_min_q8() {
    constexpr int n = 512, rows = 13;
    constexpr auto type = GGML_TYPE_IQ2_S;
    gg::IqCpu f{};
    std::string err;
    CHECK(gg::iq_cpu_fmt(type, type, E, n, f, err));
    const auto raw = weights(type, rows, n);
    Bytes recoded(rows * gg::iq_cpu_q3x_row_bytes(type, n));
    gg::iq_cpu_q3x_convert(type, raw.data(), f.d_row, rows, n, recoded.data());
    const auto dot = ggml_get_type_traits_cpu(type)->vec_dot;
    const size_t block = ggml_type_size(GGML_TYPE_Q8_K);
    Bytes a(ggml_row_size(GGML_TYPE_Q8_K, n));
    const float d = 1.f;
    std::memcpy(a.data() + block, &d, sizeof d);
    auto& q = a[block + sizeof d + 255];
    q = uint8_t(-64);
    float ref[rows]{};
    for (int r = 1; r < rows; ++r)
        dot(n, &ref[r], 0, raw.data() + r * f.d_row, 0, a.data(), 0, 1);
    CHECK(ref[1] > 0.f);
    Bytes extreme = a;
    extreme[block + sizeof d + 255] = uint8_t(-128);
    const void* ap[N];
    float got[N][rows]{};
    float* out[N];
    w15::g_val[w15::lane_q3x] = 0;
    for (int nt = 1; nt <= N; ++nt) {
        for (int t = 0; t < nt; ++t) {
            ap[t] = t == nt - 1 ? extreme.data() : a.data();
            out[t] = got[t];
        }
        gg::iq_cpu_q3x_down(f, recoded.data(), ap, nt, out, 1, rows);
        for (int t = 0; t < nt; ++t)
            for (int r = 0; r < rows; ++r)
                CHECK(got[t][r] == ref[r] * (t == nt - 1 ? 2.f : 1.f));
    }
}

// The v3 kernel uses a dynamic buffer beyond 20 blocks and splits
// token batches into passes of at most eight. Exercise both boundaries.
static void check_long_rows() {
    constexpr int n = 21 * 256, rows = 13, tokens = 17;
    constexpr auto type = GGML_TYPE_IQ2_S;
    // Deliberately larger than the native pool. Supply the down kernel
    // with its own buffers instead of requesting the pool's geometry.
    gg::IqCpu f{};
    f.n_ff = n;
    f.d_row = ggml_row_size(type, n);
    f.d_act = ggml_get_type_traits_cpu(type)->vec_dot_type;
    const auto raw = weights(type, rows, n);
    Bytes recoded(rows * gg::iq_cpu_q3x_row_bytes(type, n)), acts(4 * n * tokens + 4);
    gg::iq_cpu_q3x_convert(type, raw.data(), f.d_row, rows, n, recoded.data());
    const auto dot = ggml_get_type_traits_cpu(type)->vec_dot;
    std::vector<float> x(n);
    const void* ap[tokens];
    float ref[tokens][rows]{}, got[tokens][rows]{};
    float* out[tokens];
    for (int t = 0; t < tokens; ++t) {
        for (auto& v : x) v = (int(rng() % 2001) - 1000) * 0.001f;
        auto* a = acts.data() + 4 + 4 * n * t;
        gg::iq_cpu_quant(f.d_act, x.data(), n, a);
        gg::lane_pack_qs(a, n / 256, 0, n / 256);
        ap[t] = a;
        out[t] = got[t];
        for (int r = 2; r < rows - 1; ++r)
            dot(n, &ref[t][r], 0, raw.data() + r * f.d_row, 0, a, 0, 1);
    }
    w15::g_val[w15::lane_q3x] = 2;
    for (bool packed : {false, true}) {
        f.lane.packed = packed;
        for (int nt : {1, 4, 5, 8, 9, 15, 17}) {
            std::memset(got, 0, sizeof got);
            gg::iq_cpu_q3x_down(f, recoded.data(), ap, nt, out, 2, rows - 1);
            CHECK(!std::memcmp(ref, got, nt * sizeof got[0]));
            for (int t = nt; t < tokens; ++t)
                for (float v : got[t]) CHECK(v == 0.f);
        }
    }
    w15::g_val[w15::lane_q3x] = 0;
}

static void check(ggml_type tg, ggml_type td) {
    gg::IqCpu f;
    std::string err;
    CHECK(gg::iq_cpu_fmt(tg, td, E, FF, f, err));
    const auto gate = weights(tg, G, E), up = weights(tg, G, E), down = weights(td, D, FF);
    const uint64_t gen = (uint64_t(1) << 40) + tg;
    auto fill = [&](uint64_t g, int expert, int part, int type) {
        return gg::l3_predec_fill(g, 9, expert, part, type, td, E, FF,
                                  gate.data(), f.gu_row, up.data(), f.gu_row, down.data(), f.d_row);
    };
    gg::l3_predec_reset_gen(gen, 9);
    gg::L3PreDecEntry e;
    CHECK(!fill(gen, 0, 0, GGML_TYPE_F32));
    CHECK(!fill(gen - 1, 0, 0, tg));
    CHECK(!fill(gen, 0, 2, tg));
    CHECK(!gg::l3_predec_lookup(gen, 9, 0, 1, e));
    gg::l3_predec_record_stat(false);
    std::atomic<bool> complete{false};
    std::thread reader([&] {
        do {
            gg::L3PreDecEntry result;
            if (gg::l3_predec_lookup(gen, 9, 0, 0, result)) {
                CHECK(result.gen == gen && result.expert == 0 && result.part == 0 && result.layer == 9);
                if (tg != GGML_TYPE_IQ1_S) {
                    const size_t last = G * gg::iq_cpu_q3x_row_bytes(tg, E);
                    CHECK(!std::memcmp(result.up + last - 2, up.data() + up.size() - ggml_type_size(tg), 2));
                }
            }
        } while (!complete.load());
    });
    std::vector<std::thread> writers;
    for (int p = 0; p < 2; ++p)
        for (int k = 0; k < 4; ++k)
            writers.emplace_back([&, k, p] { CHECK(fill(gen, 10 * p + k, p, tg)); });
    for (auto& w : writers) w.join();
    complete = true;
    reader.join();
    for (int p = 0; p < 2; ++p)
        for (int k = 0; k < 4; ++k) {
            CHECK(gg::l3_predec_lookup(gen, 9, 10 * p + k, p, e));
            gg::l3_predec_record_stat(true);
            CHECK(e.part == p && e.layer == 9 && e.expert == 10 * p + k && e.gen == gen);
            CHECK(e.kind == (tg == GGML_TYPE_IQ1_S ? 3 : 4));
            CHECK(((uintptr_t(e.gate) | uintptr_t(e.up) | uintptr_t(e.down)) & 63) == 0);
            CHECK(!gg::l3_predec_lookup(gen, 9, 10 * p + k, 1 - p, e));
            CHECK(!gg::l3_predec_lookup(gen, 8, 10 * p + k, p, e));
        }

    // Leave room for the aligned copy that the packed dispatch borrows.
    // Offset the rows so packing must handle non-cache-line-aligned Q8_K.
    Bytes a(4 * E * N + 4), h(4 * E * N + 12);
    const void *ap[N], *hp[N];
    float x[E];
    for (int t = 0; t < N; ++t) {
        for (float& v : x) v = (int(rng() % 2001) - 1000) * (t == 0 ? 1e-18f : 0.001f);
        if (t == 2) std::fill_n(x, 256, 0.f);
        auto* ax = a.data() + 4 + 4 * E * t;
        auto* hx = h.data() + 12 + 4 * E * t;
        gg::iq_cpu_quant(f.gu_act, x, E, ax);
        gg::iq_cpu_quant(f.d_act, x, FF, hx);
        gg::lane_pack_qs(ax, E / 256, 0, E / 256);
        gg::lane_pack_qs(hx, FF / 256, 0, FF / 256);
        ap[t] = ax;
        hp[t] = hx;
    }
    const auto dot = ggml_get_type_traits_cpu(tg)->vec_dot, ddot = ggml_get_type_traits_cpu(td)->vec_dot;
    const bool q3 = tg == td && tg != GGML_TYPE_IQ1_S;
    Bytes cg, cu, cd, g4, u4, d4;
    gg::L3PreDecEntry fallback;
    if (q3) {
        CHECK(gg::iq_cpu_q3x_ok(tg));
        CHECK(gg::iq_cpu_q3x_row_bytes(tg, E) == 106 * (E / 256));
        cg.resize(G * gg::iq_cpu_q3x_row_bytes(tg, E));
        cu.resize(cg.size());
        cd.resize(D * gg::iq_cpu_q3x_row_bytes(td, FF));
        gg::iq_cpu_q3x_convert(tg, gate.data(), f.gu_row, G, E, cg.data());
        gg::iq_cpu_q3x_convert(tg, up.data(), f.gu_row, G, E, cu.data());
        gg::iq_cpu_q3x_convert(td, down.data(), f.d_row, D, FF, cd.data());
        CHECK(!std::memcmp(cg.data(), e.gate, cg.size()) && !std::memcmp(cu.data(), e.up, cu.size()));
        CHECK(!std::memcmp(cd.data(), e.down, cd.size()));
        const bool xxs = tg == GGML_TYPE_IQ2_XXS;
        CHECK(xxs ? gg::iq_cpu_q4x_ok(tg) : gg::iq_cpu_q4x16_ok(tg));
        const auto recode = [&](const Bytes& src, Bytes& dst, int rows, int n, size_t rb) {
            dst.resize(rows * (xxs ? gg::iq_cpu_q4x_row_bytes(n) : gg::iq_cpu_q4x16_row_bytes(n)));
            if (xxs) gg::iq_cpu_q4x_convert(src.data(), rb, rows, n, dst.data());
            else gg::iq_cpu_q4x16_convert(tg, src.data(), rb, rows, n, dst.data());
        };
        recode(gate, g4, G, E, f.gu_row);
        recode(up, u4, G, E, f.gu_row);
        recode(down, d4, D, FF, f.d_row);
        fallback.kind = xxs ? 1 : 2;
        fallback.gate = g4.data();
        fallback.up = u4.data();
        fallback.down = d4.data();
    }
    for (int nt = 1; nt <= N; ++nt) {
        const float limit = nt % 2 ? 10.f : 0.f;
        float ref[N][G]{}, dref[N][D]{};
        for (int t = 0; t < nt; ++t) {
            for (int r = 1; r < G - 2; ++r) {
                float g, u;
                dot(E, &g, 0, gate.data() + r * f.gu_row, 0, ap[t], 0, 1);
                dot(E, &u, 0, up.data() + r * f.gu_row, 0, ap[t], 0, 1);
                if (limit > 0) g = std::fmin(g, limit), u = std::fmin(std::fmax(u, -limit), limit);
                ref[t][r] = (g / (1.f + std::exp(-g))) * u;
            }
            for (int r = 3; r < D - 1; ++r)
                ddot(FF, &dref[t][r], 0, down.data() + r * f.d_row, 0, hp[t], 0, 1);
        }
        for (int mode = 0; mode <= 4; ++mode) {
            if (!q3 && mode != 0 && mode != 4) continue;
            float got[N][G]{}, dgot[N][D]{};
            float *gp[N], *dp[N];
            for (int t = 0; t < nt; ++t) gp[t] = got[t], dp[t] = dgot[t];
            if (mode == 4) {
                gg::IqCpu packed = f;
                packed.lane.packed = true;
                w15::g_val[w15::lane_q3x] = 2;
                for (int pair : {0, 1}) {
                    gg::iq_cpu_live_set("iq1x_pair", pair);
                    gg::l3_predec_gate_up(packed, e, ap, nt, gp, 1, G - 2, limit);
                    CHECK(!std::memcmp(ref, got, sizeof got));
                    if (!pair) std::memset(got, 0, sizeof got);
                }
                gg::iq_cpu_live_set("iq1x_pair", -1);
                gg::l3_predec_down(packed, e, hp, nt, dp, 3, D - 1);
                w15::g_val[w15::lane_q3x] = 0;
            } else if (mode == 1 || mode == 3) {
                w15::g_val[w15::lane_q3x] = (mode == 3 ? 2 : 1);
                gg::iq_cpu_q3x_gate_up(f, cg.data(), cu.data(), ap, nt, gp, 1, G - 2, limit);
                gg::iq_cpu_q3x_down(f, cd.data(), hp, nt, dp, 3, D - 1);
                w15::g_val[w15::lane_q3x] = 0;
            } else {
                const auto& entry = mode == 2 ? fallback : e;
                gg::l3_predec_gate_up(f, entry, ap, nt, gp, 1, G - 2, limit);
                gg::l3_predec_down(f, entry, hp, nt, dp, 3, D - 1);
            }
            CHECK(!std::memcmp(ref, got, sizeof got));
            CHECK(!std::memcmp(dref, dgot, sizeof dgot));
        }
    }
    // A racing reset can reject or cancel an old producer. No stale slot
    // may become visible, even if the caller reuses the same generation.
    for (int i = 0; i < 32; ++i) {
        gg::l3_predec_reset_gen(gen, 9);
        std::atomic<bool> started{false};
        std::thread producer([&] { started = true; fill(gen, 8, 0, tg); });
        while (!started) std::this_thread::yield();
        gg::l3_predec_reset_gen(gen + 1, 9);
        producer.join();
        CHECK(!gg::l3_predec_lookup(gen, 9, 8, 0, e));
        CHECK(!gg::l3_predec_lookup(gen + 1, 9, 8, 0, e));
        CHECK(fill(gen + 1, 8, 0, tg));
        CHECK(gg::l3_predec_lookup(gen + 1, 9, 8, 0, e));
        gg::l3_predec_reset_gen(gen + 1, 9);
        CHECK(!gg::l3_predec_lookup(gen + 1, 9, 8, 0, e));
    }
    // No wrapping onto a borrowed entry in a full socket.
    gg::l3_predec_reset_gen(gen, 9);
    CHECK(fill(gen, 0, 0, tg));
    CHECK(gg::l3_predec_lookup(gen, 9, 0, 0, e));
    const auto* first = e.gate;
    int count = 1;
    while (count < 16 && fill(gen, count, 0, tg)) ++count;
    CHECK(count < 16 && !gg::l3_predec_lookup(gen, 9, count, 0, e));
    CHECK(gg::l3_predec_lookup(gen, 9, 0, 0, e) && e.gate == first);
    std::printf("ggml memcmp NT=1..8: %s/%s OK\n", ggml_type_name(tg), ggml_type_name(td));
}

static void swiglu() {
    CHECK(gg::lane_swiglu_check());
    constexpr int n = 8195;
    float g[n], u[n], out[n], worst = 0;
    for (int i = 0; i < n; ++i) g[i] = (i - 4096) / 64.f, u[i] = (int(rng() % 4001) - 2000) * .001f;
    CHECK(!gg::lane_swiglu_avx2(g, u, out, n, 0));
    w15::g_val[w15::lane_swiglu_avx2] = 1;
    for (float limit : {0.f, 1.5f, 10.f}) {
        CHECK(gg::lane_swiglu_avx2(g, u, out, n, limit));
        for (int i = 0; i < n; ++i) {
            const float a = limit > 0 ? std::fmin(g[i], limit) : g[i];
            const float b = limit > 0 ? std::clamp(u[i], -limit, limit) : u[i];
            const volatile float ref = (a / (1.f + std::exp(-a))) * b;
            const float diff = std::fabs(out[i] - ref);
            CHECK(diff < 1.e-6f);
            worst = std::max(worst, diff);
        }
    }
    w15::g_val[w15::lane_swiglu_avx2] = 0;
    std::printf("SwiGLU max absolute error %.9g\n", worst);
}

int main() {
#if defined(__GNUC__) && defined(__x86_64__)
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") || !__builtin_cpu_supports("f16c"))
        return std::puts("SKIP: requires AVX2/FMA/F16C"), 0;
#endif
    ggml_cpu_init();
    std::string err;
    CHECK(!gg::iq_cpu_q3x_ok(GGML_TYPE_IQ1_S));
    CHECK(!gg::iq_cpu_q3x_row_bytes(GGML_TYPE_IQ2_S, 257));
    CHECK(gg::lane_q3x_check());
    CHECK(!gg::l3_predec_init(0, 4096, err));
    CHECK(gg::l3_predec_init(2, 2 << 20, err));
    for (auto t : {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ1_S}) check(t, t);
    check(GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_XXS);
    check(GGML_TYPE_IQ2_XS, GGML_TYPE_IQ1_S);
    check_long_rows();
    check_min_q8();
    gg::l3_predec_report();
#if defined(__GNUC__) && defined(__x86_64__)
    swiglu();
#endif
}
