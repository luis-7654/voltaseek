// IQ2 decode rows and the 4-bit recodes q4x / q4x16 (both sources) vs ggml-cpu, bit for bit, 1-16 tokens. Run the same inputs
// with DS4_IQ2_FAST, DS4_IQ2_FAST2, DS4_IQ2_SELECT and DS4_Q4X_FAST off and on. The raw formats' two AVX2 down kernels
// (iq2v::fast_down, fast_down2) are also called directly, whatever the switches: every nt 1-16, odd block counts, row
// ranges with remainders (rows outside a range untouched), boundary q8 (-128 / 127 / alternating), all-zero and all-ones
// weight rows, several thread counts; and MAYA_DS4_IQ2_SELECT's spec parser.
// --bench --threads N [--kernels def,ggml,fast,fast2] [--formats xxs,xs,s] [--nt a-b] [--width n]: stream whole expert
// matrices through the lane's 64-row jobs (weight GB/s, not counting activations or multiplying by tokens). Pin to a
// socket with numactl -N0 -m0. def is iq_cpu_down as the switches leave it. --abba SPEC (with --threads N): the
// default against FAST2 + SELECT=SPEC, A B B A per format x nt, in this process (live switches).
#include "../src/ds4/ds4_gguf_cpu.hpp"
#include "../src/ds4/ds4_pool.hpp"
#include "maya/kernels/cpu/iq2v_rows.hpp"
#include "maya/kernels/cpu/pool.hpp"
#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace gg = maya::ds4::gguf;
namespace iv = maya::kernels::cpu::iq2v;
namespace {
struct Format {
    ggml_type type;
    const char* name;
    int recode;
};
constexpr Format formats[] = {{GGML_TYPE_IQ2_XXS, "iq2_xxs", 0}, {GGML_TYPE_IQ2_XS, "iq2_xs", 0},
                              {GGML_TYPE_IQ2_S, "iq2_s", 0}, {GGML_TYPE_IQ2_XXS, "q4x", 8},
                              {GGML_TYPE_IQ2_XS, "q4x16", 16}, {GGML_TYPE_IQ2_S, "q4x16_s", 16}};

using RowsFn = void (*)(int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int);

// Q8_K: d (float), qs[256], bsums[16] - 292 bytes a block. Tokens t % 4: 1 all -128, 2 all 127, 3 alternating -128 / 127
// (ggml's quantizer never makes -128, but the dot products take any byte: vpsignb wraps it, in every form alike; the
// recodes' 7+ token rows do not follow it there - they get -127: not in this change's scope, quantizer data never has it)
void edge_q8(uint8_t* a, int n, int t, bool m128) {
    if (t % 4 == 0) return;
    for (int b = 0; b < n / 256; ++b) {
        int8_t* q = (int8_t*) (a + b * 292 + 4);
        int16_t* bs = (int16_t*) (a + b * 292 + 4 + 256);
        for (int i = 0; i < 256; ++i)
            q[i] = t % 4 == 1 ? (int8_t) (m128 ? -128 : -127) : t % 4 == 2 ? (int8_t) 127 : (i & 1 ? (int8_t) 127 : (int8_t) (m128 ? -128 : -127));
        for (int j = 0; j < 16; ++j) {
            int s = 0;
            for (int i = 0; i < 16; ++i) s += q[16 * j + i];
            bs[j] = (int16_t) s;
        }
    }
}

// the raw formats' two AVX2 down kernels against ggml's dot: all nt, row ranges, thread counts
bool check_kernels(const Format& fmt, int n, const uint8_t* w, size_t rb, int rows, const void* const* act,
                   const std::vector<float>& ref, int ref_stride) {
    static const RowsFn fns[2] = {iv::fast_down, iv::fast_down2};
    static const char* names[2] = {"fast", "fast2"};
    constexpr int ranges[][2] = {{3, 18}, {0, 19}, {18, 19}, {0, 1}, {7, 8}, {0, 16}, {1, 19}};
    if (fmt.type == GGML_TYPE_IQ2_XXS) {
        for (int t = 0; t < 16; ++t)
            for (const auto& rg : ranges) {
                std::vector<float> base(rows, -7.f), got(rows, -7.f);
                float* a = base.data();
                float* b = got.data();
                iv::fast_down(fmt.type, w, rb, n, act + t, 1, &a, rg[0], rg[1]);
                iv::xxs_one(w, rb, n, act + t, &b, rg[0], rg[1]);
                if (std::memcmp(a, b, rows * sizeof(float))) {
                    std::fprintf(stderr, "IQ2_ONE differs from IQ2_FAST width %d t %d\n", n, t);
                    return false;
                }
            }
    }
    for (int k = 0; k < 2; ++k)
        for (int nt = 1; nt <= 16; ++nt)
            for (const auto& rg : ranges) {
                std::vector<float> got((size_t) 16 * ref_stride, -7.f);
                float* out[16];
                for (int t = 0; t < 16; ++t) out[t] = got.data() + (size_t) t * ref_stride;
                fns[k](fmt.type, w, rb, n, act, nt, out, rg[0], rg[1]);
                for (int t = 0; t < 16; ++t)
                    for (int r = 0; r < rows; ++r) {
                        const bool in = t < nt && r >= rg[0] && r < rg[1];
                        const float want = in ? ref[(size_t) t * ref_stride + r] : -7.f;
                        if (std::memcmp(&got[(size_t) t * ref_stride + r], &want, 4)) {
                            std::fprintf(stderr, "%s width %d %s nt %d rows [%d,%d) t %d r %d differs from ggml\n", fmt.name, n,
                                         names[k], nt, rg[0], rg[1], t, r);
                            return false;
                        }
                    }
            }
    // Distinct overlapping weight ranges, disjoint outputs with guard rows.
    for (int nt = 1; nt <= 16; ++nt) {
        std::vector<float> got(2 * 16 * rows, -7.f);
        float* gate[16], *up[16];
        for (int t = 0; t < 16; ++t) {
            gate[t] = got.data() + t * rows + 1;
            up[t] = gate[t] + 16 * rows;
        }
        iv::broadwell_rows(fmt.type, w, w + 2 * rb, rb, n, act, nt, gate, up, rows - 2);
        for (int t = 0; t < 16; ++t)
            for (int r = 0; r < rows; ++r)
                for (int u = 0; u < 2; ++u) {
                    const bool in = t < nt && r > 0 && r < rows - 1;
                    const float want = in ? ref[t * ref_stride + r - 1 + 2 * u] : -7.f;
                    if (std::memcmp(&got[(16 * u + t) * rows + r], &want, sizeof(float))) {
                        std::fprintf(stderr, "Broadwell %s width %d nt %d up %d t %d r %d mismatch\n",
                                     fmt.name, n, nt, u, t, r);
                        return false;
                    }
                }
    }
    // threads: the same rows split into jobs of 7 rows, 1 / 2 / 3 / 5 threads, every nt
    for (int threads : {1, 2, 3, 5}) {
        maya::ds4::Pool pool(threads - 1, {}, 200);
        for (int k = 0; k < 2; ++k)
            for (int nt = 1; nt <= 16; ++nt) {
                std::vector<float> got((size_t) 16 * ref_stride, -7.f);
                float* out[16];
                for (int t = 0; t < 16; ++t) out[t] = got.data() + (size_t) t * ref_stride;
                pool.run((rows + 6) / 7, [&](int j) { fns[k](fmt.type, w, rb, n, act, nt, out, 7 * j, std::min(rows, 7 * j + 7)); });
                for (int t = 0; t < nt; ++t)
                    for (int r = 0; r < rows; ++r)
                        if (std::memcmp(&got[(size_t) t * ref_stride + r], &ref[(size_t) t * ref_stride + r], 4)) {
                            std::fprintf(stderr, "%s width %d %s nt %d on %d threads differs from ggml\n", fmt.name, n, names[k], nt,
                                         threads);
                            return false;
                        }
            }
    }
    return true;
}

bool run(Format fmt, int n, maya::ds4::Pool* pool, const std::vector<int>& nts, const std::vector<std::string>& kernels) {
    const bool bench = pool != nullptr;
    const size_t rb = ggml_row_size(fmt.type, n), bb = ggml_type_size(fmt.type);
    const size_t stride = fmt.recode == 8 ? gg::iq_cpu_q4x_row_bytes(n)
                          : fmt.recode == 16 ? gg::iq_cpu_q4x16_row_bytes(n) : rb;
    const int rows = bench ? (n == 5120 ? 2304 : 5120) : 19;
    const int matrices = bench ? 1 + (64 << 20) / (stride * rows) : 1;
    const int total = matrices * rows;
    std::mt19937 rng(1234);
    std::vector<uint8_t> raw(rb * total), packed;
    for (auto& b : raw) b = (uint8_t) rng();
    if (!bench)   // (every field at its minimum / maximum: indices, sign fields, scales, qh)
        for (int r = 4; r < rows; r += 6) std::memset(&raw[(size_t) r * rb], r % 12 == 4 ? 0x00 : 0xff, rb);
    for (size_t i = 0; i < raw.size(); i += bb) {
        static constexpr uint16_t edge[] = {0, 0x8000, 1, 0x03ff, 0x0400, 0x7bff, 0xfbff, 0x8001, 0x3c00};
        uint16_t d = ggml_fp32_to_fp16(0.001f * (1 + rng() % 16));
        if (!bench && rng() % 3 == 0) d = edge[rng() % 9];
        std::memcpy(&raw[i], &d, 2);
    }
    if (fmt.recode) {
        packed.resize(stride * total);
        if (fmt.recode == 8) gg::iq_cpu_q4x_convert(raw.data(), rb, total, n, packed.data());
        else gg::iq_cpu_q4x16_convert(fmt.type, raw.data(), rb, total, n, packed.data());
    }
    gg::IqCpu f{};
    f.td = fmt.type;
    f.n_ff = n;
    f.d_row = stride;
    const auto down = fmt.recode == 8 ? gg::iq_cpu_q4x_down : fmt.recode == 16 ? gg::iq_cpu_q4x16_down : gg::iq_cpu_down;
    const auto* w = fmt.recode ? packed.data() : raw.data();
    const size_t ab = ggml_row_size(GGML_TYPE_Q8_K, n);
    std::vector<uint8_t> a(ab * 16);
    std::vector<float> x(n), got(16 * total, -7.f);
    const void* act[16];
    float* out[16];
    for (int t = 0; t < 16; ++t) {
        for (auto& v : x) v = (int(rng() % 2001) - 1000) * 0.001f;
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(x.data(), a.data() + t * ab, n);
        if (!bench) edge_q8(a.data() + t * ab, n, t, !fmt.recode);
        act[t] = a.data() + t * ab;
        out[t] = got.data() + t * total;
    }
    if (!bench) {
        std::vector<float> ref(got.size());
        const auto dot = ggml_get_type_traits_cpu(fmt.type)->vec_dot;
        for (int nt = 1; nt <= 16; ++nt) {
            std::fill(got.begin(), got.end(), -7.f);
            std::fill(ref.begin(), ref.end(), -7.f);
            down(f, w, act, nt, out, 3, 18);
            for (int t = 0; t < nt; ++t)
                for (int r = 3; r < 18; ++r)
                    dot(n, &ref[t * rows + r], 0, raw.data() + r * rb, 0, act[t], 0, 1);
            if (std::memcmp(got.data(), ref.data(), got.size() * sizeof(float))) {
                std::fprintf(stderr, "%s width %d nt %d differs from ggml\n", fmt.name, n, nt);
                return false;
            }
        }
        if (!fmt.recode) {
            for (int t = 0; t < 16; ++t)
                for (int r = 0; r < rows; ++r) dot(n, &ref[t * rows + r], 0, raw.data() + r * rb, 0, act[t], 0, 1);
            if (!check_kernels(fmt, n, w, rb, rows, act, ref, rows)) return false;
        }
        return true;
    }

    // the kernels: def = iq_cpu_down as the switches leave it; ggml = its vec_dot; fast / fast2 = the AVX2 kernels direct.
    // Per nt the kernels take turns (7 rounds, one timed pass each), so a slow stretch of a shared machine hits them alike
    const auto dot = ggml_get_type_traits_cpu(fmt.type)->vec_dot;
    for (int nt : nts) {
        std::vector<std::string> ks;
        for (const auto& kn : kernels)
            if (!fmt.recode || kn == "def") ks.push_back(kn);
        std::vector<std::vector<double>> ns(ks.size());
        const auto pass_of = [&](const std::string& kn) {
            return [&, kn] {
                pool->run(total / 64, [&](int j) {
                    const int r0 = 64 * j, r1 = 64 * (j + 1);
                    if (kn == "def") down(f, w, act, nt, out, r0, r1);
                    else if (kn == "fast") iv::fast_down(fmt.type, w, stride, n, act, nt, out, r0, r1);
                    else if (kn == "fast2") iv::fast_down2(fmt.type, w, stride, n, act, nt, out, r0, r1);
                    else
                        for (int r = r0; r < r1; ++r)
                            for (int t = 0; t < nt; ++t) dot(n, &out[t][r], 0, w + r * stride, 0, act[t], 0, 1);
                });
            };
        };
        for (const auto& kn : ks) {
            pass_of(kn)();   // (including the lane's one-time bit checks and choice of rows)
            const auto warm = std::chrono::steady_clock::now();
            while (std::chrono::steady_clock::now() - warm < std::chrono::milliseconds(20)) pass_of(kn)();
        }
        for (int round = 0; round < 7; ++round)
            for (size_t k = 0; k < ks.size(); ++k) {
                const auto start = std::chrono::steady_clock::now();
                pass_of(ks[k])();
                ns[k].push_back(std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count());
            }
        for (size_t k = 0; k < ks.size(); ++k) {
            std::sort(ns[k].begin(), ns[k].end());
            const double blocks = total * (n / 256), mn = ns[k][0], md = ns[k][3];
            std::printf("%-8s %-5s %dx%d threads %d nt %d ns/block min/median %.2f %.2f GB/s best/median %.2f %.2f\n",
                        fmt.name, ks[k].c_str(), rows, n, pool->size(), nt, mn / blocks, md / blocks, stride * total / mn,
                        stride * total / md);
        }
    }
    return true;
}

// A B B A per format x nt through iq_cpu_down (the live switches): A as the environment leaves them, B = FAST2 on with
// SELECT = spec (the other formats / widths the same rows as A). ns/block min of 5 passes per leg.
bool abba(Format fmt, int n, maya::ds4::Pool* pool, const std::string& spec, const std::vector<int>& nts) {
    const size_t rb = ggml_row_size(fmt.type, n), bb = ggml_type_size(fmt.type);
    const int rows = 5120, matrices = 1 + (64 << 20) / (rb * rows), total = matrices * rows;
    std::mt19937 rng(1234);
    std::vector<uint8_t> raw(rb * total);
    for (auto& b : raw) b = (uint8_t) rng();
    for (size_t i = 0; i < raw.size(); i += bb) {
        uint16_t d = ggml_fp32_to_fp16(0.001f * (1 + rng() % 16));
        std::memcpy(&raw[i], &d, 2);
    }
    gg::IqCpu f{};
    f.td = fmt.type;
    f.n_ff = n;
    f.d_row = rb;
    const size_t ab = ggml_row_size(GGML_TYPE_Q8_K, n);
    std::vector<uint8_t> a(ab * 16);
    std::vector<float> x(n), got(16 * total);
    const void* act[16];
    float* out[16];
    for (int t = 0; t < 16; ++t) {
        for (auto& v : x) v = (int(rng() % 2001) - 1000) * 0.001f;
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(x.data(), a.data() + t * ab, n);
        act[t] = a.data() + t * ab;
        out[t] = got.data() + t * total;
    }
    std::vector<int> cells = nts;
    cells.insert(cells.begin(), nts[0]);   // (the first cell is a dry run: the lane's one-time checks, a cold pool)
    for (size_t ci = 0; ci < cells.size(); ++ci) {
        const int nt = cells[ci];
        double best[2] = {1e30, 1e30};
        for (int leg : {0, 1, 1, 0}) {
            if (leg == 1) {
                gg::iq_cpu_iq2_fast2_live(1);
                gg::iq_cpu_iq2_select_live(spec.c_str());
            } else {
                gg::iq_cpu_iq2_fast2_live(-1);
                gg::iq_cpu_iq2_select_live(nullptr);
            }
            auto pass = [&] {
                pool->run(total / 64, [&](int j) { gg::iq_cpu_down(f, raw.data(), act, nt, out, 64 * j, 64 * (j + 1)); });
            };
            pass();
            for (int rep = 0; rep < 5; ++rep) {
                const auto start = std::chrono::steady_clock::now();
                pass();
                best[leg] = std::min(best[leg],
                                     std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count());
            }
        }
        gg::iq_cpu_iq2_fast2_live(-1);
        gg::iq_cpu_iq2_select_live(nullptr);
        if (ci == 0) continue;
        const double blocks = (double) total * (n / 256);
        std::printf("%-8s abba %dx%d threads %d nt %d default %.2f select %.2f ns/block ratio %.3f\n", fmt.name, rows, n,
                    pool->size(), nt, best[0] / blocks, best[1] / blocks, best[1] / best[0]);
    }
    return true;
}

bool parse_cases() {
    struct Case {
        const char* spec;
        bool ok;
        unsigned m[3];
    };
    const unsigned all = 0x1fffeu;
    const Case cases[] = {
        {"xxs:1-4,8;xs:2-4;s:none", true, {0x11eu, 0x1cu, 0u}},
        {"xxs:all;xs:all;s:all", true, {all, all, all}},
        {"XXS:1,2 ; Xs : 16", true, {0x6u, 0x10000u, 0u}},
        {"iq2_xxs:3;iq2_xs:5-5;iq2_s:7-9", true, {0x8u, 0x20u, 0x380u}},
        {"s:12-16;", true, {0u, 0u, 0x1f000u}},
        {"xxs:none", true, {0u, 0u, 0u}},
        {"xxs:2,2,1-3", true, {0xeu, 0u, 0u}},
        {"", false, {}},
        {"  ", false, {}},
        {";", false, {}},
        {"xxs", false, {}},
        {"xxs:", false, {}},
        {"xxs:0", false, {}},
        {"xxs:17", false, {}},
        {"xxs:4-2", false, {}},
        {"xxs:1-", false, {}},
        {"xxs:-3", false, {}},
        {"xxs:a", false, {}},
        {"xxs:1;;;xxs:2", false, {}},
        {"xxs:2|xs:3|s:4", true, {0x4u, 0x8u, 0x10u}},
        {"xxs:1;xxs:2", false, {}},
        {"q4x:1", false, {}},
        {"xxs:1,,2", false, {}},
        {"xxs:001", false, {}},
        {"xxs:1-4-6", false, {}},
        {"xxs:1 2", true, {1u << 12, 0u, 0u}},   // (blanks are dropped: "12")
    };
    for (const auto& c : cases) {
        uint32_t m[3] = {0xdeadu, 0xbeefu, 0xf00du};
        std::string err;
        const bool ok = gg::iq_cpu_iq2_select_parse(c.spec, m, &err);
        if (ok != c.ok || (ok && (m[0] != c.m[0] || m[1] != c.m[1] || m[2] != c.m[2])) ||
            (!ok && (m[0] != 0xdeadu || m[1] != 0xbeefu || m[2] != 0xf00du || err.empty()))) {
            std::fprintf(stderr, "IQ2 select spec '%s': parsed %d (want %d) %x %x %x %s\n", c.spec, ok, c.ok, m[0], m[1], m[2],
                         err.c_str());
            return false;
        }
    }
    if (gg::iq_cpu_iq2_select_live("xxs:oops") || !gg::iq_cpu_iq2_select_live("xxs:1") || !gg::iq_cpu_iq2_select_live(nullptr)) {
        std::fprintf(stderr, "IQ2 select live setter\n");
        return false;
    }
    return true;
}

// the dispatch: which kernel serves (type, nt) with the switches as set (env + live), against the rule in the header
bool dispatch_cases() {
    const bool selective = gg::iq_cpu_iq2_selective();
    const bool fast_env = gg::iq_cpu_iq2_fast_enabled(), fast2_env = gg::iq_cpu_iq2_fast2_enabled();
    // the environment's spec, if any, via the live setter's own parser (nullptr: the environment's)
    for (int live : {0, 1, -1})
        for (int live2 : {0, 1, -1}) {
            gg::iq_cpu_switches(-1, live);
            gg::iq_cpu_iq2_fast2_live(live2);
            const bool f1 = live < 0 ? fast_env : live != 0, f2 = live2 < 0 ? fast2_env : live2 != 0;
            for (int spec = 0; spec < 3; ++spec) {
                // spec 0: as the environment, 1: "xxs:1-4,8;xs:2-4;s:none", 2: "xxs:none;s:5,7,9,11,13,15" (xs left out)
                gg::iq_cpu_iq2_select_live(spec == 1 ? "xxs:1-4,8;xs:2-4;s:none" : spec == 2 ? "xxs:none;s:5,7,9,11,13,15" : nullptr);
                for (int type : {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ1_S}) {
                    const int k = type == GGML_TYPE_IQ2_XXS ? 0 : type == GGML_TYPE_IQ2_XS ? 1 : type == GGML_TYPE_IQ2_S ? 2 : -1;
                    for (int nt = 0; nt <= 17; ++nt) {
                        unsigned want_mask = 0x1fffeu;   // (no spec: SELECTIVE's table, else every width)
                        if (spec == 1) want_mask = k == 0 ? 0x11eu : k == 1 ? 0x1cu : 0u;
                        else if (spec == 2) want_mask = k == 2 ? 0xaaa0u : 0u;
                        else if (std::getenv("MAYA_DS4_IQ2_SELECT") || std::getenv("DS4_IQ2_SELECT")) continue;   // (the CI's)
                        else if (selective) want_mask = k == 0 ? 0x116u : k == 1 ? 0x1cu : 0u;
                        int want = 0;
                        if (k >= 0 && nt >= 1 && nt <= 16 && (want_mask & (1u << nt))) {
                            if (f2 && gg::iq_cpu_iq2_fast2_ok(type)) want = 2;
                            else if (f1 && gg::iq_cpu_iq2_fast_ok(type)) want = 1;
                        }
                        const int got = gg::iq_cpu_iq2_down_kernel(type, nt);
                        if (got != want || gg::iq_cpu_iq2_fast_use(type, nt) != (want != 0)) {
                            std::fprintf(stderr,
                                         "IQ2 dispatch mismatch: type=%d nt=%d fast=%d fast2=%d spec=%d: kernel %d want %d\n",
                                         type, nt, live, live2, spec, got, want);
                            return false;
                        }
                    }
                }
            }
        }
    gg::iq_cpu_switches(-1, -1);
    gg::iq_cpu_iq2_fast2_live(-1);
    gg::iq_cpu_iq2_select_live(nullptr);
    return true;
}
}  // namespace

int main(int argc, char** argv) {
    int threads = 0, width = 0;
    std::vector<std::string> kernels = {"def", "ggml", "fast", "fast2"},
                             fmts = {"iq2_xxs", "iq2_xs", "iq2_s", "q4x", "q4x16", "q4x16_s"};
    std::vector<int> nts;
    std::string abba_spec;
    const auto split = [](const std::string& s) {
        std::vector<std::string> v;
        for (size_t p = 0; p <= s.size();) {
            size_t c = s.find(',', p);
            if (c == std::string::npos) c = s.size();
            v.push_back(s.substr(p, c - p));
            p = c + 1;
        }
        return v;
    };
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const bool more = i + 1 < argc;
        if (a == "--bench") bench = true;
        else if (a == "--threads" && more) threads = std::atoi(argv[++i]);
        else if (a == "--kernels" && more) kernels = split(argv[++i]);
        else if (a == "--formats" && more) fmts = split(argv[++i]);
        else if (a == "--width" && more) width = std::atoi(argv[++i]);
        else if (a == "--abba" && more) abba_spec = argv[++i];
        else if (a == "--nt" && more) {
            int lo = 0, hi = 0;
            if (std::sscanf(argv[++i], "%d-%d", &lo, &hi) == 1) hi = lo;
            if (lo < 1 || hi > 16 || hi < lo) return 2;
            for (int nt = lo; nt <= hi; ++nt) nts.push_back(nt);
        } else return 2;
    }
    if (bench != (threads > 0)) return 2;
    if (nts.empty()) for (int nt = 1; nt <= 16; ++nt) nts.push_back(nt);
    ggml_cpu_init();
    if (!ggml_cpu_has_avx2() || !ggml_cpu_has_fma() || !ggml_cpu_has_f16c()) return 77;
    if (!threads) {
        if (!parse_cases()) return 1;
        const bool selective = gg::iq_cpu_iq2_selective();
        const bool enabled = gg::iq_cpu_iq2_fast_enabled();
        // One bit per token count. Also exercise live off/on and restoring the environment.
        for (int live : {0, 1, -1}) {
            gg::iq_cpu_switches(-1, live);
            const bool on = live < 0 ? enabled : live != 0;
            // (with a spec in the environment, or FAST2 on, IQ2_FAST's widths are dispatch_cases' to check)
            if (std::getenv("MAYA_DS4_IQ2_SELECT") || std::getenv("DS4_IQ2_SELECT") || gg::iq_cpu_iq2_fast2_enabled()) break;
            for (int type : {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ1_S}) {
                const unsigned mask = type == GGML_TYPE_IQ1_S ? 0u : !selective ? 0x1fffeu
                                    : type == GGML_TYPE_IQ2_XXS ? 0x116u : type == GGML_TYPE_IQ2_XS ? 0x1cu : 0u;
                for (int nt = 0; nt <= 17; ++nt) {
                    if (gg::iq_cpu_iq2_fast_use(type, nt) != (on && (mask & (1u << nt)))) {
                        std::fprintf(stderr, "IQ2 dispatch mismatch: type=%d nt=%d live=%d\n", type, nt, live);
                        return 1;
                    }
                }
            }
        }
        gg::iq_cpu_switches(-1, -1);
        if (!dispatch_cases()) return 1;
    }
    std::vector<int> cores;
    if (threads) {
        cores = maya::kernels::cpu::physical_cores(false);
        if (threads > (int) cores.size()) return 2;
        maya::ds4::os::pin_self(cores.front());
        cores.erase(cores.begin());
    }
    maya::ds4::Pool pool(threads ? threads - 1 : 0, cores, 20000);
    const char* own = std::getenv("DS4_IQ_OWN");
    for (auto fmt : formats) {
        if (!threads && !fmt.recode && gg::iq_cpu_iq2_fast_enabled() && !gg::iq_cpu_iq2_fast_ok(fmt.type)) {
            std::fprintf(stderr, "%s failed the fast down bit check\n", fmt.name);
            return 1;
        }
        if (!threads && !fmt.recode && gg::iq_cpu_iq2_fast2_enabled() && !gg::iq_cpu_iq2_fast2_ok(fmt.type)) {
            std::fprintf(stderr, "%s failed the fast2 down bit check\n", fmt.name);
            return 1;
        }
        if (!threads && !fmt.recode && own && std::atoi(own) == 1 && !gg::iq_cpu_own_rows(fmt.type)) {
            std::fprintf(stderr, "%s failed the lane's bit check\n", fmt.name);
            return 1;
        }
        if (fmt.recode == 8 && !gg::iq_cpu_q4x_ok(fmt.type)) return 1;
        if (fmt.recode == 16 && !gg::iq_cpu_q4x16_ok(fmt.type)) return 1;
        if (threads) {
            const std::string alias = fmt.recode ? fmt.name : fmt.type == GGML_TYPE_IQ2_XXS ? "xxs" : fmt.type == GGML_TYPE_IQ2_XS ? "xs" : "s";
            if (std::find(fmts.begin(), fmts.end(), fmt.name) == fmts.end() && std::find(fmts.begin(), fmts.end(), alias) == fmts.end())
                continue;
            if (fmt.recode) {   // (the recodes: their production rows alone, nt 1-4 unless asked, as before)
                if (fmt.recode == 16 && fmt.type == GGML_TYPE_IQ2_S) continue;
                const std::vector<int> nr = nts.size() == 16 ? std::vector<int>{1, 2, 3, 4} : nts;
                for (int n : {5120, 2304})
                    if (!run(fmt, n, &pool, nr, {"def"})) return 1;
                continue;
            }
            for (int n : {width ? width : 2304})
                if (!(abba_spec.empty() ? run(fmt, n, &pool, nts, kernels) : abba(fmt, n, &pool, abba_spec, nts))) return 1;
            continue;
        }
        if (!run(fmt, 256, nullptr, nts, kernels)) return 1;
        for (int n : {768, 1792, 5120, 2304}) {
            if (fmt.recode && (n == 768 || n == 1792)) continue;
            if (!run(fmt, n, nullptr, nts, kernels)) return 1;
        }
    }
    if (!threads) std::puts("IQ2 rows: bit-exact");
    return 0;
}
