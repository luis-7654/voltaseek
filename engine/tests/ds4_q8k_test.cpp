// tests/ds4_q8k_test.cpp - the CPU lane's Q8_K activations in AVX2 (TLLX_LIVE_q8k_fast, src/ds4/ds4_q8k_avx2.hpp)
// against ggml-cpu's from_float, every byte: rows of 2304 and 5120 values of every scale, ties, equal magnitudes, zero
// blocks, subnormals, infinities, NaNs.  --bench: ns a row of each.
#include "../src/ds4/ds4_gguf_cpu.hpp"

#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace gg = maya::ds4::gguf;

int main(int argc, char** argv) {
    ggml_cpu_init();
    const ggml_type_traits_cpu* t = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
    std::mt19937 rng(20261223);
    std::normal_distribution<float> nd;
    long long blocks = 0;
    if (!gg::iq_cpu_live_set("q8k_fast", 1)) return std::fprintf(stderr, "no q8k_fast switch\n"), 1;
    for (int it = 0; it < 6000; ++it) {
        const int k = it % 3 == 0 ? 256 * (1 + (int) (rng() % 4)) : it % 3 == 1 ? 2304 : 5120;
        const size_t bytes = ggml_row_size(GGML_TYPE_Q8_K, k);
        std::vector<float> x((size_t) k);
        std::vector<uint8_t> a(bytes, 0x5a), b(bytes, 0x5a);
        const float scale = std::pow(10.f, (float) (int) (rng() % 9) - 5.f);
        for (float& v : x) v = nd(rng) * scale;
        const auto any = [&]() -> float& { return x[rng() % x.size()]; };
        switch (it % 12) {
            case 1: for (float& v : x) v = v > 0 ? scale : -scale; break;                       // one magnitude
            case 2: for (float& v : x) v = (float) ((int) (rng() % 509) - 254) * .5f * scale; break;   // ties
            case 3: std::fill(x.begin(), x.begin() + 256, 0.f); break;
            case 4: std::fill(x.begin(), x.begin() + 256, -0.f); any() = 0.f; break;
            case 5: for (int i = 0; i < 256; ++i) x[(size_t) i] = nd(rng) * 1e-39f; break;      // subnormal
            case 6: for (int i = 0; i < 256; ++i) x[(size_t) i] = nd(rng) * 3e37f; break;
            case 7: any() = std::numeric_limits<float>::infinity(); break;
            case 8: any() = std::numeric_limits<float>::quiet_NaN(); any() = -std::numeric_limits<float>::quiet_NaN(); break;
            case 9: for (float& v : x) v = v * v * v; break;                                    // a heavy tail
            case 10: x[0] = 40.f * scale; x[255] = -40.f * scale; break;
            case 11: {  // first maximum at every 32-value group boundary, opposing sign in the next group
                const int at = (it / 12) % 8 * 32 + 31;
                x[at] = -40.f * scale;
                if (at < 255) x[at + 1] = -x[at];
                break;
            }
            default: break;
        }
        t->from_float(x.data(), a.data(), k);
        gg::iq_cpu_quant(GGML_TYPE_Q8_K, x.data(), k, b.data());
        if (std::memcmp(a.data(), b.data(), bytes) != 0) {
            size_t at = 0;
            while (a[at] == b[at]) ++at;
            std::fprintf(stderr, "FAIL: case %d (k %d, scale %g): byte %zu of block %zu: ggml %d, ours %d\n", it % 12, k, scale,
                         at % (bytes / (size_t) (k / 256)), at / (bytes / (size_t) (k / 256)), a[at], b[at]);
            return 1;
        }
        blocks += k / 256;
    }
    std::printf("q8k: %lld blocks, ggml's bytes\n", blocks);
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0)
        for (int k : {2304, 5120}) {
            std::vector<float> x((size_t) k * 64);
            for (float& v : x) v = nd(rng);
            std::vector<uint8_t> d(ggml_row_size(GGML_TYPE_Q8_K, k));
            double best[2] = {1e30, 1e30};
            for (int rep = 0; rep < 200; ++rep)
                for (int f = 0; f < 2; ++f) {
                    gg::iq_cpu_live_set("q8k_fast", f);
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int r = 0; r < 64; ++r) gg::iq_cpu_quant(GGML_TYPE_Q8_K, x.data() + (size_t) r * k, k, d.data());
                    best[f] = std::min(best[f], std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / 64);
                }
            std::printf("  %d values: ggml %.0f ns, AVX2 %.0f ns (%.1fx)\n", k, best[0], best[1], best[0] / best[1]);
        }
    return 0;
}
