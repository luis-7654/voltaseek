// src/ds4/ds4_q8k_avx2.hpp - ggml's quantize_row_q8_K in AVX2, byte for byte.
//
// ggml-cpu has no x86 kernel for it: a float at a time finds the block's largest value, ~13 us for a DeepSeek row of
// 5120 on a 2.4 GHz Broadwell, and every CPU-lane call waits for one such row before its first gate / up band and for
// one of 2304 before its last expert's down.  Same arithmetic here: the first value of the largest magnitude (NaN never
// is), -127 / it, each product rounded as nearest_int does (its magic addition, contracted into an FMA or not as the
// ggml build at hand did: check() finds out), at most 127, the sums of 16.  A block whose magnitude is 0
// or outside [1e-30, 1e30] goes to ggml's own code.
#pragma once

#include <cstdint>
#include <cstring>

#include <immintrin.h>

namespace maya::ds4::q8k {

#if defined(__GNUC__) || defined(__clang__)
#define DS4_Q8K_AVX2 __attribute__((target("avx2,fma")))
#else
#define DS4_Q8K_AVX2
#endif

// ref(x, dst, 256): one block by ggml's from_float
using RefFn = void (*)(const float* x, void* dst, int64_t k);

// eight products rounded as nearest_int rounds them
template <bool FMA>
DS4_Q8K_AVX2 inline __m256i round8(const float* p, __m256 sc) {
    const __m256 magic = _mm256_set1_ps(12582912.f), v = _mm256_loadu_ps(p);
    const __m256 r = FMA ? _mm256_fmadd_ps(sc, v, magic) : _mm256_add_ps(_mm256_mul_ps(sc, v), magic);
    return _mm256_sub_epi32(_mm256_and_si256(_mm256_castps_si256(r), _mm256_set1_epi32(0x007fffff)), _mm256_set1_epi32(0x00400000));
}

// Block: ggml's block_q8_K { float d; int8_t qs[256]; int16_t bsums[16]; }
template <class Block, bool FMA, bool Broadwell = false>
DS4_Q8K_AVX2 inline void quantize(const float* x, Block* y, int nb, RefFn ref) {
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const __m256i one8 = _mm256_set1_epi8(1), one16 = _mm256_set1_epi16(1);
    for (int i = 0; i < nb; ++i, x += 256) {
        // Record the running maximum every 32 elements. Locate the first
        // winning group from these summaries, then re-read at most 32 floats.
        __m256 prefix[8];
        __m256 m0 = _mm256_setzero_ps(), m1 = m0, m2 = m0, m3 = m0;
        for (int j = 0; j < 256; j += 32) {   // (max_ps gives its second operand where the first is NaN)
            m0 = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(x + j), absm), m0);
            m1 = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(x + j + 8), absm), m1);
            m2 = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(x + j + 16), absm), m2);
            m3 = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(x + j + 24), absm), m3);
            if constexpr (Broadwell)
                prefix[j / 32] = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
        }
        m0 = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
        __m128 h = _mm_max_ps(_mm256_castps256_ps128(m0), _mm256_extractf128_ps(m0, 1));
        h = _mm_max_ps(h, _mm_movehl_ps(h, h));
        h = _mm_max_ss(h, _mm_movehdup_ps(h));
        const float amax = _mm_cvtss_f32(h);
        if (!(amax >= 1e-30f && amax <= 1e30f)) {
            ref(x, y + i, 256);
            continue;
        }
        const __m256 am = _mm256_set1_ps(amax);
        int at = 0;
        if constexpr (Broadwell) {
            while (at < 224 && !_mm256_movemask_ps(_mm256_cmp_ps(prefix[at / 32], am, _CMP_EQ_OQ)))
                at += 32;
        }
        for (;; at += 8) {   // (one of the 256 has it)
            int k = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_and_ps(_mm256_loadu_ps(x + at), absm), am, _CMP_EQ_OQ));
            if (k == 0) continue;
            if constexpr (Broadwell) {
#if defined(__GNUC__) || defined(__clang__)
                at += __builtin_ctz((unsigned) k);  // nonzero, tzcnt on Broadwell
#else
                unsigned long bit;
                _BitScanForward(&bit, (unsigned long) k);
                at += (int) bit;
#endif
            } else {
                for (; !(k & 1); k >>= 1) ++at;
            }
            break;
        }
        const float iscale = -127.f / x[at];
        const __m256 sc = _mm256_set1_ps(iscale);
        __m256i s[8];
        for (int j = 0; j < 8; ++j) {
            const float* p = x + 32 * j;
            const __m256i b = _mm256_permutevar8x32_epi32(
                _mm256_packs_epi16(_mm256_packs_epi32(round8<FMA>(p, sc), round8<FMA>(p + 8, sc)),
                                   _mm256_packs_epi32(round8<FMA>(p + 16, sc), round8<FMA>(p + 24, sc))), order);
            _mm256_storeu_si256((__m256i*) (y[i].qs + 32 * j), b);
            s[j] = _mm256_madd_epi16(_mm256_maddubs_epi16(one8, b), one16);
        }
        for (int j = 0; j < 2; ++j) {
            const __m256i t = _mm256_hadd_epi32(_mm256_hadd_epi32(s[4 * j], s[4 * j + 1]), _mm256_hadd_epi32(s[4 * j + 2], s[4 * j + 3]));
            const __m128i lo = _mm256_castsi256_si128(t), hi = _mm256_extracti128_si256(t, 1);
            _mm_storeu_si128((__m128i*) (y[i].bsums + 8 * j), _mm_packs_epi32(_mm_unpacklo_epi32(lo, hi), _mm_unpackhi_epi32(lo, hi)));
        }
        y[i].d = 1 / iscale;
    }
}

// Which form is ggml's here: 1 the FMA, 0 the multiply and add, -1 neither (then ggml's code stays).  `blocks` blocks of
// random and edge values, every byte compared (the sums ggml leaves alone in an all-zero block too)
template <class Block, bool Broadwell = false>
inline int check(RefFn ref, int blocks = 512) {
    static_assert(sizeof(Block) == 4 + 256 + 32, "block_q8_K");
    uint32_t seed = 0x9e3779b9u;
    const auto rnd = [&] { return seed = seed * 1664525u + 1013904223u, seed >> 8; };
    bool ok[2] = {true, true};
    alignas(32) float x[256];
    Block a, b;
    for (int n = 0; n < blocks; ++n) {
        const float scale = n % 7 == 0 ? 1e-3f : n % 7 == 1 ? 50.f : 1.f;
        for (int j = 0; j < 256; ++j) {
            const float u = ((float) rnd() / 8388608.f - 1.f) * scale;
            x[j] = n % 5 == 0 ? u * u * u : u;
        }
        if (n % 4 == 1) {   // (halves: products that end on a tie, where one and two roundings part)
            const float top = 127.f * (float) (1 + rnd() % 3) / 256.f;
            for (int j = 0; j < 256; ++j) x[j] = top * ((float) (rnd() % 509) - 254.f) / 254.f;
            x[rnd() % 256] = rnd() & 1 ? top : -top;
        }
        if (n % 11 == 3) x[rnd() % 256] = x[0] = -x[17];   // (equal magnitudes: the first one's sign counts)
        if (n % 13 == 5) for (float& v : x) v = 0.f;
        if (n % 17 == 6) for (float& v : x) v *= 1e-35f;
        if (n % 19 == 7) x[rnd() % 256] = -0.f;
        std::memset(&a, 0x5a, sizeof a);
        ref(x, &a, 256);
        for (int f = 0; f < 2; ++f) {
            if (!ok[f]) continue;
            std::memset(&b, 0x5a, sizeof b);
            if (f) quantize<Block, true, Broadwell>(x, &b, 1, ref);
            else quantize<Block, false, Broadwell>(x, &b, 1, ref);
            ok[f] = std::memcmp(&a, &b, sizeof a) == 0;
        }
    }
    return ok[1] ? 1 : ok[0] ? 0 : -1;
}

}   // namespace maya::ds4::q8k
