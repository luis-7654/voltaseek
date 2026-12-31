// src/kernels/cpu/iq_few.cpp - IQ1_S / IQ2_XXS / IQ2_XS / IQ2_S rows for one to eight tokens (see iq_few.hpp).
//
// The older one-token rows issue 3 of Broadwell's 4 uops a cycle with no port full: a block's ~85 loads fill the load
// buffer (72), or its table assembly the vector registers (RESOURCE_STALLS / RESOURCE_STALLS2 on an E5-2680 v4).  So:
//  - a row's prologue first, in vectors: the grid indices as byte offsets, the sign bytes, the scales, the blocks'
//    F16 scales (F16C, four at once) times the activation's, IQ1_S's delta sums (hadd, four blocks at once);
//  - the indices then loaded two at a time where they are 16 bits;
//  - a chunk's four table entries by two movq + pinsrq pairs and an insert (five registers; broadcasts and blends: seven);
//  - one prefetch a cache line of the row after next.
// Five to eight tokens (Wave 14, TLLX_LIVE_rows_wide): the same loop.  A block's tables, signs and scales are built once a
// pass, and eight sums still leave registers for them.  Against the rows production took there, on an E5-2680 v4 beside a
// loaded lane, 5 / 6 / 7 / 8 tokens, gate and up: IQ2_XXS -19 / -20 / -37 / -32 %, IQ2_XS -21 / -28 / -36 / -33 %, IQ2_S
// -15 / -14 / -32 / -29 %; whole lane calls of six tokens an expert -12 to -14 % (IQ1_S halves, as before, among them).
// Timings, alone on a core and beside another thread, and why the lane leaves IQ1_S out: docs/data/2026-12-23-cpu-rows.
#include "maya/kernels/cpu/iq_few.hpp"

#if (defined(__x86_64__) || defined(_M_X64))
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#include <immintrin.h>

#if defined(__GNUC__) || defined(__clang__)
#define FEW_ATTR __attribute__((target("avx2,fma,f16c")))
#define FEW_FI inline __attribute__((always_inline, target("avx2,fma,f16c")))
#define FEW_INLINE __attribute__((always_inline, target("avx2,fma,f16c")))   // (a lambda)
#define FEW_UNROLL(n) _Pragma(FEW_STR(GCC unroll n))
#define FEW_STR(x) #x
// a token's running sum, kept a chain: GCC makes a tree of a block's additions and holds the products on the stack until
// their turn (16 registers) - 32 to 38 of its 260 to 292 instructions at three tokens.  Integers: the same bits.  E5-2680
// v4, the mean of 12 processes: IQ2_XXS at 2 / 3 tokens -5 / -3 %, IQ2_XS at 3 / 4 -3 / -5 %, IQ2_S the same speed
#define FEW_CHAIN(NT, v)                              \
    do {                                              \
        if constexpr (NT > 1) __asm__("" : "+x"(v));  \
    } while (0)
#else
#define FEW_ATTR
#define FEW_FI __forceinline
#define FEW_INLINE
#define FEW_UNROLL(n)
#define FEW_CHAIN(NT, v) ((void) 0)
#endif

namespace maya::kernels::cpu::iq_few {
namespace {

constexpr int kXs = 17, kXxs = 16, kS = 22, kIq1s = 19;   // (ggml's type numbers)
constexpr int kNb = kMaxN / QK_K, kPad = (kNb + 3) / 4 * 4;
constexpr float kDelta = 0.125f;                          // (ggml's IQ1S_DELTA)
constexpr int kPos[8] = {0, 1, 4, 5, 2, 3, 6, 7};         // chunk c's place in a block's sign words (shufps order)

struct Tabs {
    alignas(64) uint8_t ctrl[8][32];    // chunk c: its four sign bytes over its 8-value groups (XXS / XS)
    alignas(64) uint8_t ctrl_s[8][32];  // IQ2_S: sign bytes already in natural chunk order
    alignas(64) uint8_t wctl[8][32];    // word c of each lane over the lane (IQ2_XS / IQ2_S: its two scales)
    constexpr Tabs() : ctrl(), ctrl_s(), wctl() {
        for (int c = 0; c < 8; ++c)
            for (int b = 0; b < 32; ++b) {
                ctrl[c][b] = (uint8_t) (2 * kPos[c] + ((b & 15) < 8 ? 0 : 1));
                wctl[c][b] = (uint8_t) (2 * c + (b & 1));
            }
        for (int c = 0; c < 8; ++c)
            for (int b = 0; b < 32; ++b) ctrl_s[c][b] = ctrl[kPos[c]][b];
    }
};
constexpr Tabs kT{};

inline bool few_tab4() {
    static const bool on = [] {
        const char* v = std::getenv("DS4_FEW_TAB4");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}
inline bool few_tile() {
    static const bool on = [] {
        const char* v = std::getenv("DS4_FEW_TILE");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}

FEW_FI float hsum(__m256 x) {   // ggml's hsum_float_8, the same additions in the same order
    __m128 r = _mm256_extractf128_ps(x, 1);
    r = _mm_add_ps(r, _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}
inline float mul_exact(float a, float b) {   // a * b rounded on its own
    volatile float p = a * b;
    return p;
}
FEW_FI uint32_t u32(const void* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
FEW_FI long long q64(const char* p) {
    long long v;
    std::memcpy(&v, p, 8);
    return v;
}
FEW_FI __m256i four(const char* t, size_t a, size_t b, size_t c, size_t d) {   // the entries at byte offsets a .. d
    return _mm256_set_epi64x(q64(t + d), q64(t + c), q64(t + b), q64(t + a));
}
FEW_FI __m256i bq(const char* p) { return _mm256_castpd_si256(_mm256_broadcast_sd((const double*) p)); }
FEW_FI __m256i tab4(const char* t, size_t a, size_t b, size_t c, size_t d) {   // 0 Port-5 uops: broadcasts + blends
    const __m256i ab = _mm256_blend_epi32(bq(t + a), bq(t + b), 0x0C);
    const __m256i cd = _mm256_blend_epi32(bq(t + c), bq(t + d), 0xC0);
    return _mm256_blend_epi32(ab, cd, 0xF0);
}
template <bool TAB4>
FEW_FI __m256i grid4(const char* t, size_t a, size_t b, size_t c, size_t d) {
    if constexpr (TAB4) return tab4(t, a, b, c, d);
    else return four(t, a, b, c, d);
}
FEW_FI __m128 f16x4(uint64_t h) { return _mm_cvtph_ps(_mm_cvtsi64_si128((long long) h)); }
FEW_FI __m256i load(const void* p) { return _mm256_loadu_si256((const __m256i*) p); }
FEW_FI void store(void* p, __m256i v) { _mm256_storeu_si256((__m256i*) p, v); }

// ---- the IQ2s' signs: a vector of a block's 32 sign bytes -> each chunk's four by one shuffle (kT.ctrl)
struct K2 {
    __m256i pt, tsh, k0f, bitsel, k7f;
    FEW_ATTR K2() {
        pt = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0));
        tsh = _mm256_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15, 0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15);
        k0f = _mm256_set1_epi8(0x0F);
        bitsel = _mm256_set1_epi64x((long long) 0x8040201008040201ull);
        k7f = _mm256_set1_epi8(0x7F);
    }
};
FEW_FI __m256i parity(const K2& K, __m256i s) {   // 7 sign bits a byte -> the 8th by their parity
    return _mm256_or_si256(s, _mm256_shuffle_epi8(K.pt, _mm256_and_si256(_mm256_xor_si256(s, _mm256_srli_epi16(s, 4)), K.k0f)));
}
FEW_FI __m256i spread(const K2& K, __m256i s) { return _mm256_permute4x64_epi64(_mm256_shuffle_epi8(s, K.tsh), 0xD8); }

template <int TY, int NT, bool TAB4, bool PAIR>
FEW_ATTR void iq2_core(const uint8_t* w0, const uint8_t* w1, size_t rb, int nb, const block_q8_K* const* y,
                       float* const* out0, float* const* out1, int r0, int r1, Options opt) {
    if (r1 <= r0) return;
    using B = std::conditional_t<TY == kXxs, block_iq2_xxs, std::conditional_t<TY == kXs, block_iq2_xs, block_iq2_s>>;
    const K2 K;
    alignas(32) float yd[NT][kPad] = {};
    // (Wave 10B, Astra #2 #3) block_q8_K is 292 B so 44.4% of AVX2 qs loads cross a 64 B cacheline on Broadwell;
    // copy qs once per job into a 64-byte-aligned L1 buffer -> 0 cacheline splits (100% bit-exact).
    alignas(64) int8_t local[NT][kNb * 256];
    const int8_t* qs[NT];
    for (int t = 0; t < NT; ++t) qs[t] = opt.packed ? packed_qs(y[t], nb) : local[t];
    for (int t = 0; t < NT; ++t)
        for (int i = 0; i < nb; ++i) {
            yd[t][i] = y[t][i].d;
            if (!opt.packed) std::memcpy(local[t] + 256 * i, y[t][i].qs, 256);
        }
    const char* const grid = (const char*) (TY == kXxs ? iq2xxs_grid : TY == kXs ? iq2xs_grid : iq2s_grid);
    // IQ2_XXS: a dword's four 7-bit fields to its bytes, in two steps
    const __m256i f0 = _mm256_set1_epi32(0x00003FFF), f1 = _mm256_set1_epi32(0x0FFFC000);
    const __m256i f2 = _mm256_set1_epi32(0x007F007F), f3 = _mm256_set1_epi32(0x3F803F80), one32 = _mm256_set1_epi32(1);
    // IQ2_S: the indices' bits 8-9
    const __m256i qhx = _mm256_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7);
    const __m256i qhm = _mm256_set1_epi32((int) 0xC0300C03u);
    const __m256i mulk = _mm256_setr_epi16(256, 64, 16, 4, 256, 64, 16, 4, 256, 64, 16, 4, 256, 64, 16, 4);
    const __m256i m511 = _mm256_set1_epi16(511 << 3), zero = _mm256_setzero_si256();
    const __m128i x0f = _mm_set1_epi8(0x0F), x1 = _mm_set1_epi8(1);
    const auto prep_blk = [&](const B& bx, uint8_t* sg_out, uint8_t* sc_out, uint16_t* ix_out) FEW_INLINE {
        const uint8_t* const q = (const uint8_t*) bx.qs;
        if constexpr (TY == kXxs) {
            const __m256i a = load(q), b = load(q + 32);
            const __m256i s = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b), 0xDD));
            const __m256i v = _mm256_or_si256(_mm256_and_si256(s, f0), _mm256_slli_epi32(_mm256_and_si256(s, f1), 2));
            store(sg_out, spread(K, parity(K, _mm256_or_si256(_mm256_and_si256(v, f2), _mm256_slli_epi32(_mm256_and_si256(v, f3), 1)))));
            const __m256i c = _mm256_or_si256(_mm256_srli_epi32(s, 27), one32);
            store(sc_out, _mm256_permute4x64_epi64(_mm256_or_si256(c, _mm256_slli_epi32(c, 16)), 0xD8));
        } else {
            if constexpr (TY == kXs) {
                const __m256i a = load(q), b = load(q + 32);
                store(ix_out, _mm256_and_si256(_mm256_slli_epi16(a, 3), m511));
                store(ix_out + 16, _mm256_and_si256(_mm256_slli_epi16(b, 3), m511));
                store(sg_out, spread(K, parity(K, _mm256_packus_epi16(_mm256_srli_epi16(a, 9), _mm256_srli_epi16(b, 9)))));
            } else {
                const __m256i a = load(q);
                const __m256i t = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_broadcastq_epi64(_mm_loadl_epi64((const __m128i*) bx.qh)), qhx), qhm);
                const __m256i lo = _mm256_slli_epi16(_mm256_or_si256(_mm256_unpacklo_epi8(a, zero), _mm256_mullo_epi16(_mm256_unpacklo_epi8(t, zero), mulk)), 3);
                const __m256i hi = _mm256_slli_epi16(_mm256_or_si256(_mm256_unpackhi_epi8(a, zero), _mm256_mullo_epi16(_mm256_unpackhi_epi8(t, zero), mulk)), 3);
                store(ix_out, _mm256_permute2x128_si256(lo, hi, 0x20));        // chunks 0, 1, 2, 3
                store(ix_out + 16, _mm256_permute2x128_si256(lo, hi, 0x31));   // chunks 4, 5, 6, 7
                store(sg_out, spread(K, load(q + 32)));
            }
            const __m128i s8 = _mm_loadl_epi64((const __m128i*) bx.scales);
            const __m128i n = _mm_and_si128(_mm_unpacklo_epi64(s8, _mm_srli_epi16(s8, 4)), x0f);
            store(sc_out, _mm256_cvtepu8_epi16(_mm_or_si128(_mm_add_epi8(n, n), x1)));
        }
    };
    const auto dot_block = [&](const B& bx, const uint8_t* sg_p, const uint8_t* sc_p, const uint16_t* ix_p,
                               int i, __m256i* sum) FEW_INLINE {
        const __m256i sg = load(sg_p);
        [[maybe_unused]] const __m256i Z = (TY == kXxs) ? sg : load(sc_p);
        for (int t = 0; t < NT; ++t) sum[t] = _mm256_setzero_si256();
        const auto chunk = [&](int c) FEW_INLINE {
            __m256i g, cv;
            if constexpr (TY == kXxs) {
                const uint8_t* const q = (const uint8_t*) bx.qs + 8 * c;
                g = grid4<TAB4>(grid, 8 * (size_t) q[0], 8 * (size_t) q[1], 8 * (size_t) q[2], 8 * (size_t) q[3]);
                cv = _mm256_castps_si256(_mm256_broadcast_ss((const float*) (const void*) (sc_p + 4 * c)));
            } else {
                const uint16_t* const q = ix_p + 4 * c;
                const uint32_t a = u32(q), b = u32(q + 2);
                g = grid4<TAB4>(grid, (uint16_t) a, a >> 16, (uint16_t) b, b >> 16);
                cv = _mm256_shuffle_epi8(Z, _mm256_load_si256((const __m256i*) kT.wctl[c]));
            }
            const __m256i s = _mm256_shuffle_epi8(sg, _mm256_load_si256((const __m256i*) (TY == kS ? kT.ctrl_s[c] : kT.ctrl[c])));
            const __m256i neg = _mm256_add_epi8(_mm256_and_si256(s, K.bitsel), K.k7f);
            FEW_UNROLL(8)
            for (int t = 0; t < NT; ++t) {
                const __m256i p = _mm256_maddubs_epi16(g, _mm256_sign_epi8(_mm256_load_si256((const __m256i*) (qs[t] + 256 * i + 32 * c)), neg));
                sum[t] = _mm256_add_epi32(sum[t], _mm256_madd_epi16(p, cv));
                if constexpr (NT > 1 && NT <= 4) FEW_CHAIN(NT, sum[t]);
            }
        };
        if constexpr (NT <= 2) {
            FEW_UNROLL(8)
            for (int c = 0; c < 8; ++c) chunk(c);
        } else if constexpr (NT <= 4) {
            FEW_UNROLL(4)
            for (int c = 0; c < 8; ++c) chunk(c);
        } else {
            // Keep NT=5..8 inside Broadwell's 1.5K-uop DSB with zero YMM spills.
            for (int c = 0; c < 8; ++c) chunk(c);
        }
    };

    const bool use_tile = (NT >= 5) && nb >= 8 && few_tile();
    for (int pass = 0; pass < (PAIR ? 2 : 1); ++pass) {
        const uint8_t* const w = pass == 0 ? w0 : w1;
        float* const* const out = pass == 0 ? out0 : out1;
        if (use_tile) {
            constexpr int kTileR = 16;
            alignas(32) uint8_t signs[4][32], scales[4][32];
            alignas(32) uint16_t ix[TY == kXxs ? 1 : 4][32];
            alignas(32) float d[NT][4];
            alignas(32) float acc_t[kTileR][NT][8];
            for (int rb0 = r0; rb0 < r1; rb0 += kTileR) {
                const int nr = r1 - rb0 < kTileR ? r1 - rb0 : kTileR;
                std::memset(acc_t, 0, (size_t) nr * NT * 8 * sizeof(float));
                for (int i0 = 0; i0 < nb; i0 += 4) {
                    const int ne = nb - i0 < 4 ? nb - i0 : 4;
                    for (int rr = 0; rr < nr; ++rr) {
                        const B* const x = (const B*) (w + (size_t) (rb0 + rr) * rb) + i0;
                        if (rr + 2 < nr) {
                            const char* const pf = (const char*) (w + (size_t) (rb0 + rr + 2) * rb) + (size_t) i0 * sizeof(B);
                            const size_t bytes = (size_t) ne * sizeof(B);
                            for (size_t j = 0; j < bytes; j += 64) _mm_prefetch(pf + j, _MM_HINT_T0);
                        }
                        uint64_t h = 0;
                        for (int k = 0; k < ne; ++k) {
                            prep_blk(x[k], signs[k], scales[k], ix[TY == kXxs ? 0 : k]);
                            h |= (uint64_t) x[k].d << (16 * k);
                        }
                        const __m128 dx = f16x4(h);
                        for (int t = 0; t < NT; ++t) _mm_store_ps(d[t], _mm_mul_ps(dx, _mm_load_ps(yd[t] + i0)));
                        std::atomic_signal_fence(std::memory_order_seq_cst);
                        for (int k = 0; k < ne; ++k) {
                            __m256i sum[NT];
                            dot_block(x[k], signs[k], scales[k], ix[TY == kXxs ? 0 : k], i0 + k, sum);
                            for (int t = 0; t < NT; ++t) {
                                const __m256 a = _mm256_fmadd_ps(_mm256_broadcast_ss(d[t] + k), _mm256_cvtepi32_ps(sum[t]),
                                                                 _mm256_load_ps(acc_t[rr][t]));
                                _mm256_store_ps(acc_t[rr][t], a);
                            }
                        }
                    }
                }
                for (int rr = 0; rr < nr; ++rr)
                    for (int t = 0; t < NT; ++t) out[t][rb0 + rr - r0] = 0.125f * hsum(_mm256_load_ps(acc_t[rr][t]));
            }
            continue;
        }
        alignas(32) uint8_t signs[kNb][32], scales[kNb][32];
        alignas(32) uint16_t ix[TY == kXxs ? 1 : kNb][32];
        alignas(32) float d[NT][kPad];
        for (int r = r0; r < r1; ++r) {
            const B* const x = (const B*) (w + (size_t) r * rb);
            for (int i4 = 0; i4 < nb; i4 += 4) {
                uint64_t h = 0;
                const int ne = nb - i4 < 4 ? nb - i4 : 4;
                for (int k = 0; k < ne; ++k) {
                    const int i = i4 + k;
                    prep_blk(x[i], signs[i], scales[i], ix[TY == kXxs ? 0 : i]);
                    h |= (uint64_t) x[i].d << (16 * k);
                }
                const __m128 dx = f16x4(h);
                for (int t = 0; t < NT; ++t) _mm_store_ps(d[t] + i4, _mm_mul_ps(dx, _mm_load_ps(yd[t] + i4)));
            }
            std::atomic_signal_fence(std::memory_order_seq_cst);   // (the prologue's stores stay before the dots' loads)
            alignas(32) float acc_m[NT][8];
            __m256 acc[NT <= 4 ? NT : 1];
            if constexpr (NT <= 4) {
                for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
            } else {
                std::memset(acc_m, 0, sizeof acc_m);
            }
            const char* next = (const char*) x + (r + 2 < r1 ? 2 * rb : 0);
            if (opt.lines && r + 2 < r1) {
                // A 66-byte block almost always shares its last line with the next block.
                const size_t bytes = nb * sizeof(B);
                _mm_prefetch(next, _MM_HINT_T0);
                for (size_t j = 64 - ((uintptr_t) next & 63); j < bytes; j += 64)
                    _mm_prefetch(next + j, _MM_HINT_T0);
            }
            for (int i = 0; i < nb; ++i, next += sizeof(B)) {
                if (!opt.lines) {
                    _mm_prefetch(next, _MM_HINT_T0);
                    if constexpr (sizeof(B) > 64) _mm_prefetch(next + sizeof(B) - 1, _MM_HINT_T0);
                }
                __m256i sum[NT];
                dot_block(x[i], signs[i], scales[i], ix[TY == kXxs ? 0 : i], i, sum);
                if constexpr (NT <= 4) {
                    for (int t = 0; t < NT; ++t) acc[t] = _mm256_fmadd_ps(_mm256_broadcast_ss(d[t] + i), _mm256_cvtepi32_ps(sum[t]), acc[t]);
                } else {
                    for (int t = 0; t < NT; ++t) {
                        const __m256 a = _mm256_fmadd_ps(_mm256_broadcast_ss(d[t] + i), _mm256_cvtepi32_ps(sum[t]),
                                                         _mm256_load_ps(acc_m[t]));
                        _mm256_store_ps(acc_m[t], a);
                    }
                }
            }
            if constexpr (NT <= 4) {
                for (int t = 0; t < NT; ++t) out[t][r - r0] = 0.125f * hsum(acc[t]);
            } else {
                for (int t = 0; t < NT; ++t) out[t][r - r0] = 0.125f * hsum(_mm256_load_ps(acc_m[t]));
            }
        }
    }
}

template <int TY, int NT, bool PAIR = false>
void iq2(const uint8_t* w0, const uint8_t* w1, size_t rb, int nb, const block_q8_K* const* y,
         float* const* out0, float* const* out1, int r0, int r1, Options opt) {
    if (few_tab4()) iq2_core<TY, NT, true, PAIR>(w0, w1, rb, nb, y, out0, out1, r0, r1, opt);
    else iq2_core<TY, NT, false, PAIR>(w0, w1, rb, nb, y, out0, out1, r0, r1, opt);
}

// ---- IQ1_S (d | qs[32]: the indices' low bytes | qh[8]: a chunk's four 3-bit high parts, scale s (3 bits), delta sign)
template <int NT>
FEW_ATTR void iq1s(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0, int r1, int fma) {
    const bool fa = (fma & 1) != 0, ff = (fma & 2) != 0;
    // dword c of a vector: chunk c's qh word twice.  Its indices 0, 2 come from the even bytes of qs, 1, 3 from the odd
    const __m256i twice = _mm256_setr_epi8(0, 1, 0, 1, 2, 3, 2, 3, 4, 5, 4, 5, 6, 7, 6, 7, 8, 9, 8, 9, 10, 11, 10, 11, 12, 13, 12, 13, 14, 15, 14, 15);
    const __m256i me = _mm256_set1_epi32(2048 | 32 << 16), mo = _mm256_set1_epi32(256 | 4 << 16);   // (field k to bits 11-13)
    const __m256i lo = _mm256_set1_epi16(0x07F8), hi = _mm256_set1_epi16(0x3800);
    const __m256i k14 = _mm256_set1_epi16(14), k1 = _mm256_set1_epi16(1);
    const char* const grid = (const char*) iq1s_grid;
    alignas(32) uint32_t even[kNb][8], odd[kNb][8];
    alignas(32) uint8_t scales[kNb][32];
    alignas(32) float d[NT][kPad], yd[NT][kPad] = {}, s1[NT][kPad], ds[NT][kPad];
    alignas(64) int8_t qs[NT][kNb][256];
    for (int t = 0; t < NT; ++t)
        for (int i = 0; i < nb; ++i) {
            yd[t][i] = y[t][i].d;
            std::memcpy(qs[t][i], y[t][i].qs, 256);
        }
    for (int r = r0; r < r1; ++r) {
        const block_iq1_s* const x = (const block_iq1_s*) (w + (size_t) r * rb);
        for (int i4 = 0; i4 < nb; i4 += 4) {
            __m256i m[NT][4];
            for (int t = 0; t < NT; ++t)
                for (int k = 0; k < 4; ++k) m[t][k] = _mm256_setzero_si256();
            uint64_t h = 0;
            const auto block = [&](int i, int k) FEW_INLINE {
                const __m256i v = load(x[i].qs);
                const __m256i q = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) x[i].qh)), twice);
                store(even[i], _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi16(v, 3), lo), _mm256_and_si256(_mm256_mullo_epi16(q, me), hi)));
                store(odd[i], _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(v, 5), lo), _mm256_and_si256(_mm256_mullo_epi16(q, mo), hi)));
                const __m256i s = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q, 11), k14), k1);   // 2 s + 1
                store(scales[i], _mm256_or_si256(s, _mm256_slli_epi16(s, 8)));
                // (the delta's integer sum: each chunk's signed scale times its two bsums)
                const __m256i sl = _mm256_sign_epi16(s, _mm256_or_si256(q, k1));
                for (int t = 0; t < NT; ++t) m[t][k] = _mm256_madd_epi16(sl, load(y[t][i].bsums));
                h |= (uint64_t) x[i].d << (16 * k);
            };
            if (nb - i4 >= 4) block(i4, 0), block(i4 + 1, 1), block(i4 + 2, 2), block(i4 + 3, 3);
            else
                for (int k = 0; i4 + k < nb; ++k) block(i4 + k, k);
            const __m128 dx = f16x4(h);
            for (int t = 0; t < NT; ++t) {
                const __m256i v = _mm256_hadd_epi32(_mm256_hadd_epi32(m[t][0], m[t][1]), _mm256_hadd_epi32(m[t][2], m[t][3]));
                const __m128 sums = _mm_cvtepi32_ps(_mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)));
                const __m128 dv = _mm_mul_ps(_mm_load_ps(yd[t] + i4), dx);
                _mm_store_ps(d[t] + i4, dv);
                _mm_store_ps(s1[t] + i4, sums);
                _mm_store_ps(ds[t] + i4, _mm_mul_ps(dv, sums));
            }
        }
        std::atomic_signal_fence(std::memory_order_seq_cst);
        __m256 acc[NT];
        __m128 delta[NT];
        for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps(), delta[t] = _mm_setzero_ps();
        const char* next = (const char*) x + (r + 2 < r1 ? 2 * rb : 0);
        for (int i = 0; i < nb; ++i, next += sizeof(block_iq1_s)) {
            _mm_prefetch(next, _MM_HINT_T0);
            const __m256i sa = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i*) scales[i]));
            const __m256i sb = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i*) (scales[i] + 16)));
            // (a chunk's byte pairs are scaled in maddubs: eight chunks still fit int16, 8 * 2 * 128 * 15 = 30720)
            __m256i sum[NT];
            for (int t = 0; t < NT; ++t) sum[t] = _mm256_setzero_si256();
            FEW_UNROLL(8)
            for (int c = 0; c < 8; ++c) {
                const uint32_t e = even[i][c], o = odd[i][c];
                const __m256i g = four(grid, (uint16_t) e, (uint16_t) o, e >> 16, o >> 16);
                const __m256i sv = c < 4 ? sa : sb;
                const __m256i sc = (c & 3) == 0 ? _mm256_shuffle_epi32(sv, 0x00) : (c & 3) == 1 ? _mm256_shuffle_epi32(sv, 0x55)
                                 : (c & 3) == 2 ? _mm256_shuffle_epi32(sv, 0xAA) : _mm256_shuffle_epi32(sv, 0xFF);
                FEW_UNROLL(8)
                for (int t = 0; t < NT; ++t) {
                    sum[t] = _mm256_add_epi16(sum[t], _mm256_maddubs_epi16(sc, _mm256_sign_epi8(_mm256_load_si256((const __m256i*) (qs[t][i] + 32 * c)), g)));
                    FEW_CHAIN(NT, sum[t]);
                }
            }
            for (int t = 0; t < NT; ++t) {
                const __m256 dv = _mm256_broadcast_ss(d[t] + i);
                acc[t] = _mm256_fmadd_ps(dv, _mm256_cvtepi32_ps(_mm256_madd_epi16(sum[t], k1)), acc[t]);
                delta[t] = fa ? _mm_fmadd_ss(_mm256_castps256_ps128(dv), _mm_load_ss(s1[t] + i), delta[t]) : _mm_add_ss(delta[t], _mm_load_ss(ds[t] + i));
            }
        }
        for (int t = 0; t < NT; ++t) {
            const float a = _mm_cvtss_f32(delta[t]), b = hsum(acc[t]);
            out[t][r - r0] = ff ? _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(kDelta), _mm_set_ss(a), _mm_set_ss(b))) : b + mul_exact(kDelta, a);
        }
    }
}

}  // namespace

bool has(int type) { return type == kIq1s || type == kXxs || type == kXs || type == kS; }

namespace {
template <int NT>
void pick(int type, const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0, int r1, int fma, Options opt) {
    switch (type) {
        case kIq1s: return iq1s<NT>(w, rb, nb, y, out, r0, r1, fma);
        case kXxs: return iq2<kXxs, NT, false>(w, nullptr, rb, nb, y, out, nullptr, r0, r1, opt);
        case kXs: return iq2<kXs, NT, false>(w, nullptr, rb, nb, y, out, nullptr, r0, r1, opt);
        default: return iq2<kS, NT, false>(w, nullptr, rb, nb, y, out, nullptr, r0, r1, opt);
    }
}
template <int NT>
void pick_pair(int type, const uint8_t* g, const uint8_t* u, size_t rb, int nb, const block_q8_K* const* y,
               float* const* go, float* const* uo, int r0, int r1, int fma, Options opt) {
    switch (type) {
        case kIq1s:
            iq1s<NT>(g, rb, nb, y, go, r0, r1, fma);
            iq1s<NT>(u, rb, nb, y, uo, r0, r1, fma);
            return;
        case kXxs: return iq2<kXxs, NT, true>(g, u, rb, nb, y, go, uo, r0, r1, opt);
        case kXs: return iq2<kXs, NT, true>(g, u, rb, nb, y, go, uo, r0, r1, opt);
        default: return iq2<kS, NT, true>(g, u, rb, nb, y, go, uo, r0, r1, opt);
    }
}
}  // namespace

void rows(int type, const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1, int fma, Options opt) {
    const block_q8_K* y[kMaxNt];
    for (int t = 0; t < nt; ++t) y[t] = (const block_q8_K*) act[t];
    switch (nt) {
        case 1: return pick<1>(type, w, rb, n / QK_K, y, out, r0, r1, fma, opt);
        case 2: return pick<2>(type, w, rb, n / QK_K, y, out, r0, r1, fma, opt);
        case 3: return pick<3>(type, w, rb, n / QK_K, y, out, r0, r1, fma, opt);
        case 4: return pick<4>(type, w, rb, n / QK_K, y, out, r0, r1, fma, opt);
        case 5: return pick<5>(type, w, rb, n / QK_K, y, out, r0, r1, fma, opt);
        case 6: return pick<6>(type, w, rb, n / QK_K, y, out, r0, r1, fma, opt);
        case 7: return pick<7>(type, w, rb, n / QK_K, y, out, r0, r1, fma, opt);
        default: return pick<8>(type, w, rb, n / QK_K, y, out, r0, r1, fma, opt);
    }
}

void rows_pair(int type, const uint8_t* gate, const uint8_t* up, size_t rb, int n, const void* const* act, int nt,
               float* const* go, float* const* uo, int r0, int r1, int fma, Options opt) {
    const block_q8_K* y[kMaxNt];
    for (int t = 0; t < nt; ++t) y[t] = (const block_q8_K*) act[t];
    switch (nt) {
        case 1: return pick_pair<1>(type, gate, up, rb, n / QK_K, y, go, uo, r0, r1, fma, opt);
        case 2: return pick_pair<2>(type, gate, up, rb, n / QK_K, y, go, uo, r0, r1, fma, opt);
        case 3: return pick_pair<3>(type, gate, up, rb, n / QK_K, y, go, uo, r0, r1, fma, opt);
        case 4: return pick_pair<4>(type, gate, up, rb, n / QK_K, y, go, uo, r0, r1, fma, opt);
        case 5: return pick_pair<5>(type, gate, up, rb, n / QK_K, y, go, uo, r0, r1, fma, opt);
        case 6: return pick_pair<6>(type, gate, up, rb, n / QK_K, y, go, uo, r0, r1, fma, opt);
        case 7: return pick_pair<7>(type, gate, up, rb, n / QK_K, y, go, uo, r0, r1, fma, opt);
        default: return pick_pair<8>(type, gate, up, rb, n / QK_K, y, go, uo, r0, r1, fma, opt);
    }
}

}  // namespace maya::kernels::cpu::iq_few

#else
namespace maya::kernels::cpu::iq_few {
bool has(int) { return false; }
void rows(int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int, int, Options) {}
void rows_pair(int, const uint8_t*, const uint8_t*, size_t, int, const void* const*, int, float* const*, float* const*, int, int, int, Options) {}
}  // namespace maya::kernels::cpu::iq_few
#endif
