// src/kernels/cpu/iq_few.cpp - Broadwell-optimized IQ1_S / IQ2_XXS / IQ2_XS / IQ2_S rows (1..8 tokens).
#include "maya/kernels/cpu/iq_few.hpp"

#if (defined(__x86_64__) || defined(_M_X64))
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <atomic>
#include <cmath>
#include <cstring>
#include <type_traits>

#include <immintrin.h>

#if defined(__GNUC__) || defined(__clang__)
#define FEW_ATTR __attribute__((target("avx2,fma,f16c")))
#define FEW_NOINLINE __attribute__((noinline, target("avx2,fma,f16c")))
#define FEW_FI inline __attribute__((always_inline, target("avx2,fma,f16c")))
#define FEW_INLINE __attribute__((always_inline, target("avx2,fma,f16c")))
#define FEW_UNROLL(n) _Pragma(FEW_STR(GCC unroll n))
#define FEW_STR(x) #x
#define FEW_CHAIN(NT, v)                              \
    do {                                              \
        if constexpr (NT > 1) __asm__("" : "+x"(v));  \
    } while (0)
#else
#define FEW_ATTR
#define FEW_NOINLINE
#define FEW_FI __forceinline
#define FEW_INLINE
#define FEW_UNROLL(n)
#define FEW_CHAIN(NT, v) ((void) 0)
#endif

namespace maya::kernels::cpu::iq_few {
namespace {

constexpr int kXs = 17, kXxs = 16, kS = 22, kIq1s = 19;
constexpr int kNb = kMaxN / QK_K, kPad = (kNb + 3) / 4 * 4;
constexpr float kDelta = 0.125f;
constexpr int kPos[8] = {0, 1, 4, 5, 2, 3, 6, 7};

constexpr int kTab4Max = 0;
constexpr bool kPipe = false;

struct Tabs {
    alignas(64) uint8_t ctrl[8][32];
    constexpr Tabs() : ctrl() {
        for (int c = 0; c < 8; ++c)
            for (int b = 0; b < 32; ++b)
                ctrl[c][b] = (uint8_t) (2 * kPos[c] + ((b & 15) < 8 ? 0 : 1));
    }
};
constexpr Tabs kT{};

struct ScaleLut {
    alignas(64) int16_t v[256][16];
    constexpr ScaleLut() : v{} {
        for (int s = 0; s < 256; ++s) {
            const int16_t lo = (int16_t) (2 * (s & 15) + 1);
            const int16_t hi = (int16_t) (2 * (s >> 4) + 1);
            for (int k = 0; k < 8; ++k) v[s][k] = lo;
            for (int k = 8; k < 16; ++k) v[s][k] = hi;
        }
    }
};
constexpr ScaleLut kScaleLut{};

struct ScaleXxsLut {
    alignas(64) int16_t v[16][16];
    constexpr ScaleXxsLut() : v{} {
        for (int s = 0; s < 16; ++s) {
            const int16_t val = (int16_t) (2 * s + 1);
            for (int k = 0; k < 16; ++k) v[s][k] = val;
        }
    }
};
constexpr ScaleXxsLut kScaleXxs{};

FEW_FI float hsum(__m256 x) {
    __m128 r = _mm256_extractf128_ps(x, 1);
    r = _mm_add_ps(r, _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}
inline float mul_exact(float a, float b) {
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
FEW_FI __m256i four(const char* t, size_t a, size_t b, size_t c, size_t d) {
    return _mm256_set_epi64x(q64(t + d), q64(t + c), q64(t + b), q64(t + a));
}
FEW_FI __m256i bq_off(const char* t, size_t off) {
    return _mm256_castpd_si256(_mm256_broadcast_sd((const double*) (t + off)));
}
FEW_FI __m256i tab4_off(const char* t, size_t a, size_t b, size_t c, size_t d) {
    return _mm256_blend_epi32(_mm256_blend_epi32(bq_off(t, a), bq_off(t, b), 0x0C),
                              _mm256_blend_epi32(bq_off(t, c), bq_off(t, d), 0xC0), 0xF0);
}
FEW_FI __m256i blendpd4_off(const char* t, size_t a, size_t b, size_t c, size_t d) {
    const __m256d va = _mm256_broadcast_sd((const double*) (t + a));
    const __m256d vb = _mm256_broadcast_sd((const double*) (t + b));
    const __m256d vc = _mm256_broadcast_sd((const double*) (t + c));
    const __m256d vd = _mm256_broadcast_sd((const double*) (t + d));
    const __m256d ab = _mm256_blend_pd(va, vb, 0x2);
    const __m256d cd = _mm256_blend_pd(vc, vd, 0x8);
    return _mm256_castpd_si256(_mm256_blend_pd(ab, cd, 0xC));
}
template <int NT>
FEW_FI __m256i gather4(const char* t, size_t a, size_t b, size_t c, size_t d) {
    if constexpr (NT <= 2) return blendpd4_off(t, a, b, c, d);
    else return four(t, a, b, c, d);
}
FEW_FI __m128 f16x4(uint64_t h) { return _mm_cvtph_ps(_mm_cvtsi64_si128((long long) h)); }
FEW_FI float f16x1(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }
FEW_FI __m256i load(const void* p) { return _mm256_loadu_si256((const __m256i*) p); }
FEW_FI void store(void* p, __m256i v) { _mm256_storeu_si256((__m256i*) p, v); }

struct K2 {
    __m256i pt, tsh, k0f, bitsel, k7f, smask;
    FEW_ATTR K2() {
        pt = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0));
        tsh = _mm256_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15, 0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15);
        k0f = _mm256_set1_epi8(0x0F);
        bitsel = _mm256_set1_epi64x((long long) 0x8040201008040201ull);
        k7f = _mm256_set1_epi8(0x7F);
        smask = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    }
};
FEW_FI __m256i parity(const K2& K, __m256i s) {
    return _mm256_or_si256(s, _mm256_shuffle_epi8(K.pt, _mm256_and_si256(_mm256_xor_si256(s, _mm256_srli_epi16(s, 4)), K.k0f)));
}
FEW_FI __m256i spread(const K2& K, __m256i s) { return _mm256_permute4x64_epi64(_mm256_shuffle_epi8(s, K.tsh), 0xD8); }

template <int NT>
struct alignas(32) FewChunk {
    __m256i q[NT];
};

template <int TY>
FEW_FI __m256i decode_blk_reg(const K2& K, const void* xb, uint8_t* sc_out, uint16_t* ix_out,
                              __m256i f0, __m256i f1, __m256i f2, __m256i f3, __m256i one32,
                              __m256i qhx, __m256i qhm, __m256i mulk, __m256i m511, __m256i zero) {
    using B = std::conditional_t<TY == kXxs, block_iq2_xxs, std::conditional_t<TY == kXs, block_iq2_xs, block_iq2_s>>;
    const B& b = *(const B*) xb;
    const uint8_t* const q = (const uint8_t*) b.qs;
    if constexpr (TY == kXxs) {
        const __m256i a = load(q), bv = load(q + 32);
        const __m256i s = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(bv), 0xDD));
        const __m256i v = _mm256_or_si256(_mm256_and_si256(s, f0), _mm256_slli_epi32(_mm256_and_si256(s, f1), 2));
        const __m256i sg = parity(K, _mm256_or_si256(_mm256_and_si256(v, f2), _mm256_slli_epi32(_mm256_and_si256(v, f3), 1)));
        const __m256i c = _mm256_or_si256(_mm256_srli_epi32(s, 27), one32);
        store(sc_out, _mm256_or_si256(c, _mm256_slli_epi32(c, 16)));
        return sg;
    } else if constexpr (TY == kXs) {
        const __m256i a = load(q), bv = load(q + 32);
        store(ix_out, _mm256_and_si256(_mm256_slli_epi16(a, 3), m511));
        store(ix_out + 16, _mm256_and_si256(_mm256_slli_epi16(bv, 3), m511));
        return parity(K, _mm256_packus_epi16(_mm256_srli_epi16(a, 9), _mm256_srli_epi16(bv, 9)));
    } else {
        const __m256i a = load(q);
        const __m256i qh = _mm256_shuffle_epi8(_mm256_broadcastq_epi64(_mm_loadl_epi64((const __m128i*) b.qh)), qhx);
        const __m256i ev = _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi16(a, 3), f0),
                                           _mm256_and_si256(_mm256_mullo_epi16(qh, qhm), f1));
        const __m256i od = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a, 5), f0),
                                           _mm256_and_si256(_mm256_mullo_epi16(qh, mulk), f1));
        store(ix_out, ev);
        store(ix_out + 16, od);
        return zero;
    }
}

template <int TY, int NT>
FEW_FI void prologue_row(const K2& K, const uint8_t* row, int nb, const float (&yd)[NT][kPad],
                         uint8_t signs[TY == kS ? 1 : kNb][32], uint8_t scales[TY == kXxs ? kNb : 1][32],
                         uint16_t ix[TY == kXxs ? 1 : kNb][32], float d[NT][kPad]) {
    using B = std::conditional_t<TY == kXxs, block_iq2_xxs, std::conditional_t<TY == kXs, block_iq2_xs, block_iq2_s>>;
    const B* const x = (const B*) row;
    const __m256i f0 = (TY == kS) ? _mm256_set1_epi16(0x07F8) : _mm256_set1_epi32(0x00003FFF);
    const __m256i f1 = (TY == kS) ? _mm256_set1_epi16(0x1800) : _mm256_set1_epi32(0x0FFFC000);
    const __m256i f2 = _mm256_set1_epi32(0x007F007F), f3 = _mm256_set1_epi32(0x3F803F80), one32 = _mm256_set1_epi32(1);
    const __m256i qhx = _mm256_setr_epi8(0,-128,0,-128, 1,-128,1,-128, 2,-128,2,-128, 3,-128,3,-128,
                                         4,-128,4,-128, 5,-128,5,-128, 6,-128,6,-128, 7,-128,7,-128);
    const __m256i qhm = _mm256_set1_epi32(2048 | (128 << 16));
    const __m256i mulk = _mm256_set1_epi32(512 | (32 << 16));
    const __m256i m511 = _mm256_set1_epi16(511 << 3), zero = _mm256_setzero_si256();
    int i4 = 0;
    for (; i4 + 4 <= nb; i4 += 4) {
        uint64_t h = 0;
        FEW_UNROLL(4)
        for (int k = 0; k < 4; ++k) {
            const int i = i4 + k;
            const __m256i sg = decode_blk_reg<TY>(K, x + i, TY == kXxs ? scales[i] : scales[0],
                                                  TY == kXxs ? ix[0] : ix[i],
                                                  f0, f1, f2, f3, one32, qhx, qhm, mulk, m511, zero);
            if constexpr (TY != kS) store(signs[i], sg);
            h |= (uint64_t) x[i].d << (16 * k);
        }
        const __m128 dx = f16x4(h);
        for (int t = 0; t < NT; ++t) _mm_store_ps(d[t] + i4, _mm_mul_ps(dx, _mm_load_ps(yd[t] + i4)));
    }
    if (i4 < nb) {
        uint64_t h = 0;
        for (int k = 0; i4 + k < nb; ++k) {
            const int i = i4 + k;
            const __m256i sg = decode_blk_reg<TY>(K, x + i, TY == kXxs ? scales[i] : scales[0],
                                                  TY == kXxs ? ix[0] : ix[i],
                                                  f0, f1, f2, f3, one32, qhx, qhm, mulk, m511, zero);
            if constexpr (TY != kS) store(signs[i], sg);
            h |= (uint64_t) x[i].d << (16 * k);
        }
        const __m128 dx = f16x4(h);
        for (int t = 0; t < NT; ++t) _mm_store_ps(d[t] + i4, _mm_mul_ps(dx, _mm_load_ps(yd[t] + i4)));
    }
}

template <int TY, int NT, bool LINES, bool CHUNK>
FEW_NOINLINE void iq2_pass_1row(const uint8_t* w, size_t rb, int nb, const float (&yd)[NT][kPad],
                                const int8_t* const* qs, const FewChunk<NT>* cbuf, float* const* out, int r0, int r1) {
    using B = std::conditional_t<TY == kXxs, block_iq2_xxs, std::conditional_t<TY == kXs, block_iq2_xs, block_iq2_s>>;
    const K2 K;
    const char* const grid = (const char*) (TY == kXxs ? iq2xxs_grid : TY == kXs ? iq2xs_grid : iq2s_grid);
    alignas(32) uint8_t signs[TY == kS ? 1 : kNb][32];
    alignas(32) uint8_t scales[TY == kXxs ? kNb : 1][32];
    alignas(32) uint16_t ix[TY == kXxs ? 1 : kNb][32];
    alignas(32) float d[NT][kPad];
    for (int r = r0; r < r1; ++r) {
        const B* const x = (const B*) (w + (size_t) r * rb);
        prologue_row<TY, NT>(K, (const uint8_t*) x, nb, yd, signs, scales, ix, d);
        std::atomic_signal_fence(std::memory_order_seq_cst);
        alignas(32) float acc_m[NT][8];
        __m256 acc[NT <= 4 ? NT : 1];
        if constexpr (NT <= 4) {
            for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
        } else {
            for (int t = 0; t < NT; ++t) _mm256_store_ps(acc_m[t], _mm256_setzero_ps());
        }
        const char* next = (const char*) x + (r + 2 < r1 ? 2 * rb : 0);
        if constexpr (LINES) {
            if (r + 2 < r1) {
                const size_t bytes = nb * sizeof(B);
                _mm_prefetch(next, _MM_HINT_T0);
                for (size_t j = 64 - ((uintptr_t) next & 63); j < bytes; j += 64) _mm_prefetch(next + j, _MM_HINT_T0);
            }
        }
        for (int ib = 0; ib < nb; ++ib, next += sizeof(B)) {
            const int i = ib;
            if constexpr (!LINES) {
                _mm_prefetch(next, _MM_HINT_T0);
                if constexpr (sizeof(B) > 64) _mm_prefetch(next + sizeof(B) - 1, _MM_HINT_T0);
            }
            
            __m256i sum[NT];
            for (int t = 0; t < NT; ++t) sum[t] = _mm256_setzero_si256();
            FEW_UNROLL(8)
            for (int c = 0; c < 8; ++c) {
                __m256i g, cv, s;
                if constexpr (TY == kXxs) {
                    const uint8_t* const q = (const uint8_t*) x[i].qs + 8 * c;
                    g = gather4<NT>(grid, 8 * (size_t) q[0], 8 * (size_t) q[1], 8 * (size_t) q[2], 8 * (size_t) q[3]);
                    cv = _mm256_castps_si256(_mm256_broadcast_ss((const float*) (const void*) (scales[ib] + 4 * kPos[c])));
                    s = _mm256_shuffle_epi8(_mm256_castps_si256(_mm256_broadcast_ss((const float*) (const void*) (signs[ib] + 4 * kPos[c]))), K.smask);
                } else if constexpr (TY == kXs) {
                    const uint16_t* const q = ix[ib] + 4 * c;
                    const uint32_t a = u32(q), b = u32(q + 2);
                    g = gather4<NT>(grid, (uint16_t) a, a >> 16, (uint16_t) b, b >> 16);
                    cv = _mm256_load_si256((const __m256i*) kScaleLut.v[x[i].scales[c]]);
                    s = _mm256_shuffle_epi8(_mm256_castps_si256(_mm256_broadcast_ss((const float*) (const void*) (signs[ib] + 4 * kPos[c]))), K.smask);
                } else {
                    const uint32_t e = u32(ix[ib] + 2 * c), o = u32(ix[ib] + 16 + 2 * c);
                    g = gather4<NT>(grid, (uint16_t) e, (uint16_t) o, e >> 16, o >> 16);
                    cv = _mm256_load_si256((const __m256i*) kScaleLut.v[x[i].scales[c]]);
                    s = _mm256_shuffle_epi8(_mm256_castps_si256(_mm256_broadcast_ss((const float*) (const void*) ((const uint8_t*) x[i].qs + 32 + 4 * c))), K.smask);
                }
                const __m256i neg = _mm256_add_epi8(_mm256_and_si256(s, K.bitsel), K.k7f);
                const __m256i* const cq = CHUNK ? cbuf[i * 8 + c].q : nullptr;
                FEW_UNROLL(8)
                for (int t = 0; t < NT; ++t) {
                    const __m256i qv = CHUNK ? cq[t] : _mm256_load_si256((const __m256i*) (qs[t] + 256 * i + 32 * c));
                    const __m256i p = _mm256_maddubs_epi16(g, _mm256_sign_epi8(qv, neg));
                    sum[t] = _mm256_add_epi32(sum[t], _mm256_madd_epi16(p, cv));
                    FEW_CHAIN(NT, sum[t]);
                }
            }
            for (int t = 0; t < NT; ++t) {
                if constexpr (NT <= 4) {
                    acc[t] = _mm256_fmadd_ps(_mm256_broadcast_ss(d[t] + i), _mm256_cvtepi32_ps(sum[t]), acc[t]);
                } else {
                    _mm256_store_ps(acc_m[t], _mm256_fmadd_ps(_mm256_broadcast_ss(d[t] + i), _mm256_cvtepi32_ps(sum[t]), _mm256_load_ps(acc_m[t])));
                }
            }
        }
        for (int t = 0; t < NT; ++t) {
            if constexpr (NT <= 4) out[t][r - r0] = 0.125f * hsum(acc[t]);
            else out[t][r - r0] = 0.125f * hsum(_mm256_load_ps(acc_m[t]));
        }
    }
}

template <int TY, int NT, bool LINES, bool FUSED_PAIR>
FEW_NOINLINE void iq2_pass_2row(const uint8_t* w0, const uint8_t* w1, size_t rb, int nb, const float (&yd)[NT][kPad],
                                const int8_t* const* qs, float* const* out0, float* const* out1, int r0, int r1) {
    using B = std::conditional_t<TY == kXxs, block_iq2_xxs, std::conditional_t<TY == kXs, block_iq2_xs, block_iq2_s>>;
    const K2 K;
    alignas(32) uint8_t signs[2][TY == kS ? 1 : kNb][32];
    alignas(32) uint8_t scales[2][TY == kXxs ? kNb : 1][32];
    alignas(32) uint16_t ix[2][TY == kXxs ? 1 : kNb][32];
    alignas(32) float d[2][NT][kPad];
    const char* const grid = (const char*) (TY == kXxs ? iq2xxs_grid : TY == kXs ? iq2xs_grid : iq2s_grid);
    int r = r0;
    const int step = FUSED_PAIR ? 1 : 2;
    for (; (FUSED_PAIR ? r < r1 : r + 1 < r1); r += step) {
        const B* const xr[2] = {
            (const B*) (w0 + (size_t) r * rb),
            FUSED_PAIR ? (const B*) (w1 + (size_t) r * rb) : (const B*) (w0 + (size_t) (r + 1) * rb)
        };
        prologue_row<TY, NT>(K, (const uint8_t*) xr[0], nb, yd, signs[0], scales[0], ix[0], d[0]);
        prologue_row<TY, NT>(K, (const uint8_t*) xr[1], nb, yd, signs[1], scales[1], ix[1], d[1]);
        std::atomic_signal_fence(std::memory_order_seq_cst);
        alignas(32) float acc0_m[NT][8], acc1_m[NT][8];
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        if constexpr (NT > 1) {
            for (int t = 0; t < NT; ++t) {
                _mm256_store_ps(acc0_m[t], _mm256_setzero_ps());
                _mm256_store_ps(acc1_m[t], _mm256_setzero_ps());
            }
        }
        const char* next0 = (const char*) xr[0] + (r + 2 < r1 ? 2 * rb : 0);
        const char* next1 = FUSED_PAIR ? ((const char*) xr[1] + (r + 2 < r1 ? 2 * rb : 0))
                                       : ((const char*) xr[1] + (r + 3 < r1 ? 2 * rb : 0));
        if constexpr (LINES) {
            if (r + 2 < r1) {
                const size_t bytes = nb * sizeof(B);
                _mm_prefetch(next0, _MM_HINT_T0); _mm_prefetch(next1, _MM_HINT_T0);
                for (size_t j = 64 - ((uintptr_t) next0 & 63); j < bytes; j += 64) _mm_prefetch(next0 + j, _MM_HINT_T0);
                for (size_t j = 64 - ((uintptr_t) next1 & 63); j < bytes; j += 64) _mm_prefetch(next1 + j, _MM_HINT_T0);
            }
        }
        for (int ib = 0; ib < nb; ++ib, next0 += sizeof(B), next1 += sizeof(B)) {
            const int i = ib;
            if constexpr (!LINES) {
                _mm_prefetch(next0, _MM_HINT_T0); _mm_prefetch(next1, _MM_HINT_T0);
                if constexpr (sizeof(B) > 64) {
                    _mm_prefetch(next0 + sizeof(B) - 1, _MM_HINT_T0);
                    _mm_prefetch(next1 + sizeof(B) - 1, _MM_HINT_T0);
                }
            }
            
            __m256i sum0[NT], sum1[NT];
            for (int t = 0; t < NT; ++t) sum0[t] = sum1[t] = _mm256_setzero_si256();
            FEW_UNROLL(8)
            for (int c = 0; c < 8; ++c) {
                __m256i qv[NT];
                for (int t = 0; t < NT; ++t) qv[t] = _mm256_load_si256((const __m256i*) (qs[t] + 256 * i + 32 * c));
                {
                    __m256i g0, cv0, s0;
                    if constexpr (TY == kXxs) {
                        const uint8_t* const q = (const uint8_t*) xr[0][i].qs + 8 * c;
                        g0 = gather4<NT>(grid, 8 * (size_t) q[0], 8 * (size_t) q[1], 8 * (size_t) q[2], 8 * (size_t) q[3]);
                        cv0 = _mm256_castps_si256(_mm256_broadcast_ss((const float*) (const void*) (scales[0][ib] + 4 * kPos[c])));
                        s0 = _mm256_shuffle_epi8(_mm256_castps_si256(_mm256_broadcast_ss((const float*) (const void*) (signs[0][ib] + 4 * kPos[c]))), K.smask);
                    } else if constexpr (TY == kXs) {
                        const uint16_t* const q = ix[0][ib] + 4 * c;
                        const uint32_t a = u32(q), b = u32(q + 2);
                        g0 = gather4<NT>(grid, (uint16_t) a, a >> 16, (uint16_t) b, b >> 16);
                        cv0 = _mm256_load_si256((const __m256i*) kScaleLut.v[xr[0][i].scales[c]]);
                        s0 = _mm256_shuffle_epi8(_mm256_castps_si256(_mm256_broadcast_ss((const float*) (const void*) (signs[0][ib] + 4 * kPos[c]))), K.smask);
                    } else {
                        const uint32_t e = u32(ix[0][ib] + 2 * c), o = u32(ix[0][ib] + 16 + 2 * c);
                        g0 = gather4<NT>(grid, (uint16_t) e, (uint16_t) o, e >> 16, o >> 16);
                        cv0 = _mm256_load_si256((const __m256i*) kScaleLut.v[xr[0][i].scales[c]]);
                        s0 = _mm256_shuffle_epi8(_mm256_castps_si256(_mm256_broadcast_ss((const float*) (const void*) ((const uint8_t*) xr[0][i].qs + 32 + 4 * c))), K.smask);
                    }
                    const __m256i neg0 = _mm256_add_epi8(_mm256_and_si256(s0, K.bitsel), K.k7f);
                    for (int t = 0; t < NT; ++t) {
                        const __m256i p = _mm256_maddubs_epi16(g0, _mm256_sign_epi8(qv[t], neg0));
                        sum0[t] = _mm256_add_epi32(sum0[t], _mm256_madd_epi16(p, cv0));
                        FEW_CHAIN(2, sum0[t]);
                    }
                }
                {
                    __m256i g1, cv1, s1;
                    if constexpr (TY == kXxs) {
                        const uint8_t* const q = (const uint8_t*) xr[1][i].qs + 8 * c;
                        g1 = gather4<NT>(grid, 8 * (size_t) q[0], 8 * (size_t) q[1], 8 * (size_t) q[2], 8 * (size_t) q[3]);
                        cv1 = _mm256_castps_si256(_mm256_broadcast_ss((const float*) (const void*) (scales[1][ib] + 4 * kPos[c])));
                        s1 = _mm256_shuffle_epi8(_mm256_castps_si256(_mm256_broadcast_ss((const float*) (const void*) (signs[1][ib] + 4 * kPos[c]))), K.smask);
                    } else if constexpr (TY == kXs) {
                        const uint16_t* const q = ix[1][ib] + 4 * c;
                        const uint32_t a = u32(q), b = u32(q + 2);
                        g1 = gather4<NT>(grid, (uint16_t) a, a >> 16, (uint16_t) b, b >> 16);
                        cv1 = _mm256_load_si256((const __m256i*) kScaleLut.v[xr[1][i].scales[c]]);
                        s1 = _mm256_shuffle_epi8(_mm256_castps_si256(_mm256_broadcast_ss((const float*) (const void*) (signs[1][ib] + 4 * kPos[c]))), K.smask);
                    } else {
                        const uint32_t e = u32(ix[1][ib] + 2 * c), o = u32(ix[1][ib] + 16 + 2 * c);
                        g1 = gather4<NT>(grid, (uint16_t) e, (uint16_t) o, e >> 16, o >> 16);
                        cv1 = _mm256_load_si256((const __m256i*) kScaleLut.v[xr[1][i].scales[c]]);
                        s1 = _mm256_shuffle_epi8(_mm256_castps_si256(_mm256_broadcast_ss((const float*) (const void*) ((const uint8_t*) xr[1][i].qs + 32 + 4 * c))), K.smask);
                    }
                    const __m256i neg1 = _mm256_add_epi8(_mm256_and_si256(s1, K.bitsel), K.k7f);
                    for (int t = 0; t < NT; ++t) {
                        const __m256i p = _mm256_maddubs_epi16(g1, _mm256_sign_epi8(qv[t], neg1));
                        sum1[t] = _mm256_add_epi32(sum1[t], _mm256_madd_epi16(p, cv1));
                        FEW_CHAIN(2, sum1[t]);
                    }
                }
            }
            if constexpr (NT == 1) {
                acc0 = _mm256_fmadd_ps(_mm256_broadcast_ss(d[0][0] + i), _mm256_cvtepi32_ps(sum0[0]), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_broadcast_ss(d[1][0] + i), _mm256_cvtepi32_ps(sum1[0]), acc1);
            } else {
                for (int t = 0; t < NT; ++t) {
                    _mm256_store_ps(acc0_m[t], _mm256_fmadd_ps(_mm256_broadcast_ss(d[0][t] + i), _mm256_cvtepi32_ps(sum0[t]), _mm256_load_ps(acc0_m[t])));
                    _mm256_store_ps(acc1_m[t], _mm256_fmadd_ps(_mm256_broadcast_ss(d[1][t] + i), _mm256_cvtepi32_ps(sum1[t]), _mm256_load_ps(acc1_m[t])));
                }
            }
        }
        if constexpr (NT == 1) {
            out0[0][r - r0] = 0.125f * hsum(acc0);
            if constexpr (FUSED_PAIR) out1[0][r - r0] = 0.125f * hsum(acc1);
            else out0[0][r + 1 - r0] = 0.125f * hsum(acc1);
        } else {
            for (int t = 0; t < NT; ++t) {
                out0[t][r - r0] = 0.125f * hsum(_mm256_load_ps(acc0_m[t]));
                if constexpr (FUSED_PAIR) out1[t][r - r0] = 0.125f * hsum(_mm256_load_ps(acc1_m[t]));
                else out0[t][r + 1 - r0] = 0.125f * hsum(_mm256_load_ps(acc1_m[t]));
            }
        }
    }
    if constexpr (!FUSED_PAIR) {
        if (r < r1) {
            float* out_tail[NT];
            for (int t = 0; t < NT; ++t) out_tail[t] = out0[t] + (r - r0);
            iq2_pass_1row<TY, NT, LINES, false>(w0, rb, nb, yd, qs, nullptr, out_tail, r, r1);
        }
    }
}

template <int TY, int NT, bool PAIR = false>
FEW_ATTR void iq2(const uint8_t* w0, const uint8_t* w1, size_t rb, int nb, const block_q8_K* const* y,
                  float* const* out0, float* const* out1, int r0, int r1, Options opt) {
    if (r1 <= r0) return;
    if constexpr (NT >= 5) {
        struct FewCache {
            int nb = 0;
            const void* ptr[NT]{};
            uint64_t stamp[NT]{};
            alignas(32) float yd[NT][kPad]{};
            alignas(64) FewChunk<NT> cbuf[kNb * 8];
        };
        thread_local FewCache fc;
        bool hit = false;
        uint64_t st[NT]{};
        if (opt.packed && fc.nb == nb) {
            hit = true;
            for (int t = 0; t < NT; ++t) {
                std::memcpy(&st[t], packed_qs(y[t], nb) + (size_t) nb * QK_K, 8);
                if (!st[t] || fc.ptr[t] != y[t] || fc.stamp[t] != st[t]) { hit = false; break; }
            }
        } else if (opt.packed) {
            for (int t = 0; t < NT; ++t)
                std::memcpy(&st[t], packed_qs(y[t], nb) + (size_t) nb * QK_K, 8);
        }
        if (!hit) {
            for (int t = 0; t < NT; ++t)
                for (int i = 0; i < nb; ++i) fc.yd[t][i] = y[t][i].d;
            for (int i = 0; i < nb; ++i)
                for (int c = 0; c < 8; ++c)
                    for (int t = 0; t < NT; ++t)
                        fc.cbuf[i * 8 + c].q[t] = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + 32 * c));
            fc.nb = opt.packed ? nb : 0;
            if (opt.packed) for (int t = 0; t < NT; ++t) fc.ptr[t] = y[t], fc.stamp[t] = st[t];
        }
        if (opt.lines) {
            iq2_pass_1row<TY, NT, true, true>(w0, rb, nb, fc.yd, nullptr, fc.cbuf, out0, r0, r1);
            if constexpr (PAIR) iq2_pass_1row<TY, NT, true, true>(w1, rb, nb, fc.yd, nullptr, fc.cbuf, out1, r0, r1);
        } else {
            iq2_pass_1row<TY, NT, false, true>(w0, rb, nb, fc.yd, nullptr, fc.cbuf, out0, r0, r1);
            if constexpr (PAIR) iq2_pass_1row<TY, NT, false, true>(w1, rb, nb, fc.yd, nullptr, fc.cbuf, out1, r0, r1);
        }
        return;
    }
    alignas(32) float yd[NT][kPad] = {};
    for (int t = 0; t < NT; ++t)
        for (int i = 0; i < nb; ++i) yd[t][i] = y[t][i].d;
    alignas(64) int8_t local[NT][kNb * 256];
    const bool use_packed = opt.packed;
    const int8_t* qs[NT];
    for (int t = 0; t < NT; ++t) qs[t] = use_packed ? packed_qs(y[t], nb) : local[t];
    if (!use_packed)
        for (int t = 0; t < NT; ++t)
            for (int i = 0; i < nb; ++i) std::memcpy(local[t] + 256 * i, y[t][i].qs, 256);
    if constexpr (PAIR && NT <= 3 && !kPipe) {
        if (opt.lines) iq2_pass_2row<TY, NT, true, true>(w0, w1, rb, nb, yd, qs, out0, out1, r0, r1);
        else iq2_pass_2row<TY, NT, false, true>(w0, w1, rb, nb, yd, qs, out0, out1, r0, r1);
        return;
    }
    if constexpr (!PAIR && NT <= 2 && !kPipe) {
        if (opt.lines) iq2_pass_2row<TY, NT, true, false>(w0, nullptr, rb, nb, yd, qs, out0, nullptr, r0, r1);
        else iq2_pass_2row<TY, NT, false, false>(w0, nullptr, rb, nb, yd, qs, out0, nullptr, r0, r1);
        return;
    }
    if (opt.lines) {
        iq2_pass_1row<TY, NT, true, false>(w0, rb, nb, yd, qs, nullptr, out0, r0, r1);
        if constexpr (PAIR) iq2_pass_1row<TY, NT, true, false>(w1, rb, nb, yd, qs, nullptr, out1, r0, r1);
    } else {
        iq2_pass_1row<TY, NT, false, false>(w0, rb, nb, yd, qs, nullptr, out0, r0, r1);
        if constexpr (PAIR) iq2_pass_1row<TY, NT, false, false>(w1, rb, nb, yd, qs, nullptr, out1, r0, r1);
    }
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
