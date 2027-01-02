// src/ds4/ds4_iq_cpu.cpp - a GGUF's low-bit experts on the CPU lane (see ds4_gguf_cpu.hpp): the GLM CPU lane's native
// experts (src/kernels/cpu/native_expert.cpp), whose arithmetic is ggml-cpu's - and for IQ3_XXS / IQ3_S (Maya-S's
// down, Maya-M's gate / up / down), the IQ2s and IQ4_XS rows of our own, the same numbers bit for bit, faster.  On a
// CPU with AVX but not AVX2 (Sandy / Ivy Bridge) the IQ2_XXS / IQ2_S / IQ3_XXS / IQ3_S rows in 128-bit integer form,
// from the call's token count where they time faster than ggml-cpu's dot (iq_rows_avx1).
#include "ds4_wave17_hooks.hpp"
#include "ds4_w15.hpp"
#include <memory>
#include <new>
#include "ds4_cpu_prepare_rows.hpp"

#if defined(MAYA_NATIVE_EXPERTS)
#include "maya/kernels/cpu/iq1v_rows.hpp"
#include "maya/kernels/cpu/iq2v_rows.hpp"
#include "maya/kernels/cpu/iq3v_rows.hpp"
#include "maya/kernels/cpu/iq_few.hpp"
#include "maya/kernels/cpu/native_expert.hpp"
#include "maya/kernels/f16_bits.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include "ggml-cpu.h"
#include "ggml.h"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <vector>
#include <atomic>
#include <thread>

#if defined(__x86_64__) || defined(_M_X64)
#define IQ_X86 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#if defined(MAYA_NATIVE_EXPERTS)
#include "ds4_q8k_avx2.hpp"
#endif
#endif
#if defined(IQ_X86) && (defined(__GNUC__) || defined(__clang__))
#define IQ_AVX2 __attribute__((target("avx2,fma")))
#define IQ_AVX1 __attribute__((target("avx,sse4.1,ssse3")))
// A running sum over a block that the compiler may not rearrange (where `on`).  GCC makes a tree of the chain of vector
// additions: every product then waits for its partner, most of them on the stack - 16 registers - a fifth of the
// instructions of iq1x's loop at four tokens, a quarter at six.  Integer sums: the same bits in any order.  E5-2680 v4,
// the mean of 12 processes: iq1x at 4 / 5 / 6 tokens -7 / -7 / -5 %, IQ2_XS at 3 / 4 -3 / -5 %, IQ1_S the same speed;
// iq1x at 3 tokens was 12 % slower on a core of its own, and one token leaves registers over: the compiler's order there
#define IQ_CHAIN(on, v)                          \
    do {                                         \
        if constexpr (on) __asm__("" : "+x"(v)); \
    } while (0)
#else
#define IQ_AVX2
#define IQ_AVX1
#define IQ_CHAIN(on, v) ((void) 0)
#endif

namespace maya::ds4::gguf {

// ---- lane_sum_rows (ds4_gguf_cpu.hpp).  Each product goes through an empty asm: with -march=broadwell gcc makes a
// product and a sum one FMA, intrinsics too, and the lane's plain loop never did.  (A target without fma cannot take
// the intrinsics then: they carry the command line's.)
namespace {
#if defined(IQ_X86) && (defined(__GNUC__) || defined(__clang__))
#define DS4_LANE_SUM_AVX2 1
#define DS4_LANE_SUM_TGT __attribute__((target("avx2")))
DS4_LANE_SUM_TGT inline __m256 lane_mul(__m256 w, const float* y) {
    __m256 p = _mm256_mul_ps(w, _mm256_loadu_ps(y));
    __asm__("" : "+x"(p));
    return p;
}
DS4_LANE_SUM_TGT void lane_sum_one(float* out, const float* const* y, const float* w, int n, int e0, int e1) {
    for (int e = e0; e < e1; ++e) {
        float a = 0.0f;
        for (int q = 0; q < n; ++q) {
            float p = w[q] * y[q][e];
            __asm__("" : "+x"(p));
            a += p;
        }
        out[e] = a;
    }
}
DS4_LANE_SUM_TGT void lane_sum_avx2(float* out, const float* const* y, const float* w, int n, int e0, int e1, bool stream) {
    int e = e0;
    if (stream) {
        const int head = (int) ((64u - ((uintptr_t) (out + e) & 63u)) & 63u) / 4;   // (`out` is a float's address)
        const int to = head < e1 - e ? e + head : e1;
        lane_sum_one(out, y, w, n, e, to);
        e = to;
    }
    for (; e + 32 <= e1; e += 32) {
        __m256 a = _mm256_setzero_ps(), b = a, c = a, d = a;
        for (int q = 0; q < n; ++q) {
            const float* p = y[q] + e;
            const __m256 v = _mm256_set1_ps(w[q]);
            a = _mm256_add_ps(a, lane_mul(v, p));
            b = _mm256_add_ps(b, lane_mul(v, p + 8));
            c = _mm256_add_ps(c, lane_mul(v, p + 16));
            d = _mm256_add_ps(d, lane_mul(v, p + 24));
        }
        float* o = out + e;
        if (stream) {
            _mm256_stream_ps(o, a), _mm256_stream_ps(o + 8, b);
            _mm256_stream_ps(o + 16, c), _mm256_stream_ps(o + 24, d);
        } else {
            _mm256_storeu_ps(o, a), _mm256_storeu_ps(o + 8, b);
            _mm256_storeu_ps(o + 16, c), _mm256_storeu_ps(o + 24, d);
        }
    }
    lane_sum_one(out, y, w, n, e, e1);
    if (stream) _mm_sfence();
}
// (Wave 13) the same sums on top of what `out` holds: the prompt lane's further batches (lane_add_rows)
DS4_LANE_SUM_TGT void lane_add_avx2(float* out, const float* const* y, const float* w, int n, int e0, int e1) {
    int e = e0;
    for (; e + 16 <= e1; e += 16) {
        __m256 a = _mm256_loadu_ps(out + e), b = _mm256_loadu_ps(out + e + 8);
        for (int q = 0; q < n; ++q) {
            const __m256 v = _mm256_set1_ps(w[q]);
            a = _mm256_add_ps(a, lane_mul(v, y[q] + e));
            b = _mm256_add_ps(b, lane_mul(v, y[q] + e + 8));
        }
        _mm256_storeu_ps(out + e, a), _mm256_storeu_ps(out + e + 8, b);
    }
    for (; e < e1; ++e) {
        float a = out[e];
        for (int q = 0; q < n; ++q) {
            float p = w[q] * y[q][e];
            __asm__("" : "+x"(p));
            a += p;
        }
        out[e] = a;
    }
}
// (Wave 13) TLLX_LIVE_combine_fp16's and _pub_fp16's conversions on the F16C unit.  vcvtps2ph to nearest even gives
// f16_from_f32's bits for every number once it lies in +-65504, vcvtph2ps is exact
#define DS4_LANE_F16_TGT __attribute__((target("avx2,f16c")))
DS4_LANE_F16_TGT inline __m128i lane_half(__m256 v) {   // (serve_lane's clamp, then the rounding)
    v = _mm256_min_ps(_mm256_set1_ps(65504.0f), _mm256_max_ps(_mm256_set1_ps(-65504.0f), v));
    return _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}
DS4_LANE_F16_TGT int lane_sum_f16_avx2(uint16_t* out, const float* const* y, const float* w, int n, int e0, int e1, bool stream) {
    stream = stream && ((uintptr_t) (out + e0) & 15u) == 0;   // (whole 16-byte stores)
    int e = e0;
    for (; e + 16 <= e1; e += 16) {
        __m256 a = _mm256_setzero_ps(), b = a;
        for (int q = 0; q < n; ++q) {
            const __m256 v = _mm256_set1_ps(w[q]);
            __m256 p = _mm256_mul_ps(v, _mm256_loadu_ps(y[q] + e)), r = _mm256_mul_ps(v, _mm256_loadu_ps(y[q] + e + 8));
            __asm__("" : "+x"(p), "+x"(r));
            a = _mm256_add_ps(a, p), b = _mm256_add_ps(b, r);
        }
        __m128i* const o = reinterpret_cast<__m128i*>(out + e);
        if (stream) _mm_stream_si128(o, lane_half(a)), _mm_stream_si128(o + 1, lane_half(b));
        else _mm_storeu_si128(o, lane_half(a)), _mm_storeu_si128(o + 1, lane_half(b));
    }
    if (stream) _mm_sfence();
    return e;
}
DS4_LANE_F16_TGT int lane_f32_avx2(const uint16_t* src, float* dst, int n) {
    int j = 0;
    for (; j + 8 <= n; j += 8)
        _mm256_storeu_ps(dst + j, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + j))));
    return j;
}
bool lane_f16c() {
    static const bool on = __builtin_cpu_supports("avx2") != 0 && __builtin_cpu_supports("f16c") != 0;
    return on;
}
#endif
}  // namespace
void lane_sum_rows_f16(uint16_t* out, const float* const* y, const float* w, int n, int e0, int e1, bool stream) {
    int e = e0;
#if defined(DS4_LANE_SUM_AVX2)
    if (lane_f16c()) e = lane_sum_f16_avx2(out, y, w, n, e0, e1, stream);
#endif
    (void) stream;
    for (; e < e1; ++e) {
        float a = 0.0f;
        for (int q = 0; q < n; ++q) {
            const volatile float p = w[q] * y[q][e];
            a += p;
        }
#if defined(MAYA_NATIVE_EXPERTS)
        out[e] = maya::kernels::f16_from_f32(a > 65504.0f ? 65504.0f : (a < -65504.0f ? -65504.0f : a));
#else
        out[e] = 0;
#endif
    }
}
// Vectorize across slots, never across the running sum. Each lane sees the original
// e = 0 .. width-1 sequence, each product rounded before the addition.
#if defined(DS4_LANE_SUM_AVX2)
DS4_LANE_SUM_TGT
#endif
void lane_size_rows(const float* y, int width, int rows, float* out) {
    int t = 0;
#if defined(DS4_LANE_SUM_AVX2)
    for (; t + 8 <= rows; t += 8) {
        __m256 sum = _mm256_setzero_ps();
        int e = 0;
        for (; e + 8 <= width; e += 8) {
            __m256 v[8];
            for (int j = 0; j < 8; ++j) v[j] = _mm256_loadu_ps(y + (t + j) * width + e);
            for (int j = 0; j < 8; j += 4) {
                const auto a = _mm256_unpacklo_ps(v[j], v[j+1]), b = _mm256_unpackhi_ps(v[j], v[j+1]);
                const auto c = _mm256_unpacklo_ps(v[j+2], v[j+3]), d = _mm256_unpackhi_ps(v[j+2], v[j+3]);
                v[j] = _mm256_shuffle_ps(a, c, 0x44);
                v[j+1] = _mm256_shuffle_ps(a, c, 0xee);
                v[j+2] = _mm256_shuffle_ps(b, d, 0x44);
                v[j+3] = _mm256_shuffle_ps(b, d, 0xee);
            }
            for (int j = 0; j < 8; ++j) {
                const auto x = j < 4 ? _mm256_permute2f128_ps(v[j], v[j+4], 0x20)
                                     : _mm256_permute2f128_ps(v[j-4], v[j], 0x31);
                __m256 p = _mm256_mul_ps(x, x);
                __asm__("" : "+x"(p));
                sum = _mm256_add_ps(sum, p);
            }
        }
        _mm256_storeu_ps(out + t, sum);
        for (; e < width; ++e)
            for (int j = t; j < t + 8; ++j) {
                const float v = y[j * width + e];
                const volatile float p = v * v;
                out[j] += p;
            }
    }
#endif
    for (; t < rows; ++t) {
        const float* row = y + t * width;
        float sum = 0;
        int e = 0;
#if defined(DS4_LANE_SUM_AVX2)
        for (; e + 8 <= width; e += 8) {
            alignas(32) float p[8];
            _mm256_store_ps(p, lane_mul(_mm256_loadu_ps(row + e), row + e));
            for (float v : p) sum += v;
        }
#endif
        for (; e < width; ++e) {
            const volatile float p = row[e] * row[e];
            sum += p;
        }
        out[t] = sum;
    }
}
bool lane_size_check() {
#if defined(DS4_LANE_SUM_AVX2)
    if (!__builtin_cpu_supports("avx2")) return false;
    for (int n : {1, 7, 8, 17, 5120}) {
        std::vector<float> y(19 * n);
        for (size_t j = 0; j < y.size(); ++j)
            y[j] = j % 59 == 0 ? 1e-21f : ((int) (j % 47) - 23) * 0.01234f;
        y[n] = -0.0f;
        y[2*n] = std::numeric_limits<float>::infinity();
        y[8*n] = std::numeric_limits<float>::quiet_NaN();
        y[18*n] = 1e30f;
        float ref[19]{}, got[19];
        for (int t = 0; t < 19; ++t)
            for (int j = 0; j < n; ++j) {
                const float v = y[t * n + j];
                const volatile float p = v * v;
                ref[t] += p;
            }
        lane_size_rows(y.data(), n, 19, got);
        if (std::memcmp(ref, got, sizeof ref)) return false;
    }
    return true;
#else
    return false;
#endif
}
bool lane_single_check() {
    alignas(64) float src[512], got[512], ref[512];
    const float* y = src;
    for (int i = 0; i < 512; ++i)
        src[i] = i % 5 == 0 ? -0.0f : i % 7 == 0 ? 1e-40f : i % 9 == 0 ? 1e9f : (i - 256) * 1.01f;
    src[13] = std::numeric_limits<float>::infinity();
    src[33] = std::numeric_limits<float>::quiet_NaN();
    for (bool half : {false, true})
        for (bool stream : {false, true})
            for (float w : {-0.0f, 0.13f, -2.0f}) {
                std::memset(ref, 0, sizeof ref);
                std::memset(got, 0, sizeof got);
                if (half) lane_sum_rows_f16(reinterpret_cast<uint16_t*>(ref), &y, &w, 1, 0, 512, stream);
                else lane_sum_rows(ref, &y, &w, 1, 0, 512, stream);
                for (int i = 0; i < 512; i += half ? 48 : 24)
                    lane_single_band(got, i, src + i, w, std::min(512 - i, half ? 48 : 24), half, stream);
                if (std::memcmp(ref, got, sizeof got) != 0) return false;
            }
    return true;
}
void lane_rows_f32(const uint16_t* src, float* dst, int n) {
    int j = 0;
#if defined(DS4_LANE_SUM_AVX2)
    if (lane_f16c()) j = lane_f32_avx2(src, dst, n);
#endif
#if defined(MAYA_NATIVE_EXPERTS)
    for (; j < n; ++j) dst[j] = maya::kernels::f32_from_f16(src[j]);
#else
    for (; j < n; ++j) dst[j] = 0.0f;
#endif
}
void lane_add_rows(float* out, const float* const* y, const float* w, int n, int e0, int e1, bool first) {
    if (first) return lane_sum_rows(out, y, w, n, e0, e1, false);
#if defined(DS4_LANE_SUM_AVX2)
    static const bool avx2 = __builtin_cpu_supports("avx2") != 0;
    if (avx2) return lane_add_avx2(out, y, w, n, e0, e1);
#endif
    for (int e = e0; e < e1; ++e) {
        float a = out[e];
        for (int q = 0; q < n; ++q) {
            const volatile float p = w[q] * y[q][e];
            a += p;
        }
        out[e] = a;
    }
}
void lane_sum_rows(float* out, const float* const* y, const float* w, int n, int e0, int e1, bool stream) {
#if defined(DS4_LANE_SUM_AVX2)
    static const bool avx2 = __builtin_cpu_supports("avx2") != 0;
    if (avx2) return lane_sum_avx2(out, y, w, n, e0, e1, stream);
#endif
    (void) stream;
    for (int e = e0; e < e1; ++e) {
        float a = 0.0f;
        for (int q = 0; q < n; ++q) {
            const volatile float p = w[q] * y[q][e];   // (rounded on its own, never part of an FMA)
            a += p;
        }
        out[e] = a;
    }
}

namespace {
std::atomic<int> live_iq1_lut{-1}, live_iq2_fast{-1}, live_iq2_fast2{-1};
std::atomic<uint64_t> live_iq2_select{0};   // (0: the environment's; else iq2_select_pack)
std::atomic<int> live_iq1_variant[kIq1Variants] = {-1, -1, -1};

bool iq_switch(const char* primary, const char* alias) {
    const char* v = std::getenv(primary);
    if (!v) v = std::getenv(alias);
    return v && std::atoi(v) == 1;
}
}  // namespace

void iq_cpu_switches(int lut, int fast) {
    live_iq1_lut.store(lut, std::memory_order_relaxed);
    live_iq2_fast.store(fast, std::memory_order_relaxed);
}
// Live switches for the in-process A/B benches (ds4_lane_bench --replay): one line a switch below, name -> its override.
// (iq1s_rows: the engine's own switch, iq_cpu_iq1s_rows - 0 = ggml-cpu's dot for IQ1_S, as on the TP2 path unless
//  DS4_IQ1S_ROWS=1; -1 = its default, on)
namespace {
std::atomic<int> live_iq1_fast{-1}, live_iq1_one{-1}, live_iq2_one{-1};
std::atomic<int> live_iq1x_direct{-1}, live_iq1x_pair{-1}, live_q8k_fast{-1}, live_rows_few{-1}, live_rows_wide{-1};
struct LiveSwitch {
    const char* name;
    std::atomic<int>* live;
    void (*set)(int);
};
const LiveSwitch kLive[] = {{"iq1_lut", &live_iq1_lut, nullptr}, {"iq2_fast", &live_iq2_fast, nullptr},
                            {"iq2_fast2", &live_iq2_fast2, nullptr}, {"iq1_fast", &live_iq1_fast, nullptr},
                            {"iq1_one", &live_iq1_one, nullptr}, {"iq2_one", &live_iq2_one, nullptr},
                            {"iq1_pf", &live_iq1_variant[kIq1Pf], nullptr},
                            {"iq1x_pf", &live_iq1_variant[kIq1xPf], nullptr},
                            {"iq1x_direct", &live_iq1x_direct, nullptr},
                            {"iq1x_pair", &live_iq1x_pair, nullptr},
                            {"iq1_fast8", &live_iq1_variant[kIq1Fast8], nullptr},
                            {"q8k_fast", &live_q8k_fast, nullptr}, {"rows_few", &live_rows_few, nullptr},
                            {"rows_wide", &live_rows_wide, nullptr},
                            {"iq1s_rows", nullptr, [](int v) { iq_cpu_iq1s_rows(v != 0); }}};
}  // namespace
bool iq_cpu_live_set(const char* name, int value) {
    if (name == nullptr || value < -1 || value > 1) return false;
    for (const LiveSwitch& l : kLive)
        if (std::strcmp(name, l.name) == 0) {
            if (l.live != nullptr) l.live->store(value, std::memory_order_relaxed);
            else l.set(value);
            return true;
        }
    return false;
}
int iq_cpu_live_count() { return (int) (sizeof kLive / sizeof kLive[0]); }
const char* iq_cpu_live_name(int i) { return i >= 0 && i < iq_cpu_live_count() ? kLive[i].name : nullptr; }
// TLLX: in-process A/B of the PR-14 kernels without a restart - lines TLLX_LIVE_<name>=0|1 in the DS4_LIVE_TUNE file
// (names in kTllxLive) override that switch; a line removed restores the environment's
// value.  Read at most every 2 s, by one caller at a time; no line: nothing changes.
namespace {
std::atomic<long long> g_live_next_ns{0};
std::atomic<bool> g_live_busy{false};
std::atomic<unsigned> g_live_set_mask{0};
constexpr const char* kTllxLive[] = {"iq1_fast", "iq1_pf", "iq1x_pf", "iq1_fast8", "iq2_fast2", "iq1_one", "iq2_one",
                                     "iq1x_direct", "iq1x_pair", "q8k_fast", "rows_few", "rows_wide"};
constexpr int kLiveCount = sizeof kTllxLive / sizeof kTllxLive[0];
std::atomic<bool> service_poll{false};
void tllx_live_poll(bool service = false) {
    if (!service) {
        if (service_poll.load(std::memory_order_relaxed)) return;
        thread_local uint32_t poll_tick = 0;
        if ((poll_tick++ & 255u) != 0) return;
    }
    const long long now = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    if (now < g_live_next_ns.load(std::memory_order_relaxed)) return;
    bool idle = false;
    if (!g_live_busy.compare_exchange_strong(idle, true, std::memory_order_acq_rel)) return;
    g_live_next_ns.store(now + 2000000000LL, std::memory_order_relaxed);
    const char* path = std::getenv("DS4_LIVE_TUNE");
    if (path == nullptr) path = std::getenv("MAYA_DS4_LIVE_TUNE");
    unsigned seen = 0;
    int val[kLiveCount] = {};
    if (path != nullptr) {
        if (FILE* f = std::fopen(path, "r")) {
            char line[256];
            while (std::fgets(line, sizeof line, f)) {
                if (std::strncmp(line, "TLLX_LIVE_", 10) != 0) continue;
                for (int i = 0; i < kLiveCount; ++i) {
                    const size_t n = std::strlen(kTllxLive[i]);
                    if (std::strncmp(line + 10, kTllxLive[i], n) == 0 && line[10 + n] == '=') {
                        val[i] = line[11 + n] == '1' ? 1 : 0;
                        seen |= 1u << i;
                    }
                }
            }
            std::fclose(f);
        }
    }
    const unsigned before = g_live_set_mask.load(std::memory_order_relaxed);
    for (int i = 0; i < kLiveCount; ++i)
        if ((seen | before) & (1u << i)) iq_cpu_live_set(kTllxLive[i], (seen & (1u << i)) ? val[i] : -1);
    g_live_set_mask.store(seen, std::memory_order_relaxed);
    g_live_busy.store(false, std::memory_order_release);
}
}  // namespace
void lane_poll_mode(bool service) { service_poll.store(service, std::memory_order_relaxed); }
void lane_poll() { tllx_live_poll(true); }
bool iq_cpu_iq1_lut_enabled() {
    static const bool env = iq_switch("MAYA_DS4_IQ1_LUT", "DS4_IQ1_LUT");
    const int live = live_iq1_lut.load(std::memory_order_relaxed);
    return live < 0 ? env : live != 0;
}
void iq_cpu_iq1_variant_set(int v, int value) {
    if (v >= 0 && v < kIq1Variants) live_iq1_variant[v].store(value, std::memory_order_relaxed);
}
bool iq_cpu_iq1_variant(int v) {
    tllx_live_poll();
    static const bool env[kIq1Variants] = {iq_switch("MAYA_DS4_IQ1_PF", "DS4_IQ1_PF"),
                                           iq_switch("MAYA_DS4_IQ1X_PF", "DS4_IQ1X_PF"),
                                           iq_switch("MAYA_DS4_IQ1_FAST8", "DS4_IQ1_FAST8")};
    if (v < 0 || v >= kIq1Variants) return false;
    const int live = live_iq1_variant[v].load(std::memory_order_relaxed);
    return live < 0 ? env[v] : live != 0;
}
bool iq_cpu_iq2_fast_enabled() {
    static const bool env = iq_switch("MAYA_DS4_IQ2_FAST", "DS4_IQ2_FAST");
    const int live = live_iq2_fast.load(std::memory_order_relaxed);
    return live < 0 ? env : live != 0;
}

bool iq_cpu_iq2_selective() {
    static const bool selective = iq_switch("MAYA_DS4_IQ2_SELECTIVE", "DS4_IQ2_SELECTIVE");
    return selective;
}

bool iq_cpu_iq2_fast2_enabled() {
    tllx_live_poll();
    static const bool env = iq_switch("MAYA_DS4_IQ2_FAST2", "DS4_IQ2_FAST2");
    const int live = live_iq2_fast2.load(std::memory_order_relaxed);
    return live < 0 ? env : live != 0;
}
void iq_cpu_iq2_fast2_live(int on) { live_iq2_fast2.store(on, std::memory_order_relaxed); }

bool iq_cpu_iq2_select_parse(const char* spec, uint32_t m[3], std::string* err) {
    const auto fail = [&](const std::string& why) {
        if (err != nullptr) *err = why;
        return false;
    };
    std::string s;
    for (const char* c = spec; c != nullptr && *c; ++c)
        if (!std::isspace((unsigned char) *c)) s += (char) std::tolower((unsigned char) *c);
    uint32_t out[3] = {0, 0, 0};
    bool seen[3] = {false, false, false}, any = false;
    for (size_t pos = 0; pos < s.size();) {
        size_t semi = s.find_first_of(";|", pos);   // ('|' as ';': a shell / CMake list needs no quoting)
        if (semi == std::string::npos) semi = s.size();
        const std::string part = s.substr(pos, semi - pos);
        pos = semi + 1;
        if (part.empty()) continue;   // (a trailing or doubled separator)
        const size_t colon = part.find(':');
        if (colon == std::string::npos) return fail("'" + part + "': expected <format>:<widths>");
        const std::string name = part.substr(0, colon);
        const int k = name == "xxs" || name == "iq2_xxs" ? 0 : name == "xs" || name == "iq2_xs" ? 1
                    : name == "s" || name == "iq2_s" ? 2 : -1;
        if (k < 0) return fail("unknown format '" + name + "' (xxs, xs, s)");
        if (seen[k]) return fail("format '" + name + "' twice");
        seen[k] = any = true;
        const std::string w = part.substr(colon + 1);
        if (w == "none") continue;
        if (w == "all") {
            out[k] = 0x1fffeu;
            continue;
        }
        for (size_t q = 0; q <= w.size();) {
            size_t comma = w.find(',', q);
            if (comma == std::string::npos) comma = w.size();
            const std::string item = w.substr(q, comma - q);
            q = comma + 1;
            const size_t dash = item.find('-');
            const auto num = [&](const std::string& t, int& v) {
                if (t.empty() || t.size() > 2 || t.find_first_not_of("0123456789") != std::string::npos) return false;
                v = std::atoi(t.c_str());
                return v >= 1 && v <= 16;
            };
            int lo = 0, hi = 0;
            if (dash == std::string::npos ? !num(item, lo) || (hi = lo, false)
                                          : !num(item.substr(0, dash), lo) || !num(item.substr(dash + 1), hi) || hi < lo)
                return fail("bad width '" + item + "' in '" + part + "' (1-16, a-b, all, none)");
            for (int nt = lo; nt <= hi; ++nt) out[k] |= 1u << nt;
        }
    }
    if (!any) return fail("empty spec");
    std::memcpy(m, out, sizeof(out));
    return true;
}
namespace {
uint64_t iq2_select_pack(const uint32_t m[3]) {
    // (16 bits a format: bit nt - 1 is width nt)
    return (1ull << 63) | (uint64_t) ((m[0] >> 1) & 0xffffu) | (uint64_t) ((m[1] >> 1) & 0xffffu) << 16 |
           (uint64_t) ((m[2] >> 1) & 0xffffu) << 32;
}
// MAYA_DS4_IQ2_SELECT (read once; an empty value is the same as unset, an invalid one is reported and ignored)
uint64_t iq2_select_env() {
    static const uint64_t env = [] {
        const char* v = std::getenv("MAYA_DS4_IQ2_SELECT");
        const char* name = "MAYA_DS4_IQ2_SELECT";
        if (!v) v = std::getenv("DS4_IQ2_SELECT"), name = "DS4_IQ2_SELECT";
        uint32_t m[3];
        std::string err;
        if (v == nullptr || *v == 0) return (uint64_t) 0;
        if (!iq_cpu_iq2_select_parse(v, m, &err)) {
            std::fprintf(stderr, "ds4: %s ignored (%s): the IQ2 down kernels are chosen as without it\n", name, err.c_str());
            return (uint64_t) 0;
        }
        return iq2_select_pack(m);
    }();
    return env;
}
}  // namespace
bool iq_cpu_iq2_select_live(const char* spec) {
    if (spec == nullptr) {
        live_iq2_select.store(0, std::memory_order_relaxed);
        return true;
    }
    uint32_t m[3];
    if (!iq_cpu_iq2_select_parse(spec, m, nullptr)) return false;
    live_iq2_select.store(iq2_select_pack(m), std::memory_order_relaxed);
    return true;
}

#if defined(MAYA_NATIVE_EXPERTS)
namespace kc = maya::kernels::cpu;
namespace {
kc::NativeFmt native(const IqCpu& f) {   // (the fields the rows read; no lookups)
    kc::NativeFmt n;
    n.gu_type = f.tg;
    n.d_type = f.td;
    n.gu_act = f.gu_act;
    n.d_act = f.d_act;
    n.n_embd = f.n_embd;
    n.n_ff = f.n_ff;
    n.gu_row = f.gu_row;
    n.d_row = f.d_row;
    n.up_off = f.gu_row * (size_t) f.n_ff;
    n.down_off = 2 * n.up_off;
    n.bytes = n.down_off + f.d_row * (size_t) f.n_embd;
    n.act_bytes = f.act_bytes;
    n.h_bytes = f.h_bytes;
    return n;
}

// ---- what this CPU runs: AVX2 + FMA (the OS saving the YMM state), and AVX-512 F / BW + VBMI with BMI2 (the ZMM state);
// x512: AVX-512 F / BW / VL / DQ with BMI2 (no VBMI: Skylake-SP Xeons too), pop512: and VPOPCNTDQ; avx1: AVX with
// SSSE3 and SSE4.1 and the YMM state, without AVX2 / FMA (Sandy / Ivy Bridge: iq_rows_avx1)
struct IqCpuIsa {
    bool avx2 = false, w512 = false, bmi2 = false, f16c = false, x512 = false, pop512 = false, avx1 = false;
    bool vnni256 = false, vnni512 = false, z512 = false;   // AVX-VNNI; AVX-512 F BW VL DQ VNNI + BMI2; + VBMI BITALG
};
IqCpuIsa iq_isa() {
    IqCpuIsa c;
#if defined(IQ_X86)
    unsigned r[4] = {0, 0, 0, 0};
    auto cpuid = [&](unsigned leaf, unsigned sub) {
#if defined(_MSC_VER)
        int x[4];
        __cpuidex(x, (int) leaf, (int) sub);
        for (int i = 0; i < 4; ++i) r[i] = (unsigned) x[i];
#else
        __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
    };
    cpuid(0, 0);
    if (r[0] < 7) return c;
    cpuid(1, 0);
    if (!((r[2] >> 27) & 1u) || !((r[2] >> 28) & 1u)) return c;   // OSXSAVE, AVX
    const bool fma = (r[2] >> 12) & 1u, sse41_ssse3 = ((r[2] >> 19) & 1u) && ((r[2] >> 9) & 1u);
    const bool f16c = (r[2] >> 29) & 1u;
#if defined(_MSC_VER)
    const unsigned long long xcr0 = _xgetbv(0);
#else
    unsigned lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    const unsigned long long xcr0 = ((unsigned long long) hi << 32) | lo;
#endif
    if ((xcr0 & 0x6) != 0x6) return c;
    cpuid(7, 0);
    c.avx2 = fma && ((r[1] >> 5) & 1u);   // (with FMA, as before)
    c.avx1 = !c.avx2 && sse41_ssse3;
    c.bmi2 = (r[1] >> 8) & 1u;
    c.f16c = f16c && c.avx2;   // (IQ1_S's rows: every FMA3 CPU has it)
    c.w512 = c.avx2 && (xcr0 & 0xE6) == 0xE6 && ((r[1] >> 16) & 1u) && ((r[1] >> 30) & 1u) && ((r[2] >> 1) & 1u) &&
             ((r[1] >> 8) & 1u);   // AVX-512 F, BW, VBMI; BMI2
    c.x512 = c.avx2 && (xcr0 & 0xE6) == 0xE6 && ((r[1] >> 16) & 1u) && ((r[1] >> 17) & 1u) && ((r[1] >> 30) & 1u) &&
             ((r[1] >> 31) & 1u) && ((r[1] >> 8) & 1u);   // AVX-512 F, DQ, BW, VL; BMI2
    c.pop512 = c.x512 && ((r[2] >> 14) & 1u);              // AVX-512 VPOPCNTDQ
    c.vnni512 = c.x512 && ((r[2] >> 11) & 1u);             // AVX-512 F, DQ, BW, VL, VNNI; BMI2
    c.z512 = c.vnni512 && c.w512 && ((r[2] >> 12) & 1u);   // and VBMI, BITALG
    cpuid(7, 1);
    c.vnni256 = c.avx2 && ((r[0] >> 4) & 1u);              // AVX-VNNI
#endif
    return c;
}
const IqCpuIsa& isa() {
    static const IqCpuIsa c = iq_isa();
    return c;
}

// ---- the CPU's vendor (AMD or Hygon) and family (0x17 Zen / Zen+ / Zen 2, 0x19 Zen 3 / Zen 4, 0x1A Zen 5); fam 0 on
// any other vendor
struct CpuFam {
    bool amd = false, hygon = false;
    unsigned fam = 0;
};
CpuFam cpu_fam() {
    CpuFam f;
#if defined(IQ_X86)
    unsigned r[4] = {0, 0, 0, 0};
    auto cpuid = [&](unsigned leaf) {
#if defined(_MSC_VER)
        int x[4];
        __cpuidex(x, (int) leaf, 0);
        for (int i = 0; i < 4; ++i) r[i] = (unsigned) x[i];
#else
        __cpuid_count(leaf, 0, r[0], r[1], r[2], r[3]);
#endif
    };
    cpuid(0);
    char v[13];
    std::memcpy(v, &r[1], 4);   // (the vendor: ebx, edx, ecx)
    std::memcpy(v + 4, &r[3], 4);
    std::memcpy(v + 8, &r[2], 4);
    v[12] = 0;
    f.amd = std::strcmp(v, "AuthenticAMD") == 0;
    f.hygon = std::strcmp(v, "HygonGenuine") == 0;
    if ((!f.amd && !f.hygon) || r[0] < 1) return CpuFam{};
    cpuid(1);
    const unsigned base = (r[0] >> 8) & 0xfu;
    f.fam = base == 0xfu ? base + ((r[0] >> 20) & 0xffu) : base;
#endif
    return f;
}

// ---- CPUs whose BMI2 pdep / pext run in microcode: AMD family 17h (Zen, Zen+, Zen 2) and Hygon's family 18h (Zen's
// design) - one pdep there takes hundreds of cycles against one elsewhere (Intel since Haswell, Zen 3 and later).
// ggml-cpu builds IQ1_S's grid indices by pdep wherever it is compiled with BMI2 (-march=native, or the portable
// build's GGML_BMI2), so a Zen 2 CPU lane spent most of an IQ1_S expert there.
bool pdep_slow_cpu() {
    const CpuFam f = cpu_fam();
    return f.amd ? f.fam == 0x17u : f.hygon && f.fam == 0x18u;
}
// IQ1_S's own rows (none of them take pdep) on every setup (the one-GPU path's switch, iq_cpu_iq1s_rows, does not turn
// them off) and without timing them against ggml-cpu's dot, whose pdep runs in microcode here.  DS4_IQ1_PDEP=0 forces
// it on any CPU (tests); =1 keeps the measured choice (ours where they time faster, while iq_cpu_iq1s_rows allows);
// unset: 0 on the CPUs above
bool iq1_no_pdep() {
    static const bool v = [] {
        const char* e = std::getenv("DS4_IQ1_PDEP");
        if (e != nullptr && e[0] != '\0') return std::atoi(e) == 0;
        return pdep_slow_cpu();
    }();
    return v;
}

// ---- IQ3_XXS / IQ3_S rows of our own.  ggml-cpu's AVX2 dots build each 32-value chunk's grid magnitudes from eight
// scalar table loads and inserts, and redo it for every token; here the grid comes in with one vpgatherdd from the
// same table, the signs are built in registers (the GLM rows' sgn7_vec / sgn_vec), and every token of a call applies
// the decoded chunk.  The arithmetic is ggml's to the bit: the same exact int32 lanes per block (lane l: the chunks'
// grid entries l, each times its 2 s + 1), then for each block fma(d_x d_y, lanes, acc) and hsum_float_8 (IQ3_XXS:
// times 0.25) - checked against ggml-cpu's own dot once per type (iq3_check), else ggml's rows are used.
inline float h2f(uint16_t h) {   // F16 -> F32, exactly
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    uint32_t b;
    if (e == 0) {
        const float f = (float) m * 5.9604644775390625e-8f;   // m 2^-24 (exact)
        std::memcpy(&b, &f, 4);
        b |= s;
    } else if (e == 31) {
        b = s | 0x7f800000u | (m << 13);
    } else {
        b = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}
inline uint32_t u32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

#if defined(IQ_X86)
IQ_AVX2 inline float hsum_ggml(__m256 x) {   // ggml's hsum_float_8, the same additions in the same order
    __m128 r = _mm256_extractf128_ps(x, 1);
    r = _mm_add_ps(r, _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}
// IQ2_S / IQ3_S: 32 explicit sign bits -> 32 bytes of -1 / +1 (ggml's bit selector)
IQ_AVX2 inline __m256i sgn32(uint32_t m) {
    const __m256i sh = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,   //
                                        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i sel = _mm256_set1_epi64x((long long) 0x8040201008040201ull);
    const __m256i b = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int) m), sh), sel);
    return _mm256_or_si256(_mm256_cmpeq_epi8(b, sel), _mm256_set1_epi8(1));
}
// table entries into a vector without the shuffle port (ggml's _mm256_set_epi64x / _epi32 of table loads ends up in
// inserts, one shuffle each; here each entry is a broadcast load and the lanes are put together by dword blends)
IQ_AVX2 inline __m256i bq(const void* p) { return _mm256_castpd_si256(_mm256_broadcast_sd((const double*) p)); }
IQ_AVX2 inline __m256i bd(const void* p) { return _mm256_castps_si256(_mm256_broadcast_ss((const float*) p)); }
IQ_AVX2 inline __m256i tab4(const uint64_t* t, unsigned a, unsigned b, unsigned c, unsigned d) {   // qwords t[a] t[b] t[c] t[d]
    return _mm256_blend_epi32(_mm256_blend_epi32(bq(t + a), bq(t + b), 0x0C), _mm256_blend_epi32(bq(t + c), bq(t + d), 0xC0),
                              0xF0);
}
IQ_AVX2 inline __m256i tab8(const uint32_t* t, const unsigned* i) {   // dwords t[i[0]] .. t[i[7]]
    const __m256i a = _mm256_blend_epi32(bd(t + i[0]), bd(t + i[1]), 0x02), b = _mm256_blend_epi32(bd(t + i[2]), bd(t + i[3]), 0x08);
    const __m256i c = _mm256_blend_epi32(bd(t + i[4]), bd(t + i[5]), 0x20), e = _mm256_blend_epi32(bd(t + i[6]), bd(t + i[7]), 0x80);
    return _mm256_blend_epi32(_mm256_blend_epi32(a, b, 0x0C), _mm256_blend_epi32(c, e, 0xC0), 0xF0);
}
// the 8 sign bytes (-1 / +1) of each 7-bit sign index with its parity bit: ggml's keven_signs_q2xs, as +-1 bytes
alignas(64) uint64_t g_ks64[128];
void build_ks64() {
    for (int i = 0; i < 128; ++i) {
        int par = 0;
        for (int b = 0; b < 7; ++b) par ^= (i >> b) & 1;
        const int s = i | (par << 7);
        uint64_t v = 0;
        for (int j = 0; j < 8; ++j) v |= (uint64_t) (((s >> j) & 1) ? 0xFFu : 0x01u) << (8 * j);
        g_ks64[i] = v;
    }
}
IQ_AVX2 inline __m256i sgn7t(uint32_t w) {   // a chunk's four 7-bit sign indices (bits 0..27 of w)
    return tab4(g_ks64, w & 127u, (w >> 7) & 127u, (w >> 14) & 127u, (w >> 21) & 127u);
}
IQ_AVX2 inline __m256i sc16(int a, int b) {   // int16 lanes 0-7 a (values 0-15), 8-15 b (values 16-31)
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi16((short) a)), _mm_set1_epi16((short) b), 1);
}
bool g_gather18 = false, g_gather21 = false;   // the IQ3_XXS / IQ3_S grids by vpgatherdd (own(): if faster here)
// IQ2_XXS's grid entry with its signs applied, for every grid index g and sign index i, at g << 7 | i (256 KB, built on
// first use): one lookup instead of two; the products are then (q8 + 128) x signed grid less 128 x the grid's pair sums
// (vpmaddubsw takes u8 x s8), the same integers as ggml's |grid| x signed q8
alignas(64) uint64_t g_ct2x[256 * 128];
bool g_ct16 = false;   // (own(): if faster here)
// the AVX1 rows' constants as table loads (Ivy Bridge issues its vector shuffles on one port only; a broadcast is a
// vmovd and two of them, a sign expansion a broadcast and a pshufb): a scale's 8 int16 lanes 2 s + 1, and an explicit
// 8-bit sign mask's 8 bytes of -1 / +1 (IQ2_S, IQ3_S).  The rows' integer products and sums are unchanged, so are the
// bits.  One thread on a Xeon E5-2697 v2, ns a row and token at 1 / 2 / 4 tokens: IQ2_S -10% / -9% / -8%, IQ3_S
// -3% / -5% / -3%, IQ2_XXS and IQ3_XXS -1% to -3%
alignas(16) int16_t g_c16[16][8];
alignas(64) uint64_t g_sg8[256];
void build_avx1_tabs() {
    for (int c = 0; c < 16; ++c)
        for (int j = 0; j < 8; ++j) g_c16[c][j] = (int16_t) (2 * c + 1);
    for (int m = 0; m < 256; ++m) {
        uint64_t v = 0;
        for (int j = 0; j < 8; ++j) v |= (uint64_t) (((m >> j) & 1) ? 0xFFu : 0x01u) << (8 * j);
        g_sg8[m] = v;
    }
}
void build_ct2x() {
    for (int g = 0; g < 256; ++g)
        for (int i = 0; i < 128; ++i) {
            const uint64_t sg = g_ks64[i];   // (+-1 bytes)
            uint64_t v = 0;
            for (int j = 0; j < 8; ++j) {
                const int gb = (int) ((iq2xxs_grid[g] >> (8 * j)) & 255u);
                const int sb = ((sg >> (8 * j)) & 255u) == 0xFFu ? -gb : gb;
                v |= (uint64_t) (uint8_t) (int8_t) sb << (8 * j);
            }
            g_ct2x[(size_t) g << 7 | (size_t) i] = v;
        }
}

// rows [r0, r1) (out[t][r - r0]) of NT tokens; TY 16 = IQ2_XXS, 22 = IQ2_S, 18 = IQ3_XXS, 21 = IQ3_S.  A pair of
// 32-value chunks a step: grid magnitudes g1 / g2, sign vectors s1 / s2 (-1 / +1), scales c1 / c2 - decoded once - then
// every token: q8 times the signs, vpmaddubsw against the grid, vpmaddwd by the scales, into ggml's 8 int32 lanes
template <int TY, int NT>
IQ_AVX2 void iq_rows_avx2(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0,
                          int r1) {
    const __m256i sub = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const bool gat = TY == 18 ? g_gather18 : TY == 21 ? g_gather21 : false;
    const bool ct = TY == 16 && g_ct16;
    const __m256i k80 = _mm256_set1_epi8((char) 0x80);
    constexpr float K = TY == 18 ? 0.25f : TY == 21 ? 1.0f : 0.125f;
    constexpr size_t BB = TY == 16 ? sizeof(block_iq2_xxs) : TY == 22 ? sizeof(block_iq2_s) :
                          TY == 18 ? sizeof(block_iq3_xxs) : sizeof(block_iq3_s);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * rb;
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = row + (size_t) i * BB;
            __m256i sumi[NT];
            for (int t = 0; t < NT; ++t) sumi[t] = _mm256_setzero_si256();
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            for (int ib = 0; ib < QK_K / 32; ib += 2) {
                __m256i g1, g2, s1, s2, c1, c2;
                if (TY == 16) {   // IQ2_XXS: per chunk a word of 4 grid indices, a word of 4 sign indices + the scale
                    const uint8_t* q = blk + 2 + 8 * ib;
                    const uint32_t a0 = u32(q), a1 = u32(q + 4), b0 = u32(q + 8), b1 = u32(q + 12);
                    if (ct) {   // (g1 / g2 the signed grids; s1 / s2 their 128 x pair sums)
                        g1 = tab4(g_ct2x, (a0 & 255u) << 7 | (a1 & 127u), ((a0 >> 8) & 255u) << 7 | ((a1 >> 7) & 127u),
                                  ((a0 >> 16) & 255u) << 7 | ((a1 >> 14) & 127u), (a0 >> 24) << 7 | ((a1 >> 21) & 127u));
                        g2 = tab4(g_ct2x, (b0 & 255u) << 7 | (b1 & 127u), ((b0 >> 8) & 255u) << 7 | ((b1 >> 7) & 127u),
                                  ((b0 >> 16) & 255u) << 7 | ((b1 >> 14) & 127u), (b0 >> 24) << 7 | ((b1 >> 21) & 127u));
                        s1 = _mm256_maddubs_epi16(k80, g1);
                        s2 = _mm256_maddubs_epi16(k80, g2);
                    } else {
                        g1 = tab4(iq2xxs_grid, a0 & 255u, (a0 >> 8) & 255u, (a0 >> 16) & 255u, a0 >> 24);
                        g2 = tab4(iq2xxs_grid, b0 & 255u, (b0 >> 8) & 255u, (b0 >> 16) & 255u, b0 >> 24);
                        s1 = sgn7t(a1);
                        s2 = sgn7t(b1);
                    }
                    c1 = _mm256_set1_epi16((short) (2 * (a1 >> 28) + 1));
                    c2 = _mm256_set1_epi16((short) (2 * (b1 >> 28) + 1));
                } else if (TY == 22) {   // IQ2_S: 10-bit grid indices (qs | 2 bits of qh), explicit signs, 2 scales a chunk
                    const uint8_t* qs = blk + 2 + 4 * ib;
                    const uint8_t* qh = blk + 2 + QK_K / 4;
                    const uint8_t* sg = blk + 2 + QK_K / 8 + 4 * ib;
                    const uint8_t* scl = blk + 2 + QK_K / 4 + QK_K / 32;
                    const unsigned h0 = qh[ib], h1 = qh[ib + 1];
                    g1 = tab4(iq2s_grid, qs[0] | ((h0 << 8) & 0x300u), qs[1] | ((h0 << 6) & 0x300u), qs[2] | ((h0 << 4) & 0x300u),
                              qs[3] | ((h0 << 2) & 0x300u));
                    g2 = tab4(iq2s_grid, qs[4] | ((h1 << 8) & 0x300u), qs[5] | ((h1 << 6) & 0x300u), qs[6] | ((h1 << 4) & 0x300u),
                              qs[7] | ((h1 << 2) & 0x300u));
                    s1 = sgn32(u32(sg));
                    s2 = sgn32(u32(sg + 4));
                    c1 = sc16(2 * (scl[ib] & 0xf) + 1, 2 * (scl[ib] >> 4) + 1);
                    c2 = sc16(2 * (scl[ib + 1] & 0xf) + 1, 2 * (scl[ib + 1] >> 4) + 1);
                } else if (TY == 18) {   // IQ3_XXS: 8 grid indices a chunk, then the chunks' sign / scale words
                    const uint8_t* q3 = blk + 2 + 8 * ib;
                    const uint8_t* gas = blk + 2 + QK_K / 4 + 4 * ib;
                    if (gat) {
                        g1 = _mm256_i32gather_epi32((const int*) iq3xxs_grid, _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) q3)), 4);
                        g2 = _mm256_i32gather_epi32((const int*) iq3xxs_grid,
                                                    _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) (q3 + 8))), 4);
                    } else {
                        unsigned i1[8], i2[8];
                        for (int k = 0; k < 8; ++k) {
                            i1[k] = q3[k];
                            i2[k] = q3[8 + k];
                        }
                        g1 = tab8(iq3xxs_grid, i1);
                        g2 = tab8(iq3xxs_grid, i2);
                    }
                    const uint32_t a0 = u32(gas), a1 = u32(gas + 4);
                    s1 = sgn7t(a0);
                    s2 = sgn7t(a1);
                    c1 = _mm256_set1_epi16((short) (2 * (a0 >> 28) + 1));
                    c2 = _mm256_set1_epi16((short) (2 * (a1 >> 28) + 1));
                } else {   // IQ3_S: 9-bit grid indices (qs | a bit of qh), explicit signs
                    const uint8_t* qs = blk + 2 + 8 * ib;
                    const uint8_t* qh = blk + 2 + QK_K / 4;
                    const uint8_t* sg = blk + 2 + QK_K / 4 + QK_K / 32 + 4 * ib;
                    const int sc = blk[2 + QK_K / 4 + QK_K / 32 + QK_K / 8 + ib / 2];
                    const unsigned h0 = qh[ib], h1 = qh[ib + 1];
                    if (gat) {
                        const __m256i hb1 = _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int) h0), sub), _mm256_set1_epi32(1)), 8);
                        const __m256i hb2 = _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int) h1), sub), _mm256_set1_epi32(1)), 8);
                        g1 = _mm256_i32gather_epi32((const int*) iq3s_grid,
                                                    _mm256_or_si256(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) qs)), hb1), 4);
                        g2 = _mm256_i32gather_epi32((const int*) iq3s_grid,
                                                    _mm256_or_si256(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) (qs + 8))), hb2), 4);
                    } else {
                        unsigned i1[8], i2[8];
                        for (int k = 0; k < 8; ++k) {
                            i1[k] = qs[k] | (((h0 >> k) & 1u) << 8);
                            i2[k] = qs[8 + k] | (((h1 >> k) & 1u) << 8);
                        }
                        g1 = tab8(iq3s_grid, i1);
                        g2 = tab8(iq3s_grid, i2);
                    }
                    s1 = sgn32(u32(sg));
                    s2 = sgn32(u32(sg + 4));
                    c1 = _mm256_set1_epi16((short) (2 * (sc & 0xf) + 1));
                    c2 = _mm256_set1_epi16((short) (2 * (sc >> 4) + 1));
                }
                if (ct) {
                    for (int t = 0; t < NT; ++t) {
                        const int8_t* q8 = y[t][i].qs + 32 * ib;
                        const __m256i u1 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*) q8), k80);   // (q8 + 128)
                        const __m256i u2 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*) (q8 + 32)), k80);
                        const __m256i d1 = _mm256_sub_epi16(_mm256_maddubs_epi16(u1, g1), s1);
                        const __m256i d2 = _mm256_sub_epi16(_mm256_maddubs_epi16(u2, g2), s2);
                        sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(_mm256_madd_epi16(d1, c1), _mm256_madd_epi16(d2, c2)));
                        IQ_CHAIN(NT > 1, sumi[t]);
                    }
                    continue;
                }
                for (int t = 0; t < NT; ++t) {
                    const int8_t* q8 = y[t][i].qs + 32 * ib;
                    const __m256i d1 = _mm256_maddubs_epi16(g1, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) q8), s1));
                    const __m256i d2 = _mm256_maddubs_epi16(g2, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) (q8 + 32)), s2));
                    sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(_mm256_madd_epi16(d1, c1), _mm256_madd_epi16(d2, c2)));
                    IQ_CHAIN(NT > 1, sumi[t]);
                }
            }
            const float dx = h2f(dh);
            for (int t = 0; t < NT; ++t)
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(sumi[t]), accf[t]);
        }
        for (int t = 0; t < NT; ++t) out[t][r - r0] = K * hsum_ggml(accf[t]);
    }
}

// ---- IQ2_XXS re-coded at 4 bits a weight (the CPU lane's hottest experts, iq_cpu_q4x_*).  Every IQ2_XXS weight is
// one of six values (a grid byte 8, 25 or 43 with its sign), so a nibble holds it: codes 0-2 = +8 / +25 / +43, 3-5 =
// their negatives.  A row of n values: its blocks' codes (128 bytes a block: 32-byte pairs of chunks, the low nibble
// of byte w weight w of the pair's first chunk, the high nibble of its second), then the chunks' scales 2 s + 1 (8
// bytes a block), then the blocks' F16 d, padded to 32 bytes.  The rows are a nibble mask and a byte shuffle a 32
// values where the grid form is ~60 instructions a 64 (index fields, table loads, sign lookups), then the same per-
// token step as the one-table form ((q8 + 128) x signed value less 128 x the value's pair sums): the same exact int32
// lanes, the same float steps - ggml-cpu's dot to the bit (q4x_check), at twice the bytes.
size_t q4x_row_bytes(int n) {
    const size_t nb = (size_t) n / QK_K;
    return (nb * (128 + 8 + 2) + 31) & ~(size_t) 31;
}
// a grid entry's 8 magnitude codes (0-2, a byte each), a sign index's 8 sign offsets (3 where the weight is negative)
alignas(64) uint64_t g_q4m[256], g_q4s[128];
void build_q4x() {
    for (int g = 0; g < 256; ++g) {
        uint64_t v = 0;
        for (int j = 0; j < 8; ++j) {
            const int gb = (int) ((iq2xxs_grid[g] >> (8 * j)) & 255u);
            v |= (uint64_t) (gb == 0x08 ? 0 : gb == 0x19 ? 1 : 2) << (8 * j);
        }
        g_q4m[g] = v;
    }
    for (int i = 0; i < 128; ++i) {
        uint64_t v = 0;
        for (int j = 0; j < 8; ++j)
            if ((ksigns_iq2xs[i] >> j) & 1) v |= (uint64_t) 3 << (8 * j);
        g_q4s[i] = v;
    }
}
void q4x_convert_row(const uint8_t* src, int n, uint8_t* dst) {
    static std::once_flag once;
    std::call_once(once, build_q4x);
    const int nb = n / QK_K;
    int8_t* sc = (int8_t*) (dst + (size_t) nb * 128);
    uint8_t* dd = dst + (size_t) nb * (128 + 8);
    const size_t end = (size_t) nb * (128 + 8 + 2);
    std::memset(dst + end, 0, q4x_row_bytes(n) - end);
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = src + (size_t) i * sizeof(block_iq2_xxs);
        std::memcpy(dd + 2 * i, blk, 2);
        for (int ib = 0; ib < QK_K / 32; ib += 2) {   // (a pair of chunks: 32 bytes, the second chunk's codes high)
            const uint8_t* q = blk + 2 + 8 * ib;
            const uint32_t a0 = u32(q), a1 = u32(q + 4), b0 = u32(q + 8), b1 = u32(q + 12);
            sc[i * 8 + ib] = (int8_t) (2 * (a1 >> 28) + 1);
            sc[i * 8 + ib + 1] = (int8_t) (2 * (b1 >> 28) + 1);
            for (int k = 0; k < 4; ++k) {   // (8 weights: codes 0-5 a byte, added without carries)
                const uint64_t lo = g_q4m[(a0 >> (8 * k)) & 255u] + g_q4s[(a1 >> (7 * k)) & 127u];
                const uint64_t hi = g_q4m[(b0 >> (8 * k)) & 255u] + g_q4s[(b1 >> (7 * k)) & 127u];
                const uint64_t v = lo | (hi << 4);
                std::memcpy(dst + (size_t) i * 128 + (size_t) (ib / 2) * 32 + 8 * (size_t) k, &v, 8);
            }
        }
    }
}
bool q4x_grid_ok() {   // (every IQ2_XXS grid byte one of 8, 25, 43: the codes' premise)
    for (int g = 0; g < 256; ++g)
        for (int j = 0; j < 8; ++j) {
            const int b = (int) ((iq2xxs_grid[g] >> (8 * j)) & 255u);
            if (b != 0x08 && b != 0x19 && b != 0x2b) return false;
        }
    return true;
}
// Pack the activations once per pass. The inner loop can then stream
// contiguous vectors without keeping seven or eight Q8 row pointers live.
template <int NT>
struct alignas(32) IqChunk { __m256i q[NT]; };
static std::atomic<uint64_t> g_lane_pack_epoch{1};
static inline uint64_t lane_pack_stamp(const void* row, int nb) {
    uint64_t v;
    std::memcpy(&v, kc::iq_few::packed_qs(row, nb) + (size_t) nb * QK_K, 8);
    return v;
}

template <int NT>
IQ_AVX2 const IqChunk<NT>* iq_pack_chunks(const block_q8_K* const* y, int nb, __m256i bias) {
    thread_local std::vector<IqChunk<NT>> buf;
    buf.resize((size_t) nb * 8);
    for (int i = 0; i < nb; ++i)
        for (int j = 0; j < 8; ++j)
            for (int t = 0; t < NT; ++t) {
                const __m256i q = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + j * 32));
                buf[i * 8 + j].q[t] = _mm256_xor_si256(bias, q);
            }
    return buf.data();
}

// The two positive byte scales (1..31) apply to 16 weights each. Broadcast
// both at once, then select byte 0 or 1 and zero the high byte of every word.
IQ_AVX2 inline __m256i sc16pack(const int8_t* sc) {
    int16_t v;
    std::memcpy(&v, sc, sizeof v);
    const __m256i select = _mm256_set_m128i(_mm_set1_epi16((short) 0x8001), _mm_set1_epi16((short) 0x8000));
    return _mm256_shuffle_epi8(_mm256_set1_epi16(v), select);
}

// A wide pass has room for eight integer sums and one shared correction on AVX2.
// Bias Q8 once per call, contiguous across tokens. Subtract the bias after the
// block instead of at every pair: 2 * 255 * 43 fits int16, all scaled sums fit
// int32. The eight float lanes and their block-by-block FMA order are unchanged.
template <int NT, int NS>
IQ_AVX2 void q4_wide_rows(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0,
                          int r1) {
    const __m256i k80 = _mm256_set1_epi8((char) 0x80), mask = _mm256_set1_epi8(15);
    const __m256i tbl = _mm256_broadcastsi128_si256(_mm_setr_epi8(8, 25, 43, -8, -25, -43, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
    const auto* buf = iq_pack_chunks<NT>(y, nb, k80);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * rb;
        const int8_t* sc = (const int8_t*) (row + (size_t) nb * 128);
        const uint8_t* dd = row + (size_t) nb * (128 + NS);
        __m256 accf[NT] = {};
        for (int i = 0; i < nb; ++i) {
            __m256i sumi[NT] = {};
            __m256i bias = _mm256_setzero_si256();
            for (int p = 0; p < 4; ++p) {
                __m256i x = _mm256_loadu_si256((const __m256i*) (row + (size_t) i * 128 + 32 * p));
                for (int j = 0; j < 2; ++j) {
                    const __m256i v = _mm256_shuffle_epi8(tbl, _mm256_and_si256(x, mask));
                    x = _mm256_srli_epi16(x, 4);
                    const int k = i * 8 + 2 * p + j;
                    const __m256i c = NS == 8 ? _mm256_set1_epi16(sc[k]) : sc16pack(sc + 2 * k);
                    bias = _mm256_add_epi32(bias, _mm256_madd_epi16(_mm256_maddubs_epi16(k80, v), c));
                    for (int t = 0; t < NT; ++t) {
                        const __m256i d = _mm256_maddubs_epi16(buf[k].q[t], v);
                        sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(d, c));
                        IQ_CHAIN(NT > 1, sumi[t]);
                    }
                }
            }
            uint16_t dh;
            std::memcpy(&dh, dd + 2 * i, 2);
            const float dx = h2f(dh);
            for (int t = 0; t < NT; ++t) {
                const __m256i dot = _mm256_sub_epi32(sumi[t], bias);
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(dot), accf[t]);
            }
        }
        for (int t = 0; t < NT; ++t) out[t][r - r0] = 0.125f * hsum_ggml(accf[t]);
    }
}

// Keep short calls and any remainder on the original six-token dispatcher.
// For raw IQ1_S / IQ2_XS and the second-generation AVX2 Q4X form the
// wider loop only paid off consistently when it saved a pass (e.g. not 9..12).
bool iq_wide_enabled(int nt, bool require_fewer_passes = false) {
    if (nt <= 6 || (require_fewer_passes && (nt - 1) / 8 == (nt - 1) / 6)) return false;
    static const bool enabled = [] {
        const char* v = std::getenv("DS4_IQ_NT8");
        return !v || std::atoi(v) != 0;
    }();
    return enabled;
}

template <auto Rows7, auto Rows8, auto ShortRows>
void iq_wide_passes(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    while (nt >= 7) {
        const block_q8_K* y[8];
        const int count = std::min(nt, 8);
        for (int t = 0; t < count; ++t) y[t] = (const block_q8_K*) act[t];
        if (count == 8) Rows8(w, rb, n / QK_K, y, out, r0, r1);
        else Rows7(w, rb, n / QK_K, y, out, r0, r1);
        act += count;
        out += count;
        nt -= count;
    }
    if (nt) ShortRows(w, rb, n, act, nt, out, r0, r1);
}

// DS4_Q4X_FAST=1 / MAYA_DS4_Q4X_FAST=1 (off by default): AVX2 decode rows (1-4 tokens) for the recode cache's two
// 4-bit forms, q4x and q4x16 (q4_fast_rows below) - the same integer sums and the same F32 steps in the same order,
// bit for bit.  The normal bit checks and CPU selection still apply; AVX-512 CPUs keep their rows unless DS4_IQ_AVX2.
bool q4x_fast() {
    static const bool on = [] {
        const char* v = std::getenv("MAYA_DS4_Q4X_FAST");
        if (!v) v = std::getenv("DS4_Q4X_FAST");
        if (!v || !std::atoi(v) || !isa().f16c) return false;
        const char* avx2 = std::getenv("DS4_IQ_AVX2");
        return !isa().x512 || (avx2 && std::atoi(avx2));
    }();
    return on;
}

// q4x / q4x16: prefetch the next row's separate scale stream, and the codes five blocks ahead. As in the
// short q4x16 rows, sign the weight by q8 (even |-128| x 43 twice fits int16). Unroll the four pairs so
// independent shuffles and products can overlap. Keep ggml's eight lanes, one FMA per block and one hsum.
template <int NT, int NS>
IQ_AVX2 void q4_fast_rows(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out,
                          int r0, int r1) {
    const __m256i tbl = _mm256_broadcastsi128_si256(_mm_setr_epi8(8, 25, 43, -8, -25, -43, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
    const __m256i mask = _mm256_set1_epi8(15);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * rb;
        const uint8_t* dd = row + nb * (128 + NS);
        __m256 acc[NT] = {};
        if (r + 1 < r1)
            for (size_t k = nb * 128; k < rb; k += 64) _mm_prefetch((const char*) row + rb + k, _MM_HINT_T0);
        for (int i = 0; i < nb; ++i) {
            if (r + 1 < r1 && nb >= 5) {   // (both lines within these two rows, even at the last block)
                const char* ahead = (const char*) row + 128 * (i + 5);
                _mm_prefetch(ahead, _MM_HINT_T0);
                _mm_prefetch(ahead + 64, _MM_HINT_T0);
            }
            const int8_t* sc = (const int8_t*) (row + nb * 128 + i * NS);
            __m256i sum[NT] = {};
#if defined(__GNUC__)
#pragma GCC unroll 4
#endif
            for (int p = 0; p < 4; ++p) {
                const __m256i x = _mm256_loadu_si256((const __m256i*) (row + i * 128 + p * 32));
                for (int h = 0; h < 2; ++h) {
                    const int j = p * 2 + h;
                    const __m256i code = _mm256_and_si256(h ? _mm256_srli_epi16(x, 4) : x, mask);
                    const __m256i v = _mm256_shuffle_epi8(tbl, code);
                    const __m256i c = NS == 8 ? _mm256_set1_epi16(sc[j]) : sc16pack(sc + 2 * j);
                    for (int t = 0; t < NT; ++t) {
                        const __m256i q = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + j * 32));
                        const __m256i d = _mm256_maddubs_epi16(_mm256_abs_epi8(q), _mm256_sign_epi8(v, q));
                        sum[t] = _mm256_add_epi32(sum[t], _mm256_madd_epi16(d, c));
                        IQ_CHAIN(NT > 1, sum[t]);
                    }
                }
            }
            uint16_t dh;
            std::memcpy(&dh, dd + 2 * i, 2);
            const float dx = h2f(dh);
            for (int t = 0; t < NT; ++t)
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(sum[t]), acc[t]);
        }
        for (int t = 0; t < NT; ++t) out[t][r - r0] = 0.125f * hsum_ggml(acc[t]);
    }
}

template <int NT>
IQ_AVX2 void q4x_rows_avx2(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0,
                           int r1) {
    if constexpr (NT <= 4)
        if (q4x_fast()) return q4_fast_rows<NT, 8>(w, rb, nb, y, out, r0, r1);
    if constexpr (NT > 6) return q4_wide_rows<NT, 8>(w, rb, nb, y, out, r0, r1);
    const __m256i k80 = _mm256_set1_epi8((char) 0x80), k0f = _mm256_set1_epi8(0x0F);
    const __m256i tbl = _mm256_setr_epi8(8, 25, 43, -8, -25, -43, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,   //
                                         8, 25, 43, -8, -25, -43, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * rb;
        const int8_t* sc = (const int8_t*) (row + (size_t) nb * 128);
        const uint8_t* dd = row + (size_t) nb * (128 + 8);
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            if (i + 2 < nb) {
                _mm_prefetch((const char*) (row + (size_t) (i + 2) * 128), _MM_HINT_T0);
                _mm_prefetch((const char*) (row + (size_t) (i + 2) * 128 + 64), _MM_HINT_T0);
            }
            __m256i sumi[NT];
            for (int t = 0; t < NT; ++t) sumi[t] = _mm256_setzero_si256();
            for (int p = 0; p < 4; ++p) {
                const __m256i x = _mm256_loadu_si256((const __m256i*) (row + (size_t) i * 128 + 32 * p));
                const __m256i v1 = _mm256_shuffle_epi8(tbl, _mm256_and_si256(x, k0f));
                const __m256i v2 = _mm256_shuffle_epi8(tbl, _mm256_and_si256(_mm256_srli_epi16(x, 4), k0f));
                const __m256i s1 = _mm256_maddubs_epi16(k80, v1), s2 = _mm256_maddubs_epi16(k80, v2);
                const __m256i c1 = _mm256_set1_epi16((short) sc[i * 8 + 2 * p]);
                const __m256i c2 = _mm256_set1_epi16((short) sc[i * 8 + 2 * p + 1]);
                for (int t = 0; t < NT; ++t) {
                    const int8_t* q8 = y[t][i].qs + 64 * p;
                    const __m256i u1 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*) q8), k80);   // (q8 + 128)
                    const __m256i u2 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*) (q8 + 32)), k80);
                    const __m256i d1 = _mm256_sub_epi16(_mm256_maddubs_epi16(u1, v1), s1);
                    const __m256i d2 = _mm256_sub_epi16(_mm256_maddubs_epi16(u2, v2), s2);
                    sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(_mm256_madd_epi16(d1, c1), _mm256_madd_epi16(d2, c2)));
                    IQ_CHAIN(NT > 1, sumi[t]);
                }
            }
            uint16_t dh;
            std::memcpy(&dh, dd + 2 * i, 2);
            const float dx = h2f(dh);
            for (int t = 0; t < NT; ++t)
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(sumi[t]), accf[t]);
        }
        for (int t = 0; t < NT; ++t) out[t][r - r0] = 0.125f * hsum_ggml(accf[t]);
    }
}
// the form's second-generation rows (maya/kernels/cpu/iq3v_rows.hpp) iq_cpu_q4x_ok took: 0 the rows above
int g_q4xv = 0;
// out[t][r - r0] for rows [r0, r1) of the form (rb = q4x_row_bytes(n)), up to 6 tokens a pass
void q4x_short_rows(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    if (g_q4xv > 0) return kc::iq3v::rows_q4x(g_q4xv, w, rb, n, act, nt, out, r0, r1);
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt; t0 += 6) {
        const block_q8_K* y[6];
        float* o[6];
        const int c = nt - t0 < 6 ? nt - t0 : 6;
        for (int t = 0; t < c; ++t) {
            y[t] = (const block_q8_K*) act[t0 + t];
            o[t] = out[t0 + t];
        }
        switch (c) {
            case 1: q4x_rows_avx2<1>(w, rb, nb, y, o, r0, r1); break;
            case 2: q4x_rows_avx2<2>(w, rb, nb, y, o, r0, r1); break;
            case 3: q4x_rows_avx2<3>(w, rb, nb, y, o, r0, r1); break;
            case 4: q4x_rows_avx2<4>(w, rb, nb, y, o, r0, r1); break;
            case 5: q4x_rows_avx2<5>(w, rb, nb, y, o, r0, r1); break;
            default: q4x_rows_avx2<6>(w, rb, nb, y, o, r0, r1); break;
        }
    }
}

void q4x_rows_n(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    // Both AVX2 forms split at six. Leave the VNNI and AVX-512 choices alone.
    if (g_q4xv <= 1 && iq_wide_enabled(nt, g_q4xv == 1))
        return iq_wide_passes<q4x_rows_avx2<7>, q4x_rows_avx2<8>, q4x_short_rows>(
            w, rb, n, act, nt, out, r0, r1);
    q4x_short_rows(w, rb, n, act, nt, out, r0, r1);
}

// ---- IQ2_XS / IQ2_S re-coded at 4 bits a weight (q4x16, iq_cpu_q4x16_*).  Their grids hold IQ2_XXS's three
// magnitudes (8, 25, 43: q4x16_grid_ok) with a sign each, and ggml-cpu's dots end in the same 0.125 x hsum of the
// same fmadd steps, so q4x's codes and rows carry over; the one difference is two scales a 32-value chunk (2 s + 1
// for each 16 values, int16 lanes 0-7 / 8-15 of the chunk's products: sc16).  A row of n values: the codes as q4x's
// (128 bytes a block: 32-byte pairs of chunks, chunk 2 p low nibbles, 2 p + 1 high), then the scales (16 bytes a
// block: chunk c's first 16 values at 2 c, its last 16 at 2 c + 1), then the blocks' F16 d, padded to 32 bytes.
size_t q4x16_row_bytes(int n) {
    const size_t nb = (size_t) n / QK_K;
    return (nb * (128 + 16 + 2) + 31) & ~(size_t) 31;
}
// a grid entry's 8 magnitude codes (0-2, a byte each) for IQ2_XS's 512 and IQ2_S's 1024 entries; an 8-bit sign mask's
// 8 sign offsets (3 where the weight is negative: bit j the sign of weight j, ksigns_iq2xs's and IQ2_S's explicit bits)
alignas(64) uint64_t g_q16m_xs[512], g_q16m_s[1024], g_q16s[256];
uint64_t q4x16_codes(uint64_t grid) {
    uint64_t v = 0;
    for (int j = 0; j < 8; ++j) {
        const int gb = (int) ((grid >> (8 * j)) & 255u);
        v |= (uint64_t) (gb == 0x08 ? 0 : gb == 0x19 ? 1 : 2) << (8 * j);
    }
    return v;
}
void build_q4x16() {
    for (int g = 0; g < 512; ++g) g_q16m_xs[g] = q4x16_codes(iq2xs_grid[g]);
    for (int g = 0; g < 1024; ++g) g_q16m_s[g] = q4x16_codes(iq2s_grid[g]);
    for (int m = 0; m < 256; ++m) {
        uint64_t v = 0;
        for (int j = 0; j < 8; ++j)
            if ((m >> j) & 1) v |= (uint64_t) 3 << (8 * j);
        g_q16s[m] = v;
    }
}
// a row of IQ2_XS or IQ2_S (`type`) into the form
void q4x16_convert_row(int type, const uint8_t* src, int n, uint8_t* dst) {
    static std::once_flag once;
    std::call_once(once, build_q4x16);
    const int nb = n / QK_K;
    int8_t* sc = (int8_t*) (dst + (size_t) nb * 128);
    uint8_t* dd = dst + (size_t) nb * (128 + 16);
    const size_t end = (size_t) nb * (128 + 16 + 2);
    std::memset(dst + end, 0, q4x16_row_bytes(n) - end);
    const bool xs = type == GGML_TYPE_IQ2_XS;
    const size_t bb = xs ? sizeof(block_iq2_xs) : sizeof(block_iq2_s);
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = src + (size_t) i * bb;
        std::memcpy(dd + 2 * i, blk, 2);
        uint64_t code[QK_K / 32][4];   // chunk ib's 8-weight groups: codes 0-5 a byte (magnitude + sign, no carries)
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            unsigned s;
            if (xs) {   // IQ2_XS: per 8 weights a uint16 of a 9-bit grid index and a 7-bit sign index; a scale byte a chunk
                const uint8_t* qs = blk + 2 + 8 * ib;
                for (int k = 0; k < 4; ++k) {
                    uint16_t q;
                    std::memcpy(&q, qs + 2 * k, 2);
                    code[ib][k] = g_q16m_xs[q & 511u] + g_q16s[ksigns_iq2xs[q >> 9]];
                }
                s = blk[2 + QK_K / 4 + ib];
            } else {   // IQ2_S: 10-bit grid indices (qs | 2 bits of qh), 32 explicit sign bits a chunk, a scale byte a chunk
                const uint8_t* qs = blk + 2 + 4 * ib;
                const unsigned h = blk[2 + QK_K / 4 + ib];
                const uint8_t* sg = blk + 2 + QK_K / 8 + 4 * ib;
                for (int k = 0; k < 4; ++k) code[ib][k] = g_q16m_s[qs[k] | ((h << (8 - 2 * k)) & 0x300u)] + g_q16s[sg[k]];
                s = blk[2 + QK_K / 4 + QK_K / 32 + ib];
            }
            sc[i * 16 + 2 * ib] = (int8_t) (2 * (s & 0xf) + 1);   // (values 0-15 of the chunk)
            sc[i * 16 + 2 * ib + 1] = (int8_t) (2 * (s >> 4) + 1);   // (values 16-31)
        }
        for (int p = 0; p < 4; ++p)
            for (int k = 0; k < 4; ++k) {
                const uint64_t v = code[2 * p][k] | (code[2 * p + 1][k] << 4);
                std::memcpy(dst + (size_t) i * 128 + 32 * (size_t) p + 8 * (size_t) k, &v, 8);
            }
    }
}
bool q4x16_grid_ok(int type) {   // (every grid byte of the type one of 8, 25, 43: the codes' premise)
    const bool xs = type == GGML_TYPE_IQ2_XS;
    const uint64_t* grid = xs ? iq2xs_grid : iq2s_grid;
    const int ng = xs ? 512 : 1024;
    for (int g = 0; g < ng; ++g)
        for (int j = 0; j < 8; ++j) {
            const int b = (int) ((grid[g] >> (8 * j)) & 255u);
            if (b != 0x08 && b != 0x19 && b != 0x2b) return false;
        }
    return true;
}
template <int NT>
IQ_AVX2 void q4x16_rows_avx2(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0,
                             int r1) {
    if constexpr (NT <= 4)
        if (q4x_fast()) return q4_fast_rows<NT, 16>(w, rb, nb, y, out, r0, r1);
    // With few tokens, move the activation sign onto the weight instead of
    // correcting a +128 bias. abs(-128) is 128 as an unsigned byte and the
    // signed weights are at most 43, so even the largest pair fits in int16.
    // From four tokens on, share the bias correction across the whole pass.
    if constexpr (NT >= 4) return q4_wide_rows<NT, 16>(w, rb, nb, y, out, r0, r1);
    const __m256i k0f = _mm256_set1_epi8(0x0F);
    const __m256i tbl = _mm256_setr_epi8(8, 25, 43, -8, -25, -43, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,   //
                                         8, 25, 43, -8, -25, -43, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * rb;
        const int8_t* sc = (const int8_t*) (row + (size_t) nb * 128);
        const uint8_t* dd = row + (size_t) nb * (128 + 16);
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            if (i + 2 < nb) {
                _mm_prefetch((const char*) (row + (size_t) (i + 2) * 128), _MM_HINT_T0);
                _mm_prefetch((const char*) (row + (size_t) (i + 2) * 128 + 64), _MM_HINT_T0);
            }
            __m256i sumi[NT];
            for (int t = 0; t < NT; ++t) sumi[t] = _mm256_setzero_si256();
            for (int p = 0; p < 4; ++p) {
                const __m256i x = _mm256_loadu_si256((const __m256i*) (row + (size_t) i * 128 + 32 * p));
                const __m256i v1 = _mm256_shuffle_epi8(tbl, _mm256_and_si256(x, k0f));
                const __m256i v2 = _mm256_shuffle_epi8(tbl, _mm256_and_si256(_mm256_srli_epi16(x, 4), k0f));
                const int8_t* cs = sc + i * 16 + 4 * p;
                const __m256i c1 = sc16pack(cs);   // (chunk 2 p: values 0-15, 16-31)
                const __m256i c2 = sc16pack(cs + 2);   // (chunk 2 p + 1)
                for (int t = 0; t < NT; ++t) {
                    const int8_t* q8 = y[t][i].qs + 64 * p;
                    const __m256i q1 = _mm256_loadu_si256((const __m256i*) q8);
                    const __m256i q2 = _mm256_loadu_si256((const __m256i*) (q8 + 32));
                    const __m256i d1 = _mm256_maddubs_epi16(_mm256_abs_epi8(q1), _mm256_sign_epi8(v1, q1));
                    const __m256i d2 = _mm256_maddubs_epi16(_mm256_abs_epi8(q2), _mm256_sign_epi8(v2, q2));
                    sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(_mm256_madd_epi16(d1, c1), _mm256_madd_epi16(d2, c2)));
                    IQ_CHAIN(NT > 1, sumi[t]);
                }
            }
            uint16_t dh;
            std::memcpy(&dh, dd + 2 * i, 2);
            const float dx = h2f(dh);
            for (int t = 0; t < NT; ++t)
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(sumi[t]), accf[t]);
        }
        for (int t = 0; t < NT; ++t) out[t][r - r0] = 0.125f * hsum_ggml(accf[t]);
    }
}
// out[t][r - r0] for rows [r0, r1) of the form (rb = q4x16_row_bytes(n)), up to 6 tokens a pass
void q4x16_short_rows(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt; t0 += 6) {
        const block_q8_K* y[6];
        float* o[6];
        const int c = nt - t0 < 6 ? nt - t0 : 6;
        for (int t = 0; t < c; ++t) {
            y[t] = (const block_q8_K*) act[t0 + t];
            o[t] = out[t0 + t];
        }
        switch (c) {
            case 1: q4x16_rows_avx2<1>(w, rb, nb, y, o, r0, r1); break;
            case 2: q4x16_rows_avx2<2>(w, rb, nb, y, o, r0, r1); break;
            case 3: q4x16_rows_avx2<3>(w, rb, nb, y, o, r0, r1); break;
            case 4: q4x16_rows_avx2<4>(w, rb, nb, y, o, r0, r1); break;
            case 5: q4x16_rows_avx2<5>(w, rb, nb, y, o, r0, r1); break;
            default: q4x16_rows_avx2<6>(w, rb, nb, y, o, r0, r1); break;
        }
    }
}

void q4x16_rows_n(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    if (iq_wide_enabled(nt))
        return iq_wide_passes<q4x16_rows_avx2<7>, q4x16_rows_avx2<8>, q4x16_short_rows>(
            w, rb, n, act, nt, out, r0, r1);
    q4x16_short_rows(w, rb, n, act, nt, out, r0, r1);
}

// ---- iq_rows_avx2's rows for a CPU with AVX but not AVX2 (Sandy / Ivy Bridge): each 32-value chunk as two 128-bit
// halves.
// ggml-cpu's AVX dots for these types (built where AVX2 is not) sum the same exact int32 lanes - lanes 0-3 a chunk's
// first 16 values, 4-7 its last 16 - then per block accumf + (d_x d_y) x lanes as a multiply and an add (no FMA on
// these CPUs) and hsum_float_8; here likewise, with each chunk pair decoded once for every token of the call.  Checked
// against ggml-cpu's own dot (own_check) like the AVX2 rows; taken from the call's token count where they time faster
IQ_AVX1 inline float hsum_ggml1(__m256 x) {   // ggml's hsum_float_8 (AVX), the same additions in the same order
    __m128 r = _mm256_extractf128_ps(x, 1);
    r = _mm_add_ps(r, _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}
IQ_AVX1 inline __m128i tab2(const uint64_t* t, unsigned a, unsigned b) {   // qwords t[a] t[b]
    return _mm_set_epi64x((long long) t[b], (long long) t[a]);
}
IQ_AVX1 inline __m128i tab4d(const uint32_t* t, const unsigned* i) {   // dwords t[i[0]] .. t[i[3]]
    return _mm_set_epi32((int) t[i[3]], (int) t[i[2]], (int) t[i[1]], (int) t[i[0]]);
}
IQ_AVX1 inline __m128i c16v(unsigned c) {   // 8 int16 lanes 2 c + 1 (c 0-15)
    return _mm_load_si128((const __m128i*) g_c16[c]);
}
IQ_AVX1 inline __m128i sg16v(uint32_t m) {   // 16 explicit sign bits (the low 16 of m) -> 16 bytes of -1 / +1
    return tab2(g_sg8, m & 255u, (m >> 8) & 255u);
}
template <int TY, int NT>
IQ_AVX1 void iq_rows_avx1(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0,
                          int r1) {
    const bool ct = TY == 16 && g_ct16;
    const __m128i k80 = _mm_set1_epi8((char) 0x80);
    constexpr float K = TY == 18 ? 0.25f : TY == 21 ? 1.0f : 0.125f;
    constexpr size_t BB = TY == 16 ? sizeof(block_iq2_xxs) : TY == 22 ? sizeof(block_iq2_s) :
                          TY == 18 ? sizeof(block_iq3_xxs) : sizeof(block_iq3_s);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * rb;
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = row + (size_t) i * BB;
            __m128i sl[NT], sh[NT];   // (a block's int32 lanes 0-3 / 4-7)
            for (int t = 0; t < NT; ++t) sl[t] = sh[t] = _mm_setzero_si128();
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            for (int ib = 0; ib < QK_K / 32; ib += 2) {
                __m128i g1l, g1h, g2l, g2h, s1l, s1h, s2l, s2h, c1l, c1h, c2l, c2h;
                if (TY == 16) {   // IQ2_XXS
                    const uint8_t* q = blk + 2 + 8 * ib;
                    const uint32_t a0 = u32(q), a1 = u32(q + 4), b0 = u32(q + 8), b1 = u32(q + 12);
                    if (ct) {   // (the signed grids from one table; s the 128 x pair sums, as the AVX2 rows)
                        g1l = tab2(g_ct2x, (a0 & 255u) << 7 | (a1 & 127u), ((a0 >> 8) & 255u) << 7 | ((a1 >> 7) & 127u));
                        g1h = tab2(g_ct2x, ((a0 >> 16) & 255u) << 7 | ((a1 >> 14) & 127u), (a0 >> 24) << 7 | ((a1 >> 21) & 127u));
                        g2l = tab2(g_ct2x, (b0 & 255u) << 7 | (b1 & 127u), ((b0 >> 8) & 255u) << 7 | ((b1 >> 7) & 127u));
                        g2h = tab2(g_ct2x, ((b0 >> 16) & 255u) << 7 | ((b1 >> 14) & 127u), (b0 >> 24) << 7 | ((b1 >> 21) & 127u));
                        s1l = _mm_maddubs_epi16(k80, g1l);
                        s1h = _mm_maddubs_epi16(k80, g1h);
                        s2l = _mm_maddubs_epi16(k80, g2l);
                        s2h = _mm_maddubs_epi16(k80, g2h);
                    } else {
                        g1l = tab2(iq2xxs_grid, a0 & 255u, (a0 >> 8) & 255u);
                        g1h = tab2(iq2xxs_grid, (a0 >> 16) & 255u, a0 >> 24);
                        g2l = tab2(iq2xxs_grid, b0 & 255u, (b0 >> 8) & 255u);
                        g2h = tab2(iq2xxs_grid, (b0 >> 16) & 255u, b0 >> 24);
                        s1l = tab2(g_ks64, a1 & 127u, (a1 >> 7) & 127u);
                        s1h = tab2(g_ks64, (a1 >> 14) & 127u, (a1 >> 21) & 127u);
                        s2l = tab2(g_ks64, b1 & 127u, (b1 >> 7) & 127u);
                        s2h = tab2(g_ks64, (b1 >> 14) & 127u, (b1 >> 21) & 127u);
                    }
                    c1l = c1h = c16v(a1 >> 28);
                    c2l = c2h = c16v(b1 >> 28);
                } else if (TY == 22) {   // IQ2_S: 10-bit grid indices, explicit signs, a scale a 16 values
                    const uint8_t* qs = blk + 2 + 4 * ib;
                    const uint8_t* qh = blk + 2 + QK_K / 4;
                    const uint8_t* sg = blk + 2 + QK_K / 8 + 4 * ib;
                    const uint8_t* scl = blk + 2 + QK_K / 4 + QK_K / 32;
                    const unsigned h0 = qh[ib], h1 = qh[ib + 1];
                    g1l = tab2(iq2s_grid, qs[0] | ((h0 << 8) & 0x300u), qs[1] | ((h0 << 6) & 0x300u));
                    g1h = tab2(iq2s_grid, qs[2] | ((h0 << 4) & 0x300u), qs[3] | ((h0 << 2) & 0x300u));
                    g2l = tab2(iq2s_grid, qs[4] | ((h1 << 8) & 0x300u), qs[5] | ((h1 << 6) & 0x300u));
                    g2h = tab2(iq2s_grid, qs[6] | ((h1 << 4) & 0x300u), qs[7] | ((h1 << 2) & 0x300u));
                    const uint32_t m1 = u32(sg), m2 = u32(sg + 4);
                    s1l = sg16v(m1);
                    s1h = sg16v(m1 >> 16);
                    s2l = sg16v(m2);
                    s2h = sg16v(m2 >> 16);
                    c1l = c16v(scl[ib] & 0xfu);
                    c1h = c16v(scl[ib] >> 4);
                    c2l = c16v(scl[ib + 1] & 0xfu);
                    c2h = c16v(scl[ib + 1] >> 4);
                } else if (TY == 18) {   // IQ3_XXS: 8 grid indices a chunk, then the chunks' sign / scale words
                    const uint8_t* q3 = blk + 2 + 8 * ib;
                    const uint8_t* gas = blk + 2 + QK_K / 4 + 4 * ib;
                    unsigned ix[16];
                    for (int k = 0; k < 16; ++k) ix[k] = q3[k];
                    g1l = tab4d(iq3xxs_grid, ix);
                    g1h = tab4d(iq3xxs_grid, ix + 4);
                    g2l = tab4d(iq3xxs_grid, ix + 8);
                    g2h = tab4d(iq3xxs_grid, ix + 12);
                    const uint32_t a0 = u32(gas), a1 = u32(gas + 4);
                    s1l = tab2(g_ks64, a0 & 127u, (a0 >> 7) & 127u);
                    s1h = tab2(g_ks64, (a0 >> 14) & 127u, (a0 >> 21) & 127u);
                    s2l = tab2(g_ks64, a1 & 127u, (a1 >> 7) & 127u);
                    s2h = tab2(g_ks64, (a1 >> 14) & 127u, (a1 >> 21) & 127u);
                    c1l = c1h = c16v(a0 >> 28);
                    c2l = c2h = c16v(a1 >> 28);
                } else {   // IQ3_S: 9-bit grid indices (qs | a bit of qh), explicit signs
                    const uint8_t* qs = blk + 2 + 8 * ib;
                    const uint8_t* qh = blk + 2 + QK_K / 4;
                    const uint8_t* sg = blk + 2 + QK_K / 4 + QK_K / 32 + 4 * ib;
                    const int sc = blk[2 + QK_K / 4 + QK_K / 32 + QK_K / 8 + ib / 2];
                    const unsigned h0 = qh[ib], h1 = qh[ib + 1];
                    unsigned ix[16];
                    for (int k = 0; k < 8; ++k) {
                        ix[k] = qs[k] | (((h0 >> k) & 1u) << 8);
                        ix[8 + k] = qs[8 + k] | (((h1 >> k) & 1u) << 8);
                    }
                    g1l = tab4d(iq3s_grid, ix);
                    g1h = tab4d(iq3s_grid, ix + 4);
                    g2l = tab4d(iq3s_grid, ix + 8);
                    g2h = tab4d(iq3s_grid, ix + 12);
                    const uint32_t m1 = u32(sg), m2 = u32(sg + 4);
                    s1l = sg16v(m1);
                    s1h = sg16v(m1 >> 16);
                    s2l = sg16v(m2);
                    s2h = sg16v(m2 >> 16);
                    c1l = c1h = c16v((unsigned) sc & 0xfu);
                    c2l = c2h = c16v((unsigned) sc >> 4);
                }
                for (int t = 0; t < NT; ++t) {
                    const int8_t* q8 = y[t][i].qs + 32 * ib;
                    const __m128i q0 = _mm_loadu_si128((const __m128i*) q8), q1 = _mm_loadu_si128((const __m128i*) (q8 + 16));
                    const __m128i q2 = _mm_loadu_si128((const __m128i*) (q8 + 32)), q3 = _mm_loadu_si128((const __m128i*) (q8 + 48));
                    __m128i d1l, d1h, d2l, d2h;
                    if (ct) {   // ((q8 + 128) x signed grid less 128 x the grid's pair sums)
                        d1l = _mm_sub_epi16(_mm_maddubs_epi16(_mm_xor_si128(q0, k80), g1l), s1l);
                        d1h = _mm_sub_epi16(_mm_maddubs_epi16(_mm_xor_si128(q1, k80), g1h), s1h);
                        d2l = _mm_sub_epi16(_mm_maddubs_epi16(_mm_xor_si128(q2, k80), g2l), s2l);
                        d2h = _mm_sub_epi16(_mm_maddubs_epi16(_mm_xor_si128(q3, k80), g2h), s2h);
                    } else {
                        d1l = _mm_maddubs_epi16(g1l, _mm_sign_epi8(q0, s1l));
                        d1h = _mm_maddubs_epi16(g1h, _mm_sign_epi8(q1, s1h));
                        d2l = _mm_maddubs_epi16(g2l, _mm_sign_epi8(q2, s2l));
                        d2h = _mm_maddubs_epi16(g2h, _mm_sign_epi8(q3, s2h));
                    }
                    sl[t] = _mm_add_epi32(sl[t], _mm_add_epi32(_mm_madd_epi16(d1l, c1l), _mm_madd_epi16(d2l, c2l)));
                    sh[t] = _mm_add_epi32(sh[t], _mm_add_epi32(_mm_madd_epi16(d1h, c1h), _mm_madd_epi16(d2h, c2h)));
                }
            }
            const float dx = h2f(dh);
            for (int t = 0; t < NT; ++t) {
                const __m256 lanes = _mm256_cvtepi32_ps(_mm256_insertf128_si256(_mm256_castsi128_si256(sl[t]), sh[t], 1));
                accf[t] = _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(dx * y[t][i].d), lanes), accf[t]);
            }
        }
        for (int t = 0; t < NT; ++t) out[t][r - r0] = K * hsum_ggml1(accf[t]);
    }
}

// IQ1_S's two scalar float steps as the compiler built ggml-cpu's: accum1 += d * sumi1 (bit 0) and hsum_float_8 +
// IQ1S_DELTA * accum1 (bit 1) each one FMA when set (gcc contracts them, MSVC does not) - own() keeps the form whose
// rows own_check finds equal to ggml's, bit for bit
int g_iq1_fma = 3;
inline float mul_exact(float a, float b) {   // a * b rounded on its own (never contracted into an FMA)
    volatile float p = a * b;
    return p;
}

// IQ1_S (Maya-XS's experts) rows [r0, r1) of NT tokens: ggml_vec_dot_iq1_s_q8_K's AVX2 branch with each block's grid,
// scales and delta signs decoded once for all the tokens (ggml decodes them again for every token).  The int32 sums
// are the same; the float steps are ggml's: d = y.d * x.d, the 8 lanes by FMA, then g_iq1_fma's two.  What ggml does
// in scalar code a block, here a segment of 20 blocks at a time in vectors (ggml's one-token dot is ~95 instructions a
// pair of chunks, bound by issue, not by memory - a cached expert runs as fast as a cold one): the 11-bit grid indices
// (no pdep: the same on Zen 2), the blocks' F16 scales (F16C, exact) and the delta's integer sums (the signed scales
// times the bsums' pair sums, folded by hadd); then a block is its table loads and the vector products.  (Ryzen 9
// 5900X, an expert 4096 x 2048: 1 token 1.43 -> 1.14 ms a thread, 4 tokens 3.2 -> 2.5 ms; vpgatherqq, broadcast +
// blend assembly and prefetching the next row were no faster)
#if defined(IQ_X86) && (defined(__GNUC__) || defined(__clang__))
#define IQ_F16C __attribute__((target("avx2,fma,f16c")))
#define IQ_F16C_IL __attribute__((always_inline, target("avx2,fma,f16c")))
#define IQ_F16C_NOINLINE __attribute__((noinline, target("avx2,fma,f16c")))
#else
#define IQ_F16C IQ_AVX2
#define IQ_F16C_IL
#define IQ_F16C_NOINLINE IQ_AVX2
#endif

// PFD > 0 (MAYA_DS4_IQ1_PF, PFD = 2): each block also prefetches the two lines it spans of the row PFD rows on. The
// unprefetched kernel meets every row cold: its staging pass waits one DRAM latency a row (the L2 streamer restarts at
// each 4 KB page, three rows), which is why it falls from 19 ns a block on one thread to 3.1 (3.0 / 14) on 14 with DRAM
// resident weights, ~17 GB/s of a ~38 GB/s socket. With the prefetch: 2.05 ns at one token (-35 %; one row ahead 2.15,
// IQ1_FAST's 1.99); nothing at one thread or in cache, nothing from two tokens (compute bound there). E5-2699 v3.
template <int NT, int PFD = 0>
IQ_F16C void iq1s_rows_avx2(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0,
                            int r1) {
    const bool fa = (g_iq1_fma & 1) != 0, ff = (g_iq1_fma & 2) != 0;
    // index j of a block (chunk j / 4): qs[j] | bits 3 (j % 4) .. + 2 of qh[j / 4] at 8 - qh's word to each of its 4
    // indices (a byte shuffle), the field to bits 9-11 (a multiply by 512 / 64 / 8 / 1), masked, then down by one
    const __m256i ca = _mm256_setr_epi8(0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 4, 5, 4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6, 7, 6, 7);
    const __m256i cb = _mm256_add_epi8(ca, _mm256_set1_epi8(8));
    const __m256i mul = _mm256_setr_epi16(512, 64, 8, 1, 512, 64, 8, 1, 512, 64, 8, 1, 512, 64, 8, 1);
    const __m256i m0e = _mm256_set1_epi16(0x0E00);
    const __m128i k14 = _mm_set1_epi16(14), k1 = _mm_set1_epi16(1);
    constexpr int S = 20;   // blocks a segment (1 pass for DeepSeek nb=20)
    // the tokens' bsums pair sums (chunk c: bsums[2c] + bsums[2c + 1], as ggml adds them), 8 int16 a block, once a call
    alignas(32) int16_t pstack[8 * NT * S];
    int16_t* P = pstack;
    if (nb > S) {
        thread_local std::vector<int16_t> pbuf;
        pbuf.resize((size_t) 8 * NT * nb);
        P = pbuf.data();
    }
    // (Wave 10B + Wave 11B L1D cap) 64-byte-aligned L1 copy of Q8_K qs blocks only when <= 20 KB (fits Broadwell 32 KB L1D
    // alongside P/ix without thrashing at NT=6..8) and enough rows amortize the copy (100% bit-exact).
    alignas(64) int8_t q_al[NT][S][256];
    const bool use_al = nb <= S && NT * nb <= 80 && (r1 - r0) >= 16;
    for (int t = 0; t < NT; ++t)
        for (int i = 0; i < nb; ++i) {
            _mm_storeu_si128((__m128i*) (P + 8 * (t * nb + i)), _mm_hadd_epi16(_mm_loadu_si128((const __m128i*) y[t][i].bsums),
                                                                              _mm_loadu_si128((const __m128i*) (y[t][i].bsums + 8))));
            if (use_al) std::memcpy(q_al[t][i], y[t][i].qs, 256);
        }
    for (int r = r0; r < r1; ++r) {
        const block_iq1_s* x = (const block_iq1_s*) (w + (size_t) r * rb);
        __m256 accf[NT];
        float acc1[NT];
        for (int t = 0; t < NT; ++t) {
            accf[t] = _mm256_setzero_ps();
            acc1[t] = 0.0f;
        }
        alignas(32) uint16_t ix[S * 32];
        [[maybe_unused]] const bool pf = PFD > 0 && r + PFD < r1;
        for (int i0 = 0; i0 < nb; i0 += S) {
            const int ns = nb - i0 < S ? nb - i0 : S;
            for (int k = 0; k < ns; ++k) {   // (stored: the table loads take them as address registers)
                const block_iq1_s& b = x[i0 + k];
                const __m256i h = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) b.qh));
                const __m256i ja = _mm256_or_si256(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*) b.qs)),
                                     _mm256_srli_epi16(_mm256_and_si256(_mm256_mullo_epi16(_mm256_shuffle_epi8(h, ca), mul), m0e), 1));
                const __m256i jb = _mm256_or_si256(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*) (b.qs + 16))),
                                     _mm256_srli_epi16(_mm256_and_si256(_mm256_mullo_epi16(_mm256_shuffle_epi8(h, cb), mul), m0e), 1));
                _mm256_store_si256((__m256i*) (ix + 32 * k), ja);
                _mm256_store_si256((__m256i*) (ix + 32 * k + 16), jb);
            }
            for (int k = 0; k < ns; ++k) {
                const int i = i0 + k;
                if constexpr (PFD > 0) {
                    if (pf) {
                        const char* const ahead = (const char*) x + (size_t) PFD * rb;
                        _mm_prefetch(ahead + (size_t) i * sizeof(block_iq1_s), _MM_HINT_T0);
                        _mm_prefetch(ahead + (size_t) i * sizeof(block_iq1_s) + sizeof(block_iq1_s) - 1, _MM_HINT_T0);
                    }
                }
                const __m128i qh = _mm_loadu_si128((const __m128i*) x[i].qh);
                const __m128i ls16 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(qh, 11), k14), k1);
                const __m128i sl16 = _mm_sign_epi16(ls16, _mm_or_si128(qh, k1));
                // Each byte pair is scaled in maddubs. Summing all eight
                // chunks still fits in int16 (8 * 2 * 128 * 15 = 30720).
                const __m128i scale8 = _mm_or_si128(ls16, _mm_slli_epi16(ls16, 8));
                const __m256i L0 = _mm256_broadcastsi128_si256(_mm_unpacklo_epi16(scale8, scale8));
                const __m256i L1 = _mm256_broadcastsi128_si256(_mm_unpackhi_epi16(scale8, scale8));
                __m256i sumi[NT];
                for (int t = 0; t < NT; ++t) sumi[t] = _mm256_setzero_si256();
#pragma GCC unroll 4
                for (int ib = 0; ib < QK_K / 32; ib += 2) {   // a pair of 32-value chunks: decoded once
                    const uint16_t* p = ix + 32 * k + 4 * ib;
                    const __m256i g1 = _mm256_set_epi64x(iq1s_grid[p[3]], iq1s_grid[p[2]], iq1s_grid[p[1]], iq1s_grid[p[0]]);
                    const __m256i g2 = _mm256_set_epi64x(iq1s_grid[p[7]], iq1s_grid[p[6]], iq1s_grid[p[5]], iq1s_grid[p[4]]);
                    const __m256i Lh = ib < 4 ? L0 : L1;
                    const __m256i c1 = (ib & 2) ? _mm256_shuffle_epi32(Lh, 0xAA) : _mm256_shuffle_epi32(Lh, 0x00);
                    const __m256i c2 = (ib & 2) ? _mm256_shuffle_epi32(Lh, 0xFF) : _mm256_shuffle_epi32(Lh, 0x55);
                    for (int t = 0; t < NT; ++t) {
                        const int8_t* q8 = use_al ? (q_al[t][i] + 32 * ib) : (y[t][i].qs + 32 * ib);
                        const __m256i d1 = _mm256_maddubs_epi16(c1, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) q8), g1));
                        const __m256i d2 = _mm256_maddubs_epi16(c2, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) (q8 + 32)), g2));
                        sumi[t] = _mm256_add_epi16(sumi[t], _mm256_add_epi16(d1, d2));
                        IQ_CHAIN(NT > 1, sumi[t]);
                    }
                }
                const float dx = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) x[i].d)));   // (_cvtsh_ss: not in MSVC)
                for (int t = 0; t < NT; ++t) {
                    __m128i ps = _mm_madd_epi16(sl16, _mm_loadu_si128((const __m128i*) (P + 8 * (t * nb + i))));
                    ps = _mm_add_epi32(ps, _mm_shuffle_epi32(ps, 0x4E));
                    ps = _mm_add_epi32(ps, _mm_shuffle_epi32(ps, 0xB1));
                    const float s1v = (float) _mm_cvtsi128_si32(ps), d = y[t][i].d * dx;
                    const __m256i tot = _mm256_madd_epi16(sumi[t], _mm256_set1_epi16(1));
                    accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(tot), accf[t]);
                    acc1[t] = fa ? std::fma(d, s1v, acc1[t]) : acc1[t] + mul_exact(d, s1v);
                }
            }
        }
        for (int t = 0; t < NT; ++t)
            out[t][r - r0] = ff ? std::fma(IQ1S_DELTA, acc1[t], hsum_ggml(accf[t])) : hsum_ggml(accf[t]) + mul_exact(IQ1S_DELTA, acc1[t]);
    }
}

// ---- IQ1_S re-coded as 2-bit ternary (80 bytes / 256 weights = 1.60x raw IQ1_S; no LUTs or pdep in the dot) ----
// Each byte j in w2[0..31] holds weight j of chunks 0..3 in bit pairs [7:6],[5:4],[3:2],[1:0] (w2[32..63]: chunks 4..7).
// Code: 00 -> 0 (0x00), 01 -> +1 (0x40 > 0), 10 -> -1 (0x80 < 0), fed directly to _mm256_sign_epi8 (vpsignb).
// Bit-for-bit identical to ggml_vec_dot_iq1_s_q8_K (verified on first use by iq1x_check).
struct BlockIq1x {
    uint8_t w2[64];
    int8_t sl[8];
    uint16_t dh;
};
static_assert(sizeof(BlockIq1x) == 74, "BlockIq1x size");

size_t iq1x_row_bytes(int n) { return (size_t) (n / QK_K) * sizeof(BlockIq1x); }

int g_iq1x_fma = 3;

#include "ds4_iq1_lut.inc"

// Build the 2-bit codes for an entire group of eight weights once. Each byte
// in the IQ1_S grid is -1, 0 or +1. Both nonzero values have bit 0 set,
// and only -1 has bit 7 set. Adding those bits gives 2, 0 or 1 respectively.
IQ_F16C void iq1x_convert_row(const uint8_t* src, int n, uint8_t* dst) {
    static const auto codes = [] {
        std::array<uint64_t, NGRID_IQ1S> table{};
        constexpr uint64_t ones = 0x0101010101010101ULL;
        for (size_t j = 0; j < table.size(); ++j) {
            const uint64_t g = iq1s_grid[j];
            table[j] = (g & ones) + ((g >> 7) & ones);
        }
        return table;
    }();
    const auto* xs = (const block_iq1_s*) src;
    auto* xd = (BlockIq1x*) dst;
    for (int i = 0; i < n / QK_K; ++i) {
        const auto& b = xs[i];
        auto& o = xd[i];
        o.dh = b.d;
        for (int h = 0; h < 2; ++h) {
            __m256i bits = _mm256_setzero_si256();
            for (int j = 0; j < 4; ++j) {
                const int k = h * 4 + j;
                const uint16_t qh = b.qh[k];
                const int ls = 2 * ((qh >> 12) & 7) + 1;
                o.sl[k] = (int8_t) ((qh & 0x8000u) ? -ls : ls);
                const uint8_t* q = b.qs + 4 * k;
                const __m256i g = _mm256_setr_epi64x(codes[q[0] | ((qh << 8) & 0x700)],
                                                     codes[q[1] | ((qh << 5) & 0x700)],
                                                     codes[q[2] | ((qh << 2) & 0x700)],
                                                     codes[q[3] | ((qh >> 1) & 0x700)]);
                // No carry across bytes: there are at most six bits before a shift.
                bits = _mm256_or_si256(_mm256_slli_epi16(bits, 2), g);
            }
            _mm256_storeu_si256((__m256i*) (o.w2 + h * 32), bits);
        }
    }
}

// The eight Q8 sums for an activation depend only on the token and block.
// With five to eight tokens, transpose pairs of sums once so one vpmaddwd
// computes a partial correction for every token. Spare lanes stay zero.
template <int NT>
struct alignas(32) Iq1Sums {
    static constexpr int width = NT > 4 ? 8 : 4;
    int16_t p[8 * width];
    float d[width];

    IQ_F16C void set(int t, const block_q8_K& y) {
        d[t] = y.d;
        const __m128i sums = _mm_hadd_epi16(_mm_loadu_si128((const __m128i*) y.bsums),
                                           _mm_loadu_si128((const __m128i*) (y.bsums + 8)));
        if constexpr (NT > 4) {
            alignas(16) int16_t lanes[8];
            _mm_store_si128((__m128i*) lanes, sums);
            for (int j = 0; j < 4; ++j) std::memcpy(p + 16 * j + 2 * t, lanes + 2 * j, 4);
        } else {
            _mm_store_si128((__m128i*) (p + t * 8), sums);
        }
    }

    template <int j>
    IQ_F16C inline __m256i partial(__m256i sl) const {
        return _mm256_madd_epi16(_mm256_shuffle_epi32(sl, 0x55 * j), _mm256_load_si256((const __m256i*) (p + 16 * j)));
    }

    IQ_F16C inline __m128 correction4(__m128i sl) const {
        if constexpr (NT == 1) {
            const __m128i a = _mm_madd_epi16(sl, _mm_load_si128((const __m128i*) p));
            const __m128i b = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0x4e));
            return _mm_cvtepi32_ps(_mm_add_epi32(b, _mm_shuffle_epi32(b, 0xb1)));
        } else {
            const auto v = _mm256_broadcastsi128_si256(sl);
            const auto a = _mm256_madd_epi16(v, _mm256_load_si256((const __m256i*) p));
            __m256i b;
            if constexpr (NT == 2) {
                const auto c = _mm256_add_epi32(a, _mm256_shuffle_epi32(a, 0x4e));
                b = _mm256_add_epi32(c, _mm256_shuffle_epi32(c, 0xb1));
            } else {
                const auto c = _mm256_madd_epi16(v, _mm256_load_si256((const __m256i*) (p + 16)));
                const auto u = _mm256_add_epi32(_mm256_unpacklo_epi32(a, c), _mm256_unpackhi_epi32(a, c));
                b = _mm256_add_epi32(u, _mm256_shuffle_epi32(u, 0x4e));
            }
            return _mm_cvtepi32_ps(_mm_unpacklo_epi32(_mm256_castsi256_si128(b), _mm256_extracti128_si256(b, 1)));
        }
    }

    // Keep ggml's choice of fused or separately rounded multiplies.
    IQ_F16C inline void accumulate(__m128i sl, float dx, float* ds, bool fa, __m128& acc4, __m256& acc8) const {
        if constexpr (NT > 4) {
            const auto v = _mm256_broadcastsi128_si256(sl);
            const auto lo = _mm256_add_epi32(partial<0>(v), partial<1>(v));
            const auto hi = _mm256_add_epi32(partial<2>(v), partial<3>(v));
            const auto corr = _mm256_cvtepi32_ps(_mm256_add_epi32(lo, hi));
            const auto dv = _mm256_mul_ps(_mm256_set1_ps(dx), _mm256_load_ps(d));
            _mm256_store_ps(ds, dv);
            if (fa) acc8 = _mm256_fmadd_ps(dv, corr, acc8);
            else {
                alignas(32) float prod[8] = {}, c[8];
                _mm256_store_ps(c, corr);
                for (int t = 0; t < NT; ++t) prod[t] = mul_exact(ds[t], c[t]);
                acc8 = _mm256_add_ps(acc8, _mm256_load_ps(prod));
            }
        } else {
            const auto corr = correction4(sl);
            const auto dv = _mm_mul_ps(_mm_set1_ps(dx), _mm_load_ps(d));
            _mm_store_ps(ds, dv);
            if (fa) acc4 = _mm_fmadd_ps(dv, corr, acc4);
            else {
                alignas(16) float prod[4] = {}, c[4];
                _mm_store_ps(c, corr);
                for (int t = 0; t < NT; ++t) prod[t] = mul_exact(ds[t], c[t]);
                acc4 = _mm_add_ps(acc4, _mm_load_ps(prod));
            }
        }
    }
};

// Gate and up reuse the activation data. Keep one copy of the matrix loop
// and compute the correction before the integer accumulators become live.

struct Iq1Mag32Lut {
    alignas(64) uint32_t v[256];
    constexpr Iq1Mag32Lut() : v{} {
        for (int i = 0; i < 256; ++i) {
            const int s = (int) (int8_t) i;
            const uint32_t m = (uint32_t) (s < 0 ? -s : s);
            v[i] = m * 0x01010101u;
        }
    }
};
static constexpr Iq1Mag32Lut kIq1Mag32{};

template <int NT, int PFD, bool DIRECT, bool PACKED, bool FMA_BOTH, bool FUSED_PAIR>
IQ_F16C_NOINLINE void iq1x_pass_2row(const uint8_t* w0, const uint8_t* w1, size_t rb, int nb, const block_q8_K* const* y,
                                     const int8_t* const* packed, const IqChunk<NT>* buf, const Iq1Sums<NT>* sums,
                                     float* const* out0, float* const* out1, int r0, int r1, bool fa_rt, bool ff_rt) {
    const bool fa = FMA_BOTH ? true : fa_rt;
    const bool ff = FMA_BOTH ? true : ff_rt;
    const __m256i m_c0 = _mm256_set1_epi8((char) 0xC0);
    const __m256i one16 = _mm256_set1_epi16(1);
    int r = r0;
    const int step = FUSED_PAIR ? 1 : 2;
    for (; (FUSED_PAIR ? r < r1 : r + 1 < r1); r += step) {
        const BlockIq1x* x0 = (const BlockIq1x*) (w0 + (size_t) r * rb);
        const BlockIq1x* x1 = FUSED_PAIR ? (const BlockIq1x*) (w1 + (size_t) r * rb) : (const BlockIq1x*) (w0 + (size_t) (r + 1) * rb);
        alignas(32) float acc0_m[NT][8], acc1_m[NT][8];
        __m256 acc0[NT == 1 ? NT : 1], acc1[NT == 1 ? NT : 1];
        if constexpr (NT == 1) {
            for (int t = 0; t < NT; ++t) acc0[t] = acc1[t] = _mm256_setzero_ps();
        } else {
            for (int t = 0; t < NT; ++t) {
                _mm256_store_ps(acc0_m[t], _mm256_setzero_ps());
                _mm256_store_ps(acc1_m[t], _mm256_setzero_ps());
            }
        }
        __m128 delta4_0 = _mm_setzero_ps(), delta4_1 = _mm_setzero_ps();
        __m256 delta8_0 = _mm256_setzero_ps(), delta8_1 = _mm256_setzero_ps();
        const char* pf0 = (const char*) (w0 + (size_t) (r + PFD < r1 ? r + PFD : r) * rb);
        const char* pf1 = FUSED_PAIR ? (const char*) (w1 + (size_t) (r + PFD < r1 ? r + PFD : r) * rb)
                                     : (const char*) (w0 + (size_t) (r + 1 + PFD < r1 ? r + 1 + PFD : r + 1) * rb);
        for (int i = 0; i < nb; ++i, pf0 += sizeof(BlockIq1x), pf1 += sizeof(BlockIq1x)) {
            if constexpr (PFD > 0) {
                _mm_prefetch(pf0, _MM_HINT_T0);
                _mm_prefetch(pf0 + sizeof(BlockIq1x) - 1, _MM_HINT_T0);
                _mm_prefetch(pf1, _MM_HINT_T0);
                _mm_prefetch(pf1 + sizeof(BlockIq1x) - 1, _MM_HINT_T0);
            }
            const BlockIq1x& b0 = x0[i];
            const BlockIq1x& b1 = x1[i];
            const __m128i sl8_0 = _mm_loadl_epi64((const __m128i*) b0.sl);
            const __m128i sl8_1 = _mm_loadl_epi64((const __m128i*) b1.sl);
            alignas(32) float ds0[4], ds1[4];
            const float dx0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) b0.dh)));
            const float dx1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) b1.dh)));
            sums[i].accumulate(_mm_cvtepi8_epi16(sl8_0), dx0, ds0, fa, delta4_0, delta8_0);
            sums[i].accumulate(_mm_cvtepi8_epi16(sl8_1), dx1, ds1, fa, delta4_1, delta8_1);
            __m256i p0[NT], p1[NT];
            for (int t = 0; t < NT; ++t) p0[t] = p1[t] = _mm256_setzero_si256();
            const auto half_step = [&](int h) IQ_F16C_IL {
                __m256i bits0 = _mm256_loadu_si256((const __m256i*) (b0.w2 + h * 32));
                __m256i bits1 = _mm256_loadu_si256((const __m256i*) (b1.w2 + h * 32));
#pragma GCC unroll 4
                for (int j = 0; j < 4; ++j) {
                    const int k = h * 4 + j;
                    const __m256i g0 = _mm256_and_si256(bits0, m_c0);
                    const __m256i g1 = _mm256_and_si256(bits1, m_c0);
                    if (j < 3) { bits0 = _mm256_slli_epi16(bits0, 2); bits1 = _mm256_slli_epi16(bits1, 2); }
                    const __m256i s0 = _mm256_castps_si256(_mm256_broadcast_ss((const float*) (kIq1Mag32.v + (uint8_t) b0.sl[k])));
                    const __m256i s1 = _mm256_castps_si256(_mm256_broadcast_ss((const float*) (kIq1Mag32.v + (uint8_t) b1.sl[k])));
                    for (int t = 0; t < NT; ++t) {
                        __m256i q;
                        if constexpr (PACKED) q = _mm256_load_si256((const __m256i*) (packed[t] + (size_t) i * 256 + (size_t) k * 32));
                        else if constexpr (DIRECT) q = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + k * 32));
                        else q = buf[i * 8 + k].q[t];
                        p0[t] = _mm256_add_epi16(p0[t], _mm256_maddubs_epi16(s0, _mm256_sign_epi8(q, g0)));
                        p1[t] = _mm256_add_epi16(p1[t], _mm256_maddubs_epi16(s1, _mm256_sign_epi8(q, g1)));
                        IQ_CHAIN(true, p0[t]);
                        IQ_CHAIN(true, p1[t]);
                    }
                }
            };
            half_step(0); half_step(1);
            for (int t = 0; t < NT; ++t) {
                if constexpr (NT == 1) {
                    acc0[t] = _mm256_fmadd_ps(_mm256_broadcast_ss(ds0 + t), _mm256_cvtepi32_ps(_mm256_madd_epi16(p0[t], one16)), acc0[t]);
                    acc1[t] = _mm256_fmadd_ps(_mm256_broadcast_ss(ds1 + t), _mm256_cvtepi32_ps(_mm256_madd_epi16(p1[t], one16)), acc1[t]);
                } else {
                    _mm256_store_ps(acc0_m[t], _mm256_fmadd_ps(_mm256_broadcast_ss(ds0 + t), _mm256_cvtepi32_ps(_mm256_madd_epi16(p0[t], one16)), _mm256_load_ps(acc0_m[t])));
                    _mm256_store_ps(acc1_m[t], _mm256_fmadd_ps(_mm256_broadcast_ss(ds1 + t), _mm256_cvtepi32_ps(_mm256_madd_epi16(p1[t], one16)), _mm256_load_ps(acc1_m[t])));
                }
            }
        }
        alignas(16) float d0[4], d1[4];
        _mm_store_ps(d0, delta4_0);
        _mm_store_ps(d1, delta4_1);
        for (int t = 0; t < NT; ++t) {
            const float s0 = NT == 1 ? hsum_ggml(acc0[t]) : hsum_ggml(_mm256_load_ps(acc0_m[t]));
            const float s1 = NT == 1 ? hsum_ggml(acc1[t]) : hsum_ggml(_mm256_load_ps(acc1_m[t]));
            out0[t][r - r0] = ff ? std::fma(IQ1S_DELTA, d0[t], s0) : s0 + mul_exact(IQ1S_DELTA, d0[t]);
            if constexpr (FUSED_PAIR) out1[t][r - r0] = ff ? std::fma(IQ1S_DELTA, d1[t], s1) : s1 + mul_exact(IQ1S_DELTA, d1[t]);
            else out0[t][r + 1 - r0] = ff ? std::fma(IQ1S_DELTA, d1[t], s1) : s1 + mul_exact(IQ1S_DELTA, d1[t]);
        }
    }
    if constexpr (!FUSED_PAIR) {
        if (r < r1) {
            float* out_tail[NT];
            for (int t = 0; t < NT; ++t) out_tail[t] = out0[t] + (r - r0);
            const BlockIq1x* x = (const BlockIq1x*) (w0 + (size_t) r * rb);
            __m256 accf[NT];
            for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
            __m128 delta4 = _mm_setzero_ps();
            __m256 delta8 = _mm256_setzero_ps();
            for (int i = 0; i < nb; ++i) {
                const BlockIq1x& b = x[i];
                const __m128i sl8 = _mm_loadl_epi64((const __m128i*) b.sl);
                alignas(32) float ds[4];
                sums[i].accumulate(_mm_cvtepi8_epi16(sl8), _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) b.dh))), ds, fa, delta4, delta8);
                __m256i pairs[NT];
                for (int t = 0; t < NT; ++t) pairs[t] = _mm256_setzero_si256();
                for (int h = 0; h < 2; ++h) {
                    __m256i bits = _mm256_loadu_si256((const __m256i*) (b.w2 + h * 32));
                    for (int j = 0; j < 4; ++j) {
                        const int k = h * 4 + j;
                        const __m256i g = _mm256_and_si256(bits, m_c0);
                        if (j < 3) bits = _mm256_slli_epi16(bits, 2);
                        const __m256i scale = _mm256_castps_si256(_mm256_broadcast_ss((const float*) (kIq1Mag32.v + (uint8_t) b.sl[k])));
                        for (int t = 0; t < NT; ++t) {
                            __m256i q = PACKED ? _mm256_load_si256((const __m256i*) (packed[t] + (size_t) i * 256 + (size_t) k * 32))
                                      : DIRECT ? _mm256_loadu_si256((const __m256i*) (y[t][i].qs + k * 32)) : buf[i * 8 + k].q[t];
                            pairs[t] = _mm256_add_epi16(pairs[t], _mm256_maddubs_epi16(scale, _mm256_sign_epi8(q, g)));
                        }
                    }
                }
                for (int t = 0; t < NT; ++t)
                    accf[t] = _mm256_fmadd_ps(_mm256_broadcast_ss(ds + t), _mm256_cvtepi32_ps(_mm256_madd_epi16(pairs[t], one16)), accf[t]);
            }
            alignas(16) float delta[4];
            _mm_store_ps(delta, delta4);
            for (int t = 0; t < NT; ++t) {
                const float s = hsum_ggml(accf[t]);
                out_tail[t][0] = ff ? std::fma(IQ1S_DELTA, delta[t], s) : s + mul_exact(IQ1S_DELTA, delta[t]);
            }
        }
    }
}

template <int NT, int PFD, bool DIRECT, bool PACKED, bool FMA_BOTH>
IQ_F16C_NOINLINE void iq1x_pass(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y,
                                const int8_t* const* packed, const IqChunk<NT>* buf, const Iq1Sums<NT>* sums,
                                float* const* out, int r0, int r1, bool fa_rt, bool ff_rt) {
    const bool fa = FMA_BOTH ? true : fa_rt;
    const bool ff = FMA_BOTH ? true : ff_rt;
    const __m256i m_c0 = _mm256_set1_epi8((char) 0xC0);
    const __m256i one16 = _mm256_set1_epi16(1);
    for (int r = r0; r < r1; ++r) {
        const BlockIq1x* x = (const BlockIq1x*) (w + (size_t) r * rb);
        alignas(32) float accf_m[NT][8];
        __m256 accf[NT <= 4 ? NT : 1];
        __m128 delta4 = _mm_setzero_ps();
        __m256 delta8 = _mm256_setzero_ps();
        if constexpr (NT <= 4) {
            for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
        } else {
            for (int t = 0; t < NT; ++t) _mm256_store_ps(accf_m[t], _mm256_setzero_ps());
        }
        const char* pf = (const char*) (w + (size_t) (r + PFD < r1 ? r + PFD : r) * rb);
        for (int i = 0; i < nb; ++i, pf += sizeof(BlockIq1x)) {
            if constexpr (PFD > 0) {
                _mm_prefetch(pf, _MM_HINT_T0);
                _mm_prefetch(pf + sizeof(BlockIq1x) - 1, _MM_HINT_T0);
            }
            const BlockIq1x& b = x[i];
            const __m128i sl8 = _mm_loadl_epi64((const __m128i*) b.sl);
            alignas(32) float ds[Iq1Sums<NT>::width];
            sums[i].accumulate(_mm_cvtepi8_epi16(sl8), _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) b.dh))), ds, fa, delta4, delta8);
            __m256i pairs[NT];
            for (int t = 0; t < NT; ++t) pairs[t] = _mm256_setzero_si256();
            const auto half_step = [&](int h) IQ_F16C_IL {
                __m256i bits = _mm256_loadu_si256((const __m256i*) (b.w2 + h * 32));
                const auto chunk = [&](int j) IQ_F16C_IL {
                    const int k = h * 4 + j;
                    const __m256i g = (j < 3) ? _mm256_and_si256(bits, m_c0) : bits;
                    if (j < 3) { bits = _mm256_add_epi8(bits, bits); bits = _mm256_add_epi8(bits, bits); }
                    const __m256i scale = _mm256_castps_si256(_mm256_broadcast_ss((const float*) (kIq1Mag32.v + (uint8_t) b.sl[k])));
                    for (int t = 0; t < NT; ++t) {
                        __m256i q;
                        if constexpr (PACKED)
                            q = _mm256_load_si256((const __m256i*) (packed[t] + (size_t) i * 256 + (size_t) k * 32));
                        else if constexpr (DIRECT)
                            q = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + k * 32));
                        else
                            q = buf[i * 8 + k].q[t];
                        const __m256i dot = _mm256_maddubs_epi16(scale, _mm256_sign_epi8(q, g));
                        pairs[t] = _mm256_add_epi16(pairs[t], dot);
                        IQ_CHAIN(NT > 1, pairs[t]);
                    }
                };
#pragma GCC unroll 4
                for (int j = 0; j < 4; ++j) chunk(j);
            };
#pragma GCC unroll 2
            for (int h = 0; h < 2; ++h) half_step(h);

            for (int t = 0; t < NT; ++t) {
                const __m256i tot = _mm256_madd_epi16(pairs[t], one16);
                if constexpr (NT <= 4) {
                    accf[t] = _mm256_fmadd_ps(_mm256_broadcast_ss(ds + t), _mm256_cvtepi32_ps(tot), accf[t]);
                } else {
                    const __m256 a = _mm256_fmadd_ps(_mm256_broadcast_ss(ds + t), _mm256_cvtepi32_ps(tot),
                                                     _mm256_load_ps(accf_m[t]));
                    _mm256_store_ps(accf_m[t], a);
                }
            }
        }
        alignas(32) float delta[Iq1Sums<NT>::width];
        if constexpr (NT > 4) _mm256_store_ps(delta, delta8);
        else _mm_store_ps(delta, delta4);
        for (int t = 0; t < NT; ++t) {
            float s;
            if constexpr (NT <= 4) s = hsum_ggml(accf[t]);
            else s = hsum_ggml(_mm256_load_ps(accf_m[t]));
            out[t][r - r0] = ff ? std::fma(IQ1S_DELTA, delta[t], s) : s + mul_exact(IQ1S_DELTA, delta[t]);
        }
    }
}

template <int NT, int PFD, bool DIRECT, bool PAIR, bool PACKED = false>
IQ_F16C void iq1x_rows_core(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0,
                           int r1, const uint8_t* up, float* const* up_out, bool can_cache = PACKED) {
    if (r1 <= r0) return;
    const bool fa = (g_iq1x_fma & 1) != 0, ff = (g_iq1x_fma & 2) != 0;
    struct Cache {
        int nb = 0;
        const void* ptr[NT]{};
        uint64_t stamp[NT]{};
        std::vector<Iq1Sums<NT>> sums;
        std::vector<IqChunk<NT>> chunks;
        bool has_chunks = false;
    };
    thread_local Cache c;
    bool hit = false;
    uint64_t st[NT]{};
    if (can_cache && c.nb == nb && (DIRECT || PACKED || c.has_chunks)) {
        hit = true;
        for (int t = 0; t < NT; ++t) {
            st[t] = lane_pack_stamp(y[t], nb);
            if (!st[t] || c.ptr[t] != y[t] || c.stamp[t] != st[t]) { hit = false; break; }
        }
    } else if (can_cache) {
        for (int t = 0; t < NT; ++t) st[t] = lane_pack_stamp(y[t], nb);
    }
    const int8_t* packed[NT];
    if constexpr (PACKED)
        for (int t = 0; t < NT; ++t) packed[t] = kc::iq_few::packed_qs(y[t], nb);
    if (!hit) {
        c.sums.resize(nb);
        for (int i = 0; i < nb; ++i)
            for (int t = 0; t < NT; ++t) c.sums[i].set(t, y[t][i]);
        if constexpr (!DIRECT && !PACKED) {
            c.chunks.resize((size_t) nb * 8);
            for (int i = 0; i < nb; ++i)
                for (int j = 0; j < 8; ++j)
                    for (int t = 0; t < NT; ++t)
                        c.chunks[i * 8 + j].q[t] = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + j * 32));
            c.has_chunks = true;
        } else {
            c.has_chunks = false;
        }
        c.nb = can_cache ? nb : 0;
        if (can_cache) for (int t = 0; t < NT; ++t) c.ptr[t] = y[t], c.stamp[t] = st[t];
    }
    auto& sums = c.sums;
    const auto* buf = (DIRECT || PACKED) ? nullptr : c.chunks.data();
    if constexpr (PAIR && NT <= 4) {
        if (fa && ff) iq1x_pass_2row<NT, PFD, DIRECT, PACKED, true, true>(w, up, rb, nb, y, packed, buf, sums.data(), out, up_out, r0, r1, true, true);
        else iq1x_pass_2row<NT, PFD, DIRECT, PACKED, false, true>(w, up, rb, nb, y, packed, buf, sums.data(), out, up_out, r0, r1, fa, ff);
        return;
    }
    if constexpr (!PAIR && NT <= 2) {
        if (fa && ff) iq1x_pass_2row<NT, PFD, DIRECT, PACKED, true, false>(w, nullptr, rb, nb, y, packed, buf, sums.data(), out, nullptr, r0, r1, true, true);
        else iq1x_pass_2row<NT, PFD, DIRECT, PACKED, false, false>(w, nullptr, rb, nb, y, packed, buf, sums.data(), out, nullptr, r0, r1, fa, ff);
        return;
    }
    if (fa && ff) {
        iq1x_pass<NT, PFD, DIRECT, PACKED, true>(w, rb, nb, y, packed, buf, sums.data(), out, r0, r1, true, true);
        if constexpr (PAIR) iq1x_pass<NT, PFD, DIRECT, PACKED, true>(up, rb, nb, y, packed, buf, sums.data(), up_out, r0, r1, true, true);
    } else {
        iq1x_pass<NT, PFD, DIRECT, PACKED, false>(w, rb, nb, y, packed, buf, sums.data(), out, r0, r1, fa, ff);
        if constexpr (PAIR) iq1x_pass<NT, PFD, DIRECT, PACKED, false>(up, rb, nb, y, packed, buf, sums.data(), up_out, r0, r1, fa, ff);
    }
}

template <int NT, int PFD = 0, bool DIRECT = false>
IQ_F16C void iq1x_rows_avx2(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0,
                           int r1) {
    iq1x_rows_core<NT, PFD, DIRECT, false, false>(w, rb, nb, y, out, r0, r1, nullptr, nullptr);
}

template <int NT, bool PAIR>
static void iq1x_dispatch_one(const uint8_t* w0, const uint8_t* w1, size_t rb, int nb, const block_q8_K* const* y,
                              float* const* out0, float* const* out1, int r0, int r1, bool pf, bool direct, bool packed) {
    // Narrow calls can borrow the caller's packed rows. With five or more
    // tokens, interleave the chunks to avoid 4 KiB strides between inputs.
    if (packed && NT < 5) {
        if (pf) iq1x_rows_core<NT, 2, false, PAIR, true>(w0, rb, nb, y, out0, r0, r1, w1, out1, true);
        else iq1x_rows_core<NT, 0, false, PAIR, true>(w0, rb, nb, y, out0, r0, r1, w1, out1, true);
    } else if (direct && NT <= 3) {
        if (pf) iq1x_rows_core<NT, 2, true, PAIR, false>(w0, rb, nb, y, out0, r0, r1, w1, out1, packed);
        else iq1x_rows_core<NT, 0, true, PAIR, false>(w0, rb, nb, y, out0, r0, r1, w1, out1, packed);
    } else {
        if (pf) iq1x_rows_core<NT, 2, false, PAIR, false>(w0, rb, nb, y, out0, r0, r1, w1, out1, packed);
        else iq1x_rows_core<NT, 0, false, PAIR, false>(w0, rb, nb, y, out0, r0, r1, w1, out1, packed);
    }
}

template <int NT>
static void iq1x_pair(const uint8_t* gate, const uint8_t* up, size_t rb, int nb, const void* const* act,
                      float* const* go, float* const* uo, int r0, int r1, LaneOptions opt = {}) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    iq1x_dispatch_one<NT, true>(gate, up, rb, nb, y, go, uo, r0, r1, iq_cpu_iq1_variant(kIq1xPf), false, opt.packed);
}

static void iq1x_pair_n(const uint8_t* gate, const uint8_t* up, size_t rb, int n, const void* const* act, int nt,
                        float* const* go, float* const* uo, int r0, int r1, LaneOptions opt) {
    const int nb = n / QK_K;
    const int passes = (nt + 7) / 8;
    for (int p = 0, t0 = 0; p < passes; ++p) {
        const int c = nt / passes + (p < nt % passes ? 1 : 0);
        switch (c) {
            case 1: iq1x_pair<1>(gate, up, rb, nb, act + t0, go + t0, uo + t0, r0, r1, opt); break;
            case 2: iq1x_pair<2>(gate, up, rb, nb, act + t0, go + t0, uo + t0, r0, r1, opt); break;
            case 3: iq1x_pair<3>(gate, up, rb, nb, act + t0, go + t0, uo + t0, r0, r1, opt); break;
            case 4: iq1x_pair<4>(gate, up, rb, nb, act + t0, go + t0, uo + t0, r0, r1, opt); break;
            case 5: iq1x_pair<5>(gate, up, rb, nb, act + t0, go + t0, uo + t0, r0, r1, opt); break;
            case 6: iq1x_pair<6>(gate, up, rb, nb, act + t0, go + t0, uo + t0, r0, r1, opt); break;
            case 7: iq1x_pair<7>(gate, up, rb, nb, act + t0, go + t0, uo + t0, r0, r1, opt); break;
            default: iq1x_pair<8>(gate, up, rb, nb, act + t0, go + t0, uo + t0, r0, r1, opt); break;
        }
        t0 += c;
    }
}

static void iq1x_rows_opt(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out,
                          int r0, int r1, LaneOptions opt) {
    const int nb = n / QK_K;
    const bool pf = iq_cpu_iq1_variant(kIq1xPf);
    bool direct = false;
    if (nt == 1 && !opt.packed) {
        static const bool env = iq_switch("MAYA_DS4_IQ1X_DIRECT", "DS4_IQ1X_DIRECT");
        const int live = live_iq1x_direct.load(std::memory_order_relaxed);
        direct = live < 0 ? env : live != 0;
    }
    const int max_w = iq_wide_enabled(nt) || nt <= 6 ? 8 : 6;
    const int passes = (nt + max_w - 1) / max_w;
    for (int p = 0, t0 = 0; p < passes; ++p) {
        const int c = nt / passes + (p < nt % passes ? 1 : 0);
        const block_q8_K* y[8];
        for (int i = 0; i < c; ++i) y[i] = (const block_q8_K*) act[t0 + i];
        switch (c) {
            case 1: iq1x_dispatch_one<1, false>(w, nullptr, rb, nb, y, out + t0, nullptr, r0, r1, pf, direct, opt.packed); break;
            case 2: iq1x_dispatch_one<2, false>(w, nullptr, rb, nb, y, out + t0, nullptr, r0, r1, pf, false, opt.packed); break;
            case 3: iq1x_dispatch_one<3, false>(w, nullptr, rb, nb, y, out + t0, nullptr, r0, r1, pf, false, opt.packed); break;
            case 4: iq1x_dispatch_one<4, false>(w, nullptr, rb, nb, y, out + t0, nullptr, r0, r1, pf, false, opt.packed); break;
            case 5: iq1x_dispatch_one<5, false>(w, nullptr, rb, nb, y, out + t0, nullptr, r0, r1, pf, false, opt.packed); break;
            case 6: iq1x_dispatch_one<6, false>(w, nullptr, rb, nb, y, out + t0, nullptr, r0, r1, pf, false, opt.packed); break;
            case 7: iq1x_dispatch_one<7, false>(w, nullptr, rb, nb, y, out + t0, nullptr, r0, r1, pf, false, opt.packed); break;
            default: iq1x_dispatch_one<8, false>(w, nullptr, rb, nb, y, out + t0, nullptr, r0, r1, pf, false, opt.packed); break;
        }
        t0 += c;
    }
}

// DS4_IQ1_FAST=1 / MAYA_DS4_IQ1_FAST=1 (off by default): IQ1_S decode rows for 1-4 tokens that pack each call's
// Q8_K activations by chunk once and accumulate the delta of up to four tokens in one register.
bool iq1_fast_enabled() {
    tllx_live_poll();
    static const bool enabled = [] {
        const char* v = std::getenv("MAYA_DS4_IQ1_FAST");
        if (!v) v = std::getenv("DS4_IQ1_FAST");
        return v && std::atoi(v) != 0;
    }();
    const int live = live_iq1_fast.load(std::memory_order_relaxed);   // (the replay bench's in-process A/B)
    return live < 0 ? enabled : live != 0;
}

// Gate and up share each block's activation and correction sums. Skip the
// local Q8 copy when the caller provides packed activation rows.
template <int NT, bool Packed>
struct alignas(32) Iq1FastAct {
    __m256i q[Packed ? 1 : 8][Packed ? 1 : NT];
    Iq1Sums<NT> sums;
};


inline IQ_F16C_IL uint32_t iq1_u32(const void* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
inline IQ_F16C_IL long long iq1_q64(const char* p) {
    long long v;
    std::memcpy(&v, p, 8);
    return v;
}
inline IQ_F16C_IL __m256i iq1_four(const char* t, size_t a, size_t b, size_t c, size_t d) {
    return _mm256_set_epi64x(iq1_q64(t + d), iq1_q64(t + c), iq1_q64(t + b), iq1_q64(t + a));
}
inline IQ_F16C_IL __m256i iq1_bq(const char* t, size_t off) {
    return _mm256_castpd_si256(_mm256_broadcast_sd((const double*) (t + off)));
}
inline IQ_F16C_IL __m256i iq1_tab4(const char* t, size_t a, size_t b, size_t c, size_t d) {
    return _mm256_blend_epi32(_mm256_blend_epi32(iq1_bq(t, a), iq1_bq(t, b), 0x0C),
                              _mm256_blend_epi32(iq1_bq(t, c), iq1_bq(t, d), 0xC0), 0xF0);
}
inline IQ_F16C_IL __m256i iq1_blendpd4(const char* t, size_t a, size_t b, size_t c, size_t d) {
    const __m256d va = _mm256_broadcast_sd((const double*) (t + a));
    const __m256d vb = _mm256_broadcast_sd((const double*) (t + b));
    const __m256d vc = _mm256_broadcast_sd((const double*) (t + c));
    const __m256d vd = _mm256_broadcast_sd((const double*) (t + d));
    const __m256d ab = _mm256_blend_pd(va, vb, 0x2);
    const __m256d cd = _mm256_blend_pd(vc, vd, 0x8);
    return _mm256_castpd_si256(_mm256_blend_pd(ab, cd, 0xC));
}
template <int NT>
inline IQ_F16C_IL __m256i iq1_gather4(const char* t, size_t a, size_t b, size_t c, size_t d) {
    if constexpr (NT <= 2) return iq1_blendpd4(t, a, b, c, d);
    else return iq1_four(t, a, b, c, d);
}

template <int NT, bool Packed, bool FMA_BOTH>
IQ_F16C_NOINLINE void iq1_fast_pass_1row(const uint8_t* w, size_t rb, int nb, const Iq1FastAct<NT, Packed>* a,
                                         const int8_t* const* packed, float* const* out, int r0, int r1, bool fa_rt, bool ff_rt) {
    const bool fa = FMA_BOTH ? true : fa_rt;
    const bool ff = FMA_BOTH ? true : ff_rt;
    const __m256i twice = _mm256_setr_epi8(0, 1, 0, 1, 2, 3, 2, 3, 4, 5, 4, 5, 6, 7, 6, 7,
                                           8, 9, 8, 9, 10, 11, 10, 11, 12, 13, 12, 13, 14, 15, 14, 15);
    const __m256i me = _mm256_set1_epi32(2048 | (32 << 16)), mo = _mm256_set1_epi32(256 | (4 << 16));
    const __m256i m_lo = _mm256_set1_epi16(0x07F8), m_hi = _mm256_set1_epi16(0x3800);
    const __m256i sh_sc = _mm256_setr_epi8(0,0,0,0, 2,2,2,2, 4,4,4,4, 6,6,6,6, 8,8,8,8, 10,10,10,10, 12,12,12,12, 14,14,14,14);
    const __m128i k1 = _mm_set1_epi16(1), k14 = _mm_set1_epi16(14);
    const __m256i one16 = _mm256_set1_epi16(1);
    const char* const grid = (const char*) iq1s_grid;
    for (int r = r0; r < r1; ++r) {
        const auto* raw = (const block_iq1_s*) (w + (size_t) r * rb);
        __m128 delta4 = _mm_setzero_ps();
        __m256 delta8 = _mm256_setzero_ps();
        alignas(32) uint32_t even[20][8], odd[20][8];
        alignas(32) uint32_t sc32[20][8];
        alignas(32) float ds[20][Iq1Sums<NT>::width];
        int i4 = 0;
        for (; i4 + 4 <= nb; i4 += 4) {
            uint64_t dh = 0;
            __m128i sl_blk[4];
#pragma GCC unroll 4
            for (int k = 0; k < 4; ++k) {
                const int i = i4 + k;
                const auto& b = raw[i];
                const __m128i qh = _mm_loadu_si128((const __m128i*) b.qh);
                const __m256i v = _mm256_loadu_si256((const __m256i*) b.qs);
                const __m256i q = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(qh), twice);
                _mm256_store_si256((__m256i*) even[i], _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi16(v, 3), m_lo), _mm256_and_si256(_mm256_mullo_epi16(q, me), m_hi)));
                _mm256_store_si256((__m256i*) odd[i],  _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(v, 5), m_lo), _mm256_and_si256(_mm256_mullo_epi16(q, mo), m_hi)));
                const __m128i ls = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(qh, 11), k14), k1);
                sl_blk[k] = _mm_sign_epi16(ls, _mm_or_si128(qh, k1));
                _mm256_store_si256((__m256i*) sc32[i], _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(ls), sh_sc));
                dh |= (uint64_t) b.d << (16 * k);
            }
            alignas(16) float dx4[4];
            _mm_store_ps(dx4, _mm_cvtph_ps(_mm_cvtsi64_si128((long long) dh)));
            for (int k = 0; k < 4; ++k)
                a[i4 + k].sums.accumulate(sl_blk[k], dx4[k], ds[i4 + k], fa, delta4, delta8);
        }
        if (i4 < nb) {
            uint64_t dh = 0;
            __m128i sl_blk[4];
            const int ne = nb - i4;
            for (int k = 0; k < ne; ++k) {
                const int i = i4 + k;
                const auto& b = raw[i];
                const __m128i qh = _mm_loadu_si128((const __m128i*) b.qh);
                const __m256i v = _mm256_loadu_si256((const __m256i*) b.qs);
                const __m256i q = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(qh), twice);
                _mm256_store_si256((__m256i*) even[i], _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi16(v, 3), m_lo), _mm256_and_si256(_mm256_mullo_epi16(q, me), m_hi)));
                _mm256_store_si256((__m256i*) odd[i],  _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(v, 5), m_lo), _mm256_and_si256(_mm256_mullo_epi16(q, mo), m_hi)));
                const __m128i ls = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(qh, 11), k14), k1);
                sl_blk[k] = _mm_sign_epi16(ls, _mm_or_si128(qh, k1));
                _mm256_store_si256((__m256i*) sc32[i], _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(ls), sh_sc));
                dh |= (uint64_t) b.d << (16 * k);
            }
            alignas(16) float dx4[4];
            _mm_store_ps(dx4, _mm_cvtph_ps(_mm_cvtsi64_si128((long long) dh)));
            for (int k = 0; k < ne; ++k)
                a[i4 + k].sums.accumulate(sl_blk[k], dx4[k], ds[i4 + k], fa, delta4, delta8);
        }
        std::atomic_signal_fence(std::memory_order_seq_cst);
        alignas(32) float acc_m[NT][8];
        __m256 acc[NT <= 4 ? NT : 1];
        if constexpr (NT <= 4) {
            for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
        } else {
            for (int t = 0; t < NT; ++t) _mm256_store_ps(acc_m[t], _mm256_setzero_ps());
        }
        const char* pf = (const char*) (w + (size_t) (r + 2 < r1 ? r + 2 : r) * rb);
        for (int i = 0; i < nb; ++i, pf += sizeof(block_iq1_s)) {
            _mm_prefetch(pf, _MM_HINT_T0);
            _mm_prefetch(pf + sizeof(block_iq1_s) - 1, _MM_HINT_T0);
            __m256i sums[NT];
            for (int t = 0; t < NT; ++t) sums[t] = _mm256_setzero_si256();
#pragma GCC unroll 8
            for (int c = 0; c < 8; ++c) {
                const uint32_t e = even[i][c], o = odd[i][c];
                const __m256i g = iq1_gather4<NT>(grid, (uint16_t) e, (uint16_t) o, e >> 16, o >> 16);
                const __m256i s = _mm256_castps_si256(_mm256_broadcast_ss((const float*) (sc32[i] + c)));
                for (int t = 0; t < NT; ++t) {
                    const auto q = Packed ? _mm256_load_si256((const __m256i*) (packed[t] + (size_t) i * 256 + (size_t) c * 32))
                                          : a[i].q[c][t];
                    sums[t] = _mm256_add_epi16(sums[t], _mm256_maddubs_epi16(s, _mm256_sign_epi8(q, g)));
                    IQ_CHAIN(NT > 1, sums[t]);
                }
            }
            for (int t = 0; t < NT; ++t) {
                const auto dot = _mm256_madd_epi16(sums[t], one16);
                if constexpr (NT <= 4) {
                    acc[t] = _mm256_fmadd_ps(_mm256_broadcast_ss(ds[i] + t), _mm256_cvtepi32_ps(dot), acc[t]);
                } else {
                    const __m256 av = _mm256_fmadd_ps(_mm256_broadcast_ss(ds[i] + t), _mm256_cvtepi32_ps(dot),
                                                      _mm256_load_ps(acc_m[t]));
                    _mm256_store_ps(acc_m[t], av);
                }
            }
        }
        alignas(32) float delta[Iq1Sums<NT>::width];
        if constexpr (NT > 4) _mm256_store_ps(delta, delta8);
        else _mm_store_ps(delta, delta4);
        for (int t = 0; t < NT; ++t) {
            const float s = NT <= 4 ? hsum_ggml(acc[t]) : hsum_ggml(_mm256_load_ps(acc_m[t]));
            out[t][r - r0] = ff ? std::fma(IQ1S_DELTA, delta[t], s) : s + mul_exact(IQ1S_DELTA, delta[t]);
        }
    }
}

template <int NT, bool Packed, bool FMA_BOTH, bool FUSED_PAIR>
IQ_F16C_NOINLINE void iq1_fast_pass_2row(const uint8_t* w0, const uint8_t* w1, size_t rb, int nb, const Iq1FastAct<NT, Packed>* a,
                                         const int8_t* const* packed, float* const* out0, float* const* out1, int r0, int r1, bool fa_rt, bool ff_rt) {
    const bool fa = FMA_BOTH ? true : fa_rt;
    const bool ff = FMA_BOTH ? true : ff_rt;
    const __m256i twice = _mm256_setr_epi8(0, 1, 0, 1, 2, 3, 2, 3, 4, 5, 4, 5, 6, 7, 6, 7,
                                           8, 9, 8, 9, 10, 11, 10, 11, 12, 13, 12, 13, 14, 15, 14, 15);
    const __m256i me = _mm256_set1_epi32(2048 | (32 << 16)), mo = _mm256_set1_epi32(256 | (4 << 16));
    const __m256i m_lo = _mm256_set1_epi16(0x07F8), m_hi = _mm256_set1_epi16(0x3800);
    const __m256i sh_sc = _mm256_setr_epi8(0,0,0,0, 2,2,2,2, 4,4,4,4, 6,6,6,6, 8,8,8,8, 10,10,10,10, 12,12,12,12, 14,14,14,14);
    const __m128i k1 = _mm_set1_epi16(1), k14 = _mm_set1_epi16(14);
    const __m256i one16 = _mm256_set1_epi16(1);
    const char* const grid = (const char*) iq1s_grid;
    int r = r0;
    const int step = FUSED_PAIR ? 1 : 2;
    for (; (FUSED_PAIR ? r < r1 : r + 1 < r1); r += step) {
        const block_iq1_s* const raws[2] = {
            (const block_iq1_s*) (w0 + (size_t) r * rb),
            FUSED_PAIR ? (const block_iq1_s*) (w1 + (size_t) r * rb) : (const block_iq1_s*) (w0 + (size_t) (r + 1) * rb)
        };
        __m128 delta4[2] = {_mm_setzero_ps(), _mm_setzero_ps()};
        __m256 delta8[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()};
        alignas(32) uint32_t even[2][20][8], odd[2][20][8];
        alignas(32) uint32_t sc32[2][20][8];
        alignas(32) float ds[2][20][Iq1Sums<NT>::width];
        for (int rr = 0; rr < 2; ++rr) {
            const auto* raw = raws[rr];
            int i4 = 0;
            for (; i4 + 4 <= nb; i4 += 4) {
                uint64_t dh = 0;
                __m128i sl_blk[4];
#pragma GCC unroll 4
                for (int k = 0; k < 4; ++k) {
                    const int i = i4 + k;
                    const auto& b = raw[i];
                    const __m128i qh = _mm_loadu_si128((const __m128i*) b.qh);
                    const __m256i v = _mm256_loadu_si256((const __m256i*) b.qs);
                    const __m256i q = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(qh), twice);
                    _mm256_store_si256((__m256i*) even[rr][i], _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi16(v, 3), m_lo), _mm256_and_si256(_mm256_mullo_epi16(q, me), m_hi)));
                    _mm256_store_si256((__m256i*) odd[rr][i],  _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(v, 5), m_lo), _mm256_and_si256(_mm256_mullo_epi16(q, mo), m_hi)));
                    const __m128i ls = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(qh, 11), k14), k1);
                    sl_blk[k] = _mm_sign_epi16(ls, _mm_or_si128(qh, k1));
                    _mm256_store_si256((__m256i*) sc32[rr][i], _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(ls), sh_sc));
                    dh |= (uint64_t) b.d << (16 * k);
                }
                alignas(16) float dx4[4];
                _mm_store_ps(dx4, _mm_cvtph_ps(_mm_cvtsi64_si128((long long) dh)));
                for (int k = 0; k < 4; ++k)
                    a[i4 + k].sums.accumulate(sl_blk[k], dx4[k], ds[rr][i4 + k], fa, delta4[rr], delta8[rr]);
            }
            if (i4 < nb) {
                uint64_t dh = 0;
                __m128i sl_blk[4];
                const int ne = nb - i4;
                for (int k = 0; k < ne; ++k) {
                    const int i = i4 + k;
                    const auto& b = raw[i];
                    const __m128i qh = _mm_loadu_si128((const __m128i*) b.qh);
                    const __m256i v = _mm256_loadu_si256((const __m256i*) b.qs);
                    const __m256i q = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(qh), twice);
                    _mm256_store_si256((__m256i*) even[rr][i], _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi16(v, 3), m_lo), _mm256_and_si256(_mm256_mullo_epi16(q, me), m_hi)));
                    _mm256_store_si256((__m256i*) odd[rr][i],  _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(v, 5), m_lo), _mm256_and_si256(_mm256_mullo_epi16(q, mo), m_hi)));
                    const __m128i ls = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(qh, 11), k14), k1);
                    sl_blk[k] = _mm_sign_epi16(ls, _mm_or_si128(qh, k1));
                    _mm256_store_si256((__m256i*) sc32[rr][i], _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(ls), sh_sc));
                    dh |= (uint64_t) b.d << (16 * k);
                }
                alignas(16) float dx4[4];
                _mm_store_ps(dx4, _mm_cvtph_ps(_mm_cvtsi64_si128((long long) dh)));
                for (int k = 0; k < ne; ++k)
                    a[i4 + k].sums.accumulate(sl_blk[k], dx4[k], ds[rr][i4 + k], fa, delta4[rr], delta8[rr]);
            }
        }
        std::atomic_signal_fence(std::memory_order_seq_cst);
        alignas(32) float acc0_m[NT][8], acc1_m[NT][8];
        __m256 acc0[NT == 1 ? NT : 1], acc1[NT == 1 ? NT : 1];
        if constexpr (NT == 1) {
            for (int t = 0; t < NT; ++t) acc0[t] = acc1[t] = _mm256_setzero_ps();
        } else {
            for (int t = 0; t < NT; ++t) {
                _mm256_store_ps(acc0_m[t], _mm256_setzero_ps());
                _mm256_store_ps(acc1_m[t], _mm256_setzero_ps());
            }
        }
        const char* pf0 = (const char*) (w0 + (size_t) (r + 2 < r1 ? r + 2 : r) * rb);
        const char* pf1 = FUSED_PAIR ? (const char*) (w1 + (size_t) (r + 2 < r1 ? r + 2 : r) * rb)
                                     : (const char*) (w0 + (size_t) (r + 3 < r1 ? r + 3 : r + 1) * rb);
        for (int i = 0; i < nb; ++i, pf0 += sizeof(block_iq1_s), pf1 += sizeof(block_iq1_s)) {
            _mm_prefetch(pf0, _MM_HINT_T0);
            _mm_prefetch(pf0 + sizeof(block_iq1_s) - 1, _MM_HINT_T0);
            _mm_prefetch(pf1, _MM_HINT_T0);
            _mm_prefetch(pf1 + sizeof(block_iq1_s) - 1, _MM_HINT_T0);
            __m256i sums0[NT], sums1[NT];
            for (int t = 0; t < NT; ++t) sums0[t] = sums1[t] = _mm256_setzero_si256();
#pragma GCC unroll 8
            for (int c = 0; c < 8; ++c) {
                __m256i qv[NT];
                for (int t = 0; t < NT; ++t)
                    qv[t] = Packed ? _mm256_load_si256((const __m256i*) (packed[t] + (size_t) i * 256 + (size_t) c * 32))
                                   : a[i].q[c][t];
                {
                    const uint32_t e0 = even[0][i][c], o0 = odd[0][i][c];
                    const __m256i g0 = iq1_gather4<NT>(grid, (uint16_t) e0, (uint16_t) o0, e0 >> 16, o0 >> 16);
                    const __m256i s0 = _mm256_castps_si256(_mm256_broadcast_ss((const float*) (sc32[0][i] + c)));
                    for (int t = 0; t < NT; ++t) {
                        sums0[t] = _mm256_add_epi16(sums0[t], _mm256_maddubs_epi16(s0, _mm256_sign_epi8(qv[t], g0)));
                        IQ_CHAIN(true, sums0[t]);
                    }
                }
                {
                    const uint32_t e1 = even[1][i][c], o1 = odd[1][i][c];
                    const __m256i g1 = iq1_gather4<NT>(grid, (uint16_t) e1, (uint16_t) o1, e1 >> 16, o1 >> 16);
                    const __m256i s1 = _mm256_castps_si256(_mm256_broadcast_ss((const float*) (sc32[1][i] + c)));
                    for (int t = 0; t < NT; ++t) {
                        sums1[t] = _mm256_add_epi16(sums1[t], _mm256_maddubs_epi16(s1, _mm256_sign_epi8(qv[t], g1)));
                        IQ_CHAIN(true, sums1[t]);
                    }
                }
            }
            for (int t = 0; t < NT; ++t) {
                if constexpr (NT == 1) {
                    acc0[t] = _mm256_fmadd_ps(_mm256_broadcast_ss(ds[0][i] + t), _mm256_cvtepi32_ps(_mm256_madd_epi16(sums0[t], one16)), acc0[t]);
                    acc1[t] = _mm256_fmadd_ps(_mm256_broadcast_ss(ds[1][i] + t), _mm256_cvtepi32_ps(_mm256_madd_epi16(sums1[t], one16)), acc1[t]);
                } else {
                    _mm256_store_ps(acc0_m[t], _mm256_fmadd_ps(_mm256_broadcast_ss(ds[0][i] + t), _mm256_cvtepi32_ps(_mm256_madd_epi16(sums0[t], one16)), _mm256_load_ps(acc0_m[t])));
                    _mm256_store_ps(acc1_m[t], _mm256_fmadd_ps(_mm256_broadcast_ss(ds[1][i] + t), _mm256_cvtepi32_ps(_mm256_madd_epi16(sums1[t], one16)), _mm256_load_ps(acc1_m[t])));
                }
            }
        }
        alignas(32) float d0[4], d1[4];
        _mm_store_ps(d0, delta4[0]);
        _mm_store_ps(d1, delta4[1]);
        for (int t = 0; t < NT; ++t) {
            const float s0 = NT == 1 ? hsum_ggml(acc0[t]) : hsum_ggml(_mm256_load_ps(acc0_m[t]));
            const float s1 = NT == 1 ? hsum_ggml(acc1[t]) : hsum_ggml(_mm256_load_ps(acc1_m[t]));
            out0[t][r - r0] = ff ? std::fma(IQ1S_DELTA, d0[t], s0) : s0 + mul_exact(IQ1S_DELTA, d0[t]);
            if constexpr (FUSED_PAIR) out1[t][r - r0] = ff ? std::fma(IQ1S_DELTA, d1[t], s1) : s1 + mul_exact(IQ1S_DELTA, d1[t]);
            else out0[t][r + 1 - r0] = ff ? std::fma(IQ1S_DELTA, d1[t], s1) : s1 + mul_exact(IQ1S_DELTA, d1[t]);
        }
    }
    if constexpr (!FUSED_PAIR) {
        if (r < r1) {
            float* out_tail[NT];
            for (int t = 0; t < NT; ++t) out_tail[t] = out0[t] + (r - r0);
            iq1_fast_pass_1row<NT, Packed, FMA_BOTH>(w0, rb, nb, a, packed, out_tail, r, r1, fa_rt, ff_rt);
        }
    }
}

template <int NT, bool Packed = false, bool PAIR = false>
IQ_F16C void iq1_fast_core(const uint8_t* w0, const uint8_t* w1, size_t rb, int nb, const void* const* act,
                           float* const* out0, float* const* out1, int r0, int r1, LaneOptions opt = {}) {
    if (r1 <= r0) return;
    if constexpr (!Packed && NT < 5)
        if (opt.packed) return iq1_fast_core<NT, true, PAIR>(w0, w1, rb, nb, act, out0, out1, r0, r1, opt);
    static_assert(NT >= 1 && NT <= 8, "iq1_fast_core: 1-8 tokens");
    const int fm = g_iq1_fma;
    const bool fa = fm & 1, ff = fm & 2;
    struct FastCache {
        int nb = 0;
        const void* ptr[NT]{};
        uint64_t stamp[NT]{};
        std::vector<Iq1FastAct<NT, Packed>> buf;
    };
    thread_local FastCache fc;
    const int8_t* packed[NT];
    if constexpr (Packed)
        for (int t = 0; t < NT; ++t) packed[t] = kc::iq_few::packed_qs(act[t], nb);
    bool hit = false;
    uint64_t st[NT]{};
    if (opt.packed && fc.nb == nb) {
        hit = true;
        for (int t = 0; t < NT; ++t) {
            st[t] = lane_pack_stamp(act[t], nb);
            if (!st[t] || fc.ptr[t] != act[t] || fc.stamp[t] != st[t]) { hit = false; break; }
        }
    } else if (opt.packed) {
        for (int t = 0; t < NT; ++t) st[t] = lane_pack_stamp(act[t], nb);
    }
    if (!hit) {
        fc.buf.resize(nb);
        Iq1FastAct<NT, Packed>* a0 = fc.buf.data();
        for (int i = 0; i < nb; ++i) {
            for (int t = 0; t < NT; ++t) {
                const auto& b = ((const block_q8_K*) act[t])[i];
                a0[i].sums.set(t, b);
                if constexpr (!Packed) for (int j = 0; j < 8; ++j) a0[i].q[j][t] = _mm256_loadu_si256((const __m256i*) (b.qs + 32 * j));
            }
        }
        fc.nb = opt.packed ? nb : 0;
        if (opt.packed) for (int t = 0; t < NT; ++t) fc.ptr[t] = act[t], fc.stamp[t] = st[t];
    }
    Iq1FastAct<NT, Packed>* a = fc.buf.data();
    if constexpr (PAIR && NT <= 3) {
        if (fa && ff) iq1_fast_pass_2row<NT, Packed, true, true>(w0, w1, rb, nb, a, packed, out0, out1, r0, r1, true, true);
        else iq1_fast_pass_2row<NT, Packed, false, true>(w0, w1, rb, nb, a, packed, out0, out1, r0, r1, fa, ff);
        return;
    }
    if constexpr (!PAIR && NT <= 2) {
        if (fa && ff) iq1_fast_pass_2row<NT, Packed, true, false>(w0, nullptr, rb, nb, a, packed, out0, nullptr, r0, r1, true, true);
        else iq1_fast_pass_2row<NT, Packed, false, false>(w0, nullptr, rb, nb, a, packed, out0, nullptr, r0, r1, fa, ff);
        return;
    }
    if (fa && ff) {
        iq1_fast_pass_1row<NT, Packed, true>(w0, rb, nb, a, packed, out0, r0, r1, true, true);
        if constexpr (PAIR) iq1_fast_pass_1row<NT, Packed, true>(w1, rb, nb, a, packed, out1, r0, r1, true, true);
    } else {
        iq1_fast_pass_1row<NT, Packed, false>(w0, rb, nb, a, packed, out0, r0, r1, fa, ff);
        if constexpr (PAIR) iq1_fast_pass_1row<NT, Packed, false>(w1, rb, nb, a, packed, out1, r0, r1, fa, ff);
    }
}

template <int NT, bool Packed = false>
IQ_F16C void iq1_fast_rows(const uint8_t* w, size_t rb, int nb, const void* const* act, float* const* out, int r0,
                           int r1, LaneOptions opt = {}) {
    iq1_fast_core<NT, Packed, false>(w, nullptr, rb, nb, act, out, nullptr, r0, r1, opt);
}

template <int NT>
IQ_F16C void iq1_fast_pair(const uint8_t* gate, const uint8_t* up, size_t rb, int nb, const void* const* act,
                           float* const* go, float* const* uo, int r0, int r1, LaneOptions opt = {}) {
    iq1_fast_core<NT, false, true>(gate, up, rb, nb, act, go, uo, r0, r1, opt);
}

static bool iq1_fast_pair_n(const uint8_t* gate, const uint8_t* up, size_t rb, int n, const void* const* act, int nt,
                            float* const* go, float* const* uo, int r0, int r1, LaneOptions opt) {
    if (n > 20 * QK_K || nt < 1 || nt > 16) return false;
    bool use = false;
    if (nt <= 4 && (nt > 1 || n == 5120) && iq1_fast_enabled()) use = true;
    else if (nt >= 5 && nt <= 16 && iq_cpu_iq1_variant(kIq1Fast8)) use = true;
    else if (nt == 1 && n == 5120 && iq_cpu_iq1_variant(kIq1Pf)) {
        static const bool env = iq_switch("MAYA_DS4_IQ1_ONE", "DS4_IQ1_ONE");
        const int live = live_iq1_one.load(std::memory_order_relaxed);
        use = live < 0 ? env : live != 0;
    }
    if (!use) return false;
    const int nb = n / QK_K, passes = (nt + 7) / 8;
    for (int p = 0, t0 = 0; p < passes; ++p) {
        const int c = nt / passes + (p < nt % passes ? 1 : 0);
        switch (c) {
            case 1: iq1_fast_pair<1>(gate, up, rb, nb, act + t0, go + t0, uo + t0, r0, r1, opt); break;
            case 2: iq1_fast_pair<2>(gate, up, rb, nb, act + t0, go + t0, uo + t0, r0, r1, opt); break;
            case 3: iq1_fast_pair<3>(gate, up, rb, nb, act + t0, go + t0, uo + t0, r0, r1, opt); break;
            case 4: iq1_fast_pair<4>(gate, up, rb, nb, act + t0, go + t0, uo + t0, r0, r1, opt); break;
            case 5: iq1_fast_pair<5>(gate, up, rb, nb, act + t0, go + t0, uo + t0, r0, r1, opt); break;
            case 6: iq1_fast_pair<6>(gate, up, rb, nb, act + t0, go + t0, uo + t0, r0, r1, opt); break;
            case 7: iq1_fast_pair<7>(gate, up, rb, nb, act + t0, go + t0, uo + t0, r0, r1, opt); break;
            default: iq1_fast_pair<8>(gate, up, rb, nb, act + t0, go + t0, uo + t0, r0, r1, opt); break;
        }
        t0 += c;
    }
    return true;
}

// MAYA_DS4_IQ1_FAST8: iq1_fast_rows for 5-16 tokens, in the fewest passes of up to eight tokens (9 -> 5 + 4, 13 -> 7 + 6),
// n <= 20 blocks. Where IQ1_FAST's four tokens stop the plain rows decode a block's grids once per six or eight tokens
// but run every token's delta sum and activation reads on their own; packed activations and one delta register per four
// tokens were 8 / 9 / 9 / 12 % faster at 5 / 6 / 7 / 8 tokens on one core (E5-2699 v3, weights in L2).
void iq1_fast8_rows(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1, LaneOptions opt = {}) {
    const int nb = n / QK_K, passes = (nt + 7) / 8;
    for (int p = 0; p < passes; ++p) {
        const int c = nt / passes + (p < nt % passes ? 1 : 0);
        switch (c) {
            case 4: iq1_fast_rows<4>(w, rb, nb, act, out, r0, r1, opt); break;
            case 5: iq1_fast_rows<5>(w, rb, nb, act, out, r0, r1, opt); break;
            case 6: iq1_fast_rows<6>(w, rb, nb, act, out, r0, r1, opt); break;
            case 7: iq1_fast_rows<7>(w, rb, nb, act, out, r0, r1, opt); break;
            default: iq1_fast_rows<8>(w, rb, nb, act, out, r0, r1, opt); break;
        }
        act += c;
        out += c;
    }
}

template <int PFD, bool DIRECT = false>
void iq1x_short_rows_t(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt; t0 += 6) {
        const int m = nt - t0 < 6 ? nt - t0 : 6;
        const block_q8_K* y[6];
        float* o[6];
        for (int i = 0; i < m; ++i) {
            y[i] = (const block_q8_K*) act[t0 + i];
            o[i] = out[t0 + i];
        }
        switch (m) {
            case 1: iq1x_rows_avx2<1, PFD, DIRECT>(w, rb, nb, y, o, r0, r1); break;
            case 2: iq1x_rows_avx2<2, PFD, DIRECT>(w, rb, nb, y, o, r0, r1); break;
            case 3: iq1x_rows_avx2<3, PFD, DIRECT>(w, rb, nb, y, o, r0, r1); break;
            case 4: iq1x_rows_avx2<4, PFD>(w, rb, nb, y, o, r0, r1); break;
            case 5: iq1x_rows_avx2<5, PFD>(w, rb, nb, y, o, r0, r1); break;
            default: iq1x_rows_avx2<6, PFD>(w, rb, nb, y, o, r0, r1); break;
        }
    }
}
void iq1x_short_rows(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    iq1x_short_rows_t<0>(w, rb, n, act, nt, out, r0, r1);
}

void iq1x_rows_n(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    iq1x_rows_opt(w, rb, n, act, nt, out, r0, r1, {});
}

bool iq1x_check() {
    ggml_cpu_init();
    const auto* tr = ggml_get_type_traits_cpu(GGML_TYPE_IQ1_S);
    const auto* q8tr = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
    if (tr == nullptr || tr->vec_dot == nullptr || q8tr == nullptr || q8tr->from_float == nullptr) return false;
    constexpr int n = 1024, nb = n / QK_K, rows = 8;
    const size_t rbs = (size_t) nb * sizeof(block_iq1_s), rbd = iq1x_row_bytes(n);
    std::vector<uint8_t> raw((size_t) rows * rbs), rec((size_t) rows * rbd);
    uint64_t s = 0x9e3779b97f4a7c15ULL;
    for (uint8_t& b : raw) { s = s * 6364136223846793005ULL + 1442695040888963407ULL; b = (uint8_t) (s >> 56); }
    for (int i = 0; i < rows * nb; ++i)
        ((block_iq1_s*) raw.data())[i].d = (uint16_t) (0x3400u + (unsigned) (i * 97) % 0x07FFu);
    for (int r = 0; r < rows; ++r) iq1x_convert_row(raw.data() + (size_t) r * rbs, n, rec.data() + (size_t) r * rbd);
    constexpr int tokens = 16;
    std::vector<float> fx(tokens * n);
    for (size_t i = 0; i < fx.size(); ++i) fx[i] = std::sin((float) i * 0.031f) * 1.7f;
    std::vector<block_q8_K> q8(tokens * nb);
    float ref[tokens][rows], got[tokens][rows];
    const void* act[tokens];
    float* op[tokens];
    for (int t = 0; t < tokens; ++t) {
        q8tr->from_float(fx.data() + (size_t) t * n, q8.data() + (size_t) t * nb, n);
        act[t] = q8.data() + (size_t) t * nb;
        op[t] = got[t];
        for (int r = 0; r < rows; ++r)
            tr->vec_dot(n, &ref[t][r], 0, raw.data() + (size_t) r * rbs, 0, act[t], 0, 1);
    }
    for (int fm : {3, 0, 1, 2}) {
        g_iq1x_fma = fm;
        bool eq = true;
        for (int nt : {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16}) {
            iq1x_rows_n(rec.data(), rbd, n, act, nt, op, 0, rows);
            if (std::memcmp(ref, got, nt * sizeof(ref[0])) != 0) {
                eq = false;
                break;
            }
        }
        if (eq) return true;
    }
    return false;
}

// ---- the same rows in 512-bit lanes (AVX-512 BW + VBMI, BMI2: Ice Lake and later Intel, Zen 4 / Zen 5), the GLM
// lane's one-token IQ2_XXS scheme (src/kernels/cpu/iq_avx512_one.cpp) for 3-bit grids: every grid byte is one of 8
// levels, so an entry is four 3-bit codes (a u16) and the grid's codes fit in registers - IQ3_XXS's 256 in 8 zmm,
// IQ3_S's 512 in 16; a block's 64 indices are looked up 32 at a time with two-register word permutes and blends, each
// 64 values' 16 codes spread to their bytes by a word permute, a multishift, an and and a byte shuffle; IQ3_XXS's signs
// come from pdep and a parity fold, IQ3_S's are a mask register's bits.  Two chunks a register, folded to ggml's 8
// lanes, then ggml's float steps: the same numbers to the bit (own_check).
#if defined(__GNUC__) || defined(__clang__)
#define IQ_512 __attribute__((target("avx512f,avx512bw,avx512vbmi,bmi2,avx2,fma")))
#define IQ_512BW __attribute__((target("avx512f,avx512bw,avx2,fma")))   // (fold, scales4: these rows' and the x512 tiers')
#define IQX_TARGET(s) __attribute__((target(s)))
#else
#define IQ_512
#define IQ_512BW
#define IQX_TARGET(s)
#endif
alignas(64) uint16_t g_code3x[256], g_code3s[512];
bool g_codes_ok = false;

IQ_512 inline uint32_t signs4(uint32_t w) {   // ksigns_iq2xs for the four 7-bit fields of w: i | parity(i) << 7
    const uint64_t s = _pdep_u64(w & 0x0FFFFFFFu, 0x7F7F7F7Full);
    uint64_t p = s ^ ((s >> 4) & 0x0F0F0F0Full);
    p ^= (p >> 2) & 0x03030303ull;
    p ^= (p >> 1) & 0x01010101ull;
    return (uint32_t) (s | ((p & 0x01010101ull) << 7));
}
// each grid entry as four 3-bit level codes; false if a byte is not one of the 8 levels (a grid this file does not know)
bool build_codes3() {
    static const int lx[8] = {4, 12, 20, 28, 36, 44, 52, 62}, ls[8] = {1, 3, 5, 7, 9, 11, 13, 15};
    auto code = [](uint32_t e, const int* lv) -> int {
        int c = 0;
        for (int k = 0; k < 4; ++k) {
            const int b = (int) ((e >> (8 * k)) & 255u);
            int l = -1;
            for (int j = 0; j < 8; ++j)
                if (lv[j] == b) l = j;
            if (l < 0) return -1;
            c |= l << (3 * k);
        }
        return c;
    };
    for (int i = 0; i < 256; ++i) {
        const int c = code(iq3xxs_grid[i], lx);
        if (c < 0) return false;
        g_code3x[i] = (uint16_t) c;
    }
    for (int i = 0; i < 512; ++i) {
        const int c = code(iq3s_grid[i], ls);
        if (c < 0) return false;
        g_code3s[i] = (uint16_t) c;
    }
    return true;
}
IQ_512BW inline __m256i fold(__m512i a) {   // a block's 16 int32 lanes -> ggml's 8 (lane k + lane k + 8), exact
    return _mm256_add_epi32(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64(a, 1));
}
IQ_512BW inline __m512i scales4(int s0, int s1, int s2, int s3) {   // int16 lanes 0-7 s0, 8-15 s1, 16-23 s2, 24-31 s3
    const __m512i idx = _mm512_set_epi16(3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1,   //
                                         0, 0, 0, 0, 0, 0, 0, 0);
    const uint64_t packed = (uint64_t) (uint16_t) s0 | ((uint64_t) (uint16_t) s1 << 16) |
                            ((uint64_t) (uint16_t) s2 << 32) | ((uint64_t) (uint16_t) s3 << 48);
    return _mm512_permutexvar_epi16(idx, _mm512_set1_epi64((long long) packed));
}
// the codes of 32 word indices: 64 entries a register pair, NP pairs, blended by the index's bits 6, 7 (and 8)
template <int NP>
IQ_512 inline __m512i lookup(const __m512i* T, __m512i idx) {
    __m512i r[NP];
    for (int j = 0; j < NP; ++j) r[j] = _mm512_permutex2var_epi16(T[2 * j], idx, T[2 * j + 1]);
    const __mmask32 m6 = _mm512_test_epi16_mask(idx, _mm512_set1_epi16(64));
    const __mmask32 m7 = _mm512_test_epi16_mask(idx, _mm512_set1_epi16(128));
    __m512i a = _mm512_mask_blend_epi16(m7, _mm512_mask_blend_epi16(m6, r[0], r[1]), _mm512_mask_blend_epi16(m6, r[2], r[3]));
    if (NP == 8) {
        const __mmask32 m8 = _mm512_test_epi16_mask(idx, _mm512_set1_epi16(256));
        const __m512i b = _mm512_mask_blend_epi16(m7, _mm512_mask_blend_epi16(m6, r[NP > 4 ? 4 : 0], r[NP > 5 ? 5 : 0]),
                                                  _mm512_mask_blend_epi16(m6, r[NP > 6 ? 6 : 0], r[NP > 7 ? 7 : 0]));
        a = _mm512_mask_blend_epi16(m8, a, b);
    }
    return a;
}

template <int TY, int NT>
IQ_512 void iq3_rows_512(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0,
                         int r1) {
    constexpr int NTAB = TY == 18 ? 8 : 16;
    constexpr size_t BB = TY == 18 ? sizeof(block_iq3_xxs) : sizeof(block_iq3_s);
    __m512i T[NTAB];
    for (int k = 0; k < NTAB; ++k)
        T[k] = _mm512_load_si512((const void*) ((TY == 18 ? g_code3x : g_code3s) + 32 * k));
    // code -> grid byte (IQ3_XXS 4 .. 62, IQ3_S 1 .. 15) in every 128-bit lane; byte b of an output qword <- 3 bits at
    // [0, 3, 6, 9] (its first entry's code, word 0) or [32, 35, 38, 41] (the second's, word 2)
    const __m512i lut = TY == 18 ? _mm512_set4_epi32(0, 0, 0x3E342C24, 0x1C140C04) : _mm512_set4_epi32(0, 0, 0x0F0D0B09, 0x07050301);
    const __m512i ctl = _mm512_set1_epi64(0x2926232009060300LL);
    const __m512i seven = _mm512_set1_epi8(7), zero = _mm512_setzero_si512();
    __m512i pidx[2];   // a 64-value group h of 32 codes: output qword m <- entries 16 h + 2 m (word 0), + 1 (word 2)
    for (int h = 0; h < 2; ++h) {
        alignas(64) uint16_t p[32];
        for (int m = 0; m < 8; ++m) {
            p[4 * m] = p[4 * m + 1] = (uint16_t) (16 * h + 2 * m);
            p[4 * m + 2] = p[4 * m + 3] = (uint16_t) (16 * h + 2 * m + 1);
        }
        pidx[h] = _mm512_load_si512((const void*) p);
    }
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * rb;
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = row + (size_t) i * BB;
            __m512i codes[2];
            if (TY == 18) {
                const __m512i q = _mm512_loadu_si512((const void*) (blk + 2));
                codes[0] = lookup<4>(T, _mm512_cvtepu8_epi16(_mm512_castsi512_si256(q)));
                codes[1] = lookup<4>(T, _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(q, 1)));
            } else {
                const uint8_t* qh = blk + 2 + QK_K / 4;
                const __m512i hi = _mm512_set1_epi16(256);
                const __m512i ia = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*) (blk + 2)));
                const __m512i ib = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*) (blk + 34)));
                // (index k of chunk c: qs[8 c + k] | bit k of qh[c] << 8 - the 32 bits of qh[0..3] are chunks 0..3's)
                codes[0] = lookup<8>(T, _mm512_or_si512(ia, _mm512_maskz_mov_epi16((__mmask32) u32(qh), hi)));
                codes[1] = lookup<8>(T, _mm512_or_si512(ib, _mm512_maskz_mov_epi16((__mmask32) u32(qh + 4), hi)));
            }
            __m512i acc[NT];
            for (int t = 0; t < NT; ++t) acc[t] = _mm512_setzero_si512();
            for (int p = 0; p < 4; ++p) {
                const __m512i rep = _mm512_permutexvar_epi16(pidx[p & 1], codes[p >> 1]);
                const __m512i g = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_multishift_epi64_epi8(ctl, rep), seven));
                uint64_t sm;
                int sa, sb;
                if (TY == 18) {
                    const uint8_t* sw = blk + 2 + QK_K / 4 + 8 * p;
                    const uint32_t wa = u32(sw), wb = u32(sw + 4);
                    sm = (uint64_t) signs4(wa) | ((uint64_t) signs4(wb) << 32);
                    sa = 2 * (int) (wa >> 28) + 1;
                    sb = 2 * (int) (wb >> 28) + 1;
                } else {
                    std::memcpy(&sm, blk + 2 + QK_K / 4 + QK_K / 32 + 8 * p, 8);
                    const int sc = blk[2 + QK_K / 4 + QK_K / 32 + QK_K / 8 + p];
                    sa = 2 * (sc & 0xf) + 1;
                    sb = 2 * (sc >> 4) + 1;
                }
                const __mmask64 m = _cvtu64_mask64(sm);
                const __m512i S = scales4(sa, sa, sb, sb);
                for (int t = 0; t < NT; ++t) {
                    const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * p));
                    const __m512i ys = _mm512_mask_sub_epi8(yv, m, zero, yv);
                    acc[t] = _mm512_add_epi32(acc[t], _mm512_madd_epi16(_mm512_maddubs_epi16(g, ys), S));
                }
            }
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            const float dx = h2f(dh);
            for (int t = 0; t < NT; ++t)
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(fold(acc[t])), accf[t]);
        }
        for (int t = 0; t < NT; ++t) out[t][r - r0] = (TY == 18 ? 0.25f : 1.0f) * hsum_ggml(accf[t]);
    }
}

// ---- the exact AVX-512 rows without VBMI (ds4_iq512_kern.inc): IQ2_XS and IQ3_XXS - their sign bytes' parities in a
// vector instead of a table load each, by VPOPCNTDQ where the CPU has it - and IQ1_M (its indices by pdep).  They need
// AVX-512 F / BW / VL / DQ and BMI2 (isa().x512); which calls take them: x512_from
bool g_iq1m_fma = true;   // IQ1_M's last step one FMA (gcc's build of ggml-cpu) or a multiply then an add (own())
#define IQX_NS iqx
#define IQX_ATTR IQX_TARGET("avx512f,avx512bw,avx512vl,avx512dq,bmi2,avx2,fma")
#include "ds4_iq512_kern.inc"
#define IQX_NS iqx_pop
#define IQX_ATTR IQX_TARGET("avx512f,avx512bw,avx512vl,avx512dq,avx512vpopcntdq,bmi2,avx2,fma")
#define IQX_POP 1
#include "ds4_iq512_kern.inc"
bool g_x512_18 = false;   // IQ3_XXS on these rows rather than the ones above (own())
// IQ2_XXS's / IQ2_S's second-generation rows (maya/kernels/cpu/iq2v_rows.hpp): the form own() took (0: the rows
// above), and whether a call of several tokens takes it on an AVX-512 CPU too (else the native lane's AVX-512 rows)
int g_iq2v = 0, g_iq2sv = 0;
bool g_iq2v_multi = false, g_iq2sv_multi = false;
// IQ3_XXS's / IQ4_XS's second-generation rows (maya/kernels/cpu/iq3v_rows.hpp): the form own() took (0: IQ3_XXS the
// rows above, IQ4_XS the native lane's), and whether a call of several tokens takes it too (else those rows)
int g_iq3v = 0, g_iq3sv = 0, g_iq4v = 0;
bool g_iq3v_multi = false, g_iq3sv_multi = false, g_iq4v_multi = false;

template <int TY, int NT>
void x512_pass(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0, int r1) {
    if constexpr (TY == 29) {
        iqx::rows_iq1m<NT>(w, rb, nb, y, out, r0, r1);
    } else {
        if (isa().pop512) iqx_pop::rows<TY, NT>(w, rb, nb, y, out, r0, r1);
        else iqx::rows<TY, NT>(w, rb, nb, y, out, r0, r1);
    }
}
// out[t][r - r0] for the rows of TY 17 (IQ2_XS), 18 (IQ3_XXS) or 29 (IQ1_M), 4 tokens a pass (as iq_rows_n)
template <int TY>
void x512_rows(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const block_q8_K* y[4];
        float* o[4];
        const int c = nt - t0 < 4 ? nt - t0 : 4;
        for (int t = 0; t < c; ++t) {
            y[t] = (const block_q8_K*) act[t0 + t];
            o[t] = out[t0 + t];
        }
        switch (c) {
            case 1: x512_pass<TY, 1>(w, rb, nb, y, o, r0, r1); break;
            case 2: x512_pass<TY, 2>(w, rb, nb, y, o, r0, r1); break;
            case 3: x512_pass<TY, 3>(w, rb, nb, y, o, r0, r1); break;
            default: x512_pass<TY, 4>(w, rb, nb, y, o, r0, r1); break;
        }
    }
}

// the calls of `type` these rows take: from how many tokens (0: none).  DS4_IQ512=1: every call of IQ2_XS, IQ3_XXS and
// IQ1_M wherever the CPU runs them; =0: none.  Unset, by the CPU (the rows give ggml-cpu's bits everywhere, so the choice
// only changes the speed): IQ2_XS from one token and IQ1_M from one token, but from two on AMD Zen 4 (family 19h: a
// cautious start there - not measured on an AMD CPU).
// A Xeon Gold 6152 (Skylake-SP), one thread, GB/s of weights against the rows the lane took before (ds4_iq512_rows_test
// --bench): IQ2_XS 1 / 2 / 4 tokens 2.32 / 2.05 / 1.37 -> 3.62 / 3.02 / 2.09, IQ1_M 1.12 / 0.95 / 0.64 -> 2.05 / 1.63 /
// 1.08.  IQ3_XXS keeps the rows above: the VBMI ones where the CPU has VBMI, and on that Xeon the AVX2 ones were faster
// (3.00 / 2.66 / 2.00 against 2.52 / 2.36 / 2.03).  The CPUs that run pdep in microcode never take the IQ1_M rows.
int x512_from(int type) {
    struct From {
        int k[3];   // (IQ2_XS, IQ3_XXS, IQ1_M)
    };
    static const From from = [] {
        const char* v = std::getenv("DS4_IQ512");
        const int mode = v == nullptr || v[0] == '\0' ? -1 : std::atoi(v) != 0 ? 1 : 0;   // (-1 unset)
        const CpuFam f = cpu_fam();
        From m{};
        if (!isa().x512 || mode == 0) return m;
        m.k[0] = 1;
        m.k[1] = mode == 1 ? 1 : 0;
        m.k[2] = pdep_slow_cpu() ? 0 : mode == 1 ? 1 : f.amd && f.fam == 0x19u ? 2 : 1;
        return m;
    }();
    return type == GGML_TYPE_IQ2_XS ? from.k[0] : type == GGML_TYPE_IQ3_XXS ? from.k[1] : type == GGML_TYPE_IQ1_M ? from.k[2] : 0;
}
// a type of these rows (IQ3_XXS when own() took them)
bool x512_type(int type) {
    return (type == GGML_TYPE_IQ2_XS && x512_from(type) > 0) || type == GGML_TYPE_IQ1_M || (type == GGML_TYPE_IQ3_XXS && g_x512_18);
}

template <int TY>
void iq_rows_n(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    static const bool w512 = [] {
        const char* v = std::getenv("DS4_IQ_AVX2");   // (=1: the AVX2 rows on an AVX-512 CPU, to compare)
        return (TY == 18 || TY == 21) && g_codes_ok && isa().w512 && !(v != nullptr && std::atoi(v) != 0);
    }();
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const block_q8_K* y[4];
        float* o[4];
        const int c = nt - t0 < 4 ? nt - t0 : 4;
        for (int t = 0; t < c; ++t) {
            y[t] = (const block_q8_K*) act[t0 + t];
            o[t] = out[t0 + t];
        }
        if constexpr (TY == 18 || TY == 21) {
            if (w512) {
                switch (c) {
                    case 1: iq3_rows_512<TY, 1>(w, rb, nb, y, o, r0, r1); break;
                    case 2: iq3_rows_512<TY, 2>(w, rb, nb, y, o, r0, r1); break;
                    case 3: iq3_rows_512<TY, 3>(w, rb, nb, y, o, r0, r1); break;
                    default: iq3_rows_512<TY, 4>(w, rb, nb, y, o, r0, r1); break;
                }
                continue;
            }
        }
        if (!isa().avx2) {   // (AVX without AVX2: own() takes these rows only on such a CPU)
            switch (c) {
                case 1: iq_rows_avx1<TY, 1>(w, rb, nb, y, o, r0, r1); break;
                case 2: iq_rows_avx1<TY, 2>(w, rb, nb, y, o, r0, r1); break;
                case 3: iq_rows_avx1<TY, 3>(w, rb, nb, y, o, r0, r1); break;
                default: iq_rows_avx1<TY, 4>(w, rb, nb, y, o, r0, r1); break;
            }
            continue;
        }
        switch (c) {
            case 1: iq_rows_avx2<TY, 1>(w, rb, nb, y, o, r0, r1); break;
            case 2: iq_rows_avx2<TY, 2>(w, rb, nb, y, o, r0, r1); break;
            case 3: iq_rows_avx2<TY, 3>(w, rb, nb, y, o, r0, r1); break;
            default: iq_rows_avx2<TY, 4>(w, rb, nb, y, o, r0, r1); break;
        }
    }
}

template <int PFD>
void iq1s_short_rows_t(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt; t0 += 6) {
        const block_q8_K* y[6];
        float* o[6];
        const int c = nt - t0 < 6 ? nt - t0 : 6;
        for (int t = 0; t < c; ++t) {
            y[t] = (const block_q8_K*) act[t0 + t];
            o[t] = out[t0 + t];
        }
        switch (c) {
            case 1: iq1s_rows_avx2<1, PFD>(w, rb, nb, y, o, r0, r1); break;
            case 2: iq1s_rows_avx2<2, PFD>(w, rb, nb, y, o, r0, r1); break;
            case 3: iq1s_rows_avx2<3, PFD>(w, rb, nb, y, o, r0, r1); break;
            case 4: iq1s_rows_avx2<4, PFD>(w, rb, nb, y, o, r0, r1); break;
            case 5: iq1s_rows_avx2<5, PFD>(w, rb, nb, y, o, r0, r1); break;
            default: iq1s_rows_avx2<6, PFD>(w, rb, nb, y, o, r0, r1); break;
        }
    }
}
void iq1s_short_rows(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    iq1s_short_rows_t<0>(w, rb, n, act, nt, out, r0, r1);
}

void iq1s_rows_n(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1, LaneOptions opt = {}) {
    if (nt <= 4 && n <= 20 * QK_K && iq1_fast_enabled()) {
        switch (nt) {
            case 1: return iq1_fast_rows<1>(w, rb, n / QK_K, act, out, r0, r1, opt);
            case 2: return iq1_fast_rows<2>(w, rb, n / QK_K, act, out, r0, r1, opt);
            case 3: return iq1_fast_rows<3>(w, rb, n / QK_K, act, out, r0, r1, opt);
            case 4: return iq1_fast_rows<4>(w, rb, n / QK_K, act, out, r0, r1, opt);
        }
    }
    if (nt >= 5 && nt <= 16 && n <= 20 * QK_K && iq_cpu_iq1_variant(kIq1Fast8))
        return iq1_fast8_rows(w, rb, n, act, nt, out, r0, r1, opt);
    if (iq_cpu_iq1_variant(kIq1Pf)) {
        // Reuse the packed Q8 kernel only for a single gate/up token. Keep the
        // existing PF rows for down, prefill and speculative multi-token jobs.
        if (nt == 1 && n == 5120) {
            static const bool env = iq_switch("MAYA_DS4_IQ1_ONE", "DS4_IQ1_ONE");
            const int live = live_iq1_one.load(std::memory_order_relaxed);
            if (live < 0 ? env : live != 0)
                return iq1_fast_rows<1>(w, rb, n / QK_K, act, out, r0, r1, opt);
        }
        if (iq_wide_enabled(nt, true))
            return iq_wide_passes<iq1s_rows_avx2<7, 2>, iq1s_rows_avx2<8, 2>, iq1s_short_rows_t<2>>(
                w, rb, n, act, nt, out, r0, r1);
        return iq1s_short_rows_t<2>(w, rb, n, act, nt, out, r0, r1);
    }
    if (iq_wide_enabled(nt, true))
        return iq_wide_passes<iq1s_rows_avx2<7>, iq1s_rows_avx2<8>, iq1s_short_rows>(
            w, rb, n, act, nt, out, r0, r1);
    iq1s_short_rows(w, rb, n, act, nt, out, r0, r1);
}

// ---- IQ2_XS AVX2 multi-token rows (NT=1..8 single-pass, bit-exact vs ggml_vec_dot_iq2_xs_q8_K) ----
template <int NT>
IQ_AVX2 void iq2xs_rows_avx2(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0,
                             int r1) {
    const __m256i mone = _mm256_set1_epi8(1);
    static const char s_shuf1[32] = {
        0,0,0,0,0,0,0,0, 2,2,2,2,2,2,2,2, 4,4,4,4,4,4,4,4, 6,6,6,6,6,6,6,6
    };
    static const char s_shuf2[32] = {
        8,8,8,8,8,8,8,8, 10,10,10,10,10,10,10,10, 12,12,12,12,12,12,12,12, 14,14,14,14,14,14,14,14
    };
    static const uint8_t s_bitsel[32] = {
        1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128
    };
    static const uint8_t s_bithelp[32] = {
        0x00,0x80,0x80,0x00,0x80,0x00,0x00,0x80, 0x80,0x00,0x00,0x80,0x00,0x80,0x80,0x00,
        0x00,0x80,0x80,0x00,0x80,0x00,0x00,0x80, 0x80,0x00,0x00,0x80,0x00,0x80,0x80,0x00
    };
    static const uint8_t s_scshuf[128] = {
         0, 0, 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1, 1, 1,
         2, 2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3, 3, 3, 3, 3,
         4, 4, 4, 4, 4, 4, 4, 4,  5, 5, 5, 5, 5, 5, 5, 5,
         6, 6, 6, 6, 6, 6, 6, 6,  7, 7, 7, 7, 7, 7, 7, 7,
         8, 8, 8, 8, 8, 8, 8, 8,  9, 9, 9, 9, 9, 9, 9, 9,
        10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11,
        12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13,
        14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15
    };
    const __m256i bitsel = _mm256_loadu_si256((const __m256i*) s_bitsel);
    const __m256i shuf1  = _mm256_loadu_si256((const __m256i*) s_shuf1);
    const __m256i shuf2  = _mm256_loadu_si256((const __m256i*) s_shuf2);
    const __m256i bhelp  = _mm256_loadu_si256((const __m256i*) s_bithelp);
    const __m256i m511   = _mm256_set1_epi16(511);
    const __m128i m4     = _mm_set1_epi8(0x0f);
    const __m128i m1     = _mm_set1_epi8(1);

    for (int r = r0; r < r1; ++r) {
        const block_iq2_xs* x = (const block_iq2_xs*) (w + (size_t) r * rb);
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const float dx = h2f((uint16_t) x[i].d);
            const uint16_t* q2 = x[i].qs;
            uint64_t aux64;
            std::memcpy(&aux64, x[i].scales, 8);
            __m128i stmp = _mm_set1_epi64x((long long) aux64);
            stmp = _mm_unpacklo_epi8(_mm_and_si128(stmp, m4), _mm_and_si128(_mm_srli_epi16(stmp, 4), m4));
            const __m128i scales = _mm_add_epi8(_mm_slli_epi16(stmp, 1), m1);

            __m256i sumi[NT];
            for (int t = 0; t < NT; ++t) sumi[t] = _mm256_setzero_si256();

            for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 4) {
                const __m256i q2_data = _mm256_loadu_si256((const __m256i*) q2);
                q2 += 16;
                alignas(32) uint16_t gindex[16];
                _mm256_store_si256((__m256i*) gindex, _mm256_and_si256(q2_data, m511));

                const __m256i psb  = _mm256_srli_epi16(q2_data, 9);
                const __m256i psbu = _mm256_srli_epi16(q2_data, 13);
                const __m256i odd  = _mm256_shuffle_epi8(bhelp, _mm256_xor_si256(psb, psbu));
                const __m256i fsb  = _mm256_or_si256(psb, odd);
                const __m128i fsl  = _mm256_castsi256_si128(fsb);
                const __m128i fsh  = _mm256_extractf128_si256(fsb, 1);
                const __m256i fs1  = _mm256_set_m128i(fsl, fsl);
                const __m256i fs2  = _mm256_set_m128i(fsh, fsh);

                {
                    const __m256i q2_1 = _mm256_set_epi64x((long long) iq2xs_grid[gindex[3]], (long long) iq2xs_grid[gindex[2]],
                                                           (long long) iq2xs_grid[gindex[1]], (long long) iq2xs_grid[gindex[0]]);
                    const __m256i q2_2 = _mm256_set_epi64x((long long) iq2xs_grid[gindex[7]], (long long) iq2xs_grid[gindex[6]],
                                                           (long long) iq2xs_grid[gindex[5]], (long long) iq2xs_grid[gindex[4]]);
                    const __m256i sg1 = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(fs1, shuf1), bitsel), bitsel), mone);
                    const __m256i sg2 = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(fs1, shuf2), bitsel), bitsel), mone);
                    const __m256i sc1 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, _mm_loadu_si128((const __m128i*) s_scshuf + ib32 + 0)));
                    const __m256i sc2 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, _mm_loadu_si128((const __m128i*) s_scshuf + ib32 + 1)));
                    for (int t = 0; t < NT; ++t) {
                        const int8_t* q8 = y[t][i].qs + 32 * ib32;
                        const __m256i d1 = _mm256_maddubs_epi16(q2_1, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) (q8 +  0)), sg1));
                        const __m256i d2 = _mm256_maddubs_epi16(q2_2, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) (q8 + 32)), sg2));
                        sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(_mm256_madd_epi16(d1, sc1), _mm256_madd_epi16(d2, sc2)));
                        IQ_CHAIN(NT > 1, sumi[t]);
                    }
                }
                {
                    const __m256i q2_3 = _mm256_set_epi64x((long long) iq2xs_grid[gindex[11]], (long long) iq2xs_grid[gindex[10]],
                                                           (long long) iq2xs_grid[gindex[ 9]], (long long) iq2xs_grid[gindex[ 8]]);
                    const __m256i q2_4 = _mm256_set_epi64x((long long) iq2xs_grid[gindex[15]], (long long) iq2xs_grid[gindex[14]],
                                                           (long long) iq2xs_grid[gindex[13]], (long long) iq2xs_grid[gindex[12]]);
                    const __m256i sg3 = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(fs2, shuf1), bitsel), bitsel), mone);
                    const __m256i sg4 = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(fs2, shuf2), bitsel), bitsel), mone);
                    const __m256i sc3 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, _mm_loadu_si128((const __m128i*) s_scshuf + ib32 + 2)));
                    const __m256i sc4 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, _mm_loadu_si128((const __m128i*) s_scshuf + ib32 + 3)));
                    for (int t = 0; t < NT; ++t) {
                        const int8_t* q8 = y[t][i].qs + 32 * ib32 + 64;
                        const __m256i d3 = _mm256_maddubs_epi16(q2_3, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) (q8 +  0)), sg3));
                        const __m256i d4 = _mm256_maddubs_epi16(q2_4, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) (q8 + 32)), sg4));
                        sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(_mm256_madd_epi16(d3, sc3), _mm256_madd_epi16(d4, sc4)));
                        IQ_CHAIN(NT > 1, sumi[t]);
                    }
                }
            }
            for (int t = 0; t < NT; ++t)
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(sumi[t]), accf[t]);
        }
        for (int t = 0; t < NT; ++t) out[t][r - r0] = 0.125f * hsum_ggml(accf[t]);
    }
}

void iq2xs_short_rows(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt; t0 += 6) {
        const block_q8_K* y[6];
        float* o[6];
        const int c = nt - t0 < 6 ? nt - t0 : 6;
        for (int t = 0; t < c; ++t) {
            y[t] = (const block_q8_K*) act[t0 + t];
            o[t] = out[t0 + t];
        }
        switch (c) {
            case 1: iq2xs_rows_avx2<1>(w, rb, nb, y, o, r0, r1); break;
            case 2: iq2xs_rows_avx2<2>(w, rb, nb, y, o, r0, r1); break;
            case 3: iq2xs_rows_avx2<3>(w, rb, nb, y, o, r0, r1); break;
            case 4: iq2xs_rows_avx2<4>(w, rb, nb, y, o, r0, r1); break;
            case 5: iq2xs_rows_avx2<5>(w, rb, nb, y, o, r0, r1); break;
            default: iq2xs_rows_avx2<6>(w, rb, nb, y, o, r0, r1); break;
        }
    }
}

void iq2xs_rows_n(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    if (iq_wide_enabled(nt, true))
        return iq_wide_passes<iq2xs_rows_avx2<7>, iq2xs_rows_avx2<8>, iq2xs_short_rows>(
            w, rb, n, act, nt, out, r0, r1);
    iq2xs_short_rows(w, rb, n, act, nt, out, r0, r1);
}
#endif  // IQ_X86

// out[t][r - r0] for the rows of `type` (an own type only)
void own_rows(int type, const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0,
              int r1, LaneOptions opt = {}) {
#if defined(IQ_X86)
    if (type == GGML_TYPE_IQ2_XXS) {
        if (g_iq2v > 0) return kc::iq2v::rows(g_iq2v, w, rb, n, act, nt, out, r0, r1);
        return iq_rows_n<16>(w, rb, n, act, nt, out, r0, r1);
    }
    if (type == GGML_TYPE_IQ2_S) {
        if (g_iq2sv > 0) return kc::iq2v::rows(10 + g_iq2sv, w, rb, n, act, nt, out, r0, r1);
        return iq_rows_n<22>(w, rb, n, act, nt, out, r0, r1);
    }
    if (type == GGML_TYPE_IQ3_XXS) {
        if (g_iq3v > 0 && (nt == 1 || g_iq3v_multi)) return kc::iq3v::rows_iq3xxs(g_iq3v, w, rb, n, act, nt, out, r0, r1);
        if (g_x512_18) return x512_rows<18>(w, rb, n, act, nt, out, r0, r1);
        return iq_rows_n<18>(w, rb, n, act, nt, out, r0, r1);
    }
    if (type == GGML_TYPE_IQ3_S) {
        if (g_iq3sv > 0 && (nt == 1 || g_iq3sv_multi)) return kc::iq3v::rows_iq3s(g_iq3sv, w, rb, n, act, nt, out, r0, r1);
        return iq_rows_n<21>(w, rb, n, act, nt, out, r0, r1);
    }
    if (type == GGML_TYPE_IQ4_XS) return kc::iq3v::rows_iq4xs(g_iq4v, w, rb, n, act, nt, out, r0, r1);
    if (type == GGML_TYPE_IQ1_S) return iq1s_rows_n(w, rb, n, act, nt, out, r0, r1, opt);
    if (type == GGML_TYPE_IQ2_XS) return x512_from(type) > 0 ? x512_rows<17>(w, rb, n, act, nt, out, r0, r1) : iq2xs_rows_n(w, rb, n, act, nt, out, r0, r1);
    if (type == GGML_TYPE_IQ1_M) return x512_rows<29>(w, rb, n, act, nt, out, r0, r1);
#endif
    (void) type, (void) w, (void) rb, (void) n, (void) act, (void) nt, (void) out, (void) r0, (void) r1;
}

// a block's F16 scale: the first field, or (IQ1_M) the top nibbles of its four scale words
void put_scale(ggml_type t, uint8_t* blk, ggml_fp16_t d) {
    if (t != GGML_TYPE_IQ1_M) {
        std::memcpy(blk, &d, sizeof d);
        return;
    }
    for (int j = 0; j < 4; ++j) {
        uint16_t sw;
        std::memcpy(&sw, blk + QK_K / 8 + QK_K / 16 + 2 * j, 2);
        sw = (uint16_t) ((sw & 0x0fffu) | (((unsigned) d >> (4 * j)) & 15u) << 12);
        std::memcpy(blk + QK_K / 8 + QK_K / 16 + 2 * j, &sw, 2);
    }
}

#if defined(IQ_X86)
// IQ1_M's final delta is a power of two: ordinary sums cannot tell a fused step from a rounded multiply then add.
// Grid 2 starts with 0, 0, -1. In units of the smallest F32 subnormal the grid sum is 1 and the delta sum 4,
// so 1 + 4 / 8 rounds to 2 fused and 1 unfused. Check both AVX-512 implementations against this build of ggml.
template <class Fn>
bool iq1m_rounding_check(Fn&& rows) {
    uint8_t w[sizeof(block_iq1_m)]{};
    w[0] = 2;
    put_scale(GGML_TYPE_IQ1_M, w, ggml_fp32_to_fp16(0x1p-24f));
    block_q8_K a{};
    a.d = 0x1p-125f;
    a.qs[0] = 5;
    a.qs[2] = -1;
    a.bsums[0] = 4;
    const void* act = &a;
    float got = 0, ref = 0;
    float* out = &got;
    rows(w, sizeof w, QK_K, &act, 1, &out, 0, 1);
    ggml_get_type_traits_cpu(GGML_TYPE_IQ1_M)->vec_dot(QK_K, &ref, 0, w, 0, &a, 0, 1);
    return std::memcmp(&got, &ref, sizeof got) == 0;
}
#endif

// our rows against ggml-cpu's dot, bit for bit: random blocks of the type (its F16 scale a small normal value), Q8_K
// activations from ggml's quantizer, up to 16 tokens, 13 rows of 8 blocks
bool own_check(int type) {
    ggml_cpu_init();
    const ggml_type t = (ggml_type) type;
    const int n = 2048, rows = 13;
    const size_t rb = ggml_row_size(t, n), bb = ggml_type_size(t), ab = ggml_row_size(GGML_TYPE_Q8_K, n);
    uint64_t st = 0x9E3779B97F4A7C15ull;
    auto next = [&st] {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        return st;
    };
    std::vector<uint8_t> w(rb * rows);
    for (auto& b : w) b = (uint8_t) next();
    for (size_t o = 0; o < w.size(); o += bb) {
        const ggml_fp16_t d = ggml_fp32_to_fp16(0.002f + 0.001f * (float) (next() % 16));
        put_scale(t, &w[o], d);
    }
    const auto* q8 = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
    const auto dot = ggml_get_type_traits_cpu(t)->vec_dot;
    for (int nt : {1, 2, 3, 5, 7, 8, 9, 12, 16}) {
        if (nt >= 7 && nt != 9 && t != GGML_TYPE_IQ1_S && t != GGML_TYPE_IQ2_XS) continue;
        std::vector<uint8_t> a(ab * (size_t) nt);
        std::vector<float> x((size_t) n), got((size_t) nt * rows), ref((size_t) nt * rows);
        std::vector<const void*> ap((size_t) nt);
        std::vector<float*> op((size_t) nt);
        for (int k = 0; k < nt; ++k) {
            for (auto& v : x) v = ((float) (next() % 2001) - 1000.0f) * 1e-3f;
            q8->from_float(x.data(), a.data() + ab * (size_t) k, n);
            ap[(size_t) k] = a.data() + ab * (size_t) k;
            op[(size_t) k] = got.data() + (size_t) k * rows;
        }
        own_rows(type, w.data(), rb, n, ap.data(), nt, op.data(), 0, rows);
        for (int k = 0; k < nt; ++k)
            for (int r = 0; r < rows; ++r) dot(n, &ref[(size_t) k * rows + r], 0, w.data() + (size_t) r * rb, 0, ap[(size_t) k], 0, 1);
        if (std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) != 0) return false;
    }
    return true;
}

#if defined(IQ_X86)
// q3x stores four consecutive 32-weight chunks in the same 32 bytes,
// two bits per chunk. Byte j of the sign plane holds the signs of weight
// j across all eight chunks, starting at bit 7. These rows are generated
// in memory when the cache is filled. XS/S scales keep their packed nibbles,
// XXS duplicates its one scale across both halves.
constexpr size_t q3x_bytes = 106;

template <size_t N>
std::array<uint64_t, N> q3x_table(const uint64_t (&grid)[N]) {
    std::array<uint64_t, N> table{};
    for (size_t i = 0; i < N; ++i) table[i] = q4x16_codes(grid[i]);
    return table;
}

template <int Type>
void q3x_convert_row(const uint8_t* src, int n, uint8_t* dst) {
    static const auto codes = [] {
        if constexpr (Type == GGML_TYPE_IQ2_XXS) return q3x_table(iq2xxs_grid);
        else if constexpr (Type == GGML_TYPE_IQ2_XS) return q3x_table(iq2xs_grid);
        else return q3x_table(iq2s_grid);
    }();
    // Fold the IQ2_XXS/XS parity lookup into the sign expansion. Each
    // input bit lands at the top of a byte so the chunk shift stays local.
    static const auto sign_bytes = [] {
        constexpr int count = Type == GGML_TYPE_IQ2_S ? 256 : 128;
        std::array<uint64_t, count> table{};
        for (int i = 0; i < count; ++i) {
            const unsigned mask = Type == GGML_TYPE_IQ2_S ? i : ksigns_iq2xs[i];
            for (int j = 0; j < 8; ++j) table[i] |= uint64_t((mask >> j) & 1) << (j * 8 + 7);
        }
        return table;
    }();
    constexpr bool xxs = Type == GGML_TYPE_IQ2_XXS, xs = Type == GGML_TYPE_IQ2_XS;
    constexpr size_t bb = xxs ? sizeof(block_iq2_xxs) : xs ? sizeof(block_iq2_xs) : sizeof(block_iq2_s);
    for (int i = 0; i < n / QK_K; ++i, src += bb, dst += q3x_bytes) {
        std::memcpy(dst + 104, src, 2);
        uint64_t signs[4]{};
        for (int h = 0; h < 2; ++h) {
            uint64_t mag[4]{};
            for (int j = 0; j < 4; ++j) {
                const int c = 4 * h + j;
                const uint8_t* q = src + 2 + (xxs || xs ? 8 : 4) * c;
                const unsigned hi = xxs ? u32(q + 4) : src[66 + c];
                dst[96 + c] = xxs ? (hi >> 28) * 17 : xs ? hi : src[74 + c];
                for (int k = 0; k < 4; ++k) {
                    unsigned idx, sign;
                    if constexpr (xxs) {
                        idx = q[k];
                        sign = (hi >> (7 * k)) & 127;
                    } else if constexpr (xs) {
                        const unsigned v = q[2 * k] | (q[2 * k + 1] << 8);
                        idx = v & 511;
                        sign = v >> 9;
                    } else {
                        idx = q[k] | ((hi << (8 - 2 * k)) & 768);
                        sign = q[32 + k];
                    }
                    mag[k] |= codes[idx] << (2 * j);
                    signs[k] |= sign_bytes[sign] >> c;
                }
            }
            std::memcpy(dst + 32 * h, mag, sizeof mag);
        }
        std::memcpy(dst + 64, signs, sizeof signs);
    }
}

struct Q3xScaleTable {
    alignas(64) int16_t v[256][16];
    constexpr Q3xScaleTable() : v{} {
        for (int s = 0; s < 256; ++s) {
            const int16_t lo = (int16_t) (2 * (s & 15) + 1);
            const int16_t hi = (int16_t) (2 * (s >> 4) + 1);
            for (int k = 0; k < 8; ++k) v[s][k] = lo;
            for (int k = 8; k < 16; ++k) v[s][k] = hi;
        }
    }
};
static constexpr Q3xScaleTable kQ3xScaleLut{};

template <int NT, bool SignQ>
IQ_AVX2 void q3x_dot_pass(const uint8_t* w, int nb, const void* const* act, const IqChunk<NT>* packed,
                          float* const* out, int r0, int r1) {
    const __m256i lut = _mm256_set1_epi32(0x002b1908);
    const __m256i mask = _mm256_set1_epi8(3);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* b = w + (size_t) r * nb * q3x_bytes;
        __m256 acc[NT]{};
        for (int i = 0; i < nb; ++i, b += q3x_bytes) {
            if (r + 2 < r1) {
                const char* pf = (const char*) (b + (size_t) 2 * nb * q3x_bytes);
                _mm_prefetch(pf, _MM_HINT_T0);
                _mm_prefetch(pf + 64, _MM_HINT_T0);
            }
            __m256i sum[NT]{};
            __m256i signs = _mm256_loadu_si256((const __m256i*) (b + 64));
#pragma GCC unroll 2
            for (int h = 0; h < 2; ++h) {
                __m256i mag = _mm256_loadu_si256((const __m256i*) (b + 32 * h));
#pragma GCC unroll 4
                for (int j = 0; j < 4; ++j) {
                    const int c = h * 4 + j;
                    const __m256i m = _mm256_shuffle_epi8(lut, _mm256_and_si256(mag, mask));
                    mag = _mm256_srli_epi16(mag, 2);
                    // As in v3, keep a non-sign bit set for vpsignb.
                    const auto neg = c == 0 ? _mm256_or_si256(signs, _mm256_set1_epi8(1)) : signs;
                    if (c < 7) signs = _mm256_add_epi8(signs, signs);
                    if (c == 0) signs = _mm256_or_si256(signs, _mm256_set1_epi8(1));
                    const __m256i v = _mm256_sign_epi8(m, neg);
                    const __m256i scale = _mm256_load_si256((const __m256i*) kQ3xScaleLut.v[b[96 + c]]);
                    for (int t = 0; t < NT; ++t) {
                        const __m256i q = packed[i * 8 + c].q[t];
                        // abs(-128) is 128 as an unsigned byte. The signed operand is <= 43.
                        const __m256i d = SignQ ? _mm256_maddubs_epi16(m, _mm256_sign_epi8(q, neg))
                                                 : _mm256_maddubs_epi16(_mm256_abs_epi8(q), _mm256_sign_epi8(v, q));
                        sum[t] = _mm256_add_epi32(sum[t], _mm256_madd_epi16(d, scale));
                        IQ_CHAIN(NT > 1, sum[t]);
                    }
                }
            }
            const float dx = h2f(b[104] | (b[105] << 8));
            for (int t = 0; t < NT; ++t) {
                const float d = dx * ((const block_q8_K*) act[t])[i].d;
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sum[t]), acc[t]);
            }
        }
        for (int t = 0; t < NT; ++t) out[t][r - r0] = 0.125f * hsum_ggml(acc[t]);
    }
}

// Pack once per band, sharing the copy between gate and up. vpsignb
// cannot negate -128. Detect it while packing and sign the weight
// instead in that case, preserving the full input range.
template <int NT>
IQ_AVX2 void q3x_dot(const uint8_t* w, int nb, const void* const* act, float* const* out, int r0, int r1,
                     const uint8_t* up, float* const* uo) {
    if (r1 <= r0) return;
    thread_local std::vector<IqChunk<NT>> packed;
    packed.resize((size_t) nb * 8);
    __m256i mn = _mm256_setzero_si256();
    for (int i = 0; i < nb; ++i)
        for (int c = 0; c < 8; ++c)
            for (int t = 0; t < NT; ++t) {
                const auto* y = (const block_q8_K*) act[t];
                const auto q = _mm256_loadu_si256((const __m256i*) (y[i].qs + c * 32));
                packed[i * 8 + c].q[t] = q;
                mn = _mm256_min_epi8(mn, q);
            }
    if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(mn, _mm256_set1_epi8(-128)))) {
        q3x_dot_pass<NT, false>(w, nb, act, packed.data(), out, r0, r1);
        if (up) q3x_dot_pass<NT, false>(up, nb, act, packed.data(), uo, r0, r1);
    } else {
        q3x_dot_pass<NT, true>(w, nb, act, packed.data(), out, r0, r1);
        if (up) q3x_dot_pass<NT, true>(up, nb, act, packed.data(), uo, r0, r1);
    }
}

void q3x_scalar(const uint8_t* w, int nb, const void* act, float* out, int r0, int r1) {
    const auto* y = (const block_q8_K*) act;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* b = w + (size_t) r * nb * q3x_bytes;
        float a[8]{};
        for (int i = 0; i < nb; ++i, b += q3x_bytes) {
            int sum[8]{};
            for (int k = 0; k < 256; ++k) {
                const int c = k / 32;
                const int code = (b[c / 4 * 32 + k % 32] >> (2 * (c % 4))) & 3;
                const int mag = code == 0 ? 8 : code == 1 ? 25 : 43;
                const int scale = 2 * ((b[96 + c] >> ((k & 16) ? 4 : 0)) & 15) + 1;
                sum[k % 32 / 4] += y[i].qs[k] * scale * ((b[64 + k % 32] >> (7 - c)) & 1 ? -mag : mag);
            }
            const float d = h2f(b[104] | (b[105] << 8)) * y[i].d;
            for (int l = 0; l < 8; ++l) a[l] = std::fma(d, (float) sum[l], a[l]);
        }
        for (int n = 4; n; n /= 2)
            for (int l = 0; l < n; ++l) a[l] += a[l + n];
        out[r - r0] = 0.125f * a[0];
    }
}

// Unroll the eight chunks at every width. For wide calls the integer
// sums stay live across chunks and the float sums only move once a block.
template <int NT, bool kChunk>
IQ_F16C_NOINLINE void q3x_v3_pass(const uint8_t* w, int nb, const IqChunk<NT>* cbuf, const int8_t* const* qs,
                                  const float* yd, float* const* out, int r0, int r1) {
    const __m256i lut0 = _mm256_set1_epi32(0x002b1908);
    const __m256i lut1 = _mm256_setr_epi8(8,0,0,0, 25,0,0,0, 43,0,0,0, 0,0,0,0, 8,0,0,0, 25,0,0,0, 43,0,0,0, 0,0,0,0);
    const __m256i mask0 = _mm256_set1_epi8(3);
    const __m256i mask1 = _mm256_set1_epi8(12);
    const size_t row_b = (size_t) nb * q3x_bytes;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* b = w + (size_t) r * row_b;
        const char* pf = (const char*) (w + (size_t) (r + 2 < r1 ? r + 2 : r) * row_b);
        alignas(32) float acc_m[NT][8];
        __m256 acc[NT <= 4 ? NT : 1];
        if constexpr (NT <= 4) {
            for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
        } else {
            for (int t = 0; t < NT; ++t) _mm256_store_ps(acc_m[t], _mm256_setzero_ps());
        }
        for (int i = 0; i < nb; ++i, b += q3x_bytes, pf += q3x_bytes) {
            _mm_prefetch(pf, _MM_HINT_T0);
            _mm_prefetch(pf + 64, _MM_HINT_T0);
            __m256i sum[NT];
            for (int t = 0; t < NT; ++t) sum[t] = _mm256_setzero_si256();
            __m256i signs = _mm256_loadu_si256((const __m256i*) (b + 64));
            const auto half_step = [&](int h) IQ_F16C_IL {
                __m256i mag = _mm256_loadu_si256((const __m256i*) (b + 32 * h));
                const auto chunk = [&](int j) IQ_F16C_IL {
                    const int c = h * 4 + j;
                    const __m256i m = (j & 1) ? _mm256_shuffle_epi8(lut1, _mm256_and_si256(mag, mask1))
                                              : _mm256_shuffle_epi8(lut0, _mm256_and_si256(mag, mask0));
                    if (j == 1) mag = _mm256_srli_epi16(mag, 4);
                    // vpsignb treats zero as a request to zero the input.
                    // After consuming bit 7, insert a sentinel in bit 0.
                    // It reaches bit 6 on the last chunk and never changes a sign.
                    const auto neg = c == 0 ? _mm256_or_si256(signs, _mm256_set1_epi8(1)) : signs;
                    if (c < 7) signs = _mm256_add_epi8(signs, signs);
                    if (c == 0) signs = _mm256_or_si256(signs, _mm256_set1_epi8(1));
                    const __m256i scale = _mm256_load_si256((const __m256i*) kQ3xScaleLut.v[b[96 + c]]);
                    for (int t = 0; t < NT; ++t) {
                        __m256i q;
                        if constexpr (kChunk)
                            q = cbuf[i * 8 + c].q[t];
                        else
                            q = _mm256_load_si256((const __m256i*) (qs[t] + (size_t) i * 256 + (size_t) c * 32));
                        const __m256i sq = _mm256_sign_epi8(q, neg);
                        const __m256i d = _mm256_maddubs_epi16(m, sq);
                        sum[t] = _mm256_add_epi32(sum[t], _mm256_madd_epi16(d, scale));
                        IQ_CHAIN(NT > 1, sum[t]);
                    }
                };
#pragma GCC unroll 4
                for (int j = 0; j < 4; ++j) chunk(j);
            };
#pragma GCC unroll 2
            for (int h = 0; h < 2; ++h) half_step(h);
            uint16_t raw_h;
            std::memcpy(&raw_h, b + 104, 2);
            const float dx = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) raw_h)));
            for (int t = 0; t < NT; ++t) {
                const float d = dx * yd[(size_t) i * NT + t];
                if constexpr (NT <= 4) {
                    acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sum[t]), acc[t]);
                } else {
                    const __m256 av = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sum[t]),
                                                      _mm256_load_ps(acc_m[t]));
                    _mm256_store_ps(acc_m[t], av);
                }
            }
        }
        for (int t = 0; t < NT; ++t) {
            if constexpr (NT <= 4) out[t][r - r0] = 0.125f * hsum_ggml(acc[t]);
            else out[t][r - r0] = 0.125f * hsum_ggml(_mm256_load_ps(acc_m[t]));
        }
    }
}

template <int NT, bool FUSED_PAIR>
IQ_F16C_NOINLINE void q3x_v3_pass_pair(const uint8_t* w0, const uint8_t* w1, int nb, const int8_t* const* qs,
                                       const float* yd, float* const* out0, float* const* out1, int r0, int r1) {
    const __m256i lut0 = _mm256_set1_epi32(0x002b1908);
    const __m256i lut1 = _mm256_setr_epi8(8,0,0,0, 25,0,0,0, 43,0,0,0, 0,0,0,0, 8,0,0,0, 25,0,0,0, 43,0,0,0, 0,0,0,0);
    const __m256i mask0 = _mm256_set1_epi8(3);
    const __m256i mask1 = _mm256_set1_epi8(12);
    const __m256i one8 = _mm256_set1_epi8(1);
    const size_t row_b = (size_t) nb * q3x_bytes;
    int r = r0;
    const int step = FUSED_PAIR ? 1 : 2;
    for (; (FUSED_PAIR ? r < r1 : r + 1 < r1); r += step) {
        const uint8_t* b0 = w0 + (size_t) r * row_b;
        const uint8_t* b1 = FUSED_PAIR ? (w1 + (size_t) r * row_b) : (w0 + (size_t) (r + 1) * row_b);
        const char* pf0 = (const char*) (w0 + (size_t) (r + 2 < r1 ? r + 2 : r) * row_b);
        const char* pf1 = FUSED_PAIR ? (const char*) (w1 + (size_t) (r + 2 < r1 ? r + 2 : r) * row_b)
                                     : (const char*) (w0 + (size_t) (r + 3 < r1 ? r + 3 : r + 1) * row_b);
        alignas(32) float acc0_m[NT][8], acc1_m[NT][8];
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        if constexpr (NT > 1) {
            for (int t = 0; t < NT; ++t) {
                _mm256_store_ps(acc0_m[t], _mm256_setzero_ps());
                _mm256_store_ps(acc1_m[t], _mm256_setzero_ps());
            }
        }
        for (int i = 0; i < nb; ++i, b0 += q3x_bytes, b1 += q3x_bytes, pf0 += q3x_bytes, pf1 += q3x_bytes) {
            _mm_prefetch(pf0, _MM_HINT_T0); _mm_prefetch(pf0 + 64, _MM_HINT_T0);
            _mm_prefetch(pf1, _MM_HINT_T0); _mm_prefetch(pf1 + 64, _MM_HINT_T0);
            __m256i sum0[NT], sum1[NT];
            for (int t = 0; t < NT; ++t) sum0[t] = sum1[t] = _mm256_setzero_si256();
            __m256i signs0 = _mm256_loadu_si256((const __m256i*) (b0 + 64));
            __m256i signs1 = _mm256_loadu_si256((const __m256i*) (b1 + 64));
#pragma GCC unroll 2
            for (int h = 0; h < 2; ++h) {
                __m256i mag0 = _mm256_loadu_si256((const __m256i*) (b0 + 32 * h));
                __m256i mag1 = _mm256_loadu_si256((const __m256i*) (b1 + 32 * h));
#pragma GCC unroll 4
                for (int j = 0; j < 4; ++j) {
                    const int c = h * 4 + j;
                    __m256i qv[NT];
                    for (int t = 0; t < NT; ++t)
                        qv[t] = _mm256_load_si256((const __m256i*) (qs[t] + (size_t) i * 256 + (size_t) c * 32));
                    {
                        const __m256i m0 = (j & 1) ? _mm256_shuffle_epi8(lut1, _mm256_and_si256(mag0, mask1))
                                                   : _mm256_shuffle_epi8(lut0, _mm256_and_si256(mag0, mask0));
                        if (j == 1) mag0 = _mm256_srli_epi16(mag0, 4);
                        const auto neg0 = c == 0 ? _mm256_or_si256(signs0, one8) : signs0;
                        if (c < 7) signs0 = _mm256_add_epi8(signs0, signs0);
                        if (c == 0) signs0 = _mm256_or_si256(signs0, one8);
                        const __m256i sc0 = _mm256_load_si256((const __m256i*) kQ3xScaleLut.v[b0[96 + c]]);
                        for (int t = 0; t < NT; ++t) {
                            const __m256i d = _mm256_maddubs_epi16(m0, _mm256_sign_epi8(qv[t], neg0));
                            sum0[t] = _mm256_add_epi32(sum0[t], _mm256_madd_epi16(d, sc0));
                            IQ_CHAIN(true, sum0[t]);
                        }
                    }
                    {
                        const __m256i m1 = (j & 1) ? _mm256_shuffle_epi8(lut1, _mm256_and_si256(mag1, mask1))
                                                   : _mm256_shuffle_epi8(lut0, _mm256_and_si256(mag1, mask0));
                        if (j == 1) mag1 = _mm256_srli_epi16(mag1, 4);
                        const auto neg1 = c == 0 ? _mm256_or_si256(signs1, one8) : signs1;
                        if (c < 7) signs1 = _mm256_add_epi8(signs1, signs1);
                        if (c == 0) signs1 = _mm256_or_si256(signs1, one8);
                        const __m256i sc1 = _mm256_load_si256((const __m256i*) kQ3xScaleLut.v[b1[96 + c]]);
                        for (int t = 0; t < NT; ++t) {
                            const __m256i d = _mm256_maddubs_epi16(m1, _mm256_sign_epi8(qv[t], neg1));
                            sum1[t] = _mm256_add_epi32(sum1[t], _mm256_madd_epi16(d, sc1));
                            IQ_CHAIN(true, sum1[t]);
                        }
                    }
                }
            }
            uint16_t h0, h1;
            std::memcpy(&h0, b0 + 104, 2); std::memcpy(&h1, b1 + 104, 2);
            const float dx0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h0)));
            const float dx1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h1)));
            if constexpr (NT == 1) {
                const float yv = yd[(size_t) i];
                acc0 = _mm256_fmadd_ps(_mm256_set1_ps(dx0 * yv), _mm256_cvtepi32_ps(sum0[0]), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_set1_ps(dx1 * yv), _mm256_cvtepi32_ps(sum1[0]), acc1);
            } else {
                for (int t = 0; t < NT; ++t) {
                    const float yv = yd[(size_t) i * NT + t];
                    _mm256_store_ps(acc0_m[t], _mm256_fmadd_ps(_mm256_set1_ps(dx0 * yv), _mm256_cvtepi32_ps(sum0[t]), _mm256_load_ps(acc0_m[t])));
                    _mm256_store_ps(acc1_m[t], _mm256_fmadd_ps(_mm256_set1_ps(dx1 * yv), _mm256_cvtepi32_ps(sum1[t]), _mm256_load_ps(acc1_m[t])));
                }
            }
        }
        if constexpr (NT == 1) {
            out0[0][r - r0] = 0.125f * hsum_ggml(acc0);
            if constexpr (FUSED_PAIR) out1[0][r - r0] = 0.125f * hsum_ggml(acc1);
            else out0[0][r + 1 - r0] = 0.125f * hsum_ggml(acc1);
        } else {
            for (int t = 0; t < NT; ++t) {
                out0[t][r - r0] = 0.125f * hsum_ggml(_mm256_load_ps(acc0_m[t]));
                if constexpr (FUSED_PAIR) out1[t][r - r0] = 0.125f * hsum_ggml(_mm256_load_ps(acc1_m[t]));
                else out0[t][r + 1 - r0] = 0.125f * hsum_ggml(_mm256_load_ps(acc1_m[t]));
            }
        }
    }
    if constexpr (!FUSED_PAIR) {
        if (r < r1) {
            float* out_tail[NT];
            for (int t = 0; t < NT; ++t) out_tail[t] = out0[t] + (r - r0);
            q3x_v3_pass<NT, false>(w0, nb, nullptr, qs, yd, out_tail, r, r1);
        }
    }
}

template <int NT, bool PAIR>
IQ_F16C void q3x_dot_v3(const uint8_t* w0, const uint8_t* w1, int nb, const void* const* act,
                        float* const* out0, float* const* out1, int r0, int r1, LaneOptions opt) {
    if (r1 <= r0) return;
    constexpr int kNb = kc::iq_few::kMaxN / QK_K;
    constexpr bool kChunk = NT >= 5;

    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    struct Q3Cache {
        int nb = 0;
        const void* ptr[NT]{};
        uint64_t stamp[NT]{};
        std::vector<float> yd;
        std::vector<IqChunk<NT>> cbuf;
    };
    thread_local Q3Cache qc;
    bool qhit = false;
    uint64_t st[NT]{};
    if (opt.packed && qc.nb == nb) {
        qhit = true;
        for (int t = 0; t < NT; ++t) {
            st[t] = lane_pack_stamp(act[t], nb);
            if (!st[t] || qc.ptr[t] != act[t] || qc.stamp[t] != st[t]) { qhit = false; break; }
        }
    } else if (opt.packed) {
        for (int t = 0; t < NT; ++t) st[t] = lane_pack_stamp(act[t], nb);
    }
    if (!qhit) {
        qc.yd.resize((size_t) nb * NT);
        for (int i = 0; i < nb; ++i)
            for (int t = 0; t < NT; ++t) qc.yd[(size_t) i * NT + t] = y[t][i].d;
        if constexpr (kChunk) {
            qc.cbuf.resize((size_t) nb * 8);
            for (int i = 0; i < nb; ++i)
                for (int c = 0; c < 8; ++c)
                    for (int t = 0; t < NT; ++t)
                        qc.cbuf[i * 8 + c].q[t] = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + 32 * c));
        }
        qc.nb = opt.packed ? nb : 0;
        if (opt.packed) for (int t = 0; t < NT; ++t) qc.ptr[t] = act[t], qc.stamp[t] = st[t];
    }
    const float* const yd = qc.yd.data();
    const IqChunk<NT>* cbuf = kChunk ? qc.cbuf.data() : nullptr;
    alignas(64) int8_t local[kChunk ? 1 : NT][kChunk ? 1 : kNb * 256];
    thread_local std::vector<int8_t> heap_qs;
    const int8_t* qs[NT];
    if constexpr (kChunk) {
        (void) local;
    } else {
        if (nb <= kNb) {
            for (int t = 0; t < NT; ++t) {
                qs[t] = opt.packed ? kc::iq_few::packed_qs(y[t], nb) : local[t];
                if (!opt.packed)
                    for (int i = 0; i < nb; ++i) std::memcpy(local[t] + (size_t) i * 256, y[t][i].qs, 256);
            }
        } else {
            const size_t stride = (size_t) nb * 256;
            if (!opt.packed) heap_qs.resize((size_t) NT * stride + 64);
            int8_t* const base = opt.packed ? nullptr
                : reinterpret_cast<int8_t*>((reinterpret_cast<uintptr_t>(heap_qs.data()) + 63) & ~uintptr_t(63));
            for (int t = 0; t < NT; ++t) {
                qs[t] = opt.packed ? kc::iq_few::packed_qs(y[t], nb) : (base + (size_t) t * stride);
                if (!opt.packed)
                    for (int i = 0; i < nb; ++i) std::memcpy(base + (size_t) t * stride + (size_t) i * 256, y[t][i].qs, 256);
            }
        }
    }

    if constexpr (PAIR && NT <= 3) {
        q3x_v3_pass_pair<NT, true>(w0, w1, nb, qs, yd, out0, out1, r0, r1);
        return;
    }
    if constexpr (!PAIR && NT <= 2) {
        q3x_v3_pass_pair<NT, false>(w0, nullptr, nb, qs, yd, out0, nullptr, r0, r1);
        return;
    }
    q3x_v3_pass<NT, kChunk>(w0, nb, cbuf, qs, yd, out0, r0, r1);
    if constexpr (PAIR)
        q3x_v3_pass<NT, kChunk>(w1, nb, cbuf, qs, yd, out1, r0, r1);
}

template <bool PAIR>
void q3x_rows_v3(const uint8_t* gate, const uint8_t* up, int n, const void* const* act, int nt,
                   float* const* go, float* const* uo, int r0, int r1, LaneOptions opt) {
    const int nb = n / QK_K;
    const int passes = (nt + 7) / 8;
    for (int p = 0, t0 = 0; p < passes; ++p) {
        const int c = nt / passes + (p < nt % passes ? 1 : 0);
        float* const* up_out = PAIR ? uo + t0 : nullptr;
        switch (c) {
            case 1: q3x_dot_v3<1, PAIR>(gate, up, nb, act + t0, go + t0, up_out, r0, r1, opt); break;
            case 2: q3x_dot_v3<2, PAIR>(gate, up, nb, act + t0, go + t0, up_out, r0, r1, opt); break;
            case 3: q3x_dot_v3<3, PAIR>(gate, up, nb, act + t0, go + t0, up_out, r0, r1, opt); break;
            case 4: q3x_dot_v3<4, PAIR>(gate, up, nb, act + t0, go + t0, up_out, r0, r1, opt); break;
            case 5: q3x_dot_v3<5, PAIR>(gate, up, nb, act + t0, go + t0, up_out, r0, r1, opt); break;
            case 6: q3x_dot_v3<6, PAIR>(gate, up, nb, act + t0, go + t0, up_out, r0, r1, opt); break;
            case 7: q3x_dot_v3<7, PAIR>(gate, up, nb, act + t0, go + t0, up_out, r0, r1, opt); break;
            default: q3x_dot_v3<8, PAIR>(gate, up, nb, act + t0, go + t0, up_out, r0, r1, opt); break;
        }
        t0 += c;
    }
}

void q3x_rows(const uint8_t* w, int n, const void* const* act, int nt, float* const* out, int r0, int r1,
              int force_v3 = -1, LaneOptions opt = {}, const uint8_t* up = nullptr, float* const* uo = nullptr) {
    const int nb = n / QK_K;
    if (!isa().avx2) {
        for (int t = 0; t < nt; ++t) q3x_scalar(w, nb, act[t], out[t], r0, r1);
        if (up) for (int t = 0; t < nt; ++t) q3x_scalar(up, nb, act[t], uo[t], r0, r1);
        return;
    }
    const bool use_v3 = isa().f16c && (force_v3 >= 0 ? force_v3 != 0 : maya::ds4::w15::get(maya::ds4::w15::lane_q3x) >= 2);
    if (use_v3 && up) return q3x_rows_v3<true>(w, up, n, act, nt, out, uo, r0, r1, opt);
    if (use_v3) return q3x_rows_v3<false>(w, nullptr, n, act, nt, out, nullptr, r0, r1, opt);
    // Limit each pass to four live pairs of sums on Broadwell.
    while (nt >= 4) {
        q3x_dot<4>(w, nb, act, out, r0, r1, up, uo);
        nt -= 4;
        act += 4;
        out += 4;
        if (up) uo += 4;
    }
    if (nt == 3) q3x_dot<3>(w, nb, act, out, r0, r1, up, uo);
    if (nt == 2) q3x_dot<2>(w, nb, act, out, r0, r1, up, uo);
    if (nt == 1) q3x_dot<1>(w, nb, act, out, r0, r1, up, uo);
}

// the 4-bit rows against ggml-cpu's IQ2_XXS dot, bit for bit: random blocks (a small normal F16 scale), Q8_K
// activations from ggml's quantizer, up to 16 tokens, 13 rows of 8 blocks - re-coded, then dotted
bool q4x_check() {
    ggml_cpu_init();
    const ggml_type t = GGML_TYPE_IQ2_XXS;
    const int n = 2048, rows = 13;
    const size_t rb = ggml_row_size(t, n), bb = ggml_type_size(t), ab = ggml_row_size(GGML_TYPE_Q8_K, n);
    const size_t qb = q4x_row_bytes(n);
    uint64_t st = 0x9E3779B97F4A7C15ull;
    auto next = [&st] {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        return st;
    };
    std::vector<uint8_t> w(rb * rows), q((size_t) qb * rows);
    for (auto& b : w) b = (uint8_t) next();
    for (size_t o = 0; o < w.size(); o += bb) put_scale(t, &w[o], ggml_fp32_to_fp16(0.002f + 0.001f * (float) (next() % 16)));
    for (int r = 0; r < rows; ++r) q4x_convert_row(w.data() + (size_t) r * rb, n, q.data() + (size_t) r * qb);
    const auto* q8 = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
    const auto dot = ggml_get_type_traits_cpu(t)->vec_dot;
    for (int nt : {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16}) {
        std::vector<uint8_t> a(ab * (size_t) nt);
        std::vector<float> x((size_t) n), got((size_t) nt * rows), ref((size_t) nt * rows);
        std::vector<const void*> ap((size_t) nt);
        std::vector<float*> op((size_t) nt);
        for (int k = 0; k < nt; ++k) {
            for (auto& v : x) v = ((float) (next() % 2001) - 1000.0f) * 1e-3f;
            q8->from_float(x.data(), a.data() + ab * (size_t) k, n);
            ap[(size_t) k] = a.data() + ab * (size_t) k;
            op[(size_t) k] = got.data() + (size_t) k * rows;
        }
        q4x_rows_n(q.data(), qb, n, ap.data(), nt, op.data(), 0, rows);
        for (int k = 0; k < nt; ++k)
            for (int r = 0; r < rows; ++r) dot(n, &ref[(size_t) k * rows + r], 0, w.data() + (size_t) r * rb, 0, ap[(size_t) k], 0, 1);
        if (std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) != 0) return false;
    }
    return true;
}

// the q4x16 rows against ggml-cpu's IQ2_XS / IQ2_S dot (`type`), bit for bit: random blocks (every grid index, sign
// and 4-bit scale field drawn; a small normal F16 scale) plus rows of all-extreme fields, Q8_K activations from ggml's
// quantizer (uniform, and spiky ones: mostly zeros with a few +-127 a block), up to 16 tokens, 13 rows of 8 blocks
bool q4x16_check(int type, bool q3x = false, int q3x_v3 = 0) {
    ggml_cpu_init();
    const ggml_type t = (ggml_type) type;
    const int n = 2048, rows = 13;
    const size_t rb = ggml_row_size(t, n), bb = ggml_type_size(t), ab = ggml_row_size(GGML_TYPE_Q8_K, n);
    const size_t qb = q3x ? iq_cpu_q3x_row_bytes(type, n) : q4x16_row_bytes(n);
    uint64_t st = 0xD1B54A32D192ED03ull ^ (uint64_t) type;
    auto next = [&st] {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        return st;
    };
    std::vector<uint8_t> w(rb * rows), q((size_t) qb * rows);
    for (auto& b : w) b = (uint8_t) next();
    std::memset(w.data(), 0xFF, rb);       // (row 0: every field at its maximum - 15 scales, all signs negative)
    std::memset(w.data() + rb, 0x00, rb);  // (row 1: every field 0)
    for (size_t o = 0; o < w.size(); o += bb) put_scale(t, &w[o], ggml_fp32_to_fp16(0.002f + 0.001f * (float) (next() % 16)));
    if (q3x) iq_cpu_q3x_convert(type, w.data(), rb, rows, n, q.data());
    else
        for (int r = 0; r < rows; ++r)
            q4x16_convert_row(type, w.data() + (size_t) r * rb, n, q.data() + (size_t) r * qb);
    const auto* q8 = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
    const auto dot = ggml_get_type_traits_cpu(t)->vec_dot;
    for (int spiky = 0; spiky < 2; ++spiky)
        for (int nt : {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 16}) {
            std::vector<uint8_t> a(ab * (size_t) nt);
            std::vector<float> x((size_t) n), got((size_t) nt * rows), ref((size_t) nt * rows);
            std::vector<const void*> ap((size_t) nt);
            std::vector<float*> op((size_t) nt);
            for (int k = 0; k < nt; ++k) {
                for (auto& v : x) {
                    v = ((float) (next() % 2001) - 1000.0f) * 1e-3f;
                    if (spiky) v = next() % 16 == 0 ? (next() & 1 ? 50.0f : -50.0f) : v * 1e-3f;
                }
                q8->from_float(x.data(), a.data() + ab * (size_t) k, n);
                ap[(size_t) k] = a.data() + ab * (size_t) k;
                op[(size_t) k] = got.data() + (size_t) k * rows;
            }
            if (q3x) q3x_rows(q.data(), n, ap.data(), nt, op.data(), 0, rows, q3x_v3);
            else q4x16_rows_n(q.data(), qb, n, ap.data(), nt, op.data(), 0, rows);
            for (int k = 0; k < nt; ++k)
                for (int r = 0; r < rows; ++r)
                    dot(n, &ref[(size_t) k * rows + r], 0, w.data() + (size_t) r * rb, 0, ap[(size_t) k], 0, 1);
            if (std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) != 0) return false;
        }
    return true;
}

// The weights the variants are timed on (own()): rows of the type in a buffer larger than a CPU's
// caches, walked in turn - in the lane each call's experts come from RAM, and a form with a large table (IQ2_XXS's
// one-table forms: 256 KB) loses its edge to the weights' traffic there, which rows that stay in the caches (a small
// set timed over and over) never show: on Sun's Zen 5 a one-table form timed 39 us there against the blend form's 43
// ran a lane call in 5.5-6.2 ms against its 5.15; on streamed rows it times 94-121 us against 76-92
// (the rows' length: the engine's, when it said - iq_cpu_row_hint - else 4096.  A row's own work beside its blocks'
//  weighs more in short rows: on Sun's Zen 5 the AVX2 blend rows and the AVX-512 rows timed alike on rows of 4096 and
//  the lane's calls on rows of 1536 ran 6-11 % apart)
std::atomic<int> g_row_hint{0};
int tv_n() {
    const int h = g_row_hint.load(std::memory_order_relaxed);
    return h > 0 ? h : 4096;
}
struct TvBuf {
    std::vector<uint8_t> w;
    size_t rb = 0, rows = 0, at = 0;
    TvBuf(int type, size_t bytes) {
        const ggml_type t = (ggml_type) type;
        rb = ggml_row_size(t, tv_n());
        rows = std::max<size_t>(64, bytes / rb);
        w.resize(rb * rows);
        uint64_t st = 0x2545F4914F6CDD1Dull;
        for (size_t o = 0; o + 8 <= w.size(); o += 8) {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            std::memcpy(&w[o], &st, 8);
        }
        const size_t bb = ggml_type_size(t);
        const ggml_fp16_t d = ggml_fp32_to_fp16(0.003f);
        for (size_t o = 0; o + bb <= w.size(); o += bb) put_scale(t, &w[o], d);
    }
    const uint8_t* next(size_t n_rows) {   // the next n_rows, the oldest the caches hold the least
        if (at + n_rows > rows) at = 0;
        const uint8_t* p = w.data() + at * rb;
        at += n_rows;
        return p;
    }
};
// the time (us, best of 5 rounds) of 32 rows of 16 blocks of the type against nt tokens: ours with the IQ3 grids as
// broadcasts + blends (variant 1) or by vpgatherdd (2) - IQ2_XXS: its one-table form (2) - or the native lane's rows
// (0: the GLM lane's / ggml-cpu's), on big's rows when given (every call fresh ones), else on one small set
double time_variant(int type, int variant, int nt = 1, TvBuf* big = nullptr) {
    const ggml_type t = (ggml_type) type;
    const int n = big ? tv_n() : 4096, rows = std::max(8, 32 * 4096 / n);   // (the same work a call whatever n)
    const size_t rb = ggml_row_size(t, n), bb = ggml_type_size(t), ab = ggml_row_size(GGML_TYPE_Q8_K, n);
    std::vector<uint8_t> w(big ? 0 : rb * rows), a(ab * (size_t) nt);
    uint32_t s = 12345u;
    for (auto& b : w) b = (uint8_t) ((s = s * 1664525u + 1013904223u) >> 24);
    for (size_t o = 0; o < w.size(); o += bb) {
        const ggml_fp16_t d = ggml_fp32_to_fp16(0.003f);
        put_scale(t, &w[o], d);
    }
    auto rows_w = [&]() -> const uint8_t* { return big ? big->next((size_t) rows) : w.data(); };
    std::vector<float> x((size_t) n), y((size_t) rows * nt);
    std::vector<const void*> ap((size_t) nt);
    std::vector<float*> yp((size_t) nt);
    for (int k = 0; k < nt; ++k) {
        for (auto& v : x) v = (float) ((int) ((s = s * 1664525u + 1013904223u) >> 16) - 32768) / 32768.0f;
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(x.data(), a.data() + ab * (size_t) k, n);
        ap[(size_t) k] = a.data() + ab * (size_t) k;
        yp[(size_t) k] = y.data() + (size_t) rows * k;
    }
    kc::NativeFmt nf;   // (the native rows timed as a gate / up pair of the same rows: 2 x rows dots, as ours below)
    std::string err;
    if (variant == 0 && !kc::native_fmt(type, type, n, QK_K, nf, err)) return 1e30;
    bool* gflag = type == GGML_TYPE_IQ3_XXS ? &g_gather18 : type == GGML_TYPE_IQ3_S ? &g_gather21 :
                  type == GGML_TYPE_IQ2_XXS ? &g_ct16 : nullptr;
    const bool keep = gflag != nullptr && *gflag;
    if (gflag != nullptr) *gflag = variant == 2;
    int* gv = type == GGML_TYPE_IQ2_XXS ? &g_iq2v : type == GGML_TYPE_IQ2_S ? &g_iq2sv :
              type == GGML_TYPE_IQ3_XXS ? &g_iq3v : type == GGML_TYPE_IQ3_S ? &g_iq3sv :
              type == GGML_TYPE_IQ4_XS ? &g_iq4v : nullptr;
    const int keep_v = gv != nullptr ? *gv : 0;   // (IQ2_XXS / IQ2_S / IQ3_XXS / IQ3_S / IQ4_XS: variant 2 + v = the second-
    if (gv != nullptr) *gv = variant >= 3 ? variant - 2 : 0;   //  generation form v, for every call while timed)
    bool* gm = type == GGML_TYPE_IQ3_XXS ? &g_iq3v_multi : type == GGML_TYPE_IQ3_S ? &g_iq3sv_multi :
               type == GGML_TYPE_IQ4_XS ? &g_iq4v_multi : nullptr;
    const bool keep_m = gm != nullptr && *gm;
    if (gm != nullptr) *gm = true;
    double best = 1e30;
    for (int round = 0; round < 6; ++round) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int rep = 0; rep < 4; ++rep) {
            const uint8_t* w1 = rows_w();
            const uint8_t* w2 = rows_w();
            if (variant == 0) {
                kc::native_gu_rows_split(nf, w1, w2, ap.data(), nt, yp.data(), 0, rows,
                                         std::numeric_limits<float>::infinity());
            } else {
                own_rows(type, w1, rb, n, ap.data(), nt, yp.data(), 0, rows);
                own_rows(type, w2, rb, n, ap.data(), nt, yp.data(), 0, rows);
            }
        }
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        if (round > 0) best = std::min(best, us);
    }
    if (gflag != nullptr) *gflag = keep;
    if (gv != nullptr) *gv = keep_v;
    if (gm != nullptr) *gm = keep_m;
    return best;
}
#endif  // IQ_X86

#if defined(IQ_X86)
// the 4-bit rows' forms (iq_cpu_q4x_ok, once its rows above passed q4x_check): each second-generation form this CPU
// runs checked the same way, then all timed on 64 MB of streamed rows (as the lane's come from RAM) at 1 and 4 tokens
// in turns, the fastest over both kept (they give the same bits: the choice is time only).  DS4_Q4XV=0: the rows above
void q4x_pick() {
    const char* e = std::getenv("DS4_Q4XV");
    if (e != nullptr && std::atoi(e) == 0) return;
    bool vok[4] = {true, isa().avx2, isa().avx2 && isa().vnni256 && kc::iq3v::vnni_form(), isa().z512};
    for (int v = 1; v <= 3; ++v)
        if (vok[v]) {
            g_q4xv = v;
            vok[v] = q4x_check();
            g_q4xv = 0;
        }
    const int n = tv_n() % QK_K == 0 ? tv_n() : 4096, rows = std::max(8, 32 * 4096 / n);
    const size_t qb = q4x_row_bytes(n), ib = ggml_row_size(GGML_TYPE_IQ2_XXS, n), ab = ggml_row_size(GGML_TYPE_Q8_K, n);
    const size_t nr = std::max<size_t>(64, ((size_t) 64 << 20) / qb);
    std::vector<uint8_t> src(ib), q(qb * nr), a(ab * 4);
    uint64_t st = 0x2545F4914F6CDD1Dull;
    auto next = [&st] {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        return st;
    };
    for (size_t r = 0; r < nr; ++r) {   // (random IQ2_XXS rows, re-coded)
        for (auto& b : src) b = (uint8_t) next();
        for (size_t o = 0; o < ib; o += sizeof(block_iq2_xxs)) put_scale(GGML_TYPE_IQ2_XXS, &src[o], ggml_fp32_to_fp16(0.003f));
        q4x_convert_row(src.data(), n, q.data() + r * qb);
    }
    std::vector<float> x((size_t) n), y((size_t) rows * 4);
    std::vector<const void*> ap(4);
    std::vector<float*> yp(4);
    for (int k = 0; k < 4; ++k) {
        for (auto& v : x) v = (float) ((int) (next() >> 48) - 32768) / 32768.0f;
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(x.data(), a.data() + ab * (size_t) k, n);
        ap[(size_t) k] = a.data() + ab * (size_t) k;
        yp[(size_t) k] = y.data() + (size_t) rows * k;
    }
    size_t at = 0;
    auto time_v = [&](int v, int nt) {   // (us, the best of 5 rounds of 8 calls, every call fresh rows)
        g_q4xv = v;
        double best = 1e30;
        for (int round = 0; round < 6; ++round) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int rep = 0; rep < 8; ++rep) {
                if (at + (size_t) rows > nr) at = 0;
                q4x_rows_n(q.data() + at * qb, qb, n, ap.data(), nt, yp.data(), 0, rows);
                at += (size_t) rows;
            }
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            if (round > 0) best = std::min(best, us);
        }
        g_q4xv = 0;
        return best;
    };
    double t1[4] = {1e30, 1e30, 1e30, 1e30}, t4[4] = {1e30, 1e30, 1e30, 1e30};
    for (int it = 0; it < 4; ++it)
        for (int v = 0; v <= 3; ++v)
            if (vok[v]) {
                t1[v] = std::min(t1[v], time_v(v, 1));
                t4[v] = std::min(t4[v], time_v(v, 4));
            }
    int best = 0;
    std::string rep;
    for (int v = 0; v <= 3; ++v) {
        if (vok[v] && t1[v] + t4[v] < t1[best] + t4[best]) best = v;
        rep += " v" + std::to_string(v) + " " + (vok[v] ? std::to_string((int) t1[v]) + "/" + std::to_string((int) t4[v]) : std::string("-"));
    }
    g_q4xv = best;
    if (std::getenv("DS4_IQ_VERBOSE") != nullptr)
        std::fprintf(stderr, "ds4: CPU lane 4-bit IQ2_XXS rows (us at 1 / 4 tokens):%s -> v%d\n", rep.c_str(), best);
}

// IQ4_XS (own()): the second-generation forms this CPU runs, each checked against ggml-cpu's dot, timed against the
// native lane's rows and taken when clearly faster (10 %, as the other types) - a call of several tokens too where
// faster at 4 tokens, else the native lane's multi-token rows.  DS4_IQ4V=0: never (the native lane's rows, as
// before); no_timing (DS4_IQ_OWN=1): the widest form that gives ggml-cpu's bits
bool own_iq4(int type, bool no_timing) {
    const char* e = std::getenv("DS4_IQ4V");
    if (e != nullptr && std::atoi(e) == 0) return false;
    bool vok[4] = {false, isa().avx2, isa().avx2 && isa().vnni256 && kc::iq3v::vnni_form(), isa().z512};
    for (int v = 1; v <= 3; ++v)
        if (vok[v]) {
            g_iq4v = v;
            g_iq4v_multi = true;
            vok[v] = own_check(type);
            g_iq4v = 0;
            g_iq4v_multi = false;
        }
    if (no_timing) {
        for (int v = 3; v >= 1; --v)
            if (vok[v]) {
                g_iq4v = v;
                g_iq4v_multi = true;
                return true;
            }
        return false;
    }
    TvBuf big(type, (size_t) 64 << 20);   // (the weights streamed from RAM, as the lane's are)
    double tn = 1e30, tvs[4] = {1e30, 1e30, 1e30, 1e30};
    for (int it = 0; it < 5; ++it) {
        tn = std::min(tn, time_variant(type, 0, 1, &big));
        for (int v = 1; v <= 3; ++v)
            if (vok[v]) tvs[v] = std::min(tvs[v], time_variant(type, 2 + v, 1, &big));
    }
    int best = 0;
    double tv = 1e30;
    std::string vrep;
    for (int v = 1; v <= 3; ++v) {
        if (vok[v] && tvs[v] < tv) tv = tvs[v], best = v;
        vrep += " v" + std::to_string(v) + " " + (vok[v] ? std::to_string((int) tvs[v]) : std::string("-"));
    }
    const bool take = best > 0 && tv < 0.9 * tn;
    if (take) {
        g_iq4v = best;
        double tn4 = 1e30, tv4 = 1e30;
        for (int it = 0; it < 3; ++it) {
            tn4 = std::min(tn4, time_variant(type, 0, 4, &big));
            tv4 = std::min(tv4, time_variant(type, 2 + best, 4, &big));
        }
        g_iq4v_multi = tv4 < 0.9 * tn4;
        vrep += " | 4 tokens: native " + std::to_string((int) tn4) + " us, v" + std::to_string(best) + " " +
                std::to_string((int) tv4) + " us";
    }
    if (std::getenv("DS4_IQ_VERBOSE") != nullptr)
        std::fprintf(stderr, "ds4: CPU lane %s rows (1 token): native %.0f us,%s -> %s\n", ggml_type_name((ggml_type) type),
                     tn, vrep.c_str(), take ? (std::string("ours (v") + std::to_string(best) + ")").c_str() : "native");
    return take;
}
#endif

#if defined(IQ_X86)
// (AVX without AVX2) own() for IQ3_XXS (k 0), IQ3_S (1), IQ2_XXS (2), IQ2_S (3): iq_rows_avx1, checked against
// ggml-cpu's dot (IQ2_XXS in both forms), then timed against the native lane's rows - on such a CPU the 128-bit rows of
// src/kernels/cpu/iq_avx1.cpp (bit for bit ggml-cpu's dot too), or ggml-cpu's dot for a type they lack - at 1, 2 and 4
// tokens a call; ours from the first count where they are clearly faster (10 %),
// as the AVX-512 rows' x512_from.  A row's decode is the same work at one token, so the gain is in the calls of
// several (a prompt's CPU share, parallel conversations, a verify window).  DS4_IQ_OWN=1: ours from one token, untimed.
int g_avx1_from[4] = {1 << 30, 1 << 30, 1 << 30, 1 << 30};
bool own_avx1(int type, int k, int mode) {
    static std::once_flag once[4];
    static bool ok[4];
    if (mode == 0) return false;
    std::call_once(once[k], [&] {
        const char* name = ggml_type_name((ggml_type) type);
        const bool good = own_check(type);
        bool good_ct = false;   // (IQ2_XXS: the signed grid from one table, as the AVX2 rows' second form)
        if (k == 2) {
            g_ct16 = true;
            good_ct = own_check(type);
            g_ct16 = false;
        }
        if (!good && !good_ct) {
            std::fprintf(stderr, "ds4: CPU lane %s rows: the native lane's (ours on AVX differ from ggml-cpu's dot in this build)\n",
                         name);
            return;
        }
        if (mode == 1) {
            if (k == 2) g_ct16 = !good;
            g_avx1_from[k] = 1;
            ok[k] = true;
            return;
        }
        std::string times;
        for (int nt : {1, 2, 4}) {
            double tn = 1e30, tb = 1e30, tc = 1e30;
            for (int it = 0; it < 5; ++it) {   // (in turns, the best of each, as own() does)
                tn = std::min(tn, time_variant(type, 0, nt));
                if (good) tb = std::min(tb, time_variant(type, 1, nt));
                if (good_ct) tc = std::min(tc, time_variant(type, 2, nt));
            }
            char b[96];
            std::snprintf(b, sizeof b, "%s%d: %.0f / %.0f us", times.empty() ? "" : ", ", nt, tn, std::min(tb, tc));
            times += b;
            if (std::min(tb, tc) < 0.9 * tn) {
                g_avx1_from[k] = nt;
                if (k == 2) g_ct16 = tc < tb;
                ok[k] = true;
                break;
            }
        }
        if (ok[k])
            std::fprintf(stderr, "ds4: CPU lane %s rows: ours (AVX) from %d token%s a call%s (native / ours by tokens: %s)\n",
                         name, g_avx1_from[k], g_avx1_from[k] > 1 ? "s" : "", k == 2 && g_ct16 ? ", one table" : "",
                         times.c_str());
        else
            std::fprintf(stderr, "ds4: CPU lane %s rows: the native lane's (ours on AVX no faster: %s)\n", name, times.c_str());
    });
    return ok[k];
}
#endif  // IQ_X86

// our rows for this type, here: IQ3_XXS / IQ3_S on AVX2 or AVX-512 VBMI, IQ2_XXS / IQ2_S / IQ1_S on AVX2 - checked once
// against ggml-cpu's dot (each variant), then the fastest of ours and the native lane's measured on this CPU (they
// give the same bits, so the choice changes no answer).  DS4_IQ_OWN=0: the native lane's rows; =1: ours without
// measuring (DS4_IQ_GATHER=1: the IQ3 grids by vpgatherdd); DS4_IQ_AVX2=1: our AVX2 rows on an AVX-512 CPU too.
// IQ2_XS / IQ1_M (and IQ3_XXS with DS4_IQ512=1) on the AVX-512 rows without VBMI where x512_from says so, checked the
// same way and not timed.  IQ2_XXS / IQ2_S / IQ3_XXS: also the second-generation forms (iq2v_rows.hpp, iq3v_rows.hpp)
// in the same timing; IQ4_XS: those forms only (own_iq4), against the native lane's rows.  On AVX without AVX2:
// own_avx1.
bool own(int type) {
#if defined(IQ_X86)
    int k;
    switch (type) {
        case GGML_TYPE_IQ3_XXS: k = 0; break;
        case GGML_TYPE_IQ3_S: k = 1; break;
        case GGML_TYPE_IQ2_XXS: k = 2; break;
        case GGML_TYPE_IQ2_S: k = 3; break;
        case GGML_TYPE_IQ1_S: k = 4; break;
        case GGML_TYPE_IQ2_XS: k = 5; break;
        case GGML_TYPE_IQ1_M: k = 6; break;
        case GGML_TYPE_IQ4_XS: k = 7; break;   // (the second-generation rows only: iq3v_rows.hpp)
        default: return false;
    }
    static int mode = -1;   // DS4_IQ_OWN: -1 measured, 0 never, 1 always
    static bool force_avx2 = false, force_gather = false;
    static const bool allowed = [] {
        const char* v = std::getenv("DS4_IQ_OWN");
        mode = v == nullptr ? -1 : std::atoi(v) != 0 ? 1 : 0;
        const char* a2 = std::getenv("DS4_IQ_AVX2");
        force_avx2 = a2 != nullptr && std::atoi(a2) != 0;
        const char* gt = std::getenv("DS4_IQ_GATHER");
        force_gather = gt != nullptr && std::atoi(gt) != 0;
        g_codes_ok = build_codes3();   // (the 512-bit rows' tables; without them those rows are not used)
        build_ks64();
        build_ct2x();
        build_avx1_tabs();
        return mode != 0 && (isa().avx2 || isa().avx1);
    }();
    if (!isa().avx2) return isa().avx1 && k <= 3 && own_avx1(type, k, mode);   // (AVX without AVX2: the four IQ2 / IQ3)
    // (IQ2 on an AVX-512 CPU: timed against the GLM lane's AVX-512 rows like any native rows - on Sun's Zen 5 the
    //  blend form ran a lane call of IQ2_XXS 11 % faster at one thread, 6 % at 16; DS4_IQ_AVX2=0: the AVX-512 rows
    //  without timing, as before.  IQ1_S has no such rows)
    const char* a2v = std::getenv("DS4_IQ_AVX2");
    const bool avx2_off = a2v != nullptr && std::atoi(a2v) == 0;
    if (!allowed || ((k == 2 || k == 3) && isa().w512 && avx2_off && !force_avx2) || (k == 4 && !isa().f16c) ||
        (k == 6 && x512_from(type) == 0))
        return false;
    static std::once_flag once[8];
    static bool ok[8];
    std::call_once(once[k], [&] {
        if (k == 7) {   // (IQ4_XS: the second-generation forms against the native lane's rows, nothing before them)
            ok[k] = own_iq4(type, mode == 1);
            return;
        }
        if (x512_from(type) > 0) {   // (the AVX-512 rows without VBMI: chosen by the CPU, x512_from)
            bool good = false;
            if (k == 6) {   // (IQ1_M: the last step's form that gives ggml-cpu's bits, gcc's FMA first)
                for (bool fused : {true, false}) {
                    g_iq1m_fma = fused;
                    if ((good = own_check(type) && iq1m_rounding_check(x512_rows<29>))) break;
                }
            } else {
                if (k == 0) g_x512_18 = true;
                good = own_check(type);
            }
            const int from = x512_from(type);
            if (good)
                std::fprintf(stderr, "ds4: CPU lane %s rows: AVX-512%s%s\n", ggml_type_name((ggml_type) type),
                             k != 6 && isa().pop512 ? " (VPOPCNTDQ)" : "", from > 1 ? ", from 2 tokens a call" : "");
            else
                std::fprintf(stderr, "ds4: CPU lane %s rows: not the AVX-512 ones (they differ from ggml-cpu's dot in this "
                                     "build)\n", ggml_type_name((ggml_type) type));
            if (good || k != 0) {
                ok[k] = good;
                return;
            }
            g_x512_18 = false;   // (IQ3_XXS: the rows above, chosen as before)
        }
        const bool no_pdep = k == 4 && iq1_no_pdep();
        bool* gflag = k == 0 ? &g_gather18 : k == 1 ? &g_gather21 : k == 2 ? &g_ct16 : nullptr;   // (the second form)
        bool good = false;
        if (k == 4) {   // (IQ1_S: the float steps' form that gives ggml-cpu's bits, gcc's FMAs first)
            for (int m : {3, 0, 1, 2}) {
                g_iq1_fma = m;
                if ((good = own_check(type))) break;
            }
        } else {
            good = own_check(type);   // (the blend form; the 512-bit rows where they serve)
        }
        bool good_g = false;
        if (gflag != nullptr) {
            *gflag = true;
            good_g = own_check(type);
            *gflag = false;
        }
        if (mode == 1) {
            if (gflag != nullptr) *gflag = force_gather && good_g;
            ok[k] = good || (force_gather && good_g);
            return;
        }
        if (no_pdep) {   // (IQ1_S without pdep: ours whenever they give ggml-cpu's bits - nothing to time against a
            ok[k] = good;   // dot that runs pdep in microcode here, or that the test asked to leave out)
            std::fprintf(stderr, "ds4: CPU lane IQ1_S rows: %s\n",
                         !good ? "ggml-cpu's (ours differ from its dot in this build)"
                         : pdep_slow_cpu() ? "ours without pdep (this CPU runs pdep in microcode)"
                                           : "ours without pdep (DS4_IQ1_PDEP=0)");
            return;
        }
        // the variants timed in turns, the best of each kept (other work on the machine - the load's read-ahead, the
        // prompt - then hits them alike), and ours taken only when clearly faster (10 %): the choice changes no answer,
        // a wrong one costs time (Uranus' Golden Cove: one-shot timings 30-80 % apart run to run, the choice flipping)
        // (IQ1_S timed on 4 tokens, where the two differ most: ours are ~2.3x ggml-cpu's there, ~1.25x on one)
        const int nt = k == 4 ? 4 : k == 5 ? 6 : 1;
        double tn = 1e30, tb = 1e30, tg = 1e30;
        TvBuf big(type, (size_t) 64 << 20);   // (the weights streamed from RAM, as the lane's are)
        for (int it = 0; it < 5; ++it) {
            tn = std::min(tn, time_variant(type, 0, nt, &big));
            if (good) tb = std::min(tb, time_variant(type, 1, nt, &big));
            if (good_g) tg = std::min(tg, time_variant(type, 2, nt, &big));
        }
        if (gflag != nullptr) *gflag = tg < tb;
        double tv = 1e30;
        std::string vrep;
        if (k == 2 || k == 3) {   // (IQ2_XXS / IQ2_S: the second-generation forms this CPU runs, each checked
                                  //  against ggml-cpu's dot)
            int& gv = k == 2 ? g_iq2v : g_iq2sv;
            bool& gmulti = k == 2 ? g_iq2v_multi : g_iq2sv_multi;
            static const bool v_on = [] {   // (DS4_IQ2V=0: never these forms - the lane's rows as before)
                const char* e = std::getenv("DS4_IQ2V");
                return e == nullptr || std::atoi(e) != 0;
            }();
            bool vok[4] = {false, v_on && isa().avx2, v_on && isa().avx2 && isa().vnni256 && kc::iq2v::vnni_form(),
                           v_on && isa().z512};
            for (int v = 1; v <= 3; ++v)
                if (vok[v]) {
                    gv = v;
                    vok[v] = own_check(type);
                    gv = 0;
                }
            double tvs[4] = {1e30, 1e30, 1e30, 1e30};
            for (int it = 0; it < 5; ++it)
                for (int v = 1; v <= 3; ++v)
                    if (vok[v]) tvs[v] = std::min(tvs[v], time_variant(type, 2 + v, nt, &big));
            int best = 0;
            for (int v = 1; v <= 3; ++v) {
                if (vok[v] && tvs[v] < tv) tv = tvs[v], best = v;
                vrep += " v" + std::to_string(v) + " " + (vok[v] ? std::to_string((int) tvs[v]) : std::string("-"));
            }
            if (best > 0 && tv < std::min(tb, tg)) {
                gv = best;
                if (gflag != nullptr) *gflag = false;
            }
            // (an AVX-512 CPU's calls of several tokens: the native lane's AVX-512 rows unless the form is faster at 4)
            if (gv > 0 && isa().w512) {
                double tn4 = 1e30, tv4 = 1e30;
                for (int it = 0; it < 3; ++it) {
                    tn4 = std::min(tn4, time_variant(type, 0, 4, &big));
                    tv4 = std::min(tv4, time_variant(type, 2 + gv, 4, &big));
                }
                gmulti = tv4 < 0.9 * tn4;
                vrep += " | 4 tokens: native " + std::to_string((int) tn4) + " us, v" + std::to_string(gv) + " " +
                        std::to_string((int) tv4) + " us";
            }
        }
        else if (k == 0) {   // (IQ3_XXS: the second-generation forms, as IQ2's; the calls of several tokens keep the
                             //  rows above unless the form is faster at 4)
            static const bool v_on = [] {   // (DS4_IQ3V=0: never these forms - the rows as before)
                const char* e = std::getenv("DS4_IQ3V");
                return e == nullptr || std::atoi(e) != 0;
            }();
            const bool vn = isa().vnni256 && kc::iq3v::vnni_form();
            bool vok[6] = {false, v_on && isa().avx2, v_on && isa().avx2 && vn, v_on && isa().avx2,
                           v_on && isa().avx2 && vn, v_on && isa().z512};
            for (int v = 1; v <= 5; ++v)
                if (vok[v]) {
                    g_iq3v = v;
                    g_iq3v_multi = true;
                    vok[v] = own_check(type);
                    g_iq3v = 0;
                    g_iq3v_multi = false;
                }
            double tvs[6] = {1e30, 1e30, 1e30, 1e30, 1e30, 1e30};
            for (int it = 0; it < 5; ++it)
                for (int v = 1; v <= 5; ++v)
                    if (vok[v]) tvs[v] = std::min(tvs[v], time_variant(type, 2 + v, nt, &big));
            int best = 0;
            for (int v = 1; v <= 5; ++v) {
                if (vok[v] && tvs[v] < tv) tv = tvs[v], best = v;
                vrep += " v" + std::to_string(v) + " " + (vok[v] ? std::to_string((int) tvs[v]) : std::string("-"));
            }
            if (best > 0 && tv < std::min(tb, tg)) {
                g_iq3v = best;
                const bool g2 = gflag != nullptr && *gflag;   // (the rows above as chosen: the blend or gather form)
                if (g2 ? good_g : good) {
                    double to4 = 1e30, tv4 = 1e30;
                    for (int it = 0; it < 3; ++it) {
                        to4 = std::min(to4, time_variant(type, g2 ? 2 : 1, 4, &big));
                        tv4 = std::min(tv4, time_variant(type, 2 + best, 4, &big));
                    }
                    g_iq3v_multi = tv4 < to4;
                    vrep += " | 4 tokens: before " + std::to_string((int) to4) + " us, v" + std::to_string(best) + " " +
                            std::to_string((int) tv4) + " us";
                } else {
                    g_iq3v_multi = true;   // (the rows above differ from ggml-cpu's dot here: the form for every call)
                }
            }
        } else if (k == 1) {   // (IQ3_S: second-generation AVX-512 VBMI+VNNI nibble-vpermi2b form, checked & timed)
            static const bool v_on = [] {   // (DS4_IQ3SV=0: disable second-generation IQ3_S form)
                const char* e = std::getenv("DS4_IQ3SV");
                return e == nullptr || std::atoi(e) != 0;
            }();
            bool vok1 = v_on && isa().z512;
            if (vok1) {
                g_iq3sv = 1;
                g_iq3sv_multi = true;
                vok1 = own_check(type);
                g_iq3sv = 0;
                g_iq3sv_multi = false;
            }
            double tv1 = 1e30;
            if (vok1) {
                for (int it = 0; it < 5; ++it) tv1 = std::min(tv1, time_variant(type, 3, nt, &big));
                tv = tv1;
            }
            vrep += " v1 " + (vok1 ? std::to_string((int) tv1) : std::string("-"));
            if (vok1 && tv < std::min(tb, tg)) {
                g_iq3sv = 1;
                const bool g2 = gflag != nullptr && *gflag;
                if (g2 ? good_g : good) {
                    double to4 = 1e30, tv4 = 1e30;
                    for (int it = 0; it < 3; ++it) {
                        to4 = std::min(to4, time_variant(type, g2 ? 2 : 1, 4, &big));
                        tv4 = std::min(tv4, time_variant(type, 3, 4, &big));
                    }
                    g_iq3sv_multi = tv4 < to4;
                    vrep += " | 4 tokens: before " + std::to_string((int) to4) + " us, v1 " + std::to_string((int) tv4) +
                            " us";
                } else {
                    g_iq3sv_multi = true;
                }
            }
        }
        double thresh = 0.9;
        if (k == 3) {   // opt-in MAYA_IQ2S_V1=1: allow bit-exact IQ2_S v1 when faster at nt=1 (Broadwell ~9% win)
            static const bool iq2s_v1 = [] {
                const char* e = std::getenv("MAYA_IQ2S_V1");
                return e != nullptr && std::atoi(e) != 0;
            }();
            if (iq2s_v1 && g_iq2sv > 0) thresh = 0.97;
        }
        ok[k] = std::min(std::min(tb, tg), tv) < thresh * tn;
        if (std::getenv("DS4_IQ_VERBOSE") != nullptr)
            std::fprintf(stderr, "ds4: CPU lane %s rows (%d token%s): native %.0f us, ours %.0f us%s -> %s\n",
                         ggml_type_name((ggml_type) type), nt, nt > 1 ? "s" : "", tn, tb, ((gflag != nullptr ? std::string(" (second form: gather / one table ") + std::to_string((int) tg) + " us)" : std::string()) + vrep).c_str(),
                         ok[k] ? ((k == 2 ? g_iq2v : k == 3 ? g_iq2sv : k == 0 ? g_iq3v : k == 1 ? g_iq3sv : 0) > 0 ? (std::string("ours (v") + std::to_string(k == 2 ? g_iq2v : k == 3 ? g_iq2sv : k == 0 ? g_iq3v : g_iq3sv) + ")").c_str() : gflag != nullptr && *gflag ? "ours (second form)" : "ours") : "native");
    });
    return ok[k];
#else
    (void) type;
    return false;
#endif
}
// iq_cpu_iq1s_rows: whether IQ1_S may take its own rows at all (the engine's one-GPU decode path)
std::atomic<bool> g_iq1_on{true};
// own(type) for a call of nt tokens: IQ1_S's rows for one token too (a decode step's: the vector decode above is ~20 %
// faster than ggml-cpu's dot there) while g_iq1_on - and without pdep (iq1_no_pdep) for every call, ggml-cpu's dot
// taking pdep's microcode on such a CPU
bool own_nt(int type, int nt) {
    (void) nt;
    if (type == GGML_TYPE_IQ1_S && !iq1_no_pdep() && !g_iq1_on.load(std::memory_order_relaxed)) {
        // opt-in MAYA_IQ1S_MULTI=1: on Broadwell (fast hardware pdep), native wins at nt=1 while own multi-token rows
        // win 1.58x at nt=4 and 2.12x at nt=6 (speculative DSpark verify / batched / prefill).
        static const bool iq1s_multi = [] {
            const char* e = std::getenv("MAYA_IQ1S_MULTI");
            return e != nullptr && std::atoi(e) != 0;
        }();
        // (with MAYA_DS4_IQ1_PF the one-token rows prefetch the next rows and beat ggml-cpu's dot on a Haswell-EP socket,
        //  2.1 against 4.1 ns a block on 14 threads, 19.6 against 28 on one - so MULTI takes them for nt=1 as well)
        if (!iq1s_multi || (nt < 2 && !iq_cpu_iq1_variant(kIq1Pf))) return false;
    }
#if defined(IQ_X86)
    if (!own(type)) return false;
    if (type == GGML_TYPE_IQ2_XS && x512_from(type) == 0 && nt < 2) return false;   // Broadwell hybrid: native at nt=1, single-pass AVX2 at nt>=2
    if (!isa().avx2) return nt >= g_avx1_from[type == GGML_TYPE_IQ3_XXS ? 0 : type == GGML_TYPE_IQ3_S ? 1 :
                                               type == GGML_TYPE_IQ2_XXS ? 2 : 3];   // (own_avx1's threshold)
    if (type == GGML_TYPE_IQ4_XS && nt > 1 && !g_iq4v_multi) return false;   // (the native lane's multi-token rows)
    // (IQ2 on an AVX-512 CPU: ours for a decode's one token, where own() timed them; the AVX-512 multi-token rows
    //  keep the calls of several tokens)
    if ((type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_S) && isa().w512 && nt > 1 &&
        !(type == GGML_TYPE_IQ2_XXS ? g_iq2v > 0 && g_iq2v_multi : g_iq2sv > 0 && g_iq2sv_multi))
        return false;
    return !x512_type(type) || nt >= x512_from(type);   // (IQ1_M on Zen 4: from 2 tokens)
#else
    return own(type);
#endif
}
}  // namespace

bool iq_cpu_fmt(int tg, int td, int n_embd, int n_ff, IqCpu& f, std::string& err) {
    kc::NativeFmt n;
    if (!kc::native_fmt(tg, td, n_embd, n_ff, n, err)) return false;
    f.tg = tg;
    f.td = td;
    f.n_embd = n_embd;
    f.n_ff = n_ff;
    f.gu_act = n.gu_act;
    f.d_act = n.d_act;
    f.gu_row = n.gu_row;
    f.d_row = n.d_row;
    f.act_bytes = n.act_bytes;
    f.h_bytes = n.h_bytes;
    if (n.gu_act == GGML_TYPE_Q8_K && n_embd % QK_K == 0) {
        f.gu_blk = QK_K;
        f.gu_blk_bytes = ggml_type_size(GGML_TYPE_Q8_K);
    }
    if (n.d_act == GGML_TYPE_Q8_K && n_ff % QK_K == 0) {
        f.d_blk = QK_K;
        f.d_blk_bytes = ggml_type_size(GGML_TYPE_Q8_K);
    }
    return true;
}

#if defined(IQ_X86)
struct FastIqCfg {
    bool ok = false;
    int fma = 0;
};
struct FastIq2Cfg {
    bool ok1 = false;   // nt == 1
    bool ok4 = false;   // nt in {2, 3, 4, 7, 8} (same pass count as iq2v::rows(3))
    bool ok6 = false;   // nt in {5, 6} or nt >= 9 (fewer passes than iq2v::rows(3))
};
static const FastIqCfg& fast_iq1m_cfg();
static const FastIqCfg& fast_iq1s_cfg();
static const FastIq2Cfg& fast_iq2xxs_cfg();
#endif

void iq_cpu_prepare_rows(int type) {
#if defined(IQ_X86)
    if (type == GGML_TYPE_IQ1_M) (void) fast_iq1m_cfg();
    else if (type == GGML_TYPE_IQ1_S) (void) fast_iq1s_cfg();
    else if (type == GGML_TYPE_IQ2_XXS) (void) fast_iq2xxs_cfg();
#endif
    // Keep all original checks and fallback decisions; only their first-use time moves to load.
    detail::prepare_cpu_rows(type, GGML_TYPE_IQ1_S, own_nt, kc::native_rows1_exact, kc::native_multi_rows_exact);
}

#if defined(IQ_X86)
// MAYA_DS4_Q8K_FAST=1 (DS4_Q8K_FAST; live TLLX_LIVE_q8k_fast), off by default: the Q8_K activations by ds4_q8k_avx2.hpp,
// ggml's bytes - 1 / 0 the form that gave them when it was first asked for (with an FMA or not), -1 neither
static int q8k_form() {
    static const int form = [] {
        const ggml_type_traits_cpu* t = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
        if (!isa().avx2 || t == nullptr || t->from_float == nullptr) return -1;
        const int f = q8k::check<block_q8_K>(t->from_float);
        std::fprintf(stderr, "ds4: Q8_K activations in AVX2: %s\n",
                     f < 0 ? "not ggml's bytes on this build, ggml's code stays" : f ? "ggml's bytes (FMA)" : "ggml's bytes");
        return f;
    }();
    return form;
}
static bool q8k_fast_enabled() {
    tllx_live_poll();
    static const bool env = iq_switch("MAYA_DS4_Q8K_FAST", "DS4_Q8K_FAST");
    const int live = live_q8k_fast.load(std::memory_order_relaxed);
    return live < 0 ? env : live != 0;
}
#endif

void iq_cpu_quant(int act, const float* x, int k, void* dst) {
#if defined(IQ_X86)
    if (act == GGML_TYPE_Q8_K && k % QK_K == 0 && q8k_fast_enabled()) {
        const int form = q8k_form();
        const q8k::RefFn ref = form < 0 ? nullptr : ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
        if (form == 1) return q8k::quantize<block_q8_K, true>(x, (block_q8_K*) dst, k / QK_K, ref);
        if (form == 0) return q8k::quantize<block_q8_K, false>(x, (block_q8_K*) dst, k / QK_K, ref);
    }
#endif
    kc::NativeFmt n;
    n.gu_act = act;
    n.n_embd = k;
    kc::native_quant_act(n, x, dst);
}

#ifdef MAYA_LING_SWIGLU   // (maya-ling only: a negative limit = the post-SiLU clamp; no other engine builds this)
// native_gu_rows_split has no post-SiLU clamp (and the shared kernel file stays as every other engine has it), so the
// gate rows and the up rows are taken as plain dot products - native_down_rows_split on a copy of the format whose
// "down" type, row bytes and length are the gate/up ones: the same exact rows (or ggml-cpu's dot) the split gate/up
// reads - and the clamped epilogue runs here on the same values.
static void gu_rows_post_clamp(const kc::NativeFmt& f, const uint8_t* gate, const uint8_t* up, const void* const* act, int nt,
                        float* const* ff, int r0, int r1, float limit) {
    if (r1 <= r0) return;
    kc::NativeFmt d = f;
    d.d_type = f.gu_type;
    d.d_row = f.gu_row;
    d.n_ff = f.n_embd;
    const int nr = r1 - r0;
    thread_local std::vector<float> buf;
    thread_local std::vector<float*> go, uo;
    buf.resize((size_t) 2 * nt * nr);
    go.resize((size_t) nt);
    uo.resize((size_t) nt);
    for (int t = 0; t < nt; ++t) {
        go[(size_t) t] = buf.data() + (size_t) t * nr;
        uo[(size_t) t] = buf.data() + (size_t) (nt + t) * nr;
    }
    kc::native_down_rows_split(d, gate + (size_t) r0 * f.gu_row, act, nt, go.data(), 0, nr);
    kc::native_down_rows_split(d, up + (size_t) r0 * f.gu_row, act, nt, uo.data(), 0, nr);
    const float L = -limit;
    for (int t = 0; t < nt; ++t)
        for (int r = 0; r < nr; ++r) {
            const float g = go[(size_t) t][r], u = uo[(size_t) t][r];
            ff[t][r0 + r] = std::fmin(g / (1.f + std::exp(-g)), L) * std::fmin(std::fmax(u, -L), L);
        }
}
#endif

#if defined(IQ_X86)
static bool iq1v_disabled_by_env(const char* name) {
    const char* v = std::getenv(name);
    if (v != nullptr && std::atoi(v) == 0) return true;
    const char* own_e = std::getenv("DS4_IQ_OWN");
    if (own_e != nullptr && std::atoi(own_e) == 0) return true;
    const char* a2 = std::getenv("DS4_IQ_AVX2");
    if (a2 != nullptr && std::atoi(a2) > 0) return true;
    return false;
}

static bool iq1v_forced_by_env(const char* name) {
    const char* v = std::getenv(name);
    if (v != nullptr && std::atoi(v) != 0) return true;
    const char* own_e = std::getenv("DS4_IQ_OWN");
    if (own_e != nullptr && std::atoi(own_e) != 0) return true;
    return false;
}

template <class Fn>
static bool iq1v_check_exact(int type, Fn&& fn, int nt = 3) {
    ggml_cpu_init();
    if (type == GGML_TYPE_IQ1_M && !iq1m_rounding_check(fn)) return false;
    constexpr int n = 2048, rows = 12;
    const size_t rb = ggml_row_size((ggml_type) type, n), ab = ggml_row_size(GGML_TYPE_Q8_K, n);
    std::vector<uint8_t> w((size_t) rows * rb), a((size_t) nt * ab);
    uint32_t s = 0x13579bdfu + (uint32_t) type + (uint32_t) nt * 31u;
    auto rnd = [&] { s = s * 1664525u + 1013904223u; return s; };
    for (auto& b : w) b = (uint8_t) (rnd() >> 24);
    const size_t bb = ggml_type_size((ggml_type) type);
    for (size_t o = 0; o < w.size(); o += bb) {
        const ggml_fp16_t d = ggml_fp32_to_fp16(0.002f + 0.01f * (float) (rnd() & 255u) / 255.0f);
        if (type == GGML_TYPE_IQ1_M) {
            for (int j = 0; j < 4; ++j) {
                uint16_t sw;
                std::memcpy(&sw, &w[o + 48 + 2 * j], 2);
                sw = (uint16_t) ((sw & 0x0fffu) | (((unsigned) d >> (4 * j)) & 15u) << 12);
                std::memcpy(&w[o + 48 + 2 * j], &sw, 2);
            }
        } else {
            std::memcpy(&w[o], &d, 2);
        }
    }
    std::vector<float> x(n);
    std::vector<const void*> ap((size_t) nt);
    for (int t = 0; t < nt; ++t) {
        for (int i = 0; i < n; ++i) x[(size_t) i] = ((float) ((int) (rnd() & 255u) - 128)) * 0.05f;
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(x.data(), a.data() + (size_t) t * ab, n);
        if (t == nt - 1) {   // subnormal scale: distinguishes fused vs unfused final delta FMA (e.g. IQ1_M)
            for (size_t o = 0; o < ab; o += ggml_type_size(GGML_TYPE_Q8_K)) {
                float d;
                std::memcpy(&d, a.data() + (size_t) t * ab + o, 4);
                d = std::ldexp(d, -120);
                std::memcpy(a.data() + (size_t) t * ab + o, &d, 4);
            }
        }
        ap[(size_t) t] = a.data() + (size_t) t * ab;
    }
    std::vector<float> got((size_t) nt * rows, 0.0f);
    std::vector<float*> op((size_t) nt);
    for (int t = 0; t < nt; ++t) op[(size_t) t] = got.data() + (size_t) t * rows;
    fn(w.data(), rb, n, ap.data(), nt, op.data(), 0, rows);
    const auto dot = ggml_get_type_traits_cpu((ggml_type) type)->vec_dot;
    for (int t = 0; t < nt; ++t)
        for (int r = 0; r < rows; ++r) {
            float want = 0.0f;
            dot(n, &want, 0, w.data() + (size_t) r * rb, 0, ap[(size_t) t], 0, 1);
            if (std::memcmp(&got[(size_t) t * rows + r], &want, 4) != 0) return false;
        }
    return true;
}

static const FastIqCfg& fast_iq1m_cfg() {
    static const FastIqCfg cfg = [] {
        FastIqCfg c;
        if (iq1v_disabled_by_env("DS4_FAST_IQ1M")) return c;
        if (!isa().vnni512 || !isa().bmi2 || !isa().f16c || pdep_slow_cpu() || !kc::iq1v::vnni_ok()) return c;
        for (int fm : {0, 1}) {
            if (iq1v_check_exact(GGML_TYPE_IQ1_M, [&](const uint8_t* w, size_t rb, int n, const void* const* ap,
                                                      int nt, float* const* op, int r0, int r1) {
                    kc::iq1v::iq1m_down(w, rb, n, ap, nt, op, r0, r1, fm != 0);
                })) {
                c.ok = true;
                c.fma = fm;
                return c;
            }
        }
        return c;
    }();
    return cfg;
}

static const FastIqCfg& fast_iq1s_cfg() {
    static const FastIqCfg cfg = [] {
        FastIqCfg c;
        if (iq1v_disabled_by_env("DS4_FAST_IQ1S") || iq1_no_pdep()) return c;
        if (!isa().vnni512 || !isa().bmi2 || !isa().f16c || pdep_slow_cpu() || !kc::iq1v::vnni_ok()) return c;
        for (int fm : {3, 0, 1, 2}) {
            if (iq1v_check_exact(GGML_TYPE_IQ1_S, [&](const uint8_t* w, size_t rb, int n, const void* const* ap,
                                                      int nt, float* const* op, int r0, int r1) {
                    kc::iq1v::iq1s_down(w, rb, n, ap, nt, op, r0, r1, fm);
                })) {
                c.ok = true;
                c.fma = fm;
                return c;
            }
        }
        return c;
    }();
    return cfg;
}

static const FastIq2Cfg& fast_iq2xxs_cfg() {
    static const FastIq2Cfg cfg = [] {
        FastIq2Cfg c;
        if (iq1v_disabled_by_env("DS4_FAST_IQ2XXS")) return c;
        if (!isa().z512 || !isa().f16c || !kc::iq1v::z512_ok()) return c;
        auto down_fn = [](const uint8_t* w, size_t rb, int n, const void* const* ap, int nt, float* const* op,
                          int r0, int r1) { kc::iq1v::iq2xxs_down(w, rb, n, ap, nt, op, r0, r1); };
        for (int nt : {1, 3, 6})
            if (!iq1v_check_exact(GGML_TYPE_IQ2_XXS, down_fn, nt)) return c;
        if (iq1v_forced_by_env("DS4_FAST_IQ2XXS")) {
            c.ok1 = c.ok4 = c.ok6 = true;
            return c;
        }
        // DRAM-streaming timing gate against iq2v::rows(3) and native gate/up across 1, 4, and 6 tokens
        // (same 64 MB streaming buffer model as own(), ensuring no regression on any AVX-512 host/compiler).
        const char* v2e = std::getenv("DS4_IQ2V");
        bool use_v3 = (v2e == nullptr || std::atoi(v2e) != 0);
        if (use_v3) {
            use_v3 = iq1v_check_exact(GGML_TYPE_IQ2_XXS, [](const uint8_t* w, size_t rb, int n, const void* const* ap,
                                                            int nt, float* const* op, int r0, int r1) {
                kc::iq2v::rows(3, w, rb, n, ap, nt, op, r0, r1);
            });
        }
        TvBuf big(GGML_TYPE_IQ2_XXS, (size_t) 64 << 20);
        const int n = tv_n(), rows = std::max(8, 32 * 4096 / n);
        const size_t rb = ggml_row_size(GGML_TYPE_IQ2_XXS, n), ab = ggml_row_size(GGML_TYPE_Q8_K, n);
        constexpr int kMaxNt = 6;
        std::vector<uint8_t> a((size_t) kMaxNt * ab);
        std::vector<float> x((size_t) n), y((size_t) kMaxNt * rows), gbuf((size_t) kMaxNt * rows),
            ubuf((size_t) kMaxNt * rows);
        const void* ap[kMaxNt];
        float *yp[kMaxNt], *gp[kMaxNt], *up[kMaxNt];
        uint32_t s = 12345u;
        for (int t = 0; t < kMaxNt; ++t) {
            for (auto& v : x) v = (float) ((int) ((s = s * 1664525u + 1013904223u) >> 16) - 32768) / 32768.0f;
            ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(x.data(), a.data() + ab * (size_t) t, n);
            ap[t] = a.data() + ab * (size_t) t;
            yp[t] = y.data() + (size_t) rows * t;
            gp[t] = gbuf.data() + (size_t) rows * t;
            up[t] = ubuf.data() + (size_t) rows * t;
        }
        kc::NativeFmt nf;
        std::string err;
        const bool have_nat = kc::native_fmt(GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XXS, n, QK_K, nf, err);
        auto time_gu = [&](int mode, int nt) {
            double best = 1e30;
            for (int round = 0; round < 4; ++round) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int rep = 0; rep < 4; ++rep) {
                    const uint8_t* w1 = big.next((size_t) rows);
                    const uint8_t* w2 = big.next((size_t) rows);
                    if (mode == 0) {
                        kc::native_gu_rows_split(nf, w1, w2, ap, nt, yp, 0, rows,
                                                 std::numeric_limits<float>::infinity());
                    } else if (mode == 1) {
                        kc::iq2v::rows(3, w1, rb, n, ap, nt, gp, 0, rows);
                        kc::iq2v::rows(3, w2, rb, n, ap, nt, up, 0, rows);
                        for (int t = 0; t < nt; ++t)
                            for (int r = 0; r < rows; ++r) {
                                const float g = gp[t][r];
                                yp[t][r] = (g / (1.0f + std::exp(-g))) * up[t][r];
                            }
                    } else {
                        kc::iq1v::iq2xxs_gate_up(w1, w2, rb, n, ap, nt, yp, 0, rows, 0.0f);
                    }
                }
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                if (round > 0) best = std::min(best, us);
            }
            return best;
        };
        double tf[3] = {1e30, 1e30, 1e30}, tr[3] = {1e30, 1e30, 1e30};
        const int nts[3] = {1, 4, 6};
        for (int it = 0; it < 3; ++it) {
            for (int k = 0; k < 3; ++k) {
                const int nt = nts[k];
                tf[k] = std::min(tf[k], time_gu(2, nt));
                if (use_v3) tr[k] = std::min(tr[k], time_gu(1, nt));
                if (have_nat) tr[k] = std::min(tr[k], time_gu(0, nt));
            }
        }
        c.ok1 = tf[0] <= tr[0];
        c.ok4 = tf[1] <= tr[1];
        c.ok6 = tf[2] <= tr[2];
        if (std::getenv("DS4_IQ_VERBOSE") != nullptr) {
            std::fprintf(stderr,
                         "ds4: CPU lane IQ2_XXS fast rows (us at 1 / 4 / 6 tokens): iq1v %.0f / %.0f / %.0f vs ref %.0f / %.0f / %.0f -> 1:%s 2-4:%s 5+:%s\n",
                         tf[0], tf[1], tf[2], tr[0], tr[1], tr[2],
                         c.ok1 ? "iq1v" : "ref", c.ok4 ? "iq1v" : "ref", c.ok6 ? "iq1v" : "ref");
        }
        return c;
    }();
    return cfg;
}

static bool fast_iq2xxs_use(int nt) {
    const auto& c = fast_iq2xxs_cfg();
    if (nt == 1) return c.ok1;
    if (nt <= 4 || nt == 7 || nt == 8) return c.ok4;
    return c.ok6;
}
#endif

#if defined(IQ_X86)
// whether iq_few's rows for nt0 .. nt1 tokens give ggml-cpu's bits here
static bool iq_few_bits(int type, int nt0, int nt1) {
    bool ok = true;
    for (int k = nt0; k <= nt1; ++k)
        ok = ok && iq1v_check_exact(type, [type](const uint8_t* w, size_t rb, int n, const void* const* ap, int nt, float* const* op, int r0, int r1) {
            float* o[kc::iq_few::kMaxNt];
            for (int t = 0; t < nt; ++t) o[t] = op[t] + r0;
            kc::iq_few::rows(type, w, rb, n, ap, nt, o, r0, r1, g_iq1_fma);
        }, k);
    std::fprintf(stderr, "ds4: rows for %d to %d tokens (iq_few), type %d: %s\n", nt0, nt1, type,
                 ok ? "ggml's bits" : "not ggml's bits here, left out");
    return ok;
}
// MAYA_DS4_ROWS_FEW=1 (DS4_ROWS_FEW; live TLLX_LIVE_rows_few), off by default: kernels/cpu/iq_few.cpp's rows for a call
// of a few tokens, once a type's have given ggml-cpu's bits here
constexpr int kFewNt = 4;   // its most tokens; from there on rows_wide
static bool rows_few_ok(int type) {
    if (!isa().avx2 || !isa().f16c || !kc::iq_few::has(type) || (type == GGML_TYPE_IQ1_S && !own(type)))
        return false;   // (own: only needed to initialize g_iq1_fma for IQ1_S; do not block IQ2_XXS on Broadwell!)
    const auto check = [type] { return iq_few_bits(type, 1, kFewNt); };
    if (type == GGML_TYPE_IQ1_S) { static const bool ok = check(); return ok; }
    if (type == GGML_TYPE_IQ2_XXS) { static const bool ok = check(); return ok; }
    if (type == GGML_TYPE_IQ2_XS) { static const bool ok = check(); return ok; }
    static const bool ok = check();
    return ok;
}
static bool rows_few_use(int type, int n, int nt) {
    // (the calls each type wins on an E5-2680 v4, alone on a core and on the 19+19 dual-socket pool with exact prod flags:
    //  IQ1_S loses ~4 % on the SMT pool against MAYA_DS4_IQ1_PF=1 and stays at 0; IQ2_XXS, IQ2_XS and IQ2_S all win
    //  through nt=4 (-9 % .. -34 % single-core, -13 % .. -19 % on the 19+19 pool).
    //  MAYA_DS4_ROWS_FEW_NT: another most for every type, to measure)
    static const int all = [] {
        const char* v = std::getenv("MAYA_DS4_ROWS_FEW_NT");
        return v == nullptr ? 0 : std::max(1, std::min(kFewNt, std::atoi(v)));
    }();
    const int most = all > 0 ? all : type == GGML_TYPE_IQ1_S ? 0 : 4;
    if (nt < 1 || nt > most || n > kc::iq_few::kMaxN || n % QK_K != 0) return false;
    tllx_live_poll();
    static const bool env = iq_switch("MAYA_DS4_ROWS_FEW", "DS4_ROWS_FEW");
    const int live = live_rows_few.load(std::memory_order_relaxed);
    return (live < 0 ? env : live != 0) && rows_few_ok(type);
}
static bool rows_wide_ok(int type) {
    const auto check = [](int t) { return iq_few_bits(t, kFewNt, kc::iq_few::kMaxNt); };
    if (type == GGML_TYPE_IQ2_XXS) { static const bool ok = check(GGML_TYPE_IQ2_XXS); return ok; }
    if (type == GGML_TYPE_IQ2_XS) { static const bool ok = check(GGML_TYPE_IQ2_XS); return ok; }
    static const bool ok = check(GGML_TYPE_IQ2_S);
    return ok;
}
// (Wave 14) MAYA_DS4_ROWS_WIDE=1 (DS4_ROWS_WIDE; live TLLX_LIVE_rows_wide), off by default: a call of five tokens or more
// of an IQ2 type by the same rows, in the fewest passes of up to eight tokens (9 -> 5 + 4), once they gave ggml-cpu's
// bits here (timings: iq_few.cpp; ds4_rows_few_test --wide).  IQ1_S has its own: MAYA_DS4_IQ1_FAST8 from five tokens on,
// MAYA_DS4_IQ1_FAST for two to four
static bool rows_wide_use(int type, int n, int nt) {
    if (nt <= kFewNt || n > kc::iq_few::kMaxN || n % QK_K != 0) return false;
    if (type != GGML_TYPE_IQ2_XXS && type != GGML_TYPE_IQ2_XS && type != GGML_TYPE_IQ2_S) return false;
    tllx_live_poll();
    static const bool env = iq_switch("MAYA_DS4_ROWS_WIDE", "DS4_ROWS_WIDE");
    const int live = live_rows_wide.load(std::memory_order_relaxed);
    if (!(live < 0 ? env : live != 0) || !isa().avx2 || !isa().f16c || !kc::iq_few::has(type)) return false;
    return rows_wide_ok(type);
}
// run(t0, c) for nt tokens in the fewest passes of up to iq_few's most, as even as they go
template <class F>
static void iq_few_passes(int nt, F run) {
    const int passes = (nt + kc::iq_few::kMaxNt - 1) / kc::iq_few::kMaxNt;
    for (int p = 0, t0 = 0; p < passes; ++p) {
        const int c = nt / passes + (p < nt % passes ? 1 : 0);
        run(t0, c);
        t0 += c;
    }
}
#endif

bool lane_warm_rows() {
#if defined(IQ_X86)
    for (int type : {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S})
        if (!rows_few_ok(type) || !rows_wide_ok(type)) return false;
    return true;
#else
    return false;
#endif
}

void lane_pack_qs(void* row, int nb, int first, int count) {
    static_assert(sizeof(block_q8_K) == 292 && QK_K == 256);
    auto* q = const_cast<int8_t*>(kc::iq_few::packed_qs(row, nb));
    for (int i = first; i < first + count; ++i)
        std::memcpy(q + i * QK_K, ((const block_q8_K*) row)[i].qs, QK_K);
#if defined(IQ_X86)
    if (first == 0 && count > 0) {
        const uint64_t ep = g_lane_pack_epoch.fetch_add(1, std::memory_order_relaxed);
        std::memcpy(q + (size_t) nb * QK_K, &ep, 8);
    }
#endif
}

bool lane_rows_check(LaneOptions opt) {
#if defined(IQ_X86)
    if (!isa().avx2 || !isa().f16c) return false;
    ggml_cpu_init();
    uint32_t seed = 193;
    auto rnd = [&] { return (seed = seed * 1664525u + 1013904223u) >> 24; };
    for (int n : {256, 2304, 5120}) {
        const int nb = n / QK_K;
        std::vector<uint8_t> a(8 * n * 4);
        const void* act[8];
        for (int t = 0; t < 8; ++t) {
            auto* p = a.data() + t * n * 4;
            act[t] = p;
            for (int i = 0; i < nb; ++i) {
                auto& b = ((block_q8_K*) p)[i];
                b.d = t == 0 ? 1e-38f : (float) rnd() / 2048;
                for (auto& v : b.qs) v = (int8_t) rnd();
                for (auto& v : b.bsums) v = (int16_t) (rnd() * 8 - 1024);
            }
            lane_pack_qs(p, nb, nb / 2, nb - nb / 2);
            lane_pack_qs(p, nb, 0, nb / 2);
        }
        for (int type : {16, 17, 19, 22}) {
            const size_t rb = ggml_row_size((ggml_type) type, n);
            std::vector<uint8_t> w(12 * rb);
            for (auto& v : w) v = (uint8_t) rnd();
            for (size_t j = 0; j < w.size(); j += rb / nb) {
                const uint16_t scale = j == rb ? 1 : (uint16_t) (0x2800 + rnd());
                std::memcpy(w.data() + j, &scale, 2);
            }
            // Compare each token against its own single-token invocation.
            // Comparing packed/unpacked at equal NT misses a common width bug.
            float ref[8][12]{};
            for (int t = 0; t < 8; ++t) {
                float* out = ref[t];
                if (type == 19) iq1_fast_rows<1>(w.data(), rb, nb, act + t, &out, 1, 12, {});
                else kc::iq_few::rows(type, w.data(), rb, n, act + t, 1, &out, 1, 12, 0, {});
            }
            for (int nt = 1; nt <= 8; ++nt) {
                float got[8][12]{};
                float* out[8];
                for (int t = 0; t < nt; ++t) out[t] = got[t];
                if (type != 19) kc::iq_few::rows(type, w.data(), rb, n, act, nt, out, 1, 12, 0, opt);
                else if (nt == 1) iq1_fast_rows<1>(w.data(), rb, nb, act, out, 1, 12, opt);
                else if (nt == 2) iq1_fast_rows<2>(w.data(), rb, nb, act, out, 1, 12, opt);
                else if (nt == 3) iq1_fast_rows<3>(w.data(), rb, nb, act, out, 1, 12, opt);
                else iq1_fast8_rows(w.data(), rb, n, act, nt, out, 1, 12, opt);
                if (std::memcmp(ref, got, nt * sizeof ref[0]) != 0) return false;
            }
        }
    }
    return true;
#else
    return false;
#endif
}


#if defined(IQ_X86)
namespace {
static inline int swiglu_ctz32(unsigned m) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctz(m);
#else
    int k = 0; while (!(m & 1u)) { m >>= 1; ++k; } return k;
#endif
}
alignas(64) constexpr uint64_t kExpT32[32] = {
    0x3ff0000000000000ull, 0x3ff059b0d3158574ull, 0x3ff0b5586cf9890full, 0x3ff11301d0125b51ull,
    0x3ff172b83c7d517bull, 0x3ff1d4873168b9aaull, 0x3ff2387a6e756238ull, 0x3ff29e9df51fdee1ull,
    0x3ff306fe0a31b715ull, 0x3ff371a7373aa9cbull, 0x3ff3dea64c123422ull, 0x3ff44e086061892dull,
    0x3ff4bfdad5362a27ull, 0x3ff5342b569d4f82ull, 0x3ff5ab07dd485429ull, 0x3ff6247eb03a5585ull,
    0x3ff6a09e667f3bcdull, 0x3ff71f75e8ec5f74ull, 0x3ff7a11473eb0187ull, 0x3ff82589994cce13ull,
    0x3ff8ace5422aa0dbull, 0x3ff93737b0cdc5e5ull, 0x3ff9c49182a3f090ull, 0x3ffa5503b23e255dull,
    0x3ffae89f995ad3adull, 0x3ffb7f76f2fb5e47ull, 0x3ffc199bdd85529cull, 0x3ffcb720dcef9069ull,
    0x3ffd5818dcfba487ull, 0x3ffdfc97337b9b5full, 0x3ffea4afa2a490daull, 0x3fff50765b6e4540ull,
};

IQ_AVX2 void swiglu_exact_avx2(const float* gate, const float* up, float* dst, int n, float limit) {
    const __m256d invln2n = _mm256_set1_pd(32.0 / 0.693147180559945309417232121458176568);
    const __m256d ln2n_hi = _mm256_set1_pd(0.021660849392498290919288503795568);
    const __m256d shift   = _mm256_set1_pd(0x1.8p52);
    const __m256d c4 = _mm256_set1_pd(1.0 / 24.0), c3 = _mm256_set1_pd(1.0 / 6.0);
    const __m256d c2 = _mm256_set1_pd(0.5), c1 = _mm256_set1_pd(1.0);
    const __m256i m29 = _mm256_set1_epi64x(0x1FFFFFFFull);
    const __m256i sub_lo = _mm256_set1_epi64x(0x0FE00000ull);
    const __m256i width = _mm256_set1_epi64x(0x00400000ull);
    const __m256 one = _mm256_set1_ps(1.0f), lim = _mm256_set1_ps(limit), nlim = _mm256_set1_ps(-limit);
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 maxx = _mm256_set1_ps(87.0f), zero = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 g = _mm256_loadu_ps(gate + i), u = _mm256_loadu_ps(up + i);
        const __m256 bad_g = _mm256_cmp_ps(_mm256_and_ps(g, absm), maxx, _CMP_NLE_UQ);
        const __m256 bad_u = _mm256_cmp_ps(u, u, _CMP_UNORD_Q);
        if (_mm256_movemask_ps(_mm256_or_ps(bad_g, bad_u)) != 0) [[unlikely]] {
            for (int k = 0; k < 8; ++k) {
                float gv = gate[i + k], uv = up[i + k];
                if (limit > 0.f) { gv = std::fmin(gv, limit); uv = std::fmin(std::fmax(uv, -limit), limit); }
                dst[i + k] = (gv / (1.f + std::exp(-gv))) * uv;
            }
            continue;
        }
        if (limit > 0.f) {
            g = _mm256_min_ps(g, lim);
            u = _mm256_min_ps(_mm256_max_ps(u, nlim), lim);
        }
        const __m256 x = _mm256_sub_ps(zero, g);
        auto exp4 = [&](__m128 xf, int& tie_mask) IQ_AVX2 -> __m128 {
            const __m256d xd = _mm256_cvtps_pd(xf);
            const __m256d kd = _mm256_fmadd_pd(xd, invln2n, shift);
            const __m256d kn = _mm256_sub_pd(kd, shift);
            const __m256d r  = _mm256_fnmadd_pd(kn, ln2n_hi, xd);
            __m256d p = _mm256_fmadd_pd(_mm256_fmadd_pd(_mm256_fmadd_pd(c4, r, c3), r, c2), r, c1);
            p = _mm256_fmadd_pd(p, r, c1);
            alignas(32) uint64_t kbits[4];
            _mm256_store_si256((__m256i*) kbits, _mm256_castpd_si256(kd));
            const int k0 = (int) (int32_t) kbits[0], k1 = (int) (int32_t) kbits[1];
            const int k2 = (int) (int32_t) kbits[2], k3 = (int) (int32_t) kbits[3];
            const __m256d sc = _mm256_castsi256_pd(_mm256_set_epi64x(
                (long long) (kExpT32[k3 & 31] + ((uint64_t) (int64_t) (k3 >> 5) << 52)),
                (long long) (kExpT32[k2 & 31] + ((uint64_t) (int64_t) (k2 >> 5) << 52)),
                (long long) (kExpT32[k1 & 31] + ((uint64_t) (int64_t) (k1 >> 5) << 52)),
                (long long) (kExpT32[k0 & 31] + ((uint64_t) (int64_t) (k0 >> 5) << 52))));
            const __m256d res = _mm256_mul_pd(sc, p);
            const __m256i off = _mm256_and_si256(_mm256_sub_epi64(_mm256_castpd_si256(res), sub_lo), m29);
            tie_mask = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(width, off)));
            return _mm256_cvtpd_ps(res);
        };
        int m0 = 0, m1 = 0;
        const __m128 e0 = exp4(_mm256_castps256_ps128(x), m0);
        const __m128 e1 = exp4(_mm256_extractf128_ps(x, 1), m1);
        const __m256 ev = _mm256_insertf128_ps(_mm256_castps128_ps256(e0), e1, 1);
        const __m256 out = _mm256_mul_ps(_mm256_div_ps(g, _mm256_add_ps(one, ev)), u);
        _mm256_storeu_ps(dst + i, out);
        int m = m0 | (m1 << 4);
        if (m != 0) [[unlikely]] {
            while (m) {
                const int k = swiglu_ctz32((unsigned) m);
                m &= m - 1;
                float gv = gate[i + k], uv = up[i + k];
                if (limit > 0.f) { gv = std::fmin(gv, limit); uv = std::fmin(std::fmax(uv, -limit), limit); }
                dst[i + k] = (gv / (1.f + std::exp(-gv))) * uv;
            }
        }
    }
    for (; i < n; ++i) {
        float gv = gate[i], uv = up[i];
        if (limit > 0.f) { gv = std::fmin(gv, limit); uv = std::fmin(std::fmax(uv, -limit), limit); }
        dst[i] = (gv / (1.f + std::exp(-gv))) * uv;
    }
}

bool swiglu_exact_ok() {
    static const bool ok = [] {
        if (!isa().avx2) return false;
        constexpr int N = 1024;
        alignas(32) float g[N], u[N], a[N], b[N];
        uint32_t s = 0x9e3779b9u;
        for (int i = 0; i < N; ++i) {
            s = s * 1664525u + 1013904223u;
            g[i] = ((float) (int) s / 2147483648.0f) * 15.0f;
            s = s * 1664525u + 1013904223u;
            u[i] = ((float) (int) s / 2147483648.0f) * 15.0f;
        }
        g[0] = 0.f; g[1] = -0.f; g[2] = 10.f; g[3] = -10.f; g[4] = 87.f; g[5] = -87.f; g[6] = 100.f; g[7] = -100.f;
        for (float lim : {0.0f, 10.0f}) {
            swiglu_exact_avx2(g, u, a, N, lim);
            for (int r = 0; r < N; ++r) {
                float gv = g[r], uv = u[r];
                if (lim > 0.f) { gv = std::fmin(gv, lim); uv = std::fmin(std::fmax(uv, -lim), lim); }
                b[r] = (gv / (1.f + std::exp(-gv))) * uv;
            }
            if (std::memcmp(a, b, sizeof a) != 0) return false;
        }
        return true;
    }();
    return ok;
}
}  // namespace
#endif

static void lane_swiglu(const float* gate, const float* up, float* dst, int n, float limit) {
#if defined(IQ_X86)
    if (w15::get(w15::lane_swiglu_avx2) && lane_swiglu_avx2(gate, up, dst, n, limit)) return;
    if (limit >= 0.f && n >= 8 && swiglu_exact_ok()) { swiglu_exact_avx2(gate, up, dst, n, limit); return; }
#endif
    for (int r = 0; r < n; ++r) {
        float g = gate[r], u = up[r];
#ifdef MAYA_LING_SWIGLU
        if (limit < 0.f) {
            const float L = -limit;
            dst[r] = std::fmin(g / (1.f + std::exp(-g)), L) * std::fmin(std::fmax(u, -L), L);
            continue;
        }
#endif
        if (limit > 0.f) {
            g = std::fmin(g, limit);
            u = std::fmin(std::fmax(u, -limit), limit);
        }
        dst[r] = (g / (1.f + std::exp(-g))) * u;
    }
}

bool iq_cpu_uses_few_rows(int type, int n, int nt) {
#if defined(IQ_X86)
    return rows_few_use(type, n, nt) || rows_wide_use(type, n, nt);
#else
    (void) type; (void) n; (void) nt;
    return false;
#endif
}

void iq_cpu_gate_up(const IqCpu& f, const uint8_t* gate, const uint8_t* up, const void* const* act, int nt,
                    float* const* ff, int r0, int r1, float limit) {
#if defined(IQ_X86)
    if (r1 > r0 && limit >= 0.0f && iq_cpu_uses_few_rows(f.tg, f.n_embd, nt)) {
        const int nr = r1 - r0;   // (the epilogue below, on the same values)
        thread_local std::vector<float> buf;
        buf.resize((size_t) 2 * std::min(nt, kc::iq_few::kMaxNt) * nr);
        iq_few_passes(nt, [&](int t0, int c) {
            float *go[kc::iq_few::kMaxNt], *uo[kc::iq_few::kMaxNt];
            for (int t = 0; t < c; ++t) go[t] = buf.data() + (size_t) t * nr, uo[t] = buf.data() + (size_t) (c + t) * nr;
            kc::iq_few::rows_pair(f.tg, gate, up, f.gu_row, f.n_embd, act + t0, c, go, uo, r0, r1, g_iq1_fma, f.lane);
            for (int t = 0; t < c; ++t)
                lane_swiglu(go[t], uo[t], ff[t0 + t] + r0, nr, limit);
        });
        return;
    }
#endif
#if defined(IQ_X86) && !defined(MAYA_LING_SWIGLU)
    if (r1 > r0 && nt > 0) {
        if (f.tg == GGML_TYPE_IQ1_M && fast_iq1m_cfg().ok) {
            kc::iq1v::iq1m_gate_up(gate, up, f.gu_row, f.n_embd, act, nt, ff, r0, r1, limit, fast_iq1m_cfg().fma != 0);
            return;
        }
        if (f.tg == GGML_TYPE_IQ1_S && fast_iq1s_cfg().ok) {
            kc::iq1v::iq1s_gate_up(gate, up, f.gu_row, f.n_embd, act, nt, ff, r0, r1, limit, fast_iq1s_cfg().fma);
            return;
        }
        if (f.tg == GGML_TYPE_IQ2_XXS && fast_iq2xxs_use(nt)) {
            kc::iq1v::iq2xxs_gate_up(gate, up, f.gu_row, f.n_embd, act, nt, ff, r0, r1, limit);
            return;
        }
    }
#endif
    if (r1 > r0 && own_nt(f.tg, nt)) {   // (native_gu_rows_split's epilogue, on the same values)
        const int nr = r1 - r0;
        thread_local std::vector<float> buf;
        thread_local std::vector<float*> go, uo;
        buf.resize((size_t) 2 * nt * nr);
        go.resize((size_t) nt);
        uo.resize((size_t) nt);
        for (int t = 0; t < nt; ++t) {
            go[(size_t) t] = buf.data() + (size_t) t * nr;
            uo[(size_t) t] = buf.data() + (size_t) (nt + t) * nr;
        }
        bool done = false;
#if defined(IQ_X86)
        if (f.tg == GGML_TYPE_IQ1_S)
            done = iq1_fast_pair_n(gate, up, f.gu_row, f.n_embd, act, nt, go.data(), uo.data(), r0, r1, f.lane);
#endif
        if (!done) {
            own_rows(f.tg, gate, f.gu_row, f.n_embd, act, nt, go.data(), r0, r1, f.lane);
            own_rows(f.tg, up, f.gu_row, f.n_embd, act, nt, uo.data(), r0, r1, f.lane);
        }
        for (int t = 0; t < nt; ++t)
            lane_swiglu(go[t], uo[t], ff[t] + r0, nr, limit);
        return;
    }
#ifdef MAYA_LING_SWIGLU   // (maya-ling only)
    if (limit < 0.0f) {
        gu_rows_post_clamp(native(f), gate, up, act, nt, ff, r0, r1, limit);
        return;
    }
#endif
    kc::native_gu_rows_split(native(f), gate, up, act, nt, ff, r0, r1,
                             limit > 0.0f ? limit : std::numeric_limits<float>::infinity());
}

bool iq_cpu_iq2_fast_ok(int type) {
#if defined(IQ_X86)
    if (!isa().avx2) return false;
    const auto check = [](int ty) {
        for (int nt : {1, 2, 3, 4, 7, 16})
            if (!iq1v_check_exact(ty, [ty](const uint8_t* w, size_t rb, int n, const void* const* ap, int count,
                                           float* const* op, int r0, int r1) {
                    kc::iq2v::fast_down(ty, w, rb, n, ap, count, op, r0, r1);
                }, nt)) return false;
        return true;
    };
    if (type == GGML_TYPE_IQ2_XXS) { static const bool ok = check(GGML_TYPE_IQ2_XXS); return ok; }
    if (type == GGML_TYPE_IQ2_XS) { static const bool ok = check(GGML_TYPE_IQ2_XS); return ok; }
    if (type == GGML_TYPE_IQ2_S) { static const bool ok = check(GGML_TYPE_IQ2_S); return ok; }
#else
    (void) type;
#endif
    return false;
}

bool iq_cpu_iq2_fast2_ok(int type) {
#if defined(IQ_X86)
    if (!isa().avx2 || !isa().f16c) return false;
    const auto check = [](int ty) {
        for (int nt : {1, 2, 3, 5, 7, 8, 9, 16})
            if (!iq1v_check_exact(ty, [ty](const uint8_t* w, size_t rb, int n, const void* const* ap, int count,
                                           float* const* op, int r0, int r1) {
                    kc::iq2v::fast_down2(ty, w, rb, n, ap, count, op, r0, r1);
                }, nt)) return false;
        return true;
    };
    if (type == GGML_TYPE_IQ2_XXS) { static const bool ok = check(GGML_TYPE_IQ2_XXS); return ok; }
    if (type == GGML_TYPE_IQ2_XS) { static const bool ok = check(GGML_TYPE_IQ2_XS); return ok; }
    if (type == GGML_TYPE_IQ2_S) { static const bool ok = check(GGML_TYPE_IQ2_S); return ok; }
#else
    (void) type;
#endif
    return false;
}

int iq_cpu_iq2_down_kernel(int type, int nt) {
    const bool f1 = iq_cpu_iq2_fast_enabled(), f2 = iq_cpu_iq2_fast2_enabled();
    if (nt < 1 || nt > 16 || (!f1 && !f2)) return 0;
    const int k = type == GGML_TYPE_IQ2_XXS ? 0 : type == GGML_TYPE_IQ2_XS ? 1 : type == GGML_TYPE_IQ2_S ? 2 : -1;
    // MAYA_DS4_IQ2_SELECT names the widths of each format that take the kernel (any other: the lane's usual rows); it
    // replaces MAYA_DS4_IQ2_SELECTIVE's fixed table, which stays the choice without it
    uint64_t sel = live_iq2_select.load(std::memory_order_relaxed);
    if (sel == 0) sel = iq2_select_env();
    if (sel != 0) {
        if (k < 0 || !((sel >> (16 * k)) & (1u << (nt - 1)))) return 0;
    } else if (iq_cpu_iq2_selective()) {
        // Keep only widths that won on both Broadwell sockets in both independent runs.
        const bool xxs = type == GGML_TYPE_IQ2_XXS && (nt == 1 || nt == 2 || nt == 4 || nt == 8);
        const bool xs = type == GGML_TYPE_IQ2_XS && nt >= 2 && nt <= 4;
        if (!xxs && !xs) return 0;
    }
    if (f2 && iq_cpu_iq2_fast2_ok(type)) return 2;
    if (f1 && iq_cpu_iq2_fast_ok(type)) return 1;
    return 0;
}

bool iq_cpu_iq2_fast_use(int type, int nt) { return iq_cpu_iq2_down_kernel(type, nt) != 0; }

void iq_cpu_down(const IqCpu& f, const uint8_t* down, const void* const* hq, int nt, float* const* out, int r0, int r1) {
#if defined(IQ_X86)
    if (r1 > r0 && iq_cpu_uses_few_rows(f.td, f.n_ff, nt))
        return iq_few_passes(nt, [&](int t0, int c) {
            float* o[kc::iq_few::kMaxNt];
            for (int t = 0; t < c; ++t) o[t] = out[t0 + t] + r0;
            kc::iq_few::rows(f.td, down, f.d_row, f.n_ff, hq + t0, c, o, r0, r1, g_iq1_fma, f.lane);
        });
    if (r1 > r0 && nt > 0) {
        if (const int k2 = iq_cpu_iq2_down_kernel(f.td, nt)) {
            if (k2 == 1 && nt == 1 && f.td == GGML_TYPE_IQ2_XXS) {
                static const bool env = iq_switch("MAYA_DS4_IQ2_ONE", "DS4_IQ2_ONE");
                const int live = live_iq2_one.load(std::memory_order_relaxed);
                if (live < 0 ? env : live != 0)
                    return kc::iq2v::xxs_one(down, f.d_row, f.n_ff, hq, out, r0, r1);
            }
            return k2 == 2 ? kc::iq2v::fast_down2(f.td, down, f.d_row, f.n_ff, hq, nt, out, r0, r1)
                           : kc::iq2v::fast_down(f.td, down, f.d_row, f.n_ff, hq, nt, out, r0, r1);
        }
        if (f.td == GGML_TYPE_IQ1_M && fast_iq1m_cfg().ok) {
            kc::iq1v::iq1m_down(down, f.d_row, f.n_ff, hq, nt, out, r0, r1, fast_iq1m_cfg().fma != 0);
            return;
        }
        if (f.td == GGML_TYPE_IQ1_S && fast_iq1s_cfg().ok) {
            kc::iq1v::iq1s_down(down, f.d_row, f.n_ff, hq, nt, out, r0, r1, fast_iq1s_cfg().fma);
            return;
        }
        if (f.td == GGML_TYPE_IQ2_XXS && fast_iq2xxs_use(nt)) {
            kc::iq1v::iq2xxs_down(down, f.d_row, f.n_ff, hq, nt, out, r0, r1);
            return;
        }
    }
#endif
    if (r1 > r0 && own_nt(f.td, nt)) {
        thread_local std::vector<float*> o;
        o.resize((size_t) nt);
        for (int t = 0; t < nt; ++t) o[(size_t) t] = out[t] + r0;
        own_rows(f.td, down, f.d_row, f.n_ff, hq, nt, o.data(), r0, r1, f.lane);
        return;
    }
    kc::native_down_rows_split(native(f), down, hq, nt, out, r0, r1);
}

void iq_cpu_row_hint(int n) {
#if defined(IQ_X86)
    int z = 0;
    if (n > 0 && n % QK_K == 0) g_row_hint.compare_exchange_strong(z, n);
#else
    (void) n;
#endif
}

bool iq_cpu_q4x_ok(int type) {
#if defined(IQ_X86)
    if (type != GGML_TYPE_IQ2_XXS) return false;
    static const bool ok = [] {
        const char* v = std::getenv("DS4_IQ_Q4X");   // (=0: never)
        if ((v != nullptr && std::atoi(v) == 0) || !isa().avx2) return false;
        const bool good = q4x_grid_ok() && q4x_check();
        if (!good) std::fprintf(stderr, "ds4: CPU lane: the 4-bit IQ2_XXS rows differ from ggml-cpu's dot in this build - not used\n");
        if (good) q4x_pick();
        return good;
    }();
    return ok;
#else
    (void) type;
    return false;
#endif
}

size_t iq_cpu_q4x_row_bytes(int n) {
#if defined(IQ_X86)
    return q4x_row_bytes(n);
#else
    (void) n;
    return 0;
#endif
}

void iq_cpu_q4x_convert(const uint8_t* src, size_t src_row, int rows, int n, uint8_t* dst) {
#if defined(IQ_X86)
    const size_t rb = q4x_row_bytes(n);
    for (int r = 0; r < rows; ++r) q4x_convert_row(src + (size_t) r * src_row, n, dst + (size_t) r * rb);
#else
    (void) src, (void) src_row, (void) rows, (void) n, (void) dst;
#endif
}

void iq_cpu_q4x_gate_up(const IqCpu& f, const uint8_t* gate, const uint8_t* up, const void* const* act, int nt,
                        float* const* ff, int r0, int r1, float limit) {
#if defined(IQ_X86)
    if (r1 <= r0) return;
    const int nr = r1 - r0;
    const size_t rb = q4x_row_bytes(f.n_embd);
    thread_local std::vector<float> buf;
    thread_local std::vector<float*> go, uo;
    buf.resize((size_t) 2 * nt * nr);
    go.resize((size_t) nt);
    uo.resize((size_t) nt);
    for (int t = 0; t < nt; ++t) {
        go[(size_t) t] = buf.data() + (size_t) t * nr;
        uo[(size_t) t] = buf.data() + (size_t) (nt + t) * nr;
    }
    q4x_rows_n(gate, rb, f.n_embd, act, nt, go.data(), r0, r1);
    q4x_rows_n(up, rb, f.n_embd, act, nt, uo.data(), r0, r1);
    for (int t = 0; t < nt; ++t)
        lane_swiglu(go[t], uo[t], ff[t] + r0, nr, limit);
#else
    (void) f, (void) gate, (void) up, (void) act, (void) nt, (void) ff, (void) r0, (void) r1, (void) limit;
#endif
}

void iq_cpu_q4x_down(const IqCpu& f, const uint8_t* down, const void* const* hq, int nt, float* const* out, int r0,
                     int r1) {
#if defined(IQ_X86)
    if (r1 <= r0) return;
    thread_local std::vector<float*> o;
    o.resize((size_t) nt);
    for (int t = 0; t < nt; ++t) o[(size_t) t] = out[t] + r0;
    q4x_rows_n(down, q4x_row_bytes(f.n_ff), f.n_ff, hq, nt, o.data(), r0, r1);
#else
    (void) f, (void) down, (void) hq, (void) nt, (void) out, (void) r0, (void) r1;
#endif
}

bool iq_cpu_q4x16_ok(int type) {
#if defined(IQ_X86)
    if (type != GGML_TYPE_IQ2_XS && type != GGML_TYPE_IQ2_S) return false;
    static std::once_flag once;
    static bool ok[2] = {false, false};   // IQ2_XS, IQ2_S
    std::call_once(once, [] {
        const char* v = std::getenv("DS4_IQ_Q4X16");   // (=0: never)
        if ((v != nullptr && std::atoi(v) == 0) || !isa().avx2) return;
        const int types[2] = {GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S};
        const char* names[2] = {"IQ2_XS", "IQ2_S"};
        for (int k = 0; k < 2; ++k) {
            ok[k] = q4x16_grid_ok(types[k]) && q4x16_check(types[k]);
            if (!ok[k])
                std::fprintf(stderr, "ds4: CPU lane: the 4-bit %s (q4x16) rows differ from ggml-cpu's dot in this build - not used\n",
                             names[k]);
            else if (std::getenv("DS4_IQ_VERBOSE") != nullptr)
                std::fprintf(stderr, "ds4: CPU lane: 4-bit %s (q4x16) verified bit-exact\n", names[k]);
        }
    });
    return ok[type == GGML_TYPE_IQ2_XS ? 0 : 1];
#else
    (void) type;
    return false;
#endif
}

size_t iq_cpu_q4x16_row_bytes(int n) {
#if defined(IQ_X86)
    return q4x16_row_bytes(n);
#else
    (void) n;
    return 0;
#endif
}

void iq_cpu_q4x16_convert(int type, const uint8_t* src, size_t src_row, int rows, int n, uint8_t* dst) {
#if defined(IQ_X86)
    if (type != GGML_TYPE_IQ2_XS && type != GGML_TYPE_IQ2_S) return;
    const size_t rb = q4x16_row_bytes(n);
    for (int r = 0; r < rows; ++r) q4x16_convert_row(type, src + (size_t) r * src_row, n, dst + (size_t) r * rb);
#else
    (void) type, (void) src, (void) src_row, (void) rows, (void) n, (void) dst;
#endif
}

void iq_cpu_q4x16_gate_up(const IqCpu& f, const uint8_t* gate, const uint8_t* up, const void* const* act, int nt,
                          float* const* ff, int r0, int r1, float limit) {
#if defined(IQ_X86)
    if (r1 <= r0) return;
    const int nr = r1 - r0;
    const size_t rb = q4x16_row_bytes(f.n_embd);
    thread_local std::vector<float> buf;
    thread_local std::vector<float*> go, uo;
    buf.resize((size_t) 2 * nt * nr);
    go.resize((size_t) nt);
    uo.resize((size_t) nt);
    for (int t = 0; t < nt; ++t) {
        go[(size_t) t] = buf.data() + (size_t) t * nr;
        uo[(size_t) t] = buf.data() + (size_t) (nt + t) * nr;
    }
    q4x16_rows_n(gate, rb, f.n_embd, act, nt, go.data(), r0, r1);
    q4x16_rows_n(up, rb, f.n_embd, act, nt, uo.data(), r0, r1);
    for (int t = 0; t < nt; ++t)
        lane_swiglu(go[t], uo[t], ff[t] + r0, nr, limit);
#else
    (void) f, (void) gate, (void) up, (void) act, (void) nt, (void) ff, (void) r0, (void) r1, (void) limit;
#endif
}

void iq_cpu_q4x16_down(const IqCpu& f, const uint8_t* down, const void* const* hq, int nt, float* const* out, int r0,
                       int r1) {
#if defined(IQ_X86)
    if (r1 <= r0) return;
    thread_local std::vector<float*> o;
    o.resize((size_t) nt);
    for (int t = 0; t < nt; ++t) o[(size_t) t] = out[t] + r0;
    q4x16_rows_n(down, q4x16_row_bytes(f.n_ff), f.n_ff, hq, nt, o.data(), r0, r1);
#else
    (void) f, (void) down, (void) hq, (void) nt, (void) out, (void) r0, (void) r1;
#endif
}

bool iq_cpu_iq1x_ok(int type) {
#if defined(IQ_X86)
    if (type != GGML_TYPE_IQ1_S) return false;
    static const bool ok = [] {
        const char* v = std::getenv("DS4_IQ_IQ1X");
        if ((v != nullptr && std::atoi(v) == 0) || !isa().f16c) return false;
        const bool good = iq1x_check();
        if (!good) std::fprintf(stderr, "ds4: CPU lane: the 2-bit IQ1_S (iq1x) rows differ from ggml-cpu's dot in this build - not used\n");
        else if (std::getenv("DS4_IQ_VERBOSE") != nullptr)
            std::fprintf(stderr, "ds4: CPU lane: 2-bit IQ1_S (iq1x) verified bit-exact (fma=%d)\n", g_iq1x_fma);
        return good;
    }();
    return ok;
#else
    (void) type;
    return false;
#endif
}

size_t iq_cpu_iq1x_row_bytes(int n) {
#if defined(IQ_X86)
    return iq1x_row_bytes(n);
#else
    (void) n;
    return 0;
#endif
}

void iq_cpu_iq1x_convert(const uint8_t* src, size_t src_row, int rows, int n, uint8_t* dst) {
#if defined(IQ_X86)
    const size_t rb = iq1x_row_bytes(n);
    for (int r = 0; r < rows; ++r) iq1x_convert_row(src + (size_t) r * src_row, n, dst + (size_t) r * rb);
#else
    (void) src, (void) src_row, (void) rows, (void) n, (void) dst;
#endif
}

bool iq_cpu_iq1_lut_ok(int type) {
#if defined(IQ_X86)
    if (!iq_cpu_iq1x_ok(type)) return false;   // same FMA choices
    static const bool ok = iq1v_check_exact(GGML_TYPE_IQ1_S,
        [](const uint8_t* w, size_t rb, int n, const void* const* ap, int nt, float* const* op, int r0, int r1) {
            std::vector<uint8_t> rec((size_t) ((r1 + 15) / 16) * iq_cpu_iq1_lut_row_bytes(n) * 16);
            iq1_lut_convert(w, rb, r1, n / QK_K, rec.data());
            iq1_lut_rows(rec.data(), nullptr, n, ap, nt, op, nullptr, r0, r1);
        }, 4);
    return ok;
#else
    (void) type;
    return false;
#endif
}

size_t iq_cpu_iq1_lut_row_bytes(int n) {
#if defined(IQ_X86)
    return (size_t) (n / QK_K) * sizeof(Iq1LutTile) / 16;
#else
    (void) n;
    return 0;
#endif
}

void iq_cpu_iq1_lut_convert(const uint8_t* src, size_t src_row, int rows, int n, uint8_t* dst) {
#if defined(IQ_X86)
    iq1_lut_convert(src, src_row, rows, n / QK_K, dst);
#else
    (void) src, (void) src_row, (void) rows, (void) n, (void) dst;
#endif
}

static void iq1_recode_gate_up(bool lut, const IqCpu& f, const uint8_t* gate, const uint8_t* up, const void* const* act, int nt,
                         float* const* ff, int r0, int r1, float limit) {
#if defined(IQ_X86)
    if (r1 <= r0) return;
    const int nr = r1 - r0;
    const size_t rb = iq1x_row_bytes(f.n_embd);
    thread_local std::vector<float> buf;
    thread_local std::vector<float*> go, uo;
    buf.resize((size_t) 2 * nt * nr);
    go.resize((size_t) nt);
    uo.resize((size_t) nt);
    for (int t = 0; t < nt; ++t) {
        go[(size_t) t] = buf.data() + (size_t) t * nr;
        uo[(size_t) t] = buf.data() + (size_t) (nt + t) * nr;
    }
    static const bool pair_env = iq_switch("MAYA_DS4_IQ1X_PAIR", "DS4_IQ1X_PAIR");
    const int pair = live_iq1x_pair.load(std::memory_order_relaxed);
    if (lut) {
        iq1_lut_rows(gate, up, f.n_embd, act, nt, go.data(), uo.data(), r0, r1);
    } else if (pair < 0 ? pair_env : pair != 0) {
        iq1x_pair_n(gate, up, rb, f.n_embd, act, nt, go.data(), uo.data(), r0, r1, f.lane);
    } else {
        iq1x_rows_opt(gate, rb, f.n_embd, act, nt, go.data(), r0, r1, f.lane);
        iq1x_rows_opt(up, rb, f.n_embd, act, nt, uo.data(), r0, r1, f.lane);
    }
    for (int t = 0; t < nt; ++t)
        lane_swiglu(go[t], uo[t], ff[t] + r0, nr, std::max(0.f, limit));
#else
    (void) lut, (void) f, (void) gate, (void) up, (void) act, (void) nt, (void) ff, (void) r0, (void) r1, (void) limit;
#endif
}

void iq_cpu_iq1x_gate_up(const IqCpu& f, const uint8_t* gate, const uint8_t* up, const void* const* act, int nt,
                         float* const* ff, int r0, int r1, float limit) {
    iq1_recode_gate_up(false, f, gate, up, act, nt, ff, r0, r1, limit);
}

void iq_cpu_iq1_lut_gate_up(const IqCpu& f, const uint8_t* gate, const uint8_t* up, const void* const* act, int nt,
                           float* const* ff, int r0, int r1, float limit) {
    iq1_recode_gate_up(true, f, gate, up, act, nt, ff, r0, r1, limit);
}

void iq_cpu_iq1x_down(const IqCpu& f, const uint8_t* down, const void* const* hq, int nt, float* const* out, int r0,
                      int r1) {
#if defined(IQ_X86)
    if (r1 <= r0) return;
    thread_local std::vector<float*> o;
    o.resize((size_t) nt);
    for (int t = 0; t < nt; ++t) o[(size_t) t] = out[t] + r0;
    iq1x_rows_opt(down, iq1x_row_bytes(f.n_ff), f.n_ff, hq, nt, o.data(), r0, r1, f.lane);
#else
    (void) f, (void) down, (void) hq, (void) nt, (void) out, (void) r0, (void) r1;
#endif
}

int iq_cpu_act_type(int type) {
    kc::NativeFmt n;
    std::string err;
    return kc::native_fmt(type, type, 256, 256, n, err) ? n.gu_act : -1;
}

void iq_cpu_rows(int type, const uint8_t* w, size_t rb, int k, const void* const* act, int nt, float* const* out, int r0,
                 int r1) {
    IqCpu f;   // (a "down" of k inputs: its rows are what iq_cpu_down reads)
    f.td = type;
    f.n_ff = k;
    f.d_row = rb;
    iq_cpu_down(f, w, act, nt, out, r0, r1);
}

bool iq_cpu_own_rows(int type) { return own(type); }
void iq_cpu_iq1s_rows(bool on) { g_iq1_on.store(on, std::memory_order_relaxed); }

bool dense_requant(const uint8_t* q8, int n, int k, int type, std::vector<uint8_t>& out, std::string& err) {
    const ggml_type t = (ggml_type) type;
    if (type < 0 || type >= GGML_TYPE_COUNT || ggml_blck_size(t) <= 0 || k % ggml_blck_size(t) != 0) {
        err = "a row of " + std::to_string(k) + " values does not split in the type's blocks";
        return false;
    }
    const size_t rb = ggml_row_size(t, k), qb = (size_t) k / 32 * 34;
    ggml_quantize_init(t);
    out.assign((size_t) n * rb, 0);
    const int nth = (int) std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    std::atomic<int> next{0};
    constexpr int kChunk = 32;
    std::vector<std::thread> th;
    for (int w = 0; w < nth; ++w)
        th.emplace_back([&] {
            std::vector<float> f((size_t) kChunk * k);
            for (int r0; (r0 = next.fetch_add(kChunk)) < n;) {
                const int nr = std::min(kChunk, n - r0);
                for (int r = 0; r < nr; ++r) {
                    const uint8_t* row = q8 + (size_t) (r0 + r) * qb;
                    for (int b = 0; b < k / 32; ++b) {
                        const uint8_t* p = row + (size_t) b * 34;
                        const float d = ggml_fp16_to_fp32((ggml_fp16_t) (p[0] | p[1] << 8));
                        for (int j = 0; j < 32; ++j) f[(size_t) r * k + (size_t) b * 32 + j] = d * (float) (int8_t) p[2 + j];
                    }
                }
                ggml_quantize_chunk(t, f.data(), out.data() + (size_t) r0 * rb, 0, nr, k, nullptr);
            }
        });
    for (auto& x : th) x.join();
    return true;
}
#else
bool iq_cpu_fmt(int, int, int, int, IqCpu&, std::string& err) {
    err = "this build has no ggml-cpu (MAYA_NATIVE_EXPERTS=OFF): the low-bit experts' CPU lane is not in it";
    return false;
}
void iq_cpu_prepare_rows(int) {}
void lane_pack_qs(void*, int, int, int) {}
bool lane_rows_check(LaneOptions) { return false; }
bool lane_warm_rows() { return false; }
void iq_cpu_quant(int, const float*, int, void*) {}
void iq_cpu_gate_up(const IqCpu&, const uint8_t*, const uint8_t*, const void* const*, int, float* const*, int, int,
                    float) {}
void iq_cpu_down(const IqCpu&, const uint8_t*, const void* const*, int, float* const*, int, int) {}
int iq_cpu_act_type(int) { return -1; }
void iq_cpu_row_hint(int) {}
bool iq_cpu_q4x_ok(int) { return false; }
size_t iq_cpu_q4x_row_bytes(int) { return 0; }
void iq_cpu_q4x_convert(const uint8_t*, size_t, int, int, uint8_t*) {}
void iq_cpu_q4x_gate_up(const IqCpu&, const uint8_t*, const uint8_t*, const void* const*, int, float* const*, int, int,
                        float) {}
void iq_cpu_q4x_down(const IqCpu&, const uint8_t*, const void* const*, int, float* const*, int, int) {}
bool iq_cpu_q4x16_ok(int) { return false; }
size_t iq_cpu_q4x16_row_bytes(int) { return 0; }
void iq_cpu_q4x16_convert(int, const uint8_t*, size_t, int, int, uint8_t*) {}
void iq_cpu_q4x16_gate_up(const IqCpu&, const uint8_t*, const uint8_t*, const void* const*, int, float* const*, int,
                          int, float) {}
void iq_cpu_q4x16_down(const IqCpu&, const uint8_t*, const void* const*, int, float* const*, int, int) {}
bool iq_cpu_iq2_fast_ok(int) { return false; }
bool iq_cpu_iq2_fast_use(int, int) { return false; }
bool iq_cpu_iq2_fast2_ok(int) { return false; }
int iq_cpu_iq2_down_kernel(int, int) { return 0; }
bool iq_cpu_uses_few_rows(int, int, int) { return false; }
bool iq_cpu_iq1_lut_ok(int) { return false; }
size_t iq_cpu_iq1_lut_row_bytes(int) { return 0; }
void iq_cpu_iq1_lut_convert(const uint8_t*, size_t, int, int, uint8_t*) {}
void iq_cpu_iq1_lut_gate_up(const IqCpu&, const uint8_t*, const uint8_t*, const void* const*, int, float* const*, int, int,
                            float) {}
bool iq_cpu_iq1x_ok(int) { return false; }
size_t iq_cpu_iq1x_row_bytes(int) { return 0; }
void iq_cpu_iq1x_convert(const uint8_t*, size_t, int, int, uint8_t*) {}
void iq_cpu_iq1x_gate_up(const IqCpu&, const uint8_t*, const uint8_t*, const void* const*, int, float* const*, int, int,
                         float) {}
void iq_cpu_iq1x_down(const IqCpu&, const uint8_t*, const void* const*, int, float* const*, int, int) {}
void iq_cpu_rows(int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {}
bool iq_cpu_own_rows(int) { return false; }
void iq_cpu_iq1s_rows(bool) {}
bool dense_requant(const uint8_t*, int, int, int, std::vector<uint8_t>&, std::string& err) {
    err = "this build has no ggml (MAYA_NATIVE_EXPERTS=OFF)";
    return false;
}
#endif

#if defined(MAYA_NATIVE_EXPERTS) && defined(IQ_X86)
size_t iq_cpu_q3x_row_bytes(int type, int n) {
    if (n <= 0 || n % QK_K || (type != GGML_TYPE_IQ2_XXS && type != GGML_TYPE_IQ2_XS && type != GGML_TYPE_IQ2_S))
        return 0;
    return (size_t) (n / QK_K) * q3x_bytes;
}

bool iq_cpu_q3x_ok(int type) {
    if (!iq_cpu_q3x_row_bytes(type, QK_K) || !isa().avx2) return false;
    static std::once_flag once[3];
    static bool ok[3]{};
    const int k = type == GGML_TYPE_IQ2_XXS ? 0 : type == GGML_TYPE_IQ2_XS ? 1 : 2;
    std::call_once(once[k], [=] {
        ok[k] = (k == 0 ? q4x_grid_ok() : q4x16_grid_ok(type)) && q4x16_check(type, true, 0) &&
                (!isa().f16c || q4x16_check(type, true, 1));
    });
    return ok[k];
}

bool lane_q3x_check() {
    return iq_cpu_q3x_ok(GGML_TYPE_IQ2_XXS) && iq_cpu_q3x_ok(GGML_TYPE_IQ2_XS) && iq_cpu_q3x_ok(GGML_TYPE_IQ2_S);
}

void iq_cpu_q3x_convert(int type, const uint8_t* src, size_t src_row, int rows, int n, uint8_t* dst) {
    const size_t rb = iq_cpu_q3x_row_bytes(type, n);
    if (!rb || !src || !dst || src_row < ggml_row_size((ggml_type) type, n)) return;
    for (int r = 0; r < rows; ++r) {
        const auto* row = src + (size_t) r * src_row;
        if (type == GGML_TYPE_IQ2_XXS) q3x_convert_row<GGML_TYPE_IQ2_XXS>(row, n, dst);
        else if (type == GGML_TYPE_IQ2_XS) q3x_convert_row<GGML_TYPE_IQ2_XS>(row, n, dst);
        else q3x_convert_row<GGML_TYPE_IQ2_S>(row, n, dst);
        dst += rb;
    }
}

void iq_cpu_q3x_gate_up(const IqCpu& f, const uint8_t* gate, const uint8_t* up, const void* const* act, int nt,
                        float* const* ff, int r0, int r1, float limit) {
    if (r1 <= r0) return;
    const int nr = r1 - r0;
    thread_local std::vector<float> buf;
    buf.resize((size_t) 2 * std::min(nt, kMxCpuMaxN) * nr);
    for (int t0 = 0; t0 < nt; t0 += kMxCpuMaxN) {
        const int c = std::min(kMxCpuMaxN, nt - t0);
        float *go[kMxCpuMaxN], *uo[kMxCpuMaxN];
        for (int t = 0; t < c; ++t) go[t] = buf.data() + (size_t) t * nr, uo[t] = buf.data() + (size_t) (c + t) * nr;
        q3x_rows(gate, f.n_embd, act + t0, c, go, r0, r1, -1, f.lane, up, uo);
        for (int t = 0; t < c; ++t) lane_swiglu(go[t], uo[t], ff[t0 + t] + r0, nr, limit);
    }
}

void iq_cpu_q3x_down(const IqCpu& f, const uint8_t* down, const void* const* hq, int nt, float* const* out, int r0, int r1) {
    for (int t0 = 0; t0 < nt; t0 += kMxCpuMaxN) {
        const int c = std::min(kMxCpuMaxN, nt - t0);
        float* o[kMxCpuMaxN];
        for (int t = 0; t < c; ++t) o[t] = out[t0 + t] + r0;
        q3x_rows(down, f.n_ff, hq + t0, c, o, r0, r1, -1, f.lane);
    }
}
#else
bool iq_cpu_q3x_ok(int) { return false; }
bool lane_q3x_check() { return false; }
bool lane_swiglu_check() { return false; }
bool lane_swiglu_avx2(const float*, const float*, float*, int, float) { return false; }
size_t iq_cpu_q3x_row_bytes(int, int) { return 0; }
void iq_cpu_q3x_convert(int, const uint8_t*, size_t, int, int, uint8_t*) {}
void iq_cpu_q3x_gate_up(const IqCpu&, const uint8_t*, const uint8_t*, const void* const*, int, float* const*, int, int,
                        float) {}
void iq_cpu_q3x_down(const IqCpu&, const uint8_t*, const void* const*, int, float* const*, int, int) {}
#endif

namespace {
// The owner initializes between windows and drains consumers before reset:
// a lookup borrows the three pointers until the next reset. Producers may
// still be in flight. They check the epoch at every row and retain their
// reservation until they leave, even when a reset cancels them.
struct alignas(64) L3Slot {
    std::atomic<uint64_t> ready{0};
    std::atomic<int> expert{-1}, kind{0};
    std::atomic<const uint8_t*> gate{nullptr}, up{nullptr}, down{nullptr};
};
struct L3Socket {
    std::unique_ptr<uint8_t[]> storage;
    uint8_t* base = nullptr;
    L3Slot slots[8];  // P <= 4, with room for smaller IQ1_S experts
    size_t used = 0;
    int next = 0, writers = 0;
    uint64_t epoch = 0;
};
struct L3Ring {
    std::unique_ptr<L3Socket[]> sockets;
    int count = 0;
    size_t bytes = 0;
    std::mutex reserve;
    std::atomic<uint64_t> epoch{0}, gen{0};
    std::atomic<int> layer{-1};
    std::atomic<uint64_t> hits{0}, misses{0};

    uint64_t current(uint64_t g, int l) const {
        const auto e = epoch.load(std::memory_order_acquire);
        if ((e & 1) || gen.load(std::memory_order_acquire) != g || layer.load(std::memory_order_acquire) != l) return 0;
        return e == epoch.load(std::memory_order_acquire) ? e : 0;
    }
} l3;

int l3_kind(int type) {
    if (iq_cpu_q3x_ok(type)) return 4;
    if (iq_cpu_q4x_ok(type)) return 1;
    if (iq_cpu_q4x16_ok(type)) return 2;
    if (iq_cpu_iq1x_ok(type)) return 3;
    return 0;
}

#if defined(MAYA_NATIVE_EXPERTS) && defined(IQ_X86)
size_t l3_stride(int kind, int type, int n) {
    switch (kind) {
        case 1: return q4x_row_bytes(n);
        case 2: return q4x16_row_bytes(n);
        case 3: return iq1x_row_bytes(n);
        default: return iq_cpu_q3x_row_bytes(type, n);
    }
}
bool l3_convert(uint64_t epoch, int kind, int type, int n, int rows, const uint8_t* src, size_t rb, uint8_t* dst) {
    const size_t stride = l3_stride(kind, type, n);
    for (int r = 0; r < rows; ++r) {
        if (l3.epoch.load(std::memory_order_acquire) != epoch) return false;
        switch (kind) {
            case 1: q4x_convert_row(src, n, dst); break;
            case 2: q4x16_convert_row(type, src, n, dst); break;
            case 3: iq1x_convert_row(src, n, dst); break;
            case 4:
                if (type == GGML_TYPE_IQ2_XXS) q3x_convert_row<GGML_TYPE_IQ2_XXS>(src, n, dst);
                else if (type == GGML_TYPE_IQ2_XS) q3x_convert_row<GGML_TYPE_IQ2_XS>(src, n, dst);
                else q3x_convert_row<GGML_TYPE_IQ2_S>(src, n, dst);
                break;
            default: return false;
        }
        dst += stride;
        if (r + 1 < rows) src += rb;
    }
    return true;
}
#endif
} // namespace

bool l3_predec_init(int num_sockets, size_t bytes_per_socket, std::string& err) {
    if (num_sockets < 1 || num_sockets > 4 || bytes_per_socket < 64 || bytes_per_socket > PTRDIFF_MAX) {
        err = "invalid L3 socket count or capacity";
        return false;
    }
#if defined(MAYA_NATIVE_EXPERTS) && defined(IQ_X86)
    // Run all checks (including any fallback tuning) before the first speculative job.
    bool supported = false;
    for (int type : {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ1_S})
        supported |= l3_kind(type) != 0;
    if (!supported) {
        err = "no bit-exact L3 recode available";
        return false;
    }
#else
    err = "L3 pre-decode requires native x86 IQ rows";
    return false;
#endif
    if (l3.count == num_sockets && l3.bytes == (bytes_per_socket & ~size_t(63))) {
        l3_predec_reset_gen(0, -1);
        return true;
    }
    std::unique_ptr<L3Socket[]> sockets(new (std::nothrow) L3Socket[num_sockets]);
    if (sockets) {
        for (int i = 0; i < num_sockets; ++i) {
            // Leave pages untouched until their socket's producer first writes them.
            sockets[i].storage.reset(new (std::nothrow) uint8_t[bytes_per_socket + 63]);
            if (!sockets[i].storage) {
                sockets.reset();
                break;
            }
            auto* p = sockets[i].storage.get();
            sockets[i].base = p + ((64 - (uintptr_t(p) & 63)) & 63);
        }
    }
    if (!sockets) {
        err = "cannot allocate L3 pre-decode scratch";
        return false;
    }
    l3.sockets = std::move(sockets);
    l3.count = num_sockets;
    l3.bytes = bytes_per_socket & ~size_t(63);
    l3.hits = l3.misses = 0;
    l3_predec_reset_gen(0, -1);
    return true;
}

void l3_predec_reset_gen(uint64_t gen, int layer) {
    std::lock_guard<std::mutex> lock(l3.reserve);
    l3.epoch.fetch_add(1, std::memory_order_acq_rel);
    l3.gen.store(gen, std::memory_order_release);
    l3.layer.store(layer, std::memory_order_release);
    l3.epoch.fetch_add(1, std::memory_order_release);
}

bool l3_predec_fill(uint64_t gen, int layer, int expert, int part, int tg, int td, int n_embd, int n_ff,
                    const uint8_t* gate_src, size_t gate_rb, const uint8_t* up_src, size_t up_rb,
                    const uint8_t* down_src, size_t down_rb) {
#if defined(MAYA_NATIVE_EXPERTS) && defined(IQ_X86)
    const uint64_t epoch = l3.current(gen, layer);
    if (!epoch || layer < 0 || expert < 0 || part < 0 || part >= l3.count || !gate_src || !up_src || !down_src ||
        n_embd <= 0 || n_ff <= 0 || n_embd % QK_K || n_ff % QK_K || n_embd % l3.count || n_ff % l3.count) return false;
    const int gu = l3_kind(tg), dn = l3_kind(td);
    if (!gu || !dn) return false;
    const size_t raw = ggml_row_size((ggml_type) tg, n_embd);
    if (gate_rb < raw || up_rb < raw || down_rb < ggml_row_size((ggml_type) td, n_ff)) return false;
    // The source is already part-local (ent_part). Split rows, never the dot width.
    const int gr = n_ff / l3.count, dr = n_embd / l3.count;
    const auto aligned = [](size_t n) { return (n + 63) & ~size_t(63); };
    const size_t gb = aligned(l3_stride(gu, tg, n_embd) * gr), db = aligned(l3_stride(dn, td, n_ff) * dr);
    const size_t need = 2 * gb + db;
    L3Socket& socket = l3.sockets[part];
    L3Slot* slot;
    uint8_t* gate;
    {
        std::lock_guard<std::mutex> lock(l3.reserve);
        if (l3.epoch.load() != epoch) return false;
        if (socket.epoch != epoch) {
            if (socket.writers) return false; // a cancelled writer still owns the old bytes
            socket.epoch = epoch;
            socket.next = 0;
            socket.used = 0;
        }
        if (socket.next == (int) std::size(socket.slots) || need > l3.bytes - socket.used) return false;
        slot = &socket.slots[socket.next++];
        gate = socket.base + socket.used;
        socket.used += need;
        ++socket.writers;
    }
    auto* up = gate + gb;
    auto* down = up + gb;
    const bool done = l3_convert(epoch, gu, tg, n_embd, gr, gate_src, gate_rb, gate) &&
                      l3_convert(epoch, gu, tg, n_embd, gr, up_src, up_rb, up) &&
                      l3_convert(epoch, dn, td, n_ff, dr, down_src, down_rb, down);
    std::lock_guard<std::mutex> lock(l3.reserve);
    --socket.writers;
    if (!done || l3.epoch.load() != epoch) return false;
    slot->gate.store(gate, std::memory_order_release);
    slot->up.store(up, std::memory_order_release);
    slot->down.store(down, std::memory_order_release);
    slot->expert.store(expert, std::memory_order_release);
    slot->kind.store(gu, std::memory_order_release);
    slot->ready.store(epoch, std::memory_order_release);
    return true;
#else
    (void) gen, (void) layer, (void) expert, (void) part, (void) tg, (void) td, (void) n_embd, (void) n_ff;
    (void) gate_src, (void) gate_rb, (void) up_src, (void) up_rb, (void) down_src, (void) down_rb;
    return false;
#endif
}

bool l3_predec_lookup(uint64_t gen, int layer, int expert, int part, L3PreDecEntry& out) {
    const uint64_t epoch = l3.current(gen, layer);
    if (!epoch || part < 0 || part >= l3.count) return false;
    for (const auto& s : l3.sockets[part].slots) {
        if (s.ready.load(std::memory_order_acquire) != epoch || s.expert.load() != expert) continue;
        L3PreDecEntry e{layer, expert, part, s.kind.load(), gen, s.gate.load(), s.up.load(), s.down.load()};
        if (l3.epoch.load(std::memory_order_acquire) != epoch) return false;
        out = e;
        return true;
    }
    return false;
}

void l3_predec_gate_up(const IqCpu& f, const L3PreDecEntry& e, const void* const* act, int nt,
                       float* const* ff, int r0, int r1, float limit) {
    switch (e.kind) {
        case 1: return iq_cpu_q4x_gate_up(f, e.gate, e.up, act, nt, ff, r0, r1, limit);
        case 2: return iq_cpu_q4x16_gate_up(f, e.gate, e.up, act, nt, ff, r0, r1, limit);
        case 3: return iq_cpu_iq1x_gate_up(f, e.gate, e.up, act, nt, ff, r0, r1, limit);
        case 4: return iq_cpu_q3x_gate_up(f, e.gate, e.up, act, nt, ff, r0, r1, limit);
    }
}

void l3_predec_down(const IqCpu& f, const L3PreDecEntry& e, const void* const* hq, int nt,
                    float* const* out, int r0, int r1) {
    // Mixed layers (e.g. IQ1_S gate/up and IQ2_XXS down) select each role independently.
    switch (f.tg == f.td ? e.kind : l3_kind(f.td)) {
        case 1: return iq_cpu_q4x_down(f, e.down, hq, nt, out, r0, r1);
        case 2: return iq_cpu_q4x16_down(f, e.down, hq, nt, out, r0, r1);
        case 3: return iq_cpu_iq1x_down(f, e.down, hq, nt, out, r0, r1);
        case 4: return iq_cpu_q3x_down(f, e.down, hq, nt, out, r0, r1);
    }
}

void l3_predec_record_stat(bool hit) {
    (hit ? l3.hits : l3.misses).fetch_add(1, std::memory_order_relaxed);
}

void l3_predec_report() {
    const auto hits = l3.hits.exchange(0), misses = l3.misses.exchange(0);
    std::fprintf(stderr, "ds4: L3 pre-decode hits=%llu misses=%llu hit-rate=%.2f%%\n",
                 (unsigned long long) hits, (unsigned long long) misses,
                 hits + misses ? 100.0 * hits / (hits + misses) : 0.0);
}

}  // namespace maya::ds4::gguf
