// src/ds4/ds4_kernels.cu - DeepSeek-V4.1's device kernels (see ds4_kernels.cuh).  No fast math here: the rotary
// angles, the softmaxes and the roundings follow the reference's F32 arithmetic.  A window's token is blockIdx.y.
#include "ds4_opt15.hpp"
#include "ds4_w15.hpp"
#include "ds4_wave17_hooks.hpp"
#include "ds4_kernels.cuh"
#include "ds4_mk_sample.hpp"
#include "maya/kernels/sampler.hpp"
#include "ds4_peer_cuda_compat.cuh"  // (the HIP names the peer all-reduce uses, on CUDA)
#include "ds4_pdl.cuh"
#include "ds4_numerics.cuh"
#include "ds4_q6k.cuh"
#include "ds4_q6k_repack.hpp"
#include "ds4_pool.hpp"
#include "ds4_twin_check.cuh"

#include <cuda_fp16.h>
#if !defined(MAYA_USE_HIP)
#include <cuda.h>   // (cuStreamWaitValue32's types: the function itself from the driver at run time, ar_wait_fn)
#endif
#if !defined(MAYA_USE_HIP)
#include <mma.h>   // (sparse_attn_v7_kernel: Volta / Turing's FP16 tensor cores)
#endif

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <cstring>
#include <cctype>
#include <type_traits>
#include <vector>
#include <chrono>
#include <memory>
#include <thread>
#include <mutex>
#include <deque>
#include <condition_variable>
#if !defined(_WIN32)   // (the host all-reduce's rows on a NUMA node)
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace maya::ds4 {

// ---------------------------------------------------------------- MAYA_DS4_GRAPHS: the launch journal
// (ds4_pdl.cuh tells the story; this is the hooks' storage - the entries and journals the model reads are declared
// there, next to the hooks.  These are the limits a journal holds, past which the capture disarms rather than feed a
// graph it cannot verify)
namespace graphs {

constexpr size_t kMaxEntries = 8192;      // a window's launches, with room (a T=1 window: ~1,300)
constexpr size_t kMaxArena = 8 << 20;     // a window's parameter bytes, with room (a T=1 window: ~300 KB)

bool note(void (*kernel)(), dim3 grid, dim3 block, size_t smem, int n, const unsigned short* sizes,
          void* const* vals) {
    Journal* j = (Journal*) t_journal;
    if (j == nullptr || j->bad) return t_mode == Mode::kFill;   // nothing around to journal: a fill still suppresses
    size_t bytes = 0;
    for (int i = 0; i < n; ++i) bytes += sizes[i];
    if (n > kMaxArgs || j->e.size() >= kMaxEntries || j->a.size() + bytes > kMaxArena) {
        j->bad = true;
        return t_mode == Mode::kFill;
    }
    Entry en;
    en.k = kernel;
    en.grid = grid;
    en.block = block;
    en.smem = smem;
    en.n = n;
    en.dyn = t_dyn;
    en.at = (uint32_t) j->a.size();
    const size_t a0 = j->a.size();
    j->a.resize(a0 + bytes);
    size_t off = a0;
    for (int i = 0; i < n; ++i) {
        if (vals[i] != nullptr) std::memcpy(j->a.data() + off, vals[i], sizes[i]);
        else std::memset(j->a.data() + off, 0, sizes[i]);
        en.sz[i] = sizes[i];
        off += sizes[i];
    }
    j->e.push_back(en);
    // a capture journals and lets the launch through into the stream capture; a fill suppresses it (the graph
    // replays it)
    return t_mode == Mode::kFill;
}

}  // namespace graphs

// (glm_fast's moe_win_group - shared GLM kernels, no launch site of ds4's own - reaches the graphs' journal through
//  this weak hook; a null without ds4's kernels, and the GLM engines launch as they always did.  The eager path
//  launches through here too, cudaLaunchKernel with the same bytes - the same launch, whichever engine)
namespace {
// (glm_fast's moe_win_group - shared GLM kernels, no launch site of ds4's own - reaches the graphs' journal through
// the weak launch-hook variable glm_fast.cu declares; a null without ds4's kernels, and the GLM engines launch as
// they always did.  The eager path launches through it too, cudaLaunchKernel with the same bytes - the same launch,
// whichever engine)
void glmf_hook(const void* kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t s, const void* arg, int bytes) {
    void (*k)() = nullptr;
    std::memcpy(&k, &kernel, sizeof k);
    void* vp[1] = {const_cast<void*>(arg)};
    const unsigned short sz[1] = {(unsigned short) bytes};
    if (!graphs::note(k, grid, block, smem, 1, sz, vp)) {
        (void) cudaLaunchKernel(reinterpret_cast<const void*>(k), grid, block, (void**) vp, smem, s);
        if (graphs::t_mode == graphs::Mode::kCapture) graphs::record_node(s);
    }
}
}  // namespace
// (glm_fast.cu holds the launch-hook pointer and offers this setter; point it at our journaling launch before any
//  moe_win_group runs.  A namespace-scope initializer, not a weak variable: MSVC has no weak symbols, and this TU is
//  linked whole (ds4_model.cu references its symbols), so the initializer runs before main)
extern "C" void glmf_install_launch_hook(void (*h)(const void*, dim3, dim3, size_t, cudaStream_t, const void*, int));
namespace {
struct Glmf_Hook_Install {
    Glmf_Hook_Install() { glmf_install_launch_hook(&glmf_hook); }
} glmf_hook_install_;
}  // namespace

namespace {

// (the parts between "[cpu-test:" and "cpu-test]" also run on the CPU, bit for bit against each other:
//  tests/ds4_kv_cpu_test.cpp through tools/ds4/cpu_test_parts.py)
// [cpu-test: base
constexpr int kThreads = 256;

__device__ __forceinline__ float bf16f(uint16_t b) { return __uint_as_float((uint32_t) b << 16); }

__device__ __forceinline__ uint16_t f2bf16(float f) {   // round to nearest even (the values here are exact anyway)
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7f800000u) == 0x7f800000u) return (uint16_t) (u >> 16);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

#if defined(MAYA_USE_HIP) && defined(__gfx906__)
template<int Mask> __device__ __forceinline__ float ds4_lane_swizzle(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), Mask));
}
template<int Ctrl> __device__ __forceinline__ float ds4_lane_dpp(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), Ctrl, 0xf, 0xf, false));
}
#endif

__device__ __forceinline__ float warp_sum(float v) {
#if defined(MAYA_USE_HIP) && defined(__gfx906__)
    v += ds4_lane_swizzle<0x401f>(v);
    v += ds4_lane_swizzle<0x201f>(v);
    v += ds4_lane_swizzle<0x101f>(v);
    v += ds4_lane_dpp<0x4e>(v);
    v += ds4_lane_dpp<0xb1>(v);
    return v;
#else
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
#endif
}
__device__ __forceinline__ float warp_max(float v) {
#if defined(MAYA_USE_HIP) && defined(__gfx906__)
    v = fmaxf(v, ds4_lane_swizzle<0x401f>(v));
    v = fmaxf(v, ds4_lane_swizzle<0x201f>(v));
    v = fmaxf(v, ds4_lane_swizzle<0x101f>(v));
    v = fmaxf(v, ds4_lane_dpp<0x4e>(v));
    v = fmaxf(v, ds4_lane_dpp<0xb1>(v));
    return v;
#else
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
#endif
}

// block-wide sum for blockDim.x <= 1024 (a multiple of 32); every thread gets the result
__device__ float block_sum(float v) {
    __shared__ float red[32];
    __shared__ float total;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) red[w] = v;
    __syncthreads();
    if (w == 0) {
        float t = lane < (int) (blockDim.x >> 5) ? red[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) total = t;
    }
    __syncthreads();
    const float r = total;
    __syncthreads();
    return r;
}

// 2^ceil(log2(x)) for a positive normal x (the reference's fast_round_scale)
__device__ __forceinline__ float pow2_ceil(float x) {
    const uint32_t b = __float_as_uint(x);
    const int e = (int) ((b >> 23) & 0xffu) - 127 + ((b & 0x7fffffu) != 0u ? 1 : 0);
    return __uint_as_float((uint32_t) (e + 127) << 23);
}

// a load of memory another device or the host writes, never from a stale cache line (CUDA's __ldcv; HIP: volatile
// 32-bit loads)
template <class T>
__device__ __forceinline__ T ld_fresh(const T* p) {
#if defined(MAYA_USE_HIP)
    T v;
    const volatile uint32_t* s = (const volatile uint32_t*) p;
    uint32_t* d = (uint32_t*) &v;
#pragma unroll
    for (int i = 0; i < (int) (sizeof(T) / 4); ++i) d[i] = s[i];
    return v;
#else
    return __ldcv(p);
#endif
}
// (a byte: HIP's volatile load of it)
__device__ __forceinline__ unsigned char ld_fresh_byte(const unsigned char* p) {
#if defined(MAYA_USE_HIP)
    return *(const volatile unsigned char*) p;
#else
    return __ldcv(p);
#endif
}

// ld_fresh in one 16- or 8-byte load a lane (HIP: a volatile vector load - the same cache bypass as ld_fresh's 32-bit
// loads, which cut a lane's float4 into four reads over PCIe)
#if defined(MAYA_USE_HIP)
typedef unsigned int u32x4_v __attribute__((ext_vector_type(4)));
typedef unsigned int u32x2_v __attribute__((ext_vector_type(2)));
#endif
__device__ __forceinline__ float4 ld_fresh_v(const float4* p) {
#if defined(MAYA_USE_HIP)
    const u32x4_v v = *(const volatile u32x4_v*) p;
    return make_float4(__uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z), __uint_as_float(v.w));
#else
    return __ldcv(p);
#endif
}
__device__ __forceinline__ uint4 ld_fresh_v(const uint4* p) {
#if defined(MAYA_USE_HIP)
    const u32x4_v v = *(const volatile u32x4_v*) p;
    return make_uint4(v.x, v.y, v.z, v.w);
#else
    return __ldcv(p);
#endif
}
__device__ __forceinline__ uint2 ld_fresh_v(const uint2* p) {
#if defined(MAYA_USE_HIP)
    const u32x2_v v = *(const volatile u32x2_v*) p;
    return make_uint2(v.x, v.y);
#else
    return __ldcv(p);
#endif
}

__device__ __forceinline__ float fp8_rt(float v) { return e4m3_round(v); }   // E4M3, nearest even (input clamped)

__device__ __forceinline__ float e2m1_rt(float v) {   // E2M1 magnitudes 0 .5 1 1.5 2 3 4 6, nearest, ties to even
    const float a = fabsf(v);
    float r;
    if (a <= 0.25f) r = 0.0f;
    else if (a < 0.75f) r = 0.5f;
    else if (a <= 1.25f) r = 1.0f;
    else if (a < 1.75f) r = 1.5f;
    else if (a <= 2.5f) r = 2.0f;
    else if (a < 3.5f) r = 3.0f;
    else if (a <= 5.0f) r = 4.0f;
    else r = 6.0f;
    return copysignf(r, v);
}

// ---------------------------------------------------------------- the caches' packed rows (kv_row_bytes)
// the E2M1 code of a value e2m1_rt returned (bit 3 the sign, -0 kept; magnitudes 0 .5 1 1.5 2 3 4 6 as 0 .. 7)
__device__ __forceinline__ uint32_t e2m1_code(float q) {
    const float a = fabsf(q);
    const uint32_t m = a <= 1.5f ? (uint32_t) (a * 2.0f) : a <= 2.0f ? 4u : a <= 3.0f ? 5u : a <= 4.0f ? 6u : 7u;
    return m | ((__float_as_uint(q) >> 31) << 3);
}
// the E4M3 code of v / 2^k for a v whose quotient is an E4M3 value (|v / 2^k| <= 448, at most 4 significant bits, a
// multiple of 2^-9; v 0 or a normal F32): integer arithmetic, exact, -0 kept
__device__ __forceinline__ uint32_t e4m3_code(float v, int k = 0) {
    const uint32_t b = __float_as_uint(v), sg = (b >> 24) & 0x80u, a = b & 0x7fffffffu;
    if (a == 0u) return sg;
    const int e = (int) (a >> 23) - 127 - k;   // the quotient's binade
    if (e >= -6) return sg | ((uint32_t) (e + 7) << 3) | ((a >> 20) & 7u);
    return sg | (((a & 0x7fffffu) | 0x800000u) >> (14 - e));   // a subnormal: m 2^-9
}
// an E2M1 code's value times 2^-14, by the conversion of an FP16 (the code's sign, exponent and mantissa bit are an
// FP16's at bits 15 and 11..9: exact, subnormals too) - the readers' decode: (value 2^-14) (scale 2^14) is value * scale
// exactly, both products exact
__device__ __forceinline__ float e2m1_val14(uint32_t c) {
    return __half2float(__ushort_as_half((unsigned short) (((c & 8u) << 12) | ((c & 7u) << 9))));
}
// a UE8M0 scale byte's value (the byte the F32 exponent: 2^(b - 127); 0 -> 0, an unwritten row's)
__device__ __forceinline__ float ue8m0_val(uint32_t b) { return __uint_as_float(b << 23); }

// cpu-test]
// ---------------------------------------------------------------- embed
__global__ void embed_kernel(const uint16_t* __restrict__ rows, float* __restrict__ h, int dim, int hc) {
    pdl_wait();
    pdl_trigger();
    const int e = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (e >= dim) return;
    const float v = bf16f(rows[(size_t) t * dim + e]);
    for (int s = 0; s < hc; ++s) h[((size_t) t * hc + s) * dim + e] = v;
}

// ---------------------------------------------------------------- finish
// [cpu-test: finish
constexpr int kFinMax = 32;   // values a thread holds: len <= 32 * 256
// The instance for vectors of len values: its loops over a thread's values are unrolled as often as they can run - 2 for
// a head's 512, 5 for q_lora's 1280 - where every finish took the 32-fold bodies, sines and roundings included: 425 KB of
// code for finish_kernel and 857 KB for kv_rows_kernel (two of them), past every instruction cache of a V100.  A value's
// operations are the same whatever the count (tiers_check compares them on the GPU at the start).
constexpr int fin_tier(int len) { return len <= 2 * kThreads ? 2 : len <= 5 * kThreads ? 5 : kFinMax; }

// one vector of a finish: v its values, pos its rope position, d its BF16 row (or null), vi its index (its packed
// row's, its int8 row's).  kPack: the rounded rows packed to f.pdst (f.quant's cache format) instead of written to x
// or f.dst.  kMaxJ: fin_tier(len) or more
template <bool kPack, int kMaxJ = kFinMax, bool Cached = false>
__device__ __forceinline__ void finish_vec(float* v, int len, const Finish& f, int pos, uint16_t* d, long long vi,
                                          const float2* cs = nullptr) {
    float r[kMaxJ];
    const int nj = (len + kThreads - 1) / kThreads;
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < kMaxJ; ++j) {
        if (j >= nj) break;
        const int e = threadIdx.x + j * kThreads;
        r[j] = e < len ? v[e] : 0.0f;
        ss += r[j] * r[j];
    }
    if (f.w != nullptr) {
        const float tot = block_sum(ss);
        const float inv = rsqrtf(tot / (float) len + f.eps);
#pragma unroll
        for (int j = 0; j < kMaxJ; ++j) {
            if (j >= nj) break;
            const int e = threadIdx.x + j * kThreads;
            if (e < len) r[j] = r[j] * inv * f.w[e];
        }
    }
    if (f.rd > 0) {
        const int r0 = len - f.rd;
        const bool even_r0 = (r0 & 1) == 0;
#pragma unroll
        for (int j = 0; j < kMaxJ; ++j) {
            if (j >= nj) break;
            const int e = threadIdx.x + j * kThreads;
            const float other = __shfl_xor_sync(0xffffffffu, r[j], 1);
            const bool in_r = e >= r0 && e < len;
            if (even_r0) {
                float c = 0.0f, sn = 0.0f;
                if (in_r && ((e - r0) & 1) == 0) {
                    const int i = (e - r0) >> 1;
                    if constexpr (Cached) {
                        c = cs[i].x;
                        sn = cs[i].y;
                    } else {
                        const float ang = (float) pos * f.freqs[i];
                        c = cosf(ang);
                        sn = f.inverse ? -sinf(ang) : sinf(ang);
                    }
                }
                const float c_o = __shfl_xor_sync(0xffffffffu, c, 1);
                const float sn_o = __shfl_xor_sync(0xffffffffu, sn, 1);
                if (in_r) {
                    if (((e - r0) & 1) == 0) r[j] = r[j] * c - other * sn;   // re = a c - b s
                    else r[j] = other * sn_o + r[j] * c_o;                   // im = a s + b c
                }
            } else if (in_r) {
                const int i = (e - r0) >> 1;
                const float ang = (float) pos * f.freqs[i];
                const float c = cosf(ang);
                const float sn = f.inverse ? -sinf(ang) : sinf(ang);
                if (((e - r0) & 1) == 0) r[j] = r[j] * c - other * sn;
                else r[j] = other * sn + r[j] * c;
            }
        }
    }
    if (f.quant != 0 && !kPack) {
        const int g = f.quant == 2 ? 16 : 32;
#pragma unroll
        for (int j = 0; j < kMaxJ; ++j) {
            if (j >= nj) break;
            const int e = threadIdx.x + j * kThreads;
            float a = e < len ? fabsf(r[j]) : 0.0f;
            for (int o = g / 2; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
            if (e >= len) continue;
            if (f.quant == 1) {
                const float s = pow2_ceil(fmaxf(a, 1e-4f) * (1.0f / 448.0f));
                r[j] = fp8_rt(fminf(fmaxf(r[j] / s, -448.0f), 448.0f)) * s;
            } else if (f.quant == 2) {
                const float s = fp8_rt(fmaxf(a, 6.0f * 0.001953125f) / 6.0f);
                r[j] = e2m1_rt(fminf(fmaxf(r[j] / s, -6.0f), 6.0f)) * s;
            } else {
                const float s = pow2_ceil(fmaxf(a, 6.0f * 1.1754943508222875e-38f) * (1.0f / 6.0f));
                r[j] = e2m1_rt(fminf(fmaxf(r[j] / s, -6.0f), 6.0f)) * s;
            }
        }
    }
    if (kPack) {   // the same roundings, written as their codes and each group's scale (the readers' q * s: r exactly)
        const int g = f.quant == 2 ? 16 : 32;
        uint8_t* pr = f.pdst + vi * f.pdst_stride;
#pragma unroll
        for (int j = 0; j < kMaxJ; ++j) {
            if (j >= nj) break;
            const int e = threadIdx.x + j * kThreads;
            float a = e < len ? fabsf(r[j]) : 0.0f;
            for (int o = g / 2; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
            float q = 0.0f, s = 1.0f;
            if (e < len) {
                if (f.quant == 1) {
                    s = pow2_ceil(fmaxf(a, 1e-4f) * (1.0f / 448.0f));
                    q = fp8_rt(fminf(fmaxf(r[j] / s, -448.0f), 448.0f));
                } else if (f.quant == 2) {
                    s = fp8_rt(fmaxf(a, 6.0f * 0.001953125f) / 6.0f);
                    q = e2m1_rt(fminf(fmaxf(r[j] / s, -6.0f), 6.0f));
                } else {
                    s = pow2_ceil(fmaxf(a, 6.0f * 1.1754943508222875e-38f) * (1.0f / 6.0f));
                    q = e2m1_rt(fminf(fmaxf(r[j] / s, -6.0f), 6.0f));
                }
                r[j] = q * s;
            }
            if (f.quant == 1) {
                if (e < len) pr[e] = (uint8_t) e4m3_code(q);
            } else {
                const uint32_t c = e2m1_code(q);
                const uint32_t hi = __shfl_down_sync(0xffffffffu, c, 1);   // (value e + 1: the next lane's)
                if (e < len && (e & 1) == 0) pr[e >> 1] = (uint8_t) (c | (hi << 4));
            }
            if (e < len && e % g == 0)
                pr[(f.quant == 1 ? len : len / 2) + e / g] =
                    (uint8_t) (f.quant == 2 ? e4m3_code(s) : __float_as_uint(s) >> 23);
        }
    }
#pragma unroll
    for (int j = 0; j < kMaxJ; ++j) {
        if (j >= nj) break;
        const int e = threadIdx.x + j * kThreads;
        if (e >= len) continue;
        if (d != nullptr) d[e] = f.dst_f16 ? __half_as_ushort(__float2half_rn(r[j])) : f2bf16(r[j]);
        else if (!kPack) v[e] = r[j];
    }
    if (!kPack && f.q8 != nullptr) {   // (DS4_DECODE_TRIM 2) the stored values' int8 rounding: q8_quant_block's ops
        int8_t* q = f.q8 + vi * len;   // (a warp's lanes are a 32-block: e = lane + 32 w + 256 j)
        float* qd = f.q8d + vi * (len / 32);
#pragma unroll
        for (int j = 0; j < kMaxJ; ++j) {
            if (j >= nj) break;
            const int e = threadIdx.x + j * kThreads;
            float am = e < len ? fabsf(r[j]) : 0.0f;   // (len % 32 == 0: a warp all in or all past len)
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            if (e >= len) continue;
            const float sc = am / 127.0f;
            const int at = f.q8_planes ? q6r::x_index(len, e / 32, e & 31) : e;
            q[at] = (int8_t) (am > 0.0f ? __float2int_rn(r[j] / sc) : 0);
            if ((threadIdx.x & 31) == 0) qd[e / 32] = sc;
        }
    }
}
#if !defined(MAYA_USE_HIP) && !defined(DS4_CUDA_CPU)
// One CTA per position. The common rotation-only path touches only the
// rotary suffix. For a combined finish retain the original reduction tree.
template <bool Only>
__global__ void finish_sincos_kernel(float* x, int nv, int len, long long stride, Finish f, FinishRows rows, bool multi) {
    pdl_wait();
    pdl_trigger();
    __shared__ float2 cs[64];
    const int t = blockIdx.x, first = t * f.vpp, count = min(nv - first, f.vpp);
    const int pos = multi ? rows.pos[t] : f.pos + t * f.pos_step;
    const int i = threadIdx.x, pairs = f.rd / 2;
    if (i < pairs) {
        float sn, c;
        sincosf((float) pos * f.freqs[i], &sn, &c);
        cs[i] = make_float2(c, f.inverse ? -sn : sn);
    }
    __syncthreads();
    if constexpr (Only) {
        for (int j = i; j < count * pairs; j += kThreads) {
            const int h = j / pairs, d = j % pairs;
            float* v = x + (long long) (first + h) * stride + len - f.rd + 2 * d;
            const float a = v[0], b = v[1];
            v[0] = a * cs[d].x - b * cs[d].y;
            v[1] = a * cs[d].y + b * cs[d].x;
        }
    } else {
        for (int h = 0; h < count; ++h) {
            const int v = first + h, dst = multi ? rows.dst[t] * f.vpp + h : v;
            finish_vec<false, 2, true>(x + (long long) v * stride, len, f, pos,
                f.dst ? f.dst + (long long) dst * f.dst_stride : nullptr, v, cs);
        }
    }
}
#endif

__global__ void __launch_bounds__(kThreads) finish_rope_only_kernel(float* x, int n_vec, int len, long long stride,
                                                                    Finish f) {
    pdl_wait();
    pdl_trigger();
    // Wave 7: RoPE-only fast path (e.g. prefill finish(c.q) with rd=64, len=512 -> 8x less HBM2 traffic, bit-exact!)
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int v = (int) blockIdx.x * (kThreads / 32) + warp;
    if (v >= n_vec) return;
    const int r0 = len - f.rd, pairs = f.rd >> 1;
    const int pos = f.pos + (v / f.vpp) * f.pos_step;
    float* vp = x + (long long) v * stride + r0;
    for (int i = lane; i < pairs; i += 32) {
        const float a = vp[2 * i], b = vp[2 * i + 1];
        const float ang = (float) pos * f.freqs[i];
        const float c = cosf(ang);
        const float sn = f.inverse ? -sinf(ang) : sinf(ang);
        vp[2 * i] = a * c - b * sn;
        vp[2 * i + 1] = a * sn + b * c;
    }
}
template <bool kPack, int kMaxJ>
__global__ void __launch_bounds__(kThreads) finish_kernel(float* x, int len, long long stride, Finish f) {
    pdl_wait();
    pdl_trigger();
    const long long v = blockIdx.x;
    finish_vec<kPack, kMaxJ>(x + v * stride, len, f, f.rd > 0 ? f.pos + (int) (blockIdx.x / f.vpp) * f.pos_step : 0,
                      f.dst != nullptr ? f.dst + v * f.dst_stride : nullptr, v);
}
// (DS4_MULTI_ATTN) vector v is row v / vpp's: that row's position, its dst row (finish_rows)
template <int kMaxJ>
__global__ void __launch_bounds__(kThreads) finish_rows_kernel(float* x, int len, long long stride, Finish f,
                                                               FinishRows fr) {
    pdl_wait();
    pdl_trigger();
    const int v = (int) blockIdx.x, row = v / f.vpp;
    finish_vec<false, kMaxJ>(x + (long long) v * stride, len, f, fr.pos[row],
                             f.dst != nullptr ? f.dst + ((long long) fr.dst[row] * f.vpp + v % f.vpp) * f.dst_stride : nullptr, v);
}

// cpu-test]
// ---------------------------------------------------------------- hyper-connections
// [cpu-test: fn-ld
// mix m of token t (a block of kThreads; every thread gets it): h_t . fn[m] times rsqrt(mean(h_t^2) + eps) -
// hc_mix_kernel's and hc_mix_split_kernel's code
__device__ __forceinline__ float4 fn_ld(const float* __restrict__ w, int k) { return *(const float4*) (w + k); }
__device__ __forceinline__ float4 fn_ld(const uint16_t* __restrict__ w, int k) {
    const uint2 q = *(const uint2*) (w + k);
    const __half2* hp = (const __half2*) &q;
    const float2 a = __half22float2(hp[0]), b = __half22float2(hp[1]);
    return make_float4(a.x, a.y, b.x, b.y);
}
// cpu-test]
template <typename Tfn>
__device__ __forceinline__ float hc_mix_value(const float* __restrict__ h, const Tfn* __restrict__ fn, int hcdim,
                                              float eps, int m, int t) {
    const Tfn* w = fn + (size_t) m * hcdim;
    const float* x = h + (size_t) t * hcdim;
    float acc = 0.0f, ss = 0.0f;
    for (int k = threadIdx.x * 4; k < hcdim; k += kThreads * 4) {
        const float4 hv = *(const float4*) (x + k);
        const float4 wv = fn_ld(w, k);
        acc += hv.x * wv.x + hv.y * wv.y + hv.z * wv.z + hv.w * wv.w;
        ss += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
    }
    acc = block_sum(acc);
    ss = block_sum(ss);
    return acc * rsqrtf(ss / (float) hcdim + eps);
}
template <typename Tfn>
__global__ void __launch_bounds__(kThreads) hc_mix_kernel(const float* __restrict__ h, const Tfn* __restrict__ fn,
                                                          int hcdim, float eps, float* __restrict__ mixes) {
    pdl_wait();
    pdl_trigger();
    const int m = blockIdx.x, t = blockIdx.y;
    const float v = hc_mix_value(h, fn, hcdim, eps, m, t);
    if (threadIdx.x == 0) mixes[(size_t) t * 32 + m] = v;
}

// a warp a token: lane j * hc + k holds comb[j][k] (hc <= 4: lanes 0..15; wider streams fall back to lane 0 alone) -
// hc_split_kernel's and hc_mix_split_kernel's code: mx the token's mixes, pre / post / comb its rows
__device__ __forceinline__ void hc_split_row(const float* mx, const float* __restrict__ scale,
                                             const float* __restrict__ base, int hc, int iters, float eps, float* pre,
                                             float* post, float* comb, int lane) {
    if (lane < hc) {
        pre[lane] = 1.0f / (1.0f + expf(-(mx[lane] * scale[0] + base[lane]))) + eps;
        post[lane] = 2.0f / (1.0f + expf(-(mx[hc + lane] * scale[1] + base[hc + lane])));
    }
    if (hc == 4) {
        // rows are the 4-lane groups (j = lane / 4), columns the lanes 4 apart (k = lane % 4)
        const bool on = lane < 16;
        float c = on ? mx[8 + lane] * scale[2] + base[8 + lane] : -FLT_MAX;
        auto row_sum = [&](float v) {
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            return v + __shfl_xor_sync(0xffffffffu, v, 2);
        };
        auto col_sum = [&](float v) {
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            return v + __shfl_xor_sync(0xffffffffu, v, 8);
        };
        float m = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 1));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
        c = on ? expf(c - m) : 0.0f;
        c = c / row_sum(c) + eps;                       // softmax over each row, + eps
        c = on ? c : 0.0f;
        c = c / (col_sum(c) + eps);                     // each destination column over its sources
        for (int it = 1; it < iters; ++it) {
            c = c / (row_sum(c) + eps);
            c = c / (col_sum(c) + eps);
        }
        if (on) comb[lane] = c;
        return;
    }
    if (lane != 0) return;
    float c[8][8];
    for (int j = 0; j < hc; ++j) {
        float m = -FLT_MAX;
        for (int k = 0; k < hc; ++k) {
            c[j][k] = mx[2 * hc + j * hc + k] * scale[2] + base[2 * hc + j * hc + k];
            m = fmaxf(m, c[j][k]);
        }
        float s = 0.0f;
        for (int k = 0; k < hc; ++k) {
            c[j][k] = expf(c[j][k] - m);
            s += c[j][k];
        }
        for (int k = 0; k < hc; ++k) c[j][k] = c[j][k] / s + eps;
    }
    for (int k = 0; k < hc; ++k) {
        float s = 0.0f;
        for (int j = 0; j < hc; ++j) s += c[j][k];
        for (int j = 0; j < hc; ++j) c[j][k] /= s + eps;
    }
    for (int it = 1; it < iters; ++it) {
        for (int j = 0; j < hc; ++j) {
            float s = 0.0f;
            for (int k = 0; k < hc; ++k) s += c[j][k];
            for (int k = 0; k < hc; ++k) c[j][k] /= s + eps;
        }
        for (int k = 0; k < hc; ++k) {
            float s = 0.0f;
            for (int j = 0; j < hc; ++j) s += c[j][k];
            for (int j = 0; j < hc; ++j) c[j][k] /= s + eps;
        }
    }
    for (int j = 0; j < hc; ++j)
        for (int k = 0; k < hc; ++k) comb[j * hc + k] = c[j][k];
}
__global__ void hc_split_kernel(const float* __restrict__ mixes, const float* __restrict__ scale,
                                const float* __restrict__ base, int hc, int iters, float eps, float* pre, float* post,
                                float* comb) {
    pdl_wait();
    pdl_trigger();
    const size_t t = blockIdx.x;
    hc_split_row(mixes + t * 32, scale, base, hc, iters, eps, pre + t * 8, post + t * 8, comb + t * 64, threadIdx.x);
}

// (DS4_HC_MIX_SPLIT) hc_mix_kernel and hc_split_kernel in one launch: each block is hc_mix_kernel's (mix m of token
// t, the same code); the token's block that finishes last (a count per token, set back to 0 by that block) then runs
// hc_split_kernel's warp on the token's mixes as the blocks stored them - read past the L1 after a fence - so the same
// values as the two launches, without the second launch and its gap
template <typename Tfn>
__global__ void __launch_bounds__(kThreads) hc_mix_split_kernel(const float* __restrict__ h,
                                                                const Tfn* __restrict__ fn, int hcdim, float eps,
                                                                float* mixes, unsigned* cnt,
                                                                const float* __restrict__ scale,
                                                                const float* __restrict__ base, int hc, int iters,
                                                                float hc_eps, float* pre, float* post, float* comb) {
    pdl_wait();
    pdl_trigger();
    __shared__ unsigned last;
    __shared__ float mx[32];
    const int m = blockIdx.x, t = blockIdx.y;
    const float v = hc_mix_value(h, fn, hcdim, eps, m, t);
    if (threadIdx.x == 0) {
        mixes[(size_t) t * 32 + m] = v;
        __threadfence();   // (the mix stored before the count says so)
        last = atomicAdd(cnt + t, 1u) == gridDim.x - 1 ? 1u : 0u;
    }
    __syncthreads();
    if (last == 0u || threadIdx.x >= 32) return;
    __threadfence();
    const int lane = threadIdx.x;
    mx[lane] = lane < (int) gridDim.x ? ld_fresh(mixes + (size_t) t * 32 + lane) : 0.0f;
    __syncwarp();
    if (lane == 0) cnt[t] = 0u;   // (every block of the token has counted: the next launch finds 0)
    hc_split_row(mx, scale, base, hc, iters, hc_eps, pre + (size_t) t * 8, post + (size_t) t * 8,
                 comb + (size_t) t * 64, lane);
}

__global__ void __launch_bounds__(1024) hc_pre_norm_kernel(const float* __restrict__ h, const float* __restrict__ mix,
                                                           const float* __restrict__ w, int dim, int hc, float eps,
                                                           float* __restrict__ x) {
    pdl_wait();
    pdl_trigger();
    const int t = blockIdx.x;
    h += (size_t) t * hc * dim;
    mix += (size_t) t * 8;
    x += (size_t) t * dim;
    float r[8];
    float ss = 0.0f;
    int n = 0;
    for (int e = threadIdx.x; e < dim; e += blockDim.x, ++n) {
        float a = 0.0f;
        for (int s = 0; s < hc; ++s) a += mix[s] * h[(size_t) s * dim + e];
        r[n] = a;
        ss += a * a;
    }
    const float inv = rsqrtf(block_sum(ss) / (float) dim + eps);
    n = 0;
    for (int e = threadIdx.x; e < dim; e += blockDim.x, ++n) x[e] = w != nullptr ? r[n] * inv * w[e] : r[n];
}

// abliteration (ds4_ablate.hpp): row t of y loses its component along r, y -= scale * r (r . y); a block a row
__global__ void __launch_bounds__(1024) project_out_kernel(float* __restrict__ y, const float* __restrict__ r,
                                                           float scale, int dim) {
    y += (size_t) blockIdx.x * dim;
    float dot = 0.0f;
    for (int e = threadIdx.x; e < dim; e += blockDim.x) dot += r[e] * y[e];
    const float a = scale * block_sum(dot);
    for (int e = threadIdx.x; e < dim; e += blockDim.x) y[e] -= a * r[e];
}

__global__ void hc_post_kernel(const float* __restrict__ y, const float* __restrict__ res,
                               const float* __restrict__ post, const float* __restrict__ comb, int dim, int hc,
                               float* __restrict__ out) {
    pdl_wait();
    pdl_trigger();
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= dim * hc) return;
    const int k = i / dim, e = i - k * dim;
    const float* r = res + (size_t) t * hc * dim;
    float a = post[(size_t) t * 8 + k] * y[(size_t) t * dim + e];
    for (int j = 0; j < hc; ++j) a += comb[(size_t) t * 64 + j * hc + k] * r[(size_t) j * dim + e];
    out[(size_t) t * hc * dim + i] = a;
}

// (DS4_HC_FUSE) hc_split_pre_norm: block 0 is hc_pre_norm_kernel's block 0, its code and its 1024 threads as they
// are, then (q set) each warp rounds the 32-blocks of x it stored as gguf's q8_quant_block does (warp w holds x[1024 n
// + 32 w + lane]: whole blocks, every lane of a warp in or past dim together); block 1 is hc_split_kernel's warp for
// hc 4, its other warps returning at once (no barrier there).  The old kernels stay as they are: hc_fuse_check
// (ds4_model.cu) compares the two paths byte for byte
__global__ void __launch_bounds__(1024) hc_split_pre_norm_kernel(const HcFuse a) {
    const size_t t = blockIdx.y;   // (a window's row t: the old kernels' strides; row 0 as before)
    if (blockIdx.x == 0) {
        const int dim = a.dim, hc = a.hc;
        const float* mix = a.mix + 8 * t;
        const float* h = a.h + t * (size_t) hc * dim;
        float* x = a.x + t * (size_t) dim;
        int8_t* q = a.q != nullptr ? a.q + t * (size_t) dim : nullptr;
        float* qd = a.qd != nullptr ? a.qd + t * (size_t) (dim / 32) : nullptr;
        float r[8];
        float ss = 0.0f;
        int n = 0;
        for (int e = threadIdx.x; e < dim; e += blockDim.x, ++n) {
            float v = 0.0f;
            for (int s = 0; s < hc; ++s) v += mix[s] * h[(size_t) s * dim + e];
            r[n] = v;
            ss += v * v;
        }
        const float inv = rsqrtf(block_sum(ss) / (float) dim + a.eps);
        n = 0;
        for (int e = threadIdx.x; e < dim; e += blockDim.x, ++n) {
            const float v = a.w != nullptr ? r[n] * inv * a.w[e] : r[n];
            x[e] = v;
            if (q == nullptr) continue;
            float am = fabsf(v);   // (q8_quant_block's ops on the value stored, from the warp's own registers)
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            const float sc = am / 127.0f;
            const int at = a.q8_planes ? q6r::x_index(dim, e / 32, e & 31) : e;
            q[at] = (int8_t) (am > 0.0f ? __float2int_rn(v / sc) : 0);
            if ((threadIdx.x & 31) == 0) qd[e / 32] = sc;
        }
        return;
    }
    if (threadIdx.x >= 32) return;
    const int lane = threadIdx.x, hc = a.hc;
    const float* mx = a.mixes + 32 * t;
    float* pre = a.pre + 8 * t;
    float* post = a.post + 8 * t;
    float* comb = a.comb + 64 * t;
    float* pre_copy = a.pre_copy != nullptr ? a.pre_copy + 8 * t : nullptr;
    const float eps = a.hc_eps;
    float pv = 0.0f;
    if (lane < hc) {
        pv = 1.0f / (1.0f + expf(-(mx[lane] * a.scale[0] + a.base[lane]))) + eps;
        pre[lane] = pv;
        post[lane] = 2.0f / (1.0f + expf(-(mx[hc + lane] * a.scale[1] + a.base[hc + lane])));
    }
    if (pre_copy != nullptr && lane < 8) {   // (the layer's copy of the 8 slots: the rest are pre's own bits)
        if (lane < hc) pre_copy[lane] = pv;
        else ((uint32_t*) pre_copy)[lane] = ((const uint32_t*) pre)[lane];
    }
    // rows are the 4-lane groups (j = lane / 4), columns the lanes 4 apart (k = lane % 4)
    const bool on = lane < 16;
    float c = on ? mx[8 + lane] * a.scale[2] + a.base[8 + lane] : -FLT_MAX;
    auto row_sum = [&](float v) {
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        return v + __shfl_xor_sync(0xffffffffu, v, 2);
    };
    auto col_sum = [&](float v) {
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        return v + __shfl_xor_sync(0xffffffffu, v, 8);
    };
    float m = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    c = on ? expf(c - m) : 0.0f;
    c = c / row_sum(c) + eps;                       // softmax over each row, + eps
    c = on ? c : 0.0f;
    c = c / (col_sum(c) + eps);                     // each destination column over its sources
    for (int it = 1; it < a.iters; ++it) {
        c = c / (row_sum(c) + eps);
        c = c / (col_sum(c) + eps);
    }
    if (on) comb[lane] = c;
}


// [cpu-test: hc-legacy
// (DS4_HC_MSN) hc_mix + hc_split_pre_norm in one launch (ds4_kernels.cuh); grid (nmb + 1, T) of 1024 threads, nmb =
// ceil(n_mix / 4); hc_msn_check (ds4_model.cu) compares it with the two launches byte for byte at load
template <typename Tfn>
__global__ void __launch_bounds__(1024) hc_msn_kernel(const HcMsn a, const Tfn* __restrict__ fn) {
    pdl_wait();
    pdl_trigger();
    const size_t t = blockIdx.y;
    const HcFuse& f = a.f;
    const int dim = f.dim, hc = f.hc, hcdim = hc * dim;
    const int nmb = (a.n_mix + 3) / 4;
    if ((int) blockIdx.x == nmb) {   // hc_split_pre_norm's norm block, its code and its 1024 threads as they are
        const float* mix = f.mix + 8 * t;
        const float* h = f.h + t * (size_t) hcdim;
        float* x = f.x + t * (size_t) dim;
        int8_t* q = f.q != nullptr ? f.q + t * (size_t) dim : nullptr;
        float* qd = f.qd != nullptr ? f.qd + t * (size_t) (dim / 32) : nullptr;
        float r[8];
        float ss = 0.0f;
        int n = 0;
        // (2 Dec) hc 4 and dim <= 8 * 1024: a thread's 4 x 8 h values and its norm weights loaded before any sum - one
        // round trip to memory instead of one a value, the sums the loop's below in its order (hc_msn_check)
        const bool four = hc == 4 && dim <= 8 * (int) blockDim.x;
        float wn[8];
        if (four) {
            float hv[8][4];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int e = (int) threadIdx.x + u * (int) blockDim.x;
                if (e < dim) {
#pragma unroll
                    for (int s = 0; s < 4; ++s) hv[u][s] = h[(size_t) s * dim + e];
                    wn[u] = f.w != nullptr ? f.w[e] : 0.0f;
                }
            }
#pragma unroll
            for (int u = 0; u < 8; ++u)
                if ((int) threadIdx.x + u * (int) blockDim.x < dim) {
                    float v = 0.0f;
#pragma unroll
                    for (int s = 0; s < 4; ++s) v += mix[s] * hv[u][s];
                    r[u] = v;
                    ss += v * v;
                }
        } else
            for (int e = threadIdx.x; e < dim; e += blockDim.x, ++n) {
                float v = 0.0f;
                for (int s = 0; s < hc; ++s) v += mix[s] * h[(size_t) s * dim + e];
                r[n] = v;
                ss += v * v;
            }
        const float inv = rsqrtf(block_sum(ss) / (float) dim + f.eps);
        if (four) {
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int e = (int) threadIdx.x + u * (int) blockDim.x;
                if (e >= dim) continue;
                const float v = f.w != nullptr ? r[u] * inv * wn[u] : r[u];
                x[e] = v;
                if (q == nullptr) continue;
                float am = fabsf(v);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                const float sc = am / 127.0f;
                const int at = f.q8_planes ? q6r::x_index(dim, e / 32, e & 31) : e;
                q[at] = (int8_t) (am > 0.0f ? __float2int_rn(v / sc) : 0);
                if ((threadIdx.x & 31) == 0) qd[e / 32] = sc;
            }
            return;
        }
        n = 0;
        for (int e = threadIdx.x; e < dim; e += blockDim.x, ++n) {
            const float v = f.w != nullptr ? r[n] * inv * f.w[e] : r[n];
            x[e] = v;
            if (q == nullptr) continue;
            float am = fabsf(v);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            const float sc = am / 127.0f;
            const int at = f.q8_planes ? q6r::x_index(dim, e / 32, e & 31) : e;
            q[at] = (int8_t) (am > 0.0f ? __float2int_rn(v / sc) : 0);
            if ((threadIdx.x & 31) == 0) qd[e / 32] = sc;
        }
        return;
    }
    // four hc_mix blocks in one: group gq (256 threads) is hc_mix_kernel's block m = 4 blockIdx.x + gq - hc_mix_value's
    // loop on its own thread index, then block_sum's order on its own 8 warps (each warp's butterfly, then the 8 sums
    // in one warp, 24 zeros beside them)
    __shared__ float red[4][2][8];
    __shared__ float tot[4][2];
    __shared__ unsigned last[4];
    __shared__ float mx[32];
    const int gq = threadIdx.x >> 8, st = threadIdx.x & 255, lane = threadIdx.x & 31, wg = st >> 5;
    const int m = 4 * (int) blockIdx.x + gq;
    float acc = 0.0f, sq = 0.0f;
    if (m < a.n_mix) {
        const Tfn* w = fn + (size_t) m * hcdim;
        const float* xh = f.h + t * (size_t) hcdim;
        // (2 Dec) kB steps' loads out together, then their sums in the loop's order: hcdim 20480 takes a thread 2
        // round trips to memory, not 20 (the loop alone waited for each step's two loads before its sums)
        constexpr int kB = 10, kStep = kThreads * 4;
        int k = st * 4;
        for (; k + (kB - 1) * kStep < hcdim; k += kB * kStep) {
            float4 hv[kB], wv[kB];
#pragma unroll
            for (int b = 0; b < kB; ++b) {
                hv[b] = *(const float4*) (xh + k + b * kStep);
                wv[b] = fn_ld(w, k + b * kStep);
            }
#pragma unroll
            for (int b = 0; b < kB; ++b) {
                acc += hv[b].x * wv[b].x + hv[b].y * wv[b].y + hv[b].z * wv[b].z + hv[b].w * wv[b].w;
                sq += hv[b].x * hv[b].x + hv[b].y * hv[b].y + hv[b].z * hv[b].z + hv[b].w * hv[b].w;
            }
        }
        for (; k < hcdim; k += kStep) {
            const float4 hv = *(const float4*) (xh + k);
            const float4 wv = fn_ld(w, k);
            acc += hv.x * wv.x + hv.y * wv.y + hv.z * wv.z + hv.w * wv.w;
            sq += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
        }
    }
    acc = warp_sum(acc);
    sq = warp_sum(sq);
    if (lane == 0) {
        red[gq][0][wg] = acc;
        red[gq][1][wg] = sq;
    }
    __syncthreads();
    if (wg == 0) {
        const float ua = warp_sum(lane < 8 ? red[gq][0][lane] : 0.0f);
        const float us = warp_sum(lane < 8 ? red[gq][1][lane] : 0.0f);
        if (lane == 0) {
            tot[gq][0] = ua;
            tot[gq][1] = us;
        }
    }
    __syncthreads();
    float* mixes = (float*) f.mixes;
    if (st == 0) {
        last[gq] = 0u;
        if (m < a.n_mix) {
            mixes[t * 32 + m] = tot[gq][0] * rsqrtf(tot[gq][1] / (float) hcdim + a.mix_eps);
            __threadfence();   // (the mix stored before the count says so)
            last[gq] = atomicAdd(a.cnt + t, 1u) == (unsigned) a.n_mix - 1 ? 1u : 0u;
        }
    }
    __syncthreads();
    if (last[gq] == 0u || wg != 0) return;   // (the row's last group: its first warp runs the split)
    __threadfence();
    mx[lane] = lane < a.n_mix ? ld_fresh(mixes + t * 32 + lane) : 0.0f;
    __syncwarp();
    if (lane == 0) a.cnt[t] = 0u;   // (every mix block of the row has counted: the next launch finds 0)
    float* pre = f.pre + 8 * t;
    float* post = f.post + 8 * t;
    float* comb = f.comb + 64 * t;
    float* pre_copy = f.pre_copy != nullptr ? f.pre_copy + 8 * t : nullptr;
    const float eps = f.hc_eps;
    float pv = 0.0f;
    if (lane < hc) {
        pv = 1.0f / (1.0f + expf(-(mx[lane] * f.scale[0] + f.base[lane]))) + eps;
        pre[lane] = pv;
        post[lane] = 2.0f / (1.0f + expf(-(mx[hc + lane] * f.scale[1] + f.base[hc + lane])));
    }
    if (pre_copy != nullptr && lane < 8) {
        if (lane < hc) pre_copy[lane] = pv;
        else ((uint32_t*) pre_copy)[lane] = ((const uint32_t*) pre)[lane];
    }
    const bool on = lane < 16;
    float c = on ? mx[8 + lane] * f.scale[2] + f.base[8 + lane] : -FLT_MAX;
    auto row_sum = [&](float u) {
        u += __shfl_xor_sync(0xffffffffu, u, 1);
        return u + __shfl_xor_sync(0xffffffffu, u, 2);
    };
    auto col_sum = [&](float u) {
        u += __shfl_xor_sync(0xffffffffu, u, 4);
        return u + __shfl_xor_sync(0xffffffffu, u, 8);
    };
    float mm = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 1));
    mm = fmaxf(mm, __shfl_xor_sync(0xffffffffu, mm, 2));
    c = on ? expf(c - mm) : 0.0f;
    c = c / row_sum(c) + eps;
    c = on ? c : 0.0f;
    c = c / (col_sum(c) + eps);
    for (int it = 1; it < f.iters; ++it) {
        c = c / (row_sum(c) + eps);
        c = c / (col_sum(c) + eps);
    }
    if (on) comb[lane] = c;
}

// cpu-test]
// [cpu-test: hc-q8k
// (Wave 13, TLLX_LIVE_hc_q8k=1) the norm block's x as ggml's Q8_K rows too - ds4_gguf.cu's q8k_quant_kernel, whose launch
// win_experts then leaves out.  A 256-thread pass over the 1024-stride is one 256-value block of the row, a warp of it
// the warp of that kernel, and the pass already holds the warp's largest magnitude: q8k_peak adds which sign the first
// lane with it has (that kernel's tie: the lower index), q8k_finish the block's scale and its values.  dim % 256 == 0
struct Q8kRoom {   // (a block's shared memory: 32 blocks of 256 values at most)
    float peak[32 * 8], iscale[32], d[32];
};
__device__ __forceinline__ void q8k_peak(Q8kRoom& s, int g, int wid, int lane, float v, float am) {
    const unsigned eq = __ballot_sync(0xffffffffu, fabsf(v) == am), neg = __ballot_sync(0xffffffffu, v < 0.0f);
    if (lane == 0) s.peak[g * 8 + wid] = (eq & (0u - eq) & neg) != 0u ? -am : am;
}
// val(e): the row's value e, a thread's own ones alone
template <class V>
__device__ __forceinline__ void q8k_finish(Q8kRoom& s, int dim, int wid, int lane, const V& val, int8_t* q, float* d,
                                           int2* sums) {
    __syncthreads();
    if (wid == 0 && lane < dim / 256) {
        float mx = s.peak[lane * 8];
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            const float m = s.peak[lane * 8 + i];
            if (fabsf(m) > fabsf(mx)) mx = m;
        }
        const float is = fabsf(mx) > 0.0f ? __fdiv_rn(-127.0f, mx) : 0.0f;
        s.iscale[lane] = is;
        s.d[lane] = fabsf(mx) > 0.0f ? __fdiv_rn(1.0f, is) : 0.0f;
    }
    __syncthreads();
    for (int vw = 0; vw < 4; ++vw) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int g = vw + 4 * u, e = g * 256 + wid * 32 + lane;
            if (e >= dim) continue;
            const float is = s.iscale[g];
            // (q8k_nearest: ggml's nearest_int on the product rounded to F32)
            const float t = __fadd_rn(__fmul_rn(is, val(e)), 12582912.0f);
            int i;
            memcpy(&i, &t, 4);
            const int8_t qv = is != 0.0f ? (int8_t) min(127, (i & 0x007fffff) - 0x00400000) : (int8_t) 0;
            q[e] = qv;
            if (lane == 0) d[e / 32] = s.d[g];
            if (sums == nullptr) continue;
            int sv = (int) qv;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sv += __shfl_xor_sync(0xffffffffu, sv, o);
            if (lane == 0) sums[e / 32] = make_int2(-14 * sv, -18 * sv);
        }
    }
}
// cpu-test]

// [cpu-test: hc-wide
// (Wave 4, TLLX_LIVE_hc_msn=2) 256-thread wide grid dim3(T, n_mix + 1):
// Launches (n_mix + 1) * T blocks (75 blocks on 80 SMs at T=3 vs 21 for hc_msn_kernel), with T tokens of the same m
// scheduled side-by-side to share fn[m] in V100 L2 cache.  Each mix block runs the exact 256-thread loop and 8-warp
// reduction of hc_msn_kernel; the norm block (blockIdx.y == n_mix) emulates the exact 32-virtual-warp reduction order
// of 1024-thread block_sum(ss) so every output (mixes, pre, post, comb, pre_copy, x, q, qd) is 100% bit-identical.
template <typename Tfn, bool kQ8K = false>
__global__ void __launch_bounds__(kThreads, 4) hc_msn_wide_kernel(const HcMsn a, const Tfn* __restrict__ fn) {
    pdl_wait();
    pdl_trigger();
    const size_t t = blockIdx.x;
    const int m = (int) blockIdx.y;
    const HcFuse& f = a.f;
    const int dim = f.dim, hc = f.hc, hcdim = hc * dim;
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (m == a.n_mix) {
        __shared__ float wsum[32];
        __shared__ float inv_s;
        __shared__ std::conditional_t<kQ8K, Q8kRoom, int> room;
        const float* mix = f.mix + 8 * t;
        const float* h = f.h + t * (size_t) hcdim;
        float* x = f.x + t * (size_t) dim;
        int8_t* q = f.q != nullptr ? f.q + t * (size_t) dim : nullptr;
        float* qd = f.qd != nullptr ? f.qd + t * (size_t) (dim / 32) : nullptr;
        const bool four = hc == 4 && dim <= 8 * 1024;
        // Pass 1: exact 32-virtual-warp ss sum matching 1024-thread hc_msn_kernel
        for (int vw = 0; vw < 4; ++vw) {
            const int w_idx = vw * 8 + wid;
            const int vt = w_idx * 32 + lane;
            float ss = 0.0f;
            if (four) {
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const int e = vt + u * 1024;
                    if (e < dim) {
                        float v = 0.0f;
#pragma unroll
                        for (int s = 0; s < 4; ++s) v += mix[s] * h[(size_t) s * dim + e];
                        ss += v * v;
                    }
                }
            } else {
                for (int e = vt; e < dim; e += 1024) {
                    float v = 0.0f;
                    for (int s = 0; s < hc; ++s) v += mix[s] * h[(size_t) s * dim + e];
                    ss += v * v;
                }
            }
            ss = warp_sum(ss);
            if (lane == 0) wsum[w_idx] = ss;
        }
        __syncthreads();
        if (wid == 0) {
            const float tot = warp_sum(wsum[lane]);
            if (lane == 0) inv_s = rsqrtf(tot / (float) dim + f.eps);
        }
        __syncthreads();
        const float inv = inv_s;
        // Pass 2: normalize and quantize (h is 80 KB -> L1/L2 resident; zero large shared memory)
        for (int vw = 0; vw < 4; ++vw) {
            const int vt = (vw * 8 + wid) * 32 + lane;
            if (four) {
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const int e = vt + u * 1024;
                    if (e >= dim) continue;
                    float r = 0.0f;
#pragma unroll
                    for (int s = 0; s < 4; ++s) r += mix[s] * h[(size_t) s * dim + e];
                    const float v = f.w != nullptr ? r * inv * f.w[e] : r;
                    x[e] = v;
                    if (q == nullptr) continue;
                    float am = fabsf(v);
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                    if constexpr (kQ8K) q8k_peak(room, vw + 4 * u, wid, lane, v, am);
                    const float sc = am / 127.0f;
                    const int at = f.q8_planes ? q6r::x_index(dim, e / 32, e & 31) : e;
                    q[at] = (int8_t) (am > 0.0f ? __float2int_rn(v / sc) : 0);
                    if (lane == 0) qd[e / 32] = sc;
                }
            } else {
                for (int e = vt; e < dim; e += 1024) {
                    float r = 0.0f;
                    for (int s = 0; s < hc; ++s) r += mix[s] * h[(size_t) s * dim + e];
                    const float v = f.w != nullptr ? r * inv * f.w[e] : r;
                    x[e] = v;
                    if (q == nullptr) continue;
                    float am = fabsf(v);
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                    const float sc = am / 127.0f;
                    const int at = f.q8_planes ? q6r::x_index(dim, e / 32, e & 31) : e;
                    q[at] = (int8_t) (am > 0.0f ? __float2int_rn(v / sc) : 0);
                    if (lane == 0) qd[e / 32] = sc;
                }
            }
        }
        if constexpr (kQ8K)   // (hc 4, dim a multiple of 256, q given: hc_msn)
            q8k_finish(room, dim, wid, lane, [&](int e) { return x[e]; }, a.kq + t * (size_t) dim,
                       a.kd + t * (size_t) (dim / 32), a.ks != nullptr ? a.ks + t * (size_t) (dim / 32) : nullptr);
        return;
    }
    __shared__ float red[2][8];
    __shared__ float tot[2];
    __shared__ unsigned last_s;
    __shared__ float mx[32];
    const int st = (int) threadIdx.x;
    const Tfn* w = fn + (size_t) m * hcdim;
    const float* xh = f.h + t * (size_t) hcdim;
    // (Wave 10B) only block m == 0 computes sum-of-squares sq (identical across all 24 blocks) and stores inv_n in
    // mixes[t * 32 + 31]; blocks m = 1..n_mix-1 skip 23/24ths of sq FMAs and reductions (100% bit-identical).
    const bool single_sq = a.n_mix < 32;
    const bool do_sq = !single_sq || m == 0;
    float acc = 0.0f, sq = 0.0f;
    constexpr int kB = 10, kStep = kThreads * 4;
    int k = st * 4;
    if constexpr (std::is_same_v<Tfn, float>) {
        // FP32 weights: one load pair at a time avoids spills at 64 registers.
#pragma unroll 1
        for (; k < hcdim; k += kStep) {
            const float4 hv = *(const float4*) (xh + k);
            const float4 wv = fn_ld(w, k);
            acc += hv.x * wv.x + hv.y * wv.y + hv.z * wv.z + hv.w * wv.w;
            if (do_sq) sq += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
        }
    } else if (do_sq) {
        for (; k + (kB - 1) * kStep < hcdim; k += kB * kStep) {
            float4 hv[kB], wv[kB];
#pragma unroll
            for (int b = 0; b < kB; ++b) {
                hv[b] = *(const float4*) (xh + k + b * kStep);
                wv[b] = fn_ld(w, k + b * kStep);
            }
#pragma unroll
            for (int b = 0; b < kB; ++b) {
                acc += hv[b].x * wv[b].x + hv[b].y * wv[b].y + hv[b].z * wv[b].z + hv[b].w * wv[b].w;
                sq += hv[b].x * hv[b].x + hv[b].y * hv[b].y + hv[b].z * hv[b].z + hv[b].w * hv[b].w;
            }
        }
        for (; k < hcdim; k += kStep) {
            const float4 hv = *(const float4*) (xh + k);
            const float4 wv = fn_ld(w, k);
            acc += hv.x * wv.x + hv.y * wv.y + hv.z * wv.z + hv.w * wv.w;
            sq += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
        }
    } else {
        for (; k + (kB - 1) * kStep < hcdim; k += kB * kStep) {
            float4 hv[kB], wv[kB];
#pragma unroll
            for (int b = 0; b < kB; ++b) {
                hv[b] = *(const float4*) (xh + k + b * kStep);
                wv[b] = fn_ld(w, k + b * kStep);
            }
#pragma unroll
            for (int b = 0; b < kB; ++b) {
                acc += hv[b].x * wv[b].x + hv[b].y * wv[b].y + hv[b].z * wv[b].z + hv[b].w * wv[b].w;
            }
        }
        for (; k < hcdim; k += kStep) {
            const float4 hv = *(const float4*) (xh + k);
            const float4 wv = fn_ld(w, k);
            acc += hv.x * wv.x + hv.y * wv.y + hv.z * wv.z + hv.w * wv.w;
        }
    }
    acc = warp_sum(acc);
    if (do_sq) sq = warp_sum(sq);
    if (lane == 0) {
        red[0][wid] = acc;
        if (do_sq) red[1][wid] = sq;
    }
    __syncthreads();
    if (wid == 0) {
        const float ua = warp_sum(lane < 8 ? red[0][lane] : 0.0f);
        if (lane == 0) tot[0] = ua;
        if (do_sq) {
            const float us = warp_sum(lane < 8 ? red[1][lane] : 0.0f);
            if (lane == 0) tot[1] = us;
        }
    }
    __syncthreads();
    float* mixes = (float*) f.mixes;
    if (st == 0) {
        if (single_sq) {
            if (m == 0) mixes[t * 32 + 31] = rsqrtf(tot[1] / (float) hcdim + a.mix_eps);
            mixes[t * 32 + m] = tot[0];
        } else {
            mixes[t * 32 + m] = tot[0] * rsqrtf(tot[1] / (float) hcdim + a.mix_eps);
        }
        __threadfence();
        last_s = atomicAdd(a.cnt + t, 1u) == (unsigned) a.n_mix - 1 ? 1u : 0u;
    }
    __syncthreads();
    if (last_s == 0u || wid != 0) return;
    __threadfence();
    if (single_sq) {
        const float inv_n = ld_fresh(mixes + t * 32 + 31);
        mx[lane] = lane < a.n_mix ? ld_fresh(mixes + t * 32 + lane) * inv_n : 0.0f;
        if (lane < a.n_mix) mixes[t * 32 + lane] = mx[lane];
    } else {
        mx[lane] = lane < a.n_mix ? ld_fresh(mixes + t * 32 + lane) : 0.0f;
    }
    __syncwarp();
    if (lane == 0) a.cnt[t] = 0u;
    float* pre = f.pre + 8 * t;
    float* post = f.post + 8 * t;
    float* comb = f.comb + 64 * t;
    float* pre_copy = f.pre_copy != nullptr ? f.pre_copy + 8 * t : nullptr;
    const float eps = f.hc_eps;
    float pv = 0.0f;
    if (lane < hc) {
        pv = 1.0f / (1.0f + expf(-(mx[lane] * f.scale[0] + f.base[lane]))) + eps;
        pre[lane] = pv;
        post[lane] = 2.0f / (1.0f + expf(-(mx[hc + lane] * f.scale[1] + f.base[hc + lane])));
    }
    if (pre_copy != nullptr && lane < 8) {
        if (lane < hc) pre_copy[lane] = pv;
        else ((uint32_t*) pre_copy)[lane] = ((const uint32_t*) pre)[lane];
    }
    const bool on = lane < 16;
    float c = on ? mx[8 + lane] * f.scale[2] + f.base[8 + lane] : -FLT_MAX;
    auto row_sum = [&](float u) {
        u += __shfl_xor_sync(0xffffffffu, u, 1);
        return u + __shfl_xor_sync(0xffffffffu, u, 2);
    };
    auto col_sum = [&](float u) {
        u += __shfl_xor_sync(0xffffffffu, u, 4);
        return u + __shfl_xor_sync(0xffffffffu, u, 8);
    };
    float mm = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 1));
    mm = fmaxf(mm, __shfl_xor_sync(0xffffffffu, mm, 2));
    c = on ? expf(c - mm) : 0.0f;
    c = c / row_sum(c) + eps;
    c = on ? c : 0.0f;
    c = c / (col_sum(c) + eps);
    for (int it = 1; it < f.iters; ++it) {
        c = c / (row_sum(c) + eps);
        c = c / (col_sum(c) + eps);
    }
    if (on) comb[lane] = c;
}

// (Wave 9A, TLLX_LIVE_hc_msn=3) T-batched mix + 1-pass SMEM norm (256t):
// - Mix blocks (n_mix * chunks, chunks = ceil(T / kMaxT)): stream fn[m] ONCE across up to kMaxT tokens in registers
//   (3x less HBM2 at Solo T=3, 6x at 2U T=6, 4.5x at 3U T=9), 1 atomicAdd per chunk, parallel multi-warp Sinkhorn.
// - Norm blocks (T blocks): cache r[dim] in 20 KiB SMEM (dim <= 5120) so h (80 KiB) is read ONCE instead of twice.
// 100% bit-identical to hc_msn_kernel / hc_msn_wide_kernel (verified byte-for-byte by hc_msn_live_check).
template <typename Tfn, int kMaxT, bool kQ8K = false>
__global__ void __launch_bounds__(kThreads, 3) hc_msn_batch_kernel(const HcMsn a, const Tfn* __restrict__ fn, int T) {
    pdl_wait();
    pdl_trigger();
    __shared__ union {
        struct {
            float sr[5120];
            float wsum[32];
            float inv_s;
            std::conditional_t<kQ8K, Q8kRoom, int> room;
        } norm;
        struct {
            float red[kMaxT][2][8];
            float mx[kMaxT][32];
            unsigned last;
        } mix;
    } sm;
    const HcFuse& f = a.f;
    const int dim = f.dim, hc = f.hc, hcdim = hc * dim;
    const int lane = (int) (threadIdx.x & 31), wid = (int) (threadIdx.x >> 5);
    const int chunks = (T + kMaxT - 1) / kMaxT;
    const int n_mix_blks = a.n_mix * chunks;
    const int bid = (int) blockIdx.x;
    if (bid >= n_mix_blks) {
        const size_t t = (size_t) (bid - n_mix_blks);
        const float* mix = f.mix + 8 * t;
        const float* h = f.h + t * (size_t) hcdim;
        float* x = f.x + t * (size_t) dim;
        int8_t* q = f.q != nullptr ? f.q + t * (size_t) dim : nullptr;
        float* qd = f.qd != nullptr ? f.qd + t * (size_t) (dim / 32) : nullptr;
        const bool four = hc == 4 && dim <= 8 * 1024;
        const bool cache_r = dim <= 5120;
        // Pass 1: exact 32-virtual-warp ss sum matching 1024-thread hc_msn_kernel; cache r[e] in SMEM
        for (int vw = 0; vw < 4; ++vw) {
            const int w_idx = vw * 8 + wid;
            const int vt = w_idx * 32 + lane;
            float ss = 0.0f;
            if (four) {
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const int e = vt + u * 1024;
                    if (e < dim) {
                        float v = 0.0f;
#pragma unroll
                        for (int s = 0; s < 4; ++s) v += mix[s] * h[(size_t) s * dim + e];
                        if (cache_r) sm.norm.sr[e] = v;
                        ss += v * v;
                    }
                }
            } else {
                for (int e = vt; e < dim; e += 1024) {
                    float v = 0.0f;
                    for (int s = 0; s < hc; ++s) v += mix[s] * h[(size_t) s * dim + e];
                    if (cache_r) sm.norm.sr[e] = v;
                    ss += v * v;
                }
            }
            ss = warp_sum(ss);
            if (lane == 0) sm.norm.wsum[w_idx] = ss;
        }
        __syncthreads();
        if (wid == 0) {
            const float tot = warp_sum(sm.norm.wsum[lane]);
            if (lane == 0) sm.norm.inv_s = rsqrtf(tot / (float) dim + f.eps);
        }
        __syncthreads();
        const float inv = sm.norm.inv_s;
        // Pass 2: normalize and quantize from cached SMEM r[e] (zero re-read of 80 KiB h!)
        for (int vw = 0; vw < 4; ++vw) {
            const int vt = (vw * 8 + wid) * 32 + lane;
            if (four) {
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const int e = vt + u * 1024;
                    if (e >= dim) continue;
                    float r = 0.0f;
                    if (cache_r) {
                        r = sm.norm.sr[e];
                    } else {
#pragma unroll
                        for (int s = 0; s < 4; ++s) r += mix[s] * h[(size_t) s * dim + e];
                    }
                    const float v = f.w != nullptr ? r * inv * f.w[e] : r;
                    x[e] = v;
                    if constexpr (kQ8K)
                        if (cache_r) sm.norm.sr[e] = v;
                    if (q == nullptr) continue;
                    float am = fabsf(v);
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                    if constexpr (kQ8K) q8k_peak(sm.norm.room, vw + 4 * u, wid, lane, v, am);
                    const float sc = am / 127.0f;
                    const int at = f.q8_planes ? q6r::x_index(dim, e / 32, e & 31) : e;
                    q[at] = (int8_t) (am > 0.0f ? __float2int_rn(v / sc) : 0);
                    if (lane == 0) qd[e / 32] = sc;
                }
            } else {
                for (int e = vt; e < dim; e += 1024) {
                    float r = 0.0f;
                    if (cache_r) {
                        r = sm.norm.sr[e];
                    } else {
                        for (int s = 0; s < hc; ++s) r += mix[s] * h[(size_t) s * dim + e];
                    }
                    const float v = f.w != nullptr ? r * inv * f.w[e] : r;
                    x[e] = v;
                    if (q == nullptr) continue;
                    float am = fabsf(v);
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                    const float sc = am / 127.0f;
                    const int at = f.q8_planes ? q6r::x_index(dim, e / 32, e & 31) : e;
                    q[at] = (int8_t) (am > 0.0f ? __float2int_rn(v / sc) : 0);
                    if (lane == 0) qd[e / 32] = sc;
                }
            }
        }
        if constexpr (kQ8K)   // (hc 4, dim a multiple of 256, q given: hc_msn)
            q8k_finish(sm.norm.room, dim, wid, lane, [&](int e) { return cache_r ? sm.norm.sr[e] : x[e]; }, a.kq + t * (size_t) dim,
                       a.kd + t * (size_t) (dim / 32), a.ks != nullptr ? a.ks + t * (size_t) (dim / 32) : nullptr);
        return;
    }
    const int chunk = bid / a.n_mix;
    const int m = bid - chunk * a.n_mix;
    const int t0 = chunk * kMaxT;
    const int nt = min(kMaxT, T - t0);
    const int st = (int) threadIdx.x;
    const Tfn* w = fn + (size_t) m * hcdim;
    const bool single_sq = a.n_mix < 32;
    const bool do_sq = !single_sq || m == 0;
    float acc[kMaxT];
#pragma unroll
    for (int i = 0; i < kMaxT; ++i) acc[i] = 0.0f;
    if (do_sq) {
        float sq[kMaxT];
#pragma unroll
        for (int i = 0; i < kMaxT; ++i) sq[i] = 0.0f;
        for (int k = st * 4; k < hcdim; k += kThreads * 4) {
            const float4 wv = fn_ld(w, k);
#pragma unroll
            for (int i = 0; i < kMaxT; ++i) {
                if (i < nt) {
                    const float4 hv = *(const float4*) (f.h + (size_t) (t0 + i) * hcdim + k);
                    acc[i] += hv.x * wv.x + hv.y * wv.y + hv.z * wv.z + hv.w * wv.w;
                    sq[i] += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
                }
            }
        }
#pragma unroll
        for (int i = 0; i < kMaxT; ++i) {
            if (i < nt) {
                const float wa = warp_sum(acc[i]);
                const float ws = warp_sum(sq[i]);
                if (lane == 0) {
                    sm.mix.red[i][0][wid] = wa;
                    sm.mix.red[i][1][wid] = ws;
                }
            }
        }
    } else {
        for (int k = st * 4; k < hcdim; k += kThreads * 4) {
            const float4 wv = fn_ld(w, k);
#pragma unroll
            for (int i = 0; i < kMaxT; ++i) {
                if (i < nt) {
                    const float4 hv = *(const float4*) (f.h + (size_t) (t0 + i) * hcdim + k);
                    acc[i] += hv.x * wv.x + hv.y * wv.y + hv.z * wv.z + hv.w * wv.w;
                }
            }
        }
#pragma unroll
        for (int i = 0; i < kMaxT; ++i) {
            if (i < nt) {
                const float wa = warp_sum(acc[i]);
                if (lane == 0) sm.mix.red[i][0][wid] = wa;
            }
        }
    }
    __syncthreads();
    float* mixes = (float*) f.mixes;
    if (wid < nt) {
        const float ua = warp_sum(lane < 8 ? sm.mix.red[wid][0][lane] : 0.0f);
        if (do_sq) {
            const float us = warp_sum(lane < 8 ? sm.mix.red[wid][1][lane] : 0.0f);
            if (lane == 0) {
                if (single_sq) {
                    mixes[(size_t) (t0 + wid) * 32 + 31] = rsqrtf(us / (float) hcdim + a.mix_eps);
                    mixes[(size_t) (t0 + wid) * 32 + m] = ua;
                } else {
                    mixes[(size_t) (t0 + wid) * 32 + m] = ua * rsqrtf(us / (float) hcdim + a.mix_eps);
                }
            }
        } else {
            if (lane == 0) mixes[(size_t) (t0 + wid) * 32 + m] = ua;
        }
    }
    __syncthreads();
    if (st == 0) {
        __threadfence();
        sm.mix.last = atomicAdd(a.cnt + chunk, 1u) == (unsigned) a.n_mix - 1 ? 1u : 0u;
    }
    __syncthreads();
    if (sm.mix.last == 0u || wid >= nt) return;
    __threadfence();
    const size_t t = (size_t) (t0 + wid);
    if (single_sq) {
        const float inv_n = ld_fresh(mixes + t * 32 + 31);
        sm.mix.mx[wid][lane] = lane < a.n_mix ? ld_fresh(mixes + t * 32 + lane) * inv_n : 0.0f;
        if (lane < a.n_mix) mixes[t * 32 + lane] = sm.mix.mx[wid][lane];
    } else {
        sm.mix.mx[wid][lane] = lane < a.n_mix ? ld_fresh(mixes + t * 32 + lane) : 0.0f;
    }
    __syncwarp();
    if (wid == 0 && lane == 0) a.cnt[chunk] = 0u;
    float* pre = f.pre + 8 * t;
    float* post = f.post + 8 * t;
    float* comb = f.comb + 64 * t;
    float* pre_copy = f.pre_copy != nullptr ? f.pre_copy + 8 * t : nullptr;
    const float eps = f.hc_eps;
    float pv = 0.0f;
    if (lane < hc) {
        pv = 1.0f / (1.0f + expf(-(sm.mix.mx[wid][lane] * f.scale[0] + f.base[lane]))) + eps;
        pre[lane] = pv;
        post[lane] = 2.0f / (1.0f + expf(-(sm.mix.mx[wid][hc + lane] * f.scale[1] + f.base[hc + lane])));
    }
    if (pre_copy != nullptr && lane < 8) {
        if (lane < hc) pre_copy[lane] = pv;
        else ((uint32_t*) pre_copy)[lane] = ((const uint32_t*) pre)[lane];
    }
    const bool on = lane < 16;
    float c = on ? sm.mix.mx[wid][8 + lane] * f.scale[2] + f.base[8 + lane] : -FLT_MAX;
    auto row_sum = [&](float u) {
        u += __shfl_xor_sync(0xffffffffu, u, 1);
        return u + __shfl_xor_sync(0xffffffffu, u, 2);
    };
    auto col_sum = [&](float u) {
        u += __shfl_xor_sync(0xffffffffu, u, 4);
        return u + __shfl_xor_sync(0xffffffffu, u, 8);
    };
    float mm = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 1));
    mm = fmaxf(mm, __shfl_xor_sync(0xffffffffu, mm, 2));
    c = on ? expf(c - mm) : 0.0f;
    c = c / row_sum(c) + eps;
    c = on ? c : 0.0f;
    c = c / (col_sum(c) + eps);
    for (int it = 1; it < f.iters; ++it) {
        c = c / (row_sum(c) + eps);
        c = c / (col_sum(c) + eps);
    }
    if (on) comb[lane] = c;
}

// cpu-test]

// ---------------------------------------------------------------- gemv over F16 weights, a warp a row
__global__ void __launch_bounds__(kThreads) gemv_f16_kernel(const uint16_t* __restrict__ W, const float* __restrict__ x,
                                                            int n, int k, float alpha, float* __restrict__ y) {
    pdl_wait();
    pdl_trigger();
    const int row = blockIdx.x * (kThreads / 32) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, t = blockIdx.y;
    if (row >= n) return;
    const uint16_t* w = W + (size_t) row * k;
    const float* xv = x + (size_t) t * k;
    float acc = 0.0f;
    for (int c = lane * 8; c < k; c += 32 * 8) {
        const uint4 q = *(const uint4*) (w + c);
        const __half2* hp = (const __half2*) &q;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(hp[i]);
            acc += f.x * xv[c + 2 * i] + f.y * xv[c + 2 * i + 1];
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) y[(size_t) t * n + row] = alpha * acc;
}
// ... for T activations (rows ldx apart, 16-byte aligned; outputs ldy apart), kRowsT of them a block (grid y): each
// weight row read once for the block's activations, theirs in float4s - each activation's sum gemv_f16_kernel's (the
// same products in the same order), so its bits too.  (A block for all of them, 16 at most, was slower than a launch
// a token: its accumulators and guards kept the loop from unrolling - 66 against 29 us at 5 tokens on an RTX 5060 Ti,
// this 9)
constexpr int kRowsT = 2;
__global__ void __launch_bounds__(kThreads) gemv_f16_rows_kernel(const uint16_t* __restrict__ W,
                                                                 const float* __restrict__ x, size_t ldx, int n, int k,
                                                                 int T, float alpha, float* __restrict__ y, size_t ldy) {
    pdl_wait();
    pdl_trigger();
    const int row = blockIdx.x * (kThreads / 32) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int t0 = blockIdx.y * kRowsT, nt = min(kRowsT, T - t0);
    if (row >= n) return;
    const uint16_t* w = W + (size_t) row * k;
    float acc[kRowsT];
#pragma unroll
    for (int t = 0; t < kRowsT; ++t) acc[t] = 0.0f;
    for (int c = lane * 8; c < k; c += 32 * 8) {
        const uint4 q = *(const uint4*) (w + c);
        const __half2* hp = (const __half2*) &q;
        float xv[kRowsT][8];
#pragma unroll
        for (int t = 0; t < kRowsT; ++t)
            if (t < nt) {
                const float* xp = x + (size_t) (t0 + t) * ldx + c;
                const float4 a = *(const float4*) xp, b = *(const float4*) (xp + 4);
                xv[t][0] = a.x, xv[t][1] = a.y, xv[t][2] = a.z, xv[t][3] = a.w;
                xv[t][4] = b.x, xv[t][5] = b.y, xv[t][6] = b.z, xv[t][7] = b.w;
            }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(hp[i]);
#pragma unroll
            for (int t = 0; t < kRowsT; ++t)
                if (t < nt) acc[t] += f.x * xv[t][2 * i] + f.y * xv[t][2 * i + 1];
        }
    }
#pragma unroll
    for (int t = 0; t < kRowsT; ++t)
        if (t < nt) {
            const float a = warp_sum(acc[t]);
            if (lane == 0) y[(size_t) (t0 + t) * ldy + row] = alpha * a;
        }
}

// ---------------------------------------------------------------- gemv over F32 weights, a warp a row (the router)
// float4 c of a router row: F32 weights as they are, or the pack's BF16 widened (exactly: the same four values) - the
// kernels below sum the same F32 products in the same order either way, so a BF16 router keeps the F32 copy's bits
// with half its bytes read (DeepSeek-V4.1's router is BF16 in its GGUFs: 3.9 MB a layer instead of 7.9)
__device__ __forceinline__ float4 gate_ld(const float* __restrict__ w, int c) { return ((const float4*) w)[c]; }
__device__ __forceinline__ float4 gate_ld(const uint16_t* __restrict__ w, int c) {
    const uint2 a = ((const uint2*) w)[c];
    return make_float4(bf16f((uint16_t) a.x), bf16f((uint16_t) (a.x >> 16)), bf16f((uint16_t) a.y),
                       bf16f((uint16_t) (a.y >> 16)));
}
// a decoded token's router row is 5120 values a warp: kGateLd of a lane's float4s are loaded before any is summed
// (the loads in flight, not one at a time), then summed in the order c = lane + 32 j as before - the same bits.  On
// AMD 4 (gfx1151: the router 52 -> 21 us with BF16 weights); NVIDIA keeps one at a time, the loop as it was
#if defined(MAYA_USE_HIP)
constexpr int kGateLd = 4;
#else
constexpr int kGateLd = 1;
#endif
template <typename TW>
__device__ __forceinline__ float gate_row(const TW* __restrict__ w, const float4* __restrict__ xv, int k4, int lane) {
    float acc = 0.0f;
    int c = lane;
    for (; c + 32 * (kGateLd - 1) < k4; c += 32 * kGateLd) {
        float4 a[kGateLd];
#pragma unroll
        for (int u = 0; u < kGateLd; ++u) a[u] = gate_ld(w, c + 32 * u);
#pragma unroll
        for (int u = 0; u < kGateLd; ++u) {
            const float4 b = xv[c + 32 * u];
            acc = fmaf(a[u].x, b.x, acc);
            acc = fmaf(a[u].y, b.y, acc);
            acc = fmaf(a[u].z, b.z, acc);
            acc = fmaf(a[u].w, b.w, acc);
        }
    }
    for (; c < k4; c += 32) {
        const float4 a = gate_ld(w, c), b = xv[c];
        acc = fmaf(a.x, b.x, acc);
        acc = fmaf(a.y, b.y, acc);
        acc = fmaf(a.z, b.z, acc);
        acc = fmaf(a.w, b.w, acc);
    }
    return warp_sum(acc);
}
// [cpu-test: x-half
__device__ __forceinline__ uint2 x_to_h4(float4 v) {
    constexpr float m = 65504.0f;
    const __half2 lo = __floats2half2_rn(fminf(fmaxf(v.x, -m), m), fminf(fmaxf(v.y, -m), m));
    const __half2 hi = __floats2half2_rn(fminf(fmaxf(v.z, -m), m), fminf(fmaxf(v.w, -m), m));
    uint2 u;
    u.x = *reinterpret_cast<const unsigned*>(&lo);
    u.y = *reinterpret_cast<const unsigned*>(&hi);
    return u;
}
// cpu-test]
__device__ __forceinline__ void x_copy_block(const float* __restrict__ x, int k, int t, float* xdst, size_t xpitch,
                                             int chunk, int x_fp16 = 0) {
    const int i = chunk * kThreads + (int) threadIdx.x;
    if (i < k / 4) {
        const float4 v = ((const float4*) (x + (size_t) t * k))[i];
        if (x_fp16) ((uint2*) (xdst + (size_t) t * xpitch))[i] = x_to_h4(v);
        else ((float4*) (xdst + (size_t) t * xpitch))[i] = v;
    }
}
template <typename TW>
__global__ void __launch_bounds__(kThreads) gemv_f32_kernel(const TW* __restrict__ W, const float* __restrict__ x,
                                                            int n, int k, float* __restrict__ y, int ldy,
                                                            float* xdst = nullptr, size_t xpitch = 0, int x_fp16 = 0) {
    pdl_wait();
    pdl_trigger();
    const int b0 = (n + kThreads / 32 - 1) / (kThreads / 32);
    if (xdst != nullptr && (int) blockIdx.x >= b0) {
        x_copy_block(x, k, (int) blockIdx.y, xdst, xpitch, (int) blockIdx.x - b0, x_fp16);
        return;
    }
    const int row = blockIdx.x * (kThreads / 32) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, t = blockIdx.y;
    if (row >= n) return;
    const float acc = gate_row(W + (size_t) row * k, (const float4*) (x + (size_t) t * k), k / 4, lane);
    if (lane == 0) y[(size_t) t * ldy + row] = acc;
}
// (DS4_ROUTE_FUSE, a decoded token: T 1) two gemv_f32_kernel launches in one grid - its first cdiv(n0, 8) blocks are
// W0's rows into y0, the rest W1's into y1 - each row gemv_f32_kernel's code (a warp a row, a lane's float4s c = lane +
// 32 j in order, fmaf, the warp's sum), so each row's bits.  The old kernel stays as it is: route_fuse_check
// (ds4_model.cu) compares the two
// (DS4_X_EARLY) a block past the dots' copies kThreads float4s of x's row t into the request (host memory): the copy
// beside the router's dots in the same launch, so route_pair no longer stores x after its routing (the same bytes)
template <typename TW>
__global__ void __launch_bounds__(kThreads) gemv_f32_pair_kernel(const TW* __restrict__ W0, int n0,
                                                                 float* __restrict__ y0, const TW* __restrict__ W1,
                                                                 int n1, float* __restrict__ y1,
                                                                 const float* __restrict__ x, int k,
                                                                 float* xdst = nullptr, size_t xpitch = 0, int x_fp16 = 0) {
    const int b0 = (n0 + kThreads / 32 - 1) / (kThreads / 32);
    if (xdst != nullptr && (int) blockIdx.x >= b0 + (n1 + kThreads / 32 - 1) / (kThreads / 32)) {
        x_copy_block(x, k, 0, xdst, xpitch, (int) blockIdx.x - b0 - (n1 + kThreads / 32 - 1) / (kThreads / 32), x_fp16);
        return;
    }
    const bool second = (int) blockIdx.x >= b0;
    const TW* W = second ? W1 : W0;
    const int n = second ? n1 : n0;
    float* y = second ? y1 : y0;
    const int row = ((int) blockIdx.x - (second ? b0 : 0)) * (kThreads / 32) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= n) return;
    const float acc = gate_row(W + (size_t) row * k, (const float4*) x, k / 4, lane);
    if (lane == 0) y[row] = acc;
}
// (DS4_ROUTER_ROWS=2 with DS4_ROUTE_FUSE: a decode window, T 2 .. kWin) gemv_f32_pair_kernel on a grid of T rows of
// blocks, blockIdx.y the token - each (token, row) the one-token kernel's code (gate_row: a lane's float4s c = lane +
// 32 j in order, fmaf, the warp's sum), so the rows kernel's bits too, as upstream's DS4_ROUTER_ROWS=2 for one router
template <typename TW>
__global__ void __launch_bounds__(kThreads) gemv_f32_pair_tok_kernel(const TW* __restrict__ W0, int n0,
                                                                     float* __restrict__ y0, const TW* __restrict__ W1,
                                                                     int n1, float* __restrict__ y1,
                                                                     const float* __restrict__ x, int k, int ldy,
                                                                     float* xdst = nullptr, size_t xpitch = 0, int x_fp16 = 0) {
    const int b0 = (n0 + kThreads / 32 - 1) / (kThreads / 32);
    if (xdst != nullptr && (int) blockIdx.x >= b0 + (n1 + kThreads / 32 - 1) / (kThreads / 32)) {
        x_copy_block(x, k, (int) blockIdx.y, xdst, xpitch, (int) blockIdx.x - b0 - (n1 + kThreads / 32 - 1) / (kThreads / 32), x_fp16);
        return;
    }
    const bool second = (int) blockIdx.x >= b0;
    const TW* W = second ? W1 : W0;
    const int n = second ? n1 : n0;
    float* y = second ? y1 : y0;
    const int row = ((int) blockIdx.x - (second ? b0 : 0)) * (kThreads / 32) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, t = blockIdx.y;
    if (row >= n) return;
    const float acc = gate_row(W + (size_t) row * k, (const float4*) (x + (size_t) t * k), k / 4, lane);
    if (lane == 0) y[(size_t) t * ldy + row] = acc;
}
// (Wave 4, TLLX_LIVE_router_fast=3) T-specialized register-cached router GEMV (single gate & fused pair + x_copy):
// Reads each W float4 ONCE for all NT tokens (zero __syncthreads(), __ldg on small L1/L2-resident x) instead of
// thrashing the 6 MB V100 L2 cache T separate times (3x-8x HBM2 reduction on 15.73 MB F32 pair).  Exact same c = lane
// + 32 j fmaf order and warp_sum as gate_row -> 100% bit-identical.
template <typename TW, int NT>
__global__ void __launch_bounds__(kThreads) gemv_f32_nt_kernel(const TW* __restrict__ W, const float* __restrict__ x,
                                                               int n, int k, int T, float* __restrict__ y, int ldy,
                                                               float* xdst = nullptr, size_t xpitch = 0, int x_fp16 = 0) {
    pdl_wait();
    pdl_trigger();
    const int b0 = (n + kThreads / 32 - 1) / (kThreads / 32);
    const int t0 = (int) blockIdx.y * NT, nt = min(NT, T - t0);
    if (xdst != nullptr && (int) blockIdx.x >= b0) {
        const int bi = (int) blockIdx.x - b0;
        for (int t = 0; t < nt; ++t) x_copy_block(x, k, t0 + t, xdst, xpitch, bi, x_fp16);
        return;
    }
    const int row = (int) blockIdx.x * (kThreads / 32) + (threadIdx.x >> 5);
    if (row >= n) return;
    const int lane = threadIdx.x & 31, k4 = k / 4;
    const TW* w = W + (size_t) row * k;
    const float4* x4 = (const float4*) (x + (size_t) t0 * k);
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    if (nt == NT) {
        for (int c = lane; c < k4; c += 32) {
            const float4 a = gate_ld(w, c);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float4 b = __ldg(x4 + (size_t) t * k4 + c);
                acc[t] = fmaf(a.x, b.x, acc[t]);
                acc[t] = fmaf(a.y, b.y, acc[t]);
                acc[t] = fmaf(a.z, b.z, acc[t]);
                acc[t] = fmaf(a.w, b.w, acc[t]);
            }
        }
    } else {
        for (int c = lane; c < k4; c += 32) {
            const float4 a = gate_ld(w, c);
#pragma unroll
            for (int t = 0; t < NT; ++t)
                if (t < nt) {
                    const float4 b = __ldg(x4 + (size_t) t * k4 + c);
                    acc[t] = fmaf(a.x, b.x, acc[t]);
                    acc[t] = fmaf(a.y, b.y, acc[t]);
                    acc[t] = fmaf(a.z, b.z, acc[t]);
                    acc[t] = fmaf(a.w, b.w, acc[t]);
                }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
        if (t < nt) {
            const float s = warp_sum(acc[t]);
            if (lane == 0) y[(size_t) (t0 + t) * ldy + row] = s;
        }
}
template <typename TW, int NT>
__global__ void __launch_bounds__(kThreads) gemv_f32_pair_nt_kernel(
    const TW* __restrict__ W0, int n0, float* __restrict__ y0, const TW* __restrict__ W1, int n1,
    float* __restrict__ y1, const float* __restrict__ x, int k, int T, int ldy, float* xdst = nullptr,
    size_t xpitch = 0, int x_fp16 = 0) {
    const int b0 = (n0 + kThreads / 32 - 1) / (kThreads / 32);
    const int b1 = (n1 + kThreads / 32 - 1) / (kThreads / 32);
    const int t0 = (int) blockIdx.y * NT, nt = min(NT, T - t0);
    if (xdst != nullptr && (int) blockIdx.x >= b0 + b1) {
        const int bi = (int) blockIdx.x - b0 - b1;
        for (int t = 0; t < nt; ++t) x_copy_block(x, k, t0 + t, xdst, xpitch, bi, x_fp16);
        return;
    }
    const bool second = (int) blockIdx.x >= b0;
    const TW* W = second ? W1 : W0;
    const int n = second ? n1 : n0;
    float* y = second ? y1 : y0;
    const int row = ((int) blockIdx.x - (second ? b0 : 0)) * (kThreads / 32) + (threadIdx.x >> 5);
    if (row >= n) return;
    const int lane = threadIdx.x & 31, k4 = k / 4;
    const TW* w = W + (size_t) row * k;
    const float4* x4 = (const float4*) (x + (size_t) t0 * k);
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    if (nt == NT) {
        for (int c = lane; c < k4; c += 32) {
            const float4 a = gate_ld(w, c);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float4 b = __ldg(x4 + (size_t) t * k4 + c);
                acc[t] = fmaf(a.x, b.x, acc[t]);
                acc[t] = fmaf(a.y, b.y, acc[t]);
                acc[t] = fmaf(a.z, b.z, acc[t]);
                acc[t] = fmaf(a.w, b.w, acc[t]);
            }
        }
    } else {
        for (int c = lane; c < k4; c += 32) {
            const float4 a = gate_ld(w, c);
#pragma unroll
            for (int t = 0; t < NT; ++t)
                if (t < nt) {
                    const float4 b = __ldg(x4 + (size_t) t * k4 + c);
                    acc[t] = fmaf(a.x, b.x, acc[t]);
                    acc[t] = fmaf(a.y, b.y, acc[t]);
                    acc[t] = fmaf(a.z, b.z, acc[t]);
                    acc[t] = fmaf(a.w, b.w, acc[t]);
                }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
        if (t < nt) {
            const float s = warp_sum(acc[t]);
            if (lane == 0) y[(size_t) (t0 + t) * ldy + row] = s;
        }
}
// ... a prompt's rows: a block 8 rows of W for kGemvT tokens, their inputs kGemvK float4s at a time in shared memory.
// Each (token, row) sums as the one-token kernel does (a lane's float4s c = lane + 32 j in order, then the warp's sum),
// so the prompt's router logits keep the token path's bits - with W read once per kGemvT tokens, not once a token (a 4K
// prompt read DeepSeek-V4.1's 7.9 MB router 4096 times a layer)
constexpr int kGemvT = 8, kGemvK = 128;
static_assert(kGemvK % 32 == 0, "a lane's float4s in the one-token kernel's order");
template <typename TW>
__global__ void __launch_bounds__(kThreads) gemv_f32_rows_kernel(const TW* __restrict__ W, const float* __restrict__ x,
                                                                 int n, int k, int T, float* __restrict__ y, int ldy) {
    pdl_wait();
    pdl_trigger();
    __shared__ float4 xs[kGemvT][kGemvK];
    const int row = blockIdx.x * (kThreads / 32) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, t0 = blockIdx.y * kGemvT, nt = min(kGemvT, T - t0), k4 = k / 4;
    const TW* w = W + (size_t) min(row, n - 1) * k;
    float acc[kGemvT];
#pragma unroll
    for (int t = 0; t < kGemvT; ++t) acc[t] = 0.0f;
    for (int c0 = 0; c0 < k4; c0 += kGemvK) {
        const int nc = min(kGemvK, k4 - c0);
        __syncthreads();
        for (int i = (int) threadIdx.x; i < kGemvT * kGemvK; i += kThreads) {
            const int t = i / kGemvK, c = i % kGemvK;
            if (t < nt && c < nc) xs[t][c] = ((const float4*) (x + (size_t) (t0 + t) * k))[c0 + c];
        }
        __syncthreads();
        for (int c = lane; c < nc; c += 32) {
            const float4 a = gate_ld(w, c0 + c);
#pragma unroll
            for (int t = 0; t < kGemvT; ++t) {
                const float4 b = xs[t][c];
                acc[t] = fmaf(a.x, b.x, acc[t]);
                acc[t] = fmaf(a.y, b.y, acc[t]);
                acc[t] = fmaf(a.z, b.z, acc[t]);
                acc[t] = fmaf(a.w, b.w, acc[t]);
            }
        }
    }
    if (row >= n) return;
#pragma unroll
    for (int t = 0; t < kGemvT; ++t)
        if (t < nt) {
            const float s = warp_sum(acc[t]);
            if (lane == 0) y[(size_t) (t0 + t) * ldy + row] = s;
        }
}
// (DS4_ROUTE_FUSE=2, a decode window: T 2 .. kWin) two gemv_f32_rows_kernel launches in one grid - its first
// cdiv(n0, 8) blocks are W0's rows into y0, the rest W1's into y1, each block gemv_f32_rows_kernel's code for its
// kGemvT tokens (blockIdx.y) - so each (token, row) the rows kernel's bits, the one-token kernel's.  The old kernel
// stays as it is: route_fuse_check (ds4_model.cu) compares the two
template <typename TW>
__global__ void __launch_bounds__(kThreads) gemv_f32_pair_rows_kernel(const TW* __restrict__ W0, int n0,
                                                                      float* __restrict__ y0,
                                                                      const TW* __restrict__ W1, int n1,
                                                                      float* __restrict__ y1,
                                                                      const float* __restrict__ x, int k, int T,
                                                                      int ldy) {
    __shared__ float4 xs[kGemvT][kGemvK];
    const int b0 = (n0 + kThreads / 32 - 1) / (kThreads / 32);
    const bool second = (int) blockIdx.x >= b0;
    const TW* W = second ? W1 : W0;
    const int n = second ? n1 : n0;
    float* y = second ? y1 : y0;
    const int row = ((int) blockIdx.x - (second ? b0 : 0)) * (kThreads / 32) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, t0 = blockIdx.y * kGemvT, nt = min(kGemvT, T - t0), k4 = k / 4;
    const TW* w = W + (size_t) min(row, n - 1) * k;
    float acc[kGemvT];
#pragma unroll
    for (int t = 0; t < kGemvT; ++t) acc[t] = 0.0f;
    for (int c0 = 0; c0 < k4; c0 += kGemvK) {
        const int nc = min(kGemvK, k4 - c0);
        __syncthreads();
        for (int i = (int) threadIdx.x; i < kGemvT * kGemvK; i += kThreads) {
            const int t = i / kGemvK, c = i % kGemvK;
            if (t < nt && c < nc) xs[t][c] = ((const float4*) (x + (size_t) (t0 + t) * k))[c0 + c];
        }
        __syncthreads();
        for (int c = lane; c < nc; c += 32) {
            const float4 a = gate_ld(w, c0 + c);
#pragma unroll
            for (int t = 0; t < kGemvT; ++t) {
                const float4 b = xs[t][c];
                acc[t] = fmaf(a.x, b.x, acc[t]);
                acc[t] = fmaf(a.y, b.y, acc[t]);
                acc[t] = fmaf(a.z, b.z, acc[t]);
                acc[t] = fmaf(a.w, b.w, acc[t]);
            }
        }
    }
    if (row >= n) return;
#pragma unroll
    for (int t = 0; t < kGemvT; ++t)
        if (t < nt) {
            const float s = warp_sum(acc[t]);
            if (lane == 0) y[(size_t) (t0 + t) * ldy + row] = s;
        }
}

// ---------------------------------------------------------------- the router
// (PRIOR, DS4_PROMPT_ROUTE_PRIOR: an expert whose virtual slot vs[e] is under pv_n - the chunk's VRAM-resident prefix -
//  gains `prior` on the biased score its pick is taken from, as route_publish_kernel's DS4_ROUTE_PRIOR; the weights
//  stay the unbiased scores'.  PRIOR false: the kernel as it was)
template <bool PRIOR>
__global__ void __launch_bounds__(512) route_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                                    int n, int k, float route_scale, int* idx, float* w,
                                                    const float* __restrict__ bias_vl, const VlBits vl,
                                                    const int* __restrict__ vs, int pv_n, float prior) {
    pdl_wait();
    pdl_trigger();
    __shared__ float sc[1024], bs[1024];
    __shared__ float bv[32];
    __shared__ int bi[32];
    __shared__ int pick[16];
    const int t = blockIdx.x;
    logits += (size_t) t * 1024;
    if (bias_vl != nullptr && ((vl.w[t >> 5] >> (t & 31)) & 1u)) bias = bias_vl;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float l = logits[i];
        const float sp = l > 20.0f ? l : log1pf(expf(l));
        sc[i] = sqrtf(sp);
        bs[i] = sc[i] + bias[i];
        if (PRIOR && vs[i] < pv_n) bs[i] += prior;   // (DS4_PROMPT_ROUTE_PRIOR: the selection only, sc stays)
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    unsigned nf = 0u;   // (thread 0's: the picks that found no finite score)
    for (int r = 0; r < k; ++r) {
        float best = -FLT_MAX;
        int bix = 0x7fffffff;
        for (int i = threadIdx.x; i < n; i += blockDim.x)
            if (bs[i] > best || (bs[i] == best && i < bix)) best = bs[i], bix = i;
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bix, o);
            if (ov > best || (ov == best && oi < bix)) best = ov, bix = oi;
        }
        if (lane == 0) bv[wp] = best, bi[wp] = bix;
        __syncthreads();
        if (threadIdx.x == 0) {
            float b = -FLT_MAX;
            int ix = 0x7fffffff;
            for (int q = 0; q < (int) (blockDim.x >> 5); ++q)
                if (bv[q] > b || (bv[q] == b && bi[q] < ix)) b = bv[q], ix = bi[q];
            if (ix >= n) ix = 0, nf |= 1u << r;   // (no finite score left in the row: a pick in bounds, no weight)
            pick[r] = ix;
            bs[ix] = -FLT_MAX;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int r = 0; r < k; ++r) s += ((nf >> r) & 1u) ? 0.0f : sc[pick[r]];
        for (int r = 0; r < k; ++r) {
            idx[(size_t) t * kPicks + r] = pick[r];
            w[(size_t) t * kPicks + r] = ((nf >> r) & 1u) ? 0.0f : sc[pick[r]] / (s + 1e-20f) * route_scale;
        }
    }
}

// (DS4_PROMPT_SKIP_LIGHT) one block for a chunk's T tokens: a streamed expert (virtual slot in [v0, v1): the chunk's
// CPU-lane experts, past the VRAM prefix and before the helper pool's) is kept when any of its picks weighs w_min or
// more (the weight as the router left it, route_scale included) or ranks among its token's keep_min heaviest (ties by
// pick order); every other pick of it leaves the chunk - its weight 0 and its index its token's heaviest pick's, an
// expert the token keeps whatever it is (keep_min >= 1), so moe_sort never counts the dropped expert, the flow never
// streams it, and the extra row adds 0 to its token's sum.  *dropped (optional): += the picks dropped
__global__ void __launch_bounds__(1024) prompt_skip_light_kernel(int* idx, float* w, int T, int k, int n,
                                                                 const int* __restrict__ vs, int v0, int v1,
                                                                 float w_min, int keep_min, int* dropped) {
    pdl_wait();
    pdl_trigger();
    __shared__ unsigned char heavy[1024];
    __shared__ int n_drop;
    for (int e = threadIdx.x; e < n; e += blockDim.x) heavy[e] = 0;
    if (threadIdx.x == 0) n_drop = 0;
    __syncthreads();
    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        const int* ix = idx + (size_t) t * kPicks;
        const float* wt = w + (size_t) t * kPicks;
        for (int i = 0; i < k; ++i) {
            const int e = ix[i];
            if (e < 0 || e >= n) continue;
            const int v = vs[e];
            if (v < v0 || v >= v1) continue;   // (VRAM or the helper pool's: nothing streamed)
            int rank = 0;
            for (int j = 0; j < k; ++j) rank += (wt[j] > wt[i] || (wt[j] == wt[i] && j < i)) ? 1 : 0;
            if (wt[i] >= w_min || rank < keep_min) heavy[e] = 1;
        }
    }
    __syncthreads();
    int my_drop = 0;
    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        int* ix = idx + (size_t) t * kPicks;
        float* wt = w + (size_t) t * kPicks;
        int top = 0;   // (the token's heaviest pick: rank 0, kept by keep_min >= 1)
        for (int j = 1; j < k; ++j)
            if (wt[j] > wt[top]) top = j;
        const int keep_e = ix[top];
        for (int i = 0; i < k; ++i) {
            const int e = ix[i];
            if (i == top || e < 0 || e >= n) continue;
            const int v = vs[e];
            if (v < v0 || v >= v1 || heavy[e]) continue;
            ix[i] = keep_e;
            wt[i] = 0.0f;
            ++my_drop;
        }
    }
    if (dropped != nullptr) {
        if (my_drop > 0) atomicAdd(&n_drop, my_drop);
        __syncthreads();
        if (threadIdx.x == 0 && n_drop > 0) atomicAdd(dropped, n_drop);
    }
}

// (DS4_PROMPT_TOPK) picks k0 .. k1 of every row: index and pos -1, weight 0
__global__ void clear_picks_kernel(int* idx, float* w, int* pos, int T, int k0, int k1) {
    pdl_wait();
    pdl_trigger();
    const int nk = k1 - k0;
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= T * nk) return;
    const size_t i = (size_t) (q / nk) * kPicks + (size_t) (k0 + q % nk);
    idx[i] = -1;
    w[i] = 0.0f;
    pos[i] = -1;
}

// (DS4_PROMPT_SINGLETON_TOKS) one block for a chunk's T tokens: a streamed expert (virtual slot in [v0, v1)) picked
// at most max_toks times over the chunk is dropped unless one of its picks weighs w_min or more or ranks among its
// token's keep_min heaviest (ties by pick order, as prompt_skip_light_kernel); a dropped pick takes its token's heaviest
// pick's index and weight 0 (that expert the token keeps: keep_min >= 1), so moe_sort never counts the dropped expert
// and the extra row adds 0.  The other weights are left as they are (prompt_skip_light's convention)
__global__ void __launch_bounds__(1024) prompt_skip_singleton_kernel(int* idx, float* w, int T, int k, int n,
                                                                     const int* __restrict__ vs, int v0, int v1,
                                                                     int max_toks, float w_min, int keep_min,
                                                                     int* dropped) {
    pdl_wait();
    pdl_trigger();
    __shared__ int cnt[1024];
    __shared__ unsigned char heavy[1024];
    __shared__ int n_drop;
    for (int e = threadIdx.x; e < n; e += blockDim.x) {
        cnt[e] = 0;
        heavy[e] = 0;
    }
    if (threadIdx.x == 0) n_drop = 0;
    __syncthreads();
    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        const int* ix = idx + (size_t) t * kPicks;
        const float* wt = w + (size_t) t * kPicks;
        for (int i = 0; i < k; ++i) {
            const int e = ix[i];
            if (e < 0 || e >= n) continue;
            const int v = vs[e];
            if (v < v0 || v >= v1) continue;   // (VRAM or the helper pool's: nothing streamed)
            atomicAdd(&cnt[e], 1);
            int rank = 0;
            for (int j = 0; j < k; ++j) rank += (wt[j] > wt[i] || (wt[j] == wt[i] && j < i)) ? 1 : 0;
            if (wt[i] >= w_min || rank < keep_min) heavy[e] = 1;
        }
    }
    __syncthreads();
    int my_drop = 0;
    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        int* ix = idx + (size_t) t * kPicks;
        float* wt = w + (size_t) t * kPicks;
        int top = 0;   // (the token's heaviest pick: rank 0, kept by keep_min >= 1)
        for (int j = 1; j < k; ++j)
            if (wt[j] > wt[top]) top = j;
        const int keep_e = ix[top];
        for (int i = 0; i < k; ++i) {
            const int e = ix[i];
            if (i == top || e < 0 || e >= n) continue;
            const int v = vs[e];
            if (v < v0 || v >= v1 || heavy[e] || cnt[e] > max_toks) continue;
            ix[i] = keep_e;
            wt[i] = 0.0f;
            ++my_drop;
        }
    }
    if (dropped != nullptr) {
        if (my_drop > 0) atomicAdd(&n_drop, my_drop);
        __syncthreads();
        if (threadIdx.x == 0 && n_drop > 0) atomicAdd(dropped, n_drop);
    }
}

__global__ void swiglu_kernel(const float* __restrict__ g, const float* __restrict__ u, int n, float lim,
                              float* __restrict__ h) {
    pdl_wait();
    pdl_trigger();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gv = g[i], uv = u[i];
    if (lim > 0.0f) {
        gv = fminf(gv, lim);
        uv = fminf(fmaxf(uv, -lim), lim);
    }
    h[i] = gv / (1.0f + expf(-gv)) * uv;
}
// (DS4_DECODE_TRIM 1) swiglu_kernel's value, then q8_quant_block's ops on it: a warp's lanes are a 32-block of the flat
// array (blocks of kThreads from 0, n % 32 == 0: a warp all in or all past n).  The old kernel stays as it is:
// decode_trim_check (ds4_model.cu) compares the two
__global__ void swiglu_q8_kernel(const float* __restrict__ g, const float* __restrict__ u, int n, float lim,
                                 float* __restrict__ h, int8_t* __restrict__ q, float* __restrict__ qd,
                                 int row_len, int q8_planes) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gv = g[i], uv = u[i];
    if (lim > 0.0f) {
        gv = fminf(gv, lim);
        uv = fminf(fmaxf(uv, -lim), lim);
    }
    const float v = gv / (1.0f + expf(-gv)) * uv;
    h[i] = v;
    float am = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float sc = am / 127.0f;
    const int at = q8_planes ? (i / row_len) * row_len + q6r::x_index(row_len, (i % row_len) / 32, i & 31) : i;
    q[at] = (int8_t) (am > 0.0f ? __float2int_rn(v / sc) : 0);
    if ((threadIdx.x & 31) == 0) qd[i / 32] = sc;
}
// (DS4_DECODE_TRIM 4) region blockIdx.y's 4-byte words, the grid's x blocks striding over them
__global__ void copy_regions_kernel(const CopyRegions r) {
    const int k = blockIdx.y;
    uint32_t* d = (uint32_t*) r.dst[k];
    const uint32_t* sr = (const uint32_t*) r.src[k];
    const size_t n = r.bytes[k] / 4;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        d[i] = sr[i];
}

// ---------------------------------------------------------------- the compressor (ratio > 1), a window in order
// [cpu-test: compress
// one value of a completed group: (kv * softmax(score, over the slots)).sum, each slot's probability first, then the sum,
// as torch does.  R: the ratio, its scores and exponentials held in registers - the states were read three times from
// the device's memory and every exponential taken twice; 0: any ratio, as it was
template <int R>
__device__ __forceinline__ float compress_value(const float* kv_state, const float* score_state, int ratio, int d, int e) {
    float m = -FLT_MAX, den = 0.0f, acc = 0.0f;
    if constexpr (R > 0) {
        float x[R];
#pragma unroll
        for (int s = 0; s < R; ++s) x[s] = score_state[(size_t) s * d + e];
#pragma unroll
        for (int s = 0; s < R; ++s) m = fmaxf(m, x[s]);
#pragma unroll
        for (int s = 0; s < R; ++s) {
            x[s] = expf(x[s] - m);
            den += x[s];
        }
#pragma unroll
        for (int s = 0; s < R; ++s) acc += kv_state[(size_t) s * d + e] * (x[s] / den);
    } else {
        for (int s = 0; s < ratio; ++s) m = fmaxf(m, score_state[(size_t) s * d + e]);
        for (int s = 0; s < ratio; ++s) den += expf(score_state[(size_t) s * d + e] - m);
        for (int s = 0; s < ratio; ++s)
            acc += kv_state[(size_t) s * d + e] * (expf(score_state[(size_t) s * d + e] - m) / den);
    }
    return acc;
}
template <int R>
__global__ void __launch_bounds__(512) compress_kernel(const float* __restrict__ kv, const float* __restrict__ score,
                                                       float* kv_state, float* score_state, int ratio, int p0, int T,
                                                       int d, const float* __restrict__ w, float eps,
                                                       float* __restrict__ latent) {
    pdl_wait();
    pdl_trigger();
    int g = 0;
    for (int t = 0; t < T; ++t) {
        const int slot = (p0 + t) % ratio;
        const bool pool = (p0 + t + 1) % ratio == 0;
        for (int e = threadIdx.x; e < d; e += blockDim.x) {
            kv_state[(size_t) slot * d + e] = kv[(size_t) t * d + e];
            score_state[(size_t) slot * d + e] = score[(size_t) t * d + e];
        }
        __syncthreads();
        if (!pool) continue;
        float val[2] = {0.0f, 0.0f};   // d <= 2 * blockDim
        float ss = 0.0f;
        int n = 0;
        for (int e = threadIdx.x; e < d; e += blockDim.x, ++n) {
            const float acc = compress_value<R>(kv_state, score_state, ratio, d, e);
            val[n] = acc;
            ss += acc * acc;
        }
        const float inv = rsqrtf(block_sum(ss) / (float) d + eps);
        n = 0;
        for (int e = threadIdx.x; e < d; e += blockDim.x, ++n) latent[(size_t) g * d + e] = val[n] * inv * w[e];
        ++g;
        __syncthreads();
    }
}

// (Wave 11B) Multi-SM parallel prefill compressor: 1 block per output group g (uses all 80 SMs instead of 1/80 SM)
// followed by a tiny ratio-block tail copy into kv_state/score_state. Exact slot order s = 0..ratio-1 -> 100% bit-exact.
template <int R>
__global__ void __launch_bounds__(512) compress_groups_kernel(const float* __restrict__ kv,
                                                              const float* __restrict__ score,
                                                              const float* __restrict__ kv_state,
                                                              const float* __restrict__ score_state, int ratio, int rem,
                                                              int d, const float* __restrict__ w, float eps,
                                                              float* __restrict__ latent) {
    pdl_wait();
    pdl_trigger();
    const int g = (int) blockIdx.x;
    const int base_t = g * ratio - rem;
    float val[2] = {0.0f, 0.0f};   // d <= 2 * blockDim
    float ss = 0.0f;
    int n = 0;
    for (int e = (int) threadIdx.x; e < d; e += (int) blockDim.x, ++n) {
        float m = -FLT_MAX, den = 0.0f, acc = 0.0f;
        if constexpr (R > 0) {
            float x[R];
#pragma unroll
            for (int s = 0; s < R; ++s) {
                const int ti = base_t + s;
                x[s] = ti < 0 ? score_state[(size_t) s * d + e] : score[(size_t) ti * d + e];
            }
#pragma unroll
            for (int s = 0; s < R; ++s) m = fmaxf(m, x[s]);
#pragma unroll
            for (int s = 0; s < R; ++s) {
                x[s] = expf(x[s] - m);
                den += x[s];
            }
#pragma unroll
            for (int s = 0; s < R; ++s) {
                const int ti = base_t + s;
                const float kv_v = ti < 0 ? kv_state[(size_t) s * d + e] : kv[(size_t) ti * d + e];
                acc += kv_v * (x[s] / den);
            }
        } else {
            for (int s = 0; s < ratio; ++s) {
                const int ti = base_t + s;
                m = fmaxf(m, ti < 0 ? score_state[(size_t) s * d + e] : score[(size_t) ti * d + e]);
            }
            for (int s = 0; s < ratio; ++s) {
                const int ti = base_t + s;
                const float sv = ti < 0 ? score_state[(size_t) s * d + e] : score[(size_t) ti * d + e];
                den += expf(sv - m);
            }
            for (int s = 0; s < ratio; ++s) {
                const int ti = base_t + s;
                const float sv = ti < 0 ? score_state[(size_t) s * d + e] : score[(size_t) ti * d + e];
                const float kv_v = ti < 0 ? kv_state[(size_t) s * d + e] : kv[(size_t) ti * d + e];
                acc += kv_v * (expf(sv - m) / den);
            }
        }
        val[n] = acc;
        ss += acc * acc;
    }
    const float inv = rsqrtf(block_sum(ss) / (float) d + eps);
    n = 0;
    for (int e = (int) threadIdx.x; e < d; e += (int) blockDim.x, ++n) latent[(size_t) g * d + e] = val[n] * inv * w[e];
}

__global__ void __launch_bounds__(512) compress_state_tail_kernel(const float* __restrict__ kv,
                                                                  const float* __restrict__ score,
                                                                  float* __restrict__ kv_state,
                                                                  float* __restrict__ score_state, int ratio, int p0,
                                                                  int T, int d) {
    pdl_wait();
    pdl_trigger();
    const int t = T - ratio + (int) blockIdx.x;
    const int slot = (p0 + t) % ratio;
    for (int e = (int) threadIdx.x; e < d; e += (int) blockDim.x) {
        kv_state[(size_t) slot * d + e] = kv[(size_t) t * d + e];
        score_state[(size_t) slot * d + e] = score[(size_t) t * d + e];
    }
}

// ---------------------------------------------------------------- per-query sizes
__device__ __forceinline__ void rows_at(const Rows& r, int t, int& n, int& k) {
    if (r.gen == 0) {
        n = r.n[t];
        k = r.k[t];
        return;
    }
    const int nn = (int) ((r.p0 + t + 1) / r.R);
    const int cb = min(r.ccap, (nn + r.blk - 1) / r.blk);
    switch (r.gen) {
    case 1: n = nn, k = min(r.kcap, nn); break;
    case 2: n = nn, k = cb; break;
    case 3: n = cb * r.blk, k = min(r.kcap, nn); break;
    default: n = (nn + r.blk - 1) / r.blk, k = r.kcap; break;
    }
}

// cpu-test]
// ---------------------------------------------------------------- the indexer
// the same scores on the tensor cores (packed FP4 keys, hd 128, at most 32 heads), in integers: a key's 32 values are
// E2M1 codes times a power of two, and so are a query head's (quant 3) - twice each code an integer of at most 12, so a
// 32-value block's dot is an exact integer (mma.sync m16n8k32, int8 in, int32 out) times the two powers of two; the
// four blocks' sums in FP32 (index_score_kernel's FP32 sum of 128 products rounds more than this).  A tile of 128 key
// slots at a time, QT queries' 32 heads each (the shared rows: 1-6 queries a block; with candidates 1, each query its
// own rows), relu and the head weights' sum by lanes; a block loops over tiles (the queries converted once)
// RDNA 3 (gfx11, wave32): the same integers through v_wmma_i32_16x16x16_iu8, a block's 32 values two WMMAs; the heads
// are A (lane m and m + 16 head m's 16 values), the keys B (lane n and n + 16 key n's), so D's element i is head
// 2i + lane / 16 of key lane % 16 - a warp 16 keys, a lane's 8 heads summed in place and the other 8 a shuffle away.
// The powers of two as floats (sq: the query blocks', in D's head order; ek: the keys' - ue8m0_val's, a scale byte 0
// a zero block), their product exact.
#if defined(MAYA_USE_HIP) && (defined(__GFX11__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
                                defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
                                defined(__GFX12__) || defined(__gfx1200__) || defined(__gfx1201__))   // (gfx12: RDNA 4 - its iu8 WMMA is a _gfx12 intrinsic with another lane layout; local trial)
#define DS4_INDEX_WMMA 1
typedef int ds4_i4 __attribute__((ext_vector_type(4)));
typedef int ds4_i8 __attribute__((ext_vector_type(8)));
typedef int ds4_i2 __attribute__((ext_vector_type(2)));   // (gfx12: a lane holds 8 values = 2 dwords of its row)
#endif
template <int QT>
__global__ void __launch_bounds__(256) index_score_tc_kernel(const float* __restrict__ q, const float* __restrict__ w,
                                                             const uint8_t* __restrict__ kp, int heads, int n, int T,
                                                             const int* __restrict__ cand, int cand_stride, int blk,
                                                             Rows lim, float* __restrict__ out, long long out_stride,
                                                             int ntiles) {
    pdl_wait();
    pdl_trigger();
#if (!defined(MAYA_USE_HIP) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)) || defined(DS4_INDEX_WMMA)   // (int8 MMAs)
    constexpr int HD = 128, KT = 128, LD = HD + 16, NQ = QT * 32, NB = HD / 32;
    constexpr size_t RB = kv_row_bytes(kKvFp4p, HD);   // (a packed key row: its codes, its scales, padded to 16)
    extern __shared__ __align__(16) int8_t tc_smem[];   // Ks [KT][LD], Qs [NQ][LD] (int8), ek [KT][NB], eq [NQ][NB]
    int8_t* Ks = tc_smem;
    int8_t* Qs = Ks + KT * LD;
    int* ek = (int*) (Qs + NQ * LD);
    int* eq = ek + KT * NB;
    __shared__ float ws[NQ];
    __shared__ int ln_s[QT], lk_s[QT];
    const int t0 = blockIdx.y * QT;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tg = lane & 3;
    // the queries to integers: a warp 4 heads of a query at a time, a lane 4 values of each (its loads all at once),
    // a block's 32 values on 8 lanes (their largest by shuffles: a = m 2^e, m in [0.5, 1) - the block's values times
    // 2^(4 - e) are integers of at most 12)
    for (int r0 = warp * 4; r0 < NQ; r0 += (blockDim.x >> 5) * 4) {
        float4 v[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int r = r0 + u, t = t0 + r / 32, h = r % 32;
            v[u] = t < T && h < heads ? *(const float4*) (q + ((size_t) t * heads + h) * HD + lane * 4)
                                      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            float a = fmaxf(fmaxf(fabsf(v[u].x), fabsf(v[u].y)), fmaxf(fabsf(v[u].z), fabsf(v[u].w)));
            for (int o = 4; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
            // (a = m 2^e, m in [0.5, 1): e from its exponent bits; 0 for none - and its powers of two exactly)
            const int e = a > 0.0f ? (int) ((__float_as_uint(a) >> 23) & 0xffu) - 126 : 0;
            const float sc = __int_as_float((127 + 4 - e) << 23);
            const uint32_t b0 = (uint8_t) (int8_t) __float2int_rn(v[u].x * sc), b1 = (uint8_t) (int8_t) __float2int_rn(v[u].y * sc),
                           b2 = (uint8_t) (int8_t) __float2int_rn(v[u].z * sc), b3 = (uint8_t) (int8_t) __float2int_rn(v[u].w * sc);
            *(uint32_t*) (Qs + (r0 + u) * LD + lane * 4) = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
#if defined(DS4_INDEX_WMMA)   // (2^(e - 4): gfx11 at [..][tile][head % 2][head % 16 / 2] = D's order; gfx12's D element i is head 8 * hi + i - plain head order)
            const int r = r0 + u;
            if ((lane & 7) == 0)
#if defined(__GFX12__)
                ((float*) eq)[lane / 8 * NQ + (r & ~15) + (r & 15)] = ldexpf(1.0f, e - 4);
#else
                ((float*) eq)[lane / 8 * NQ + (r & ~15) + (r & 1) * 8 + (r & 15) / 2] = ldexpf(1.0f, e - 4);
#endif
#else
            if ((lane & 7) == 0) eq[(r0 + u) * NB + lane / 8] = e - 4;
#endif
        }
    }
    for (int i = threadIdx.x; i < NQ; i += blockDim.x) {
        const int t = t0 + i / 32, h = i % 32;
        ws[i] = t < T && h < heads ? w[(size_t) t * 64 + h] : 0.0f;
    }
    if ((int) threadIdx.x < QT) {
        int a = 0, b = 0;
        if (t0 + (int) threadIdx.x < T) rows_at(lim, t0 + (int) threadIdx.x, a, b);
        ln_s[threadIdx.x] = a, lk_s[threadIdx.x] = b;
    }
    __syncthreads();
    const int* cd = cand != nullptr ? cand + (size_t) t0 * cand_stride : nullptr;   // (QT 1 with candidates)
    // slot i's key position for query tq, or -1 (none: -inf)
    auto pos_of = [&](int i, int tq) -> int {
        if (i >= n) return -1;
        int p = i;
        if (cd != nullptr) {
            if (i >= lk_s[tq] * blk) return -1;
            p = cd[i / blk] * blk + i % blk;
        }
        return p < ln_s[tq] ? p : -1;
    };
    // a tile's rows: a thread 8 words of 8 codes (and their blocks' scale bytes) - fetched a tile ahead, into registers
    // while the tile before computes, then made integers in Ks (twice the E2M1 values: 0 1 2 3 4 6 8 12, signed)
    constexpr int NW = KT * (HD / 8) / 256;
    uint32_t rw[NW], sb[NW];
    auto fetch = [&](int tile) {
#pragma unroll
        for (int u = 0; u < NW; ++u) {
            const int x = threadIdx.x + u * 256, j = x / (HD / 8), c = (x % (HD / 8)) * 8, i = tile * KT + j;
            const int p = cd != nullptr ? pos_of(i, 0) : i < n ? i : -1;   // (shared rows: every slot below n)
            if (p >= 0) {
                const uint8_t* kr = kp + (size_t) p * RB;
                rw[u] = *(const uint32_t*) (kr + c / 2);
                sb[u] = (c & 31) == 0 ? kr[HD / 2 + c / 32] : 0u;
            } else
                rw[u] = 0u, sb[u] = 128u;   // (no row: zeros, its blocks' scale 2^0)
        }
    };
    auto stage = [&]() {
#pragma unroll
        for (int u = 0; u < NW; ++u) {
            const int x = threadIdx.x + u * 256, j = x / (HD / 8), c = (x % (HD / 8)) * 8;
            uint32_t lo = 0u, hi = 0u;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t cc = (rw[u] >> (4 * e)) & 15u;
                const uint32_t v = (uint32_t) (0x0C08060403020100ull >> (8 * (cc & 7u))) & 0xffu;
                const uint32_t byte = (cc & 8u ? 0u - v : v) & 0xffu;
                if (e < 4) lo |= byte << (8 * e);
                else hi |= byte << (8 * (e - 4));
            }
            *(uint2*) (Ks + j * LD + c) = make_uint2(lo, hi);
#if defined(DS4_INDEX_WMMA)   // (2^(sb - 128): ue8m0_val(sb) / 2 - 0 for a byte 0, subnormal for 1)
            if ((c & 31) == 0) ek[j * NB + c / 32] = __float_as_int(sb[u] != 0u ? ldexpf(1.0f, (int) sb[u] - 128) : 0.0f);
#else
            if ((c & 31) == 0) ek[j * NB + c / 32] = (int) sb[u] - 128;
#endif
        }
    };
    if (blockIdx.x < ntiles) fetch(blockIdx.x);
    for (int tile = blockIdx.x; tile < ntiles; tile += gridDim.x) {
        const int i0 = tile * KT;
        stage();
        __syncthreads();
        if (tile + (int) gridDim.x < ntiles) fetch(tile + gridDim.x);   // (in flight beside the MMAs below)
#if defined(DS4_INDEX_WMMA)
#if defined(__GFX12__)
        // RDNA 4 (gfx12, wave32): the same integers through the _gfx12 iu8 WMMA, but a lane holds only 8 values of its
        // row (no duplication): lane m head m's values [8 * hi .. +8) of each 16-value half, and D's element i is
        // head 8 * hi + i (key lane % 16) - the head order plain, the products the same (sparse_attn_wmma's layout).
        const int kc = warp * 16 + (lane & 15), hi = lane >> 4;
        (void) g, (void) tg;
        float acc[QT * 2][8];
#pragma unroll
        for (int ht = 0; ht < QT * 2; ++ht)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[ht][i] = 0.0f;
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int8_t* kr = Ks + kc * LD + b * 32;
            const uint2 kk0 = *(const uint2*) (kr + 8 * hi), kk1 = *(const uint2*) (kr + 16 + 8 * hi);
            const ds4_i2 bk0 = {(int) kk0.x, (int) kk0.y}, bk1 = {(int) kk1.x, (int) kk1.y};
            const float sk = __int_as_float(ek[kc * NB + b]);
            const float* sq = (const float*) eq + b * NQ + 8 * hi;
#pragma unroll
            for (int ht = 0; ht < QT * 2; ++ht) {
                const int8_t* qr = Qs + (ht * 16 + (lane & 15)) * LD + b * 32;
                const uint2 q0 = *(const uint2*) (qr + 8 * hi), q1 = *(const uint2*) (qr + 16 + 8 * hi);
                const ds4_i2 a0 = {(int) q0.x, (int) q0.y}, a1 = {(int) q1.x, (int) q1.y};
                ds4_i8 c = {0, 0, 0, 0, 0, 0, 0, 0};
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, bk0, c, false);
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, bk1, c, false);
                const float4 s0 = *(const float4*) (sq + ht * 16), s1 = *(const float4*) (sq + ht * 16 + 4);
                const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[ht][i] = fmaf((float) c[i] * sv[i], sk, acc[ht][i]);   // (c sv exact)
            }
        }
        // relu, the head weights: acc[tile][i] is head tile * 16 + 8 * hi + i here; a lane's 8 heads of each tile,
        // then the other half-warp's 8 (lane ^ 16)
#pragma unroll
        for (int tq = 0; tq < QT; ++tq) {
            float s = 0.0f;
#pragma unroll
            for (int u = 0; u < 2; ++u)
#pragma unroll
                for (int i = 0; i < 8; ++i) s += fmaxf(acc[tq * 2 + u][i], 0.0f) * ws[tq * 32 + u * 16 + 8 * hi + i];
            s += __shfl_xor_sync(0xffffffffu, s, 16);
            const int t = t0 + tq, ia = i0 + kc;
            if (hi == 0 && t < T && ia < n) out[(long long) t * out_stride + ia] = pos_of(ia, tq) >= 0 ? s : -INFINITY;
        }
#else
        // warp: keys warp*16 .. + 15 (B), lane's key kc; QT x 2 tiles of 16 heads (A); acc[tile][i]: head 2i + hi
        const int kc = warp * 16 + (lane & 15), hi = lane >> 4;
        (void) g, (void) tg;
        float acc[QT * 2][8];
#pragma unroll
        for (int ht = 0; ht < QT * 2; ++ht)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[ht][i] = 0.0f;
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const uint4 k0 = *(const uint4*) (Ks + kc * LD + b * 32), k1 = *(const uint4*) (Ks + kc * LD + b * 32 + 16);
            const ds4_i4 bk0 = {(int) k0.x, (int) k0.y, (int) k0.z, (int) k0.w}, bk1 = {(int) k1.x, (int) k1.y, (int) k1.z, (int) k1.w};
            const float sk = __int_as_float(ek[kc * NB + b]);
            const float* sq = (const float*) eq + b * NQ + hi * 8;
#pragma unroll
            for (int ht = 0; ht < QT * 2; ++ht) {
                const int8_t* qr = Qs + (ht * 16 + (lane & 15)) * LD + b * 32;
                const uint4 q0 = *(const uint4*) qr, q1 = *(const uint4*) (qr + 16);
                const ds4_i4 a0 = {(int) q0.x, (int) q0.y, (int) q0.z, (int) q0.w}, a1 = {(int) q1.x, (int) q1.y, (int) q1.z, (int) q1.w};
                ds4_i8 c = {0, 0, 0, 0, 0, 0, 0, 0};
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, bk0, c, false);
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, bk1, c, false);
                const float4 s0 = *(const float4*) (sq + ht * 16), s1 = *(const float4*) (sq + ht * 16 + 4);
                const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[ht][i] = fmaf((float) c[i] * sv[i], sk, acc[ht][i]);   // (c sv exact)
            }
        }
        // relu, the head weights: a lane's 8 heads of each tile, then the other half-warp's 8 (lane ^ 16)
#pragma unroll
        for (int tq = 0; tq < QT; ++tq) {
            float s = 0.0f;
#pragma unroll
            for (int u = 0; u < 2; ++u)
#pragma unroll
                for (int i = 0; i < 8; ++i) s += fmaxf(acc[tq * 2 + u][i], 0.0f) * ws[tq * 32 + u * 16 + 2 * i + hi];
            s += __shfl_xor_sync(0xffffffffu, s, 16);
            const int t = t0 + tq, ia = i0 + kc;
            if (hi == 0 && t < T && ia < n) out[(long long) t * out_stride + ia] = pos_of(ia, tq) >= 0 ? s : -INFINITY;
        }
#endif
#else
        float acc[QT * 4][4];
#pragma unroll
        for (int nt = 0; nt < QT * 4; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
        const int ra = warp * 16 + g;   // (this thread's rows: ra and ra + 8)
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int8_t* kr0 = Ks + ra * LD + b * 32 + tg * 4;
            const uint32_t a0 = *(const uint32_t*) kr0, a1 = *(const uint32_t*) (kr0 + 8 * LD),
                           a2 = *(const uint32_t*) (kr0 + 16), a3 = *(const uint32_t*) (kr0 + 8 * LD + 16);
            const int ea = ek[ra * NB + b], eb = ek[(ra + 8) * NB + b];
#pragma unroll
            for (int nt = 0; nt < QT * 4; ++nt) {
                const int col = nt * 8 + tg * 2;
                const int8_t* qr = Qs + (nt * 8 + g) * LD + b * 32 + tg * 4;
                const uint32_t b0 = *(const uint32_t*) qr, b1 = *(const uint32_t*) (qr + 16);
                int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                             "{%0,%1,%2,%3};\n"
                             : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                const int q0 = eq[col * NB + b], q1 = eq[(col + 1) * NB + b];
                acc[nt][0] += (float) c0 * __int_as_float((127 + ea + q0) << 23);
                acc[nt][1] += (float) c1 * __int_as_float((127 + ea + q1) << 23);
                acc[nt][2] += (float) c2 * __int_as_float((127 + eb + q0) << 23);
                acc[nt][3] += (float) c3 * __int_as_float((127 + eb + q1) << 23);
            }
        }
        // rows ra (c0, c1) and ra + 8 (c2, c3); columns nt*8 + tg*2 + {0, 1}: query nt / 4, head (nt % 4)*8 + ..
#pragma unroll
        for (int tq = 0; tq < QT; ++tq) {
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float* wh = ws + tq * 32 + u * 8 + tg * 2;
                const float* av = acc[tq * 4 + u];
                s0 += fmaxf(av[0], 0.0f) * wh[0] + fmaxf(av[1], 0.0f) * wh[1];
                s1 += fmaxf(av[2], 0.0f) * wh[0] + fmaxf(av[3], 0.0f) * wh[1];
            }
            s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
            const int t = t0 + tq;
            if (tg == 0 && t < T) {
                float* o = out + (long long) t * out_stride;
                const int ia = i0 + ra, ib = ia + 8;
                if (ia < n) o[ia] = pos_of(ia, tq) >= 0 ? s0 : -INFINITY;
                if (ib < n) o[ib] = pos_of(ib, tq) >= 0 ? s1 : -INFINITY;
            }
        }
#endif
        __syncthreads();   // (the next tile's rows over these)
    }
#elif defined(MAYA_USE_HIP)
    __builtin_trap();   // (index_score takes it on CUDA devices of compute capability 8.0 and up, and RDNA 3, alone)
#else
    __trap();
#endif
}
template <int QT>
constexpr size_t index_tc_smem() { return (size_t) (128 + QT * 32) * (128 + 16) + (size_t) (128 + QT * 32) * 4 * 4; }
template <int QT>
void index_tc_launch(int gx, int gy, cudaStream_t s, const float* q, const float* w, const uint8_t* kp, int heads, int n,
                     int T, const int* cand, int cand_stride, int blk, const Rows& lim, float* out, long long out_stride,
                     int ntiles) {
    pdl_launch(index_score_tc_kernel<QT>, dim3(gx, gy), 256, index_tc_smem<QT>(), s, q, w, kp, heads, n, T, cand, cand_stride, blk,
               lim, out, out_stride, ntiles);
}

// a thread a position: its key row (KF: kKvFp4p packed, or BF16) against every head's query (shared memory), relu,
// weighted sum
// Adapted from 1CatRT mla_indexer_v4.cu (Apache-2.0, see NOTICE).
// Mode A's 128 keys and cooperative gather, also for candidate rows.
// Keep FP4p packed. A 17-word pitch maps consecutive keys to distinct
// banks for each scalar read, including the four scale bytes.
__global__ void __launch_bounds__(128) index_score_tile128_kernel(
    const float* q, const float* w, const uint8_t* kc, int n, const int* cand,
    int cand_stride, int blk, Rows lim, float* out, long long out_stride) {
    pdl_wait();
    pdl_trigger();
    constexpr int kKTile = 128, HD = 128, heads = 32;
    constexpr size_t stride = kv_row_bytes(kKvFp4p, HD);
    __shared__ int s_row_idx[kKTile];
    __shared__ uint32_t keys[kKTile][17];
    __shared__ float qs[heads * HD + heads];
    const int tid = threadIdx.x, t = blockIdx.y, i = blockIdx.x * kKTile + tid;
    int ln, lk;
    rows_at(lim, t, ln, lk);
    int p = i;
    if (i >= n || (cand && i >= lk * blk)) p = -1;
    else if (cand) p = cand[(size_t) t * cand_stride + i / blk] * blk + i % blk;
    s_row_idx[tid] = p < ln ? p : -1;
    for (int h = 0; h < heads; ++h) qs[h * HD + tid] = q[((size_t) t * heads + h) * HD + tid];
    if (tid < heads) qs[heads * HD + tid] = w[(size_t) t * 64 + tid];
    __syncthreads();
    // Two keys per warp per round. All lanes participate even on the last tile.
#pragma unroll 4
    for (int u = 0; u < 16; ++u) {
        const int row = u * 8 + (tid >> 4), col = tid & 15;
        const int ridx = s_row_idx[row];
        if (ridx >= 0) {
            const uint32_t* src = (const uint32_t*) (kc + (size_t) ridx * stride);
            keys[row][col] = src[col];
            if (col == 0) keys[row][16] = src[16];
        }
    }
    __syncthreads();
    if (i >= n) return;
    float* o = out + (long long) t * out_stride;
    if (s_row_idx[tid] < 0) {
        o[i] = -INFINITY;
        return;
    }
    const uint32_t scales = keys[tid][16];
    float acc[heads] = {};
#pragma unroll 2
    for (int c = 0; c < HD; c += 8) {
        const uint32_t cw = keys[tid][c / 8];
        const float ks = ue8m0_val((scales >> (8 * (c / 32))) & 255u);
        float kv[8];
#pragma unroll
        for (int x = 0; x < 8; ++x) kv[x] = e2m1_val14(cw >> (4 * x)) * 16384.0f * ks;
#pragma unroll
        for (int h = 0; h < heads; ++h) {
#pragma unroll
            for (int x = 0; x < 8; ++x) acc[h] += qs[h * HD + c + x] * kv[x];
        }
    }
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < heads; ++h) score += fmaxf(acc[h], 0.0f) * qs[heads * HD + h];
    o[i] = score;
}

#if !defined(MAYA_USE_HIP)
// (Wave 4, TLLX_LIVE_index_v7=1) Volta sm_70 FP16-WMMA tensor-core indexer for kKvFp4p (heads=32, HD=128).
// Each block scores 128 keys using 8 warps (16 keys/warp).  E2M1 codes are exact in FP16 (-6..+6); each 32-dim group
// runs 2 WMMA 16x16x16 steps per 16-head tile and multiplies the FP32 accumulator by the group's UE8M0 scale.
__global__ void __launch_bounds__(kThreads, 2) index_score_v7_wmma_kernel(
    const float* __restrict__ q, const float* __restrict__ w, const uint8_t* __restrict__ kc, int n,
    const int* __restrict__ cand, int cand_stride, int blk, Rows lim, float* __restrict__ out, long long out_stride) {
    pdl_wait();
    pdl_trigger();
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    namespace wm = nvcuda::wmma;
    constexpr int kKTile = 128, HD = 128, heads = 32, kLdQ = 136, kLdK = 40;
    constexpr size_t stride = kv_row_bytes(kKvFp4p, HD);
    __shared__ int s_row_idx[kKTile];
    __shared__ uint32_t keys_raw[kKTile][17];
    __shared__ __half Qh[heads][kLdQ];
    __shared__ float q_sc[heads], ws[heads];
    __shared__ __half Kh[8][16][kLdK];
    __shared__ float out_tmp[8][16][16];

    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5, t = (int) blockIdx.y;
    int ln, lk;
    rows_at(lim, t, ln, lk);

    if (tid < kKTile) {
        const int gi = (int) blockIdx.x * kKTile + tid;
        int p = gi;
        if (gi >= n || (cand && gi >= lk * blk)) p = -1;
        else if (cand) p = cand[(size_t) t * cand_stride + gi / blk] * blk + gi % blk;
        s_row_idx[tid] = p < ln ? p : -1;
    }
    if (tid < heads) ws[tid] = w[(size_t) t * 64 + tid];

    // 8 warps x 4 heads = 32 heads: per-head power-of-2 max scale into FP16 Qh
    for (int hi = 0; hi < 4; ++hi) {
        const int h = warp * 4 + hi;
        const float4 v = *(const float4*) (q + ((size_t) t * heads + h) * HD + lane * 4);
        float a = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        for (int off = 16; off > 0; off >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, off));
        const int e = a > 0.0f ? (int) ((__float_as_uint(a) >> 23) & 0xffu) - 127 : 0;
        const float up = ldexpf(1.0f, 10 - e);
        __half* dst = &Qh[h][lane * 4];
        dst[0] = __float2half_rn(v.x * up);
        dst[1] = __float2half_rn(v.y * up);
        dst[2] = __float2half_rn(v.z * up);
        dst[3] = __float2half_rn(v.w * up);
        if (lane == 0) q_sc[h] = ldexpf(1.0f, e - 10);
    }
    __syncthreads();

    // Cooperative gather of 128 packed FP4p keys (17 uint32 each): 16 keys per pass x 8 passes
#pragma unroll 4
    for (int u = 0; u < 8; ++u) {
        const int row = u * 16 + (tid >> 4), col = tid & 15;
        const int ridx = s_row_idx[row];
        if (ridx >= 0) {
            const uint32_t* src = (const uint32_t*) (kc + (size_t) ridx * stride);
            keys_raw[row][col] = src[col];
            if (col == 0) keys_raw[row][16] = src[16];
        } else {
            keys_raw[row][col] = 0u;
            if (col == 0) keys_raw[row][16] = 0u;
        }
    }
    __syncthreads();

    const int k_base = warp * 16;
    const int kl = lane & 15, hg = lane >> 4;   // hg 0: heads 0..15, hg 1: heads 16..31
    const int my_ridx = s_row_idx[k_base + kl];
    const uint32_t my_scales = my_ridx >= 0 ? keys_raw[k_base + kl][16] : 0u;
    float acc[16];
#pragma unroll
    for (int h = 0; h < 16; ++h) acc[h] = 0.0f;

    union H8 {
        uint4 v;
        __half2 h[4];
    };
    const int u_key = lane >> 1, u_half = lane & 1;   // 2 lanes/key x 16 keys = 32 lanes
    const bool u_valid = s_row_idx[k_base + u_key] >= 0;

    for (int g = 0; g < 4; ++g) {
        const int c0 = g * 32;
        __half* kdst = &Kh[warp][u_key][u_half * 16];
        if (u_valid) {
            const uint32_t w0 = keys_raw[k_base + u_key][g * 4 + u_half * 2];
            const uint32_t w1 = keys_raw[k_base + u_key][g * 4 + u_half * 2 + 1];
            const uint32_t ws2[2] = {w0, w1};
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                H8 out8;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t b = ws2[p] >> (8 * j);
                    out8.h[j] = __floats2half2_rn(e2m1_val14(b) * 16384.0f, e2m1_val14(b >> 4) * 16384.0f);
                }
                *(uint4*) (kdst + 8 * p) = out8.v;
            }
        } else {
            *(uint4*) kdst = make_uint4(0u, 0u, 0u, 0u);
            *(uint4*) (kdst + 8) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncwarp();
        const float ks = ue8m0_val((my_scales >> (8 * g)) & 255u);
#pragma unroll
        for (int ht = 0; ht < 2; ++ht) {
            wm::fragment<wm::accumulator, 16, 16, 16, float> c;
            wm::fill_fragment(c, 0.0f);
#pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> a;
                wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> b;
                wm::load_matrix_sync(a, &Qh[ht * 16][c0 + kk], kLdQ);
                wm::load_matrix_sync(b, &Kh[warp][0][kk], kLdK);
                wm::mma_sync(c, a, b, c);
            }
            wm::store_matrix_sync(&out_tmp[warp][0][0], c, 16, wm::mem_row_major);
            __syncwarp();
            if (hg == ht) {
#pragma unroll
                for (int h = 0; h < 16; ++h) acc[h] = fmaf(out_tmp[warp][h][kl], ks, acc[h]);
            }
            __syncwarp();
        }
    }
    float s = 0.0f;
#pragma unroll
    for (int h = 0; h < 16; ++h) s += fmaxf(acc[h] * q_sc[hg * 16 + h], 0.0f) * ws[hg * 16 + h];
    s += __shfl_xor_sync(0xffffffffu, s, 16);
    if (hg == 0) {
        const int gi = (int) blockIdx.x * kKTile + k_base + kl;
        if (gi < n) out[(long long) t * out_stride + gi] = my_ridx >= 0 ? s : -INFINITY;
    }
#else
    (void) q, (void) w, (void) kc, (void) n, (void) cand, (void) cand_stride, (void) blk, (void) lim, (void) out,
        (void) out_stride;
#endif
}

// (Wave 6, TLLX_LIVE_index_v7=2) Volta native __dp4a INT8 indexer for kKvFp4p (heads=32, HD=128, 62.8 TOPS INT8 pipe).
// 128 threads/CTA: cooperatively gathers 128 packed FP4p keys (5 streaming vectors per key), loads Q quantized per 32-dim block
// to int8 [-64, +64] (4x finer than sdot4's [-16, +16]), decodes 2 nibbles/lookup via 512B SMEM pair_lut, and runs
// 32 heads x 8 __dp4a per group with 100% SMEM broadcast.  Wave 7: split 32 heads into 2x16-head passes so register
// count drops from 184 (12.5% occ) to <=96 (2-4 blocks/SM = 25-50% occ on Volta), bit-identical to v7=2!
// [cpu-test: index-v7
__device__ __forceinline__ void index_v7_lut(uint16_t* pair_lut, int tid) {
    static constexpr int8_t e2m1_i8[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    const int b0 = tid * 2, b1 = tid * 2 + 1;
    pair_lut[b0] = (uint16_t) (((uint32_t) (uint8_t) e2m1_i8[b0 & 15]) | (((uint32_t) (uint8_t) e2m1_i8[b0 >> 4]) << 8));
    pair_lut[b1] = (uint16_t) (((uint32_t) (uint8_t) e2m1_i8[b1 & 15]) | (((uint32_t) (uint8_t) e2m1_i8[b1 >> 4]) << 8));
}
__device__ __forceinline__ void index_v7_quant(const float* q, int t, int tid, int32_t* qs_i32, float* q_sc, bool clamp = false) {
    constexpr int heads = 32, NB = 4, HD = 128;
    const int g8 = tid >> 3, lane8 = tid & 7;
    for (int blk_id = g8; blk_id < heads * NB; blk_id += 16) {
        const int h = blk_id >> 2, b = blk_id & 3;
        const float4 v = *(const float4*) (q + ((size_t) t * heads + h) * HD + b * 32 + lane8 * 4);
        float a = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        for (int o = 4; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
        const bool nz = a >= 1.17549435e-38f;
        const int e = nz ? (int) ((__float_as_uint(a) >> 23) & 0xffu) - 127 : 0;
        const float sc = nz ? ldexpf(1.0f, clamp ? min(127, 5 - e) : 5 - e) : 0.0f;
        const uint32_t b0 = (uint8_t) (int8_t) __float2int_rn(v.x * sc);
        const uint32_t b1 = (uint8_t) (int8_t) __float2int_rn(v.y * sc);
        const uint32_t b2 = (uint8_t) (int8_t) __float2int_rn(v.z * sc);
        const uint32_t b3 = (uint8_t) (int8_t) __float2int_rn(v.w * sc);
        qs_i32[blk_id * 8 + lane8] = (int32_t) (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        if (lane8 == 0) q_sc[blk_id] = nz ? ldexpf(1.0f, clamp ? max(-126, e - 5) : e - 5) : 0.0f;
    }
}
__global__ void index_prequant_kernel(const float* q, IndexQ8* packed, bool clamp) {
    pdl_wait();
    pdl_trigger();
    const int t = blockIdx.x;
    index_v7_quant(q, t, threadIdx.x, packed[t].v, packed[t].scale, clamp);
}

// Keep the inline path as the reference and for callers without scratch.
template<bool Clamp = false>
__device__ __forceinline__ void index_load_query(const float* q, const IndexQ8* packed, int t, int tid,
                                                 int32_t* v, float* scale) {
    if (!packed) return index_v7_quant(q, t, tid, v, scale, Clamp);
#pragma unroll
    for (int i = tid; i < 1024; i += 128) v[i] = packed[t].v[i];
    scale[tid] = packed[t].scale[tid];
}

// Five adjacent lanes per aligned key. Preserve the odd shared pitch for dot products.
__device__ __forceinline__ void index_load_keys(const uint8_t* base, const int* gather, int first, int end,
                                                uint32_t keys[][17]) {
    static_assert(kv_row_bytes(kKvFp4p, 128) == 5 * sizeof(uint4));
#pragma unroll
    for (int i = threadIdx.x; i < 128 * 5; i += 128) {
        const int row = i / 5, col = i % 5;
        const int id = gather ? gather[row] : first + row;
        if (id < 0 || (!gather && id >= end)) continue;
        const uint4* src = (const uint4*) base + (size_t) id * 5 + col;
#if defined(DS4_CUDA_CPU) || defined(MAYA_USE_HIP)
        const uint4 v = *src;
#else
        const uint4 v = __ldcs(src);
#endif
        uint32_t* dst = keys[row] + col * 4;
        dst[0] = v.x;
        if (col < 4) dst[1] = v.y, dst[2] = v.z, dst[3] = v.w;
    }
}

__device__ __forceinline__ float index_v7_dot(const int32_t* qs_i32, const float* q_sc, const float* ws,
                                               const uint16_t* pair_lut, const uint32_t* key) {
    constexpr int NB = 4;
    const uint32_t my_scales = key[16];
    float s = 0.0f;
#pragma unroll 1
    for (int hb = 0; hb < 32; hb += 16) {
        float acc[16];
#pragma unroll
        for (int h = 0; h < 16; ++h) acc[h] = 0.0f;
#pragma unroll 1
        for (int b = 0; b < NB; ++b) {
            int32_t k_i32[8];
#pragma unroll
            for (int w_idx = 0; w_idx < 4; ++w_idx) {
                const uint32_t cw = key[b * 4 + w_idx];
                k_i32[w_idx * 2 + 0] = (int32_t) ((uint32_t) pair_lut[cw & 0xffu] | ((uint32_t) pair_lut[(cw >> 8) & 0xffu] << 16));
                k_i32[w_idx * 2 + 1] = (int32_t) ((uint32_t) pair_lut[(cw >> 16) & 0xffu] | ((uint32_t) pair_lut[cw >> 24] << 16));
            }
            const float ks = ue8m0_val((my_scales >> (8 * b)) & 0xffu) * 0.5f;
#pragma unroll
            for (int h = 0; h < 16; ++h) {
                const int hh = hb + h;
                const int32_t* qp = qs_i32 + (hh * NB + b) * 8;
                int32_t dot = __dp4a(qp[0], k_i32[0], 0);
                dot = __dp4a(qp[1], k_i32[1], dot);
                dot = __dp4a(qp[2], k_i32[2], dot);
                dot = __dp4a(qp[3], k_i32[3], dot);
                dot = __dp4a(qp[4], k_i32[4], dot);
                dot = __dp4a(qp[5], k_i32[5], dot);
                dot = __dp4a(qp[6], k_i32[6], dot);
                dot = __dp4a(qp[7], k_i32[7], dot);
                acc[h] = fmaf((float) dot, q_sc[hh * NB + b] * ks, acc[h]);
            }
        }
#pragma unroll
        for (int h = 0; h < 16; ++h) s += fmaxf(acc[h], 0.0f) * ws[hb + h];
    }
    return s;
}

__global__ void __launch_bounds__(128, 4) index_score_dp4a_v7_kernel(
    const float* __restrict__ q, const float* __restrict__ w, const uint8_t* __restrict__ kc, int n,
    const int* __restrict__ cand, int cand_stride, int blk, Rows lim, float* __restrict__ out, long long out_stride, const IndexQ8* packed) {
    pdl_wait();
    pdl_trigger();
    constexpr int kKTile = 128, heads = 32, NB = 4;
    __shared__ int s_row_idx[kKTile];
    __shared__ uint32_t keys_raw[kKTile][17];
    __shared__ int32_t qs_i32[heads * NB * 8];
    __shared__ float q_sc[heads * NB];
    __shared__ float ws[heads];
    __shared__ uint16_t pair_lut[256];

    const int tid = (int) threadIdx.x, t = (int) blockIdx.y;
    // Build 256-entry 2-nibble E2M1->2xint8 lookup table (2 entries per thread)
    index_v7_lut(pair_lut, tid);
    int ln, lk;
    rows_at(lim, t, ln, lk);
    {
        const int gi = (int) blockIdx.x * kKTile + tid;
        int p = gi;
        if (gi >= n || (cand && gi >= lk * blk)) p = -1;
        else if (cand) p = cand[(size_t) t * cand_stride + gi / blk] * blk + gi % blk;
        s_row_idx[tid] = p < ln ? p : -1;
    }
    if (tid < heads) ws[tid] = w[(size_t) t * 64 + tid];

    // Stage the prequantized query, or use the inline reference.
    index_load_query(q, packed, t, tid, qs_i32, q_sc);
    __syncthreads();

    index_load_keys(kc, s_row_idx, 0, n, keys_raw);
    __syncthreads();

    const int gi = (int) blockIdx.x * kKTile + tid;
    if (gi >= n) return;
    const int my_ridx = s_row_idx[tid];
    if (my_ridx < 0) {
        out[(long long) t * out_stride + gi] = -INFINITY;
        return;
    }
    const float s = index_v7_dot(qs_i32, q_sc, ws, pair_lut, keys_raw[tid]);
    out[(long long) t * out_stride + gi] = s;
}

// (Wave 9B, #59, TLLX_LIVE_index_v7=3) Register-only PRMT E2M1 decode (0 SMEM pair_lut bank conflicts) +
// single-pass key decode across all 32 heads (2x fewer key decodes vs v7=2) + IEEE exponent shift. Bit-identical to v7=2
// (index_v7_check proves it on the GPU, codeword by codeword, before the mode is taken).
// 0xff in byte i for a set sign bit of nibble i (bits 3, 7, 11, 15 of hw), one PRMT: its selectors' own top bit spreads
// a byte's sign over the byte.  __byte_perm cannot: it keeps the selectors' low three bits and copies the bytes
__device__ __forceinline__ uint32_t e2m1_sign_x4(uint32_t hw) {
    const uint32_t hi = hw << 4;
#if defined(__CUDA_ARCH__) && !defined(DS4_CUDA_CPU)
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, 40332;" : "=r"(r) : "r"(hw), "r"(hi));   // (0x9d8c)
    return r;
#else
    const uint64_t v = (uint64_t) hi << 32 | hw;   // (PTX's prmt.b32, as its manual writes it)
    uint32_t r = 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t sel = 0x9d8cu >> (4 * i) & 15u, b = (uint32_t) (v >> (8 * (sel & 7u))) & 255u;
        r |= (sel & 8u ? (b & 128u ? 255u : 0u) : b) << (8 * i);
    }
    return r;
#endif
}
__device__ __forceinline__ int32_t e2m1_prmt_x4(uint32_t hw) {
    const uint32_t sel = hw & 0x7777u;
    const uint32_t pos = __byte_perm(0x03020100u, 0x0c080604u, sel);
    const uint32_t neg = __byte_perm(0xfdfeff00u, 0xf4f8fafcu, sel);
    const uint32_t msk = e2m1_sign_x4(hw);
    return (int32_t) ((pos & ~msk) | (neg & msk));
}
// (index_v7_check) every codeword's four values
__global__ void index_codes_kernel(uint32_t* __restrict__ out) {
    pdl_wait();
    pdl_trigger();
    const uint32_t hw = blockIdx.x * blockDim.x + threadIdx.x;
    if (hw < 65536u) out[hw] = (uint32_t) e2m1_prmt_x4(hw);
}
__global__ void __launch_bounds__(128, 4) index_score_dp4a_v7_3_kernel(
    const float* __restrict__ q, const float* __restrict__ w, const uint8_t* __restrict__ kc, int n,
    const int* __restrict__ cand, int cand_stride, int blk, Rows lim, float* __restrict__ out, long long out_stride, const IndexQ8* packed) {
    pdl_wait();
    pdl_trigger();
    constexpr int kKTile = 128, heads = 32, NB = 4;
    __shared__ int s_row_idx[kKTile];
    __shared__ uint32_t keys_raw[kKTile][17];
    __shared__ int32_t qs_i32[heads * NB * 8];
    __shared__ float q_sc[heads * NB];
    __shared__ float ws[heads];

    const int tid = (int) threadIdx.x, t = (int) blockIdx.y;
    int ln, lk;
    rows_at(lim, t, ln, lk);
    {
        const int gi = (int) blockIdx.x * kKTile + tid;
        int p = gi;
        if (gi >= n || (cand && gi >= lk * blk)) p = -1;
        else if (cand) p = cand[(size_t) t * cand_stride + gi / blk] * blk + gi % blk;
        s_row_idx[tid] = p < ln ? p : -1;
    }
    if (tid < heads) ws[tid] = w[(size_t) t * 64 + tid];

    index_load_query<true>(q, packed, t, tid, qs_i32, q_sc);
    __syncthreads();

    index_load_keys(kc, s_row_idx, 0, n, keys_raw);
    __syncthreads();

    const int gi = (int) blockIdx.x * kKTile + tid;
    if (gi >= n) return;
    const int my_ridx = s_row_idx[tid];
    if (my_ridx < 0) {
        out[(long long) t * out_stride + gi] = -INFINITY;
        return;
    }
    const uint32_t my_scales = keys_raw[tid][16];
    float acc[32];
#pragma unroll
    for (int h = 0; h < 32; ++h) acc[h] = 0.0f;
#pragma unroll 1
    for (int b = 0; b < NB; ++b) {
        int32_t k_i32[8];
#pragma unroll
        for (int w_idx = 0; w_idx < 4; ++w_idx) {
            const uint32_t cw = keys_raw[tid][b * 4 + w_idx];
            k_i32[w_idx * 2 + 0] = e2m1_prmt_x4(cw & 0xffffu);
            k_i32[w_idx * 2 + 1] = e2m1_prmt_x4(cw >> 16);
        }
        const float ks = ue8m0_val((my_scales >> (8 * b)) & 0xffu) * 0.5f;
#pragma unroll
        for (int h = 0; h < 32; ++h) {
            const int32_t* qp = qs_i32 + (h * NB + b) * 8;
            int32_t dot = __dp4a(qp[0], k_i32[0], 0);
            dot = __dp4a(qp[1], k_i32[1], dot);
            dot = __dp4a(qp[2], k_i32[2], dot);
            dot = __dp4a(qp[3], k_i32[3], dot);
            dot = __dp4a(qp[4], k_i32[4], dot);
            dot = __dp4a(qp[5], k_i32[5], dot);
            dot = __dp4a(qp[6], k_i32[6], dot);
            dot = __dp4a(qp[7], k_i32[7], dot);
            acc[h] = fmaf((float) dot, q_sc[h * NB + b] * ks, acc[h]);
        }
    }
    float s = 0.0f;
#pragma unroll
    for (int h = 0; h < 32; ++h) s += fmaxf(acc[h], 0.0f) * ws[h];
    out[(long long) t * out_stride + gi] = s;
}
// cpu-test]
// [cpu-test: index-wide
// A query tile never spans two key arrays. Prefill has just one array and
// potentially many more than kWin queries, so its tile bounds are implicit.
struct IndexTiles {
    const uint8_t* base[kWin];
    uint8_t start[kWin], count[kWin];
};

// Pre-bias by 10 powers of two. Even 0.5 * 2^(10-23) is normal
// FP16. A zero scale is an unwritten group. Wider spreads use FP32.
__device__ __forceinline__ uint16_t index_aligned_half(unsigned code, int scale, int top) {
    const unsigned m = code & 7u, sign = (code & 8u) << 12;
    if (!m || !scale || top - scale > 23) return (uint16_t) sign;
    const unsigned mag = m == 1 ? 0x3800u : 0x3800u + (m << 9);
    return (uint16_t) (sign | (mag + ((10 + scale - top) * 1024)));
}

struct IndexQ32 { float v[32 * 128]; };


__device__ __forceinline__ float index_score_fp32(const IndexQ32& q, const float* ws, const uint32_t* key) {
    // Keep the scalar reference's eight consecutive products per word,
    // accumulating in dimension order; head weights also stay in order.
    float acc[32] = {};
#pragma unroll 2
    for (int c = 0; c < 128; c += 8) {
        const uint32_t cw = key[c / 8];
        const float ks = ue8m0_val((key[16] >> (8 * (c / 32))) & 255u);
        float kv[8];
#pragma unroll
        for (int x = 0; x < 8; ++x) kv[x] = e2m1_val14(cw >> (4 * x)) * 16384.0f * ks;
#pragma unroll
        for (int h = 0; h < 32; ++h) {
#pragma unroll
            for (int x = 0; x < 8; ++x) acc[h] += q.v[h * 128 + c + x] * kv[x];
        }
    }
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < 32; ++h) score += fmaxf(acc[h], 0.0f) * ws[h];
    return score;
}

#if !defined(MAYA_USE_HIP) && !defined(DS4_CUDA_CPU)
// Eight warps share 128 keys for up to 16 queries. Each warp owns 16
// consecutive keys. Only the completed K=128 result leaves the fragment.
__global__ void __launch_bounds__(256) index_v7_tc_kernel(
    const float* q, const float* w, const uint8_t* kc, IndexTiles tiles, int T, int qt, int n,
    const int* cand, int cand_stride, int blk, Rows lim, float* out, long long os) {
    pdl_wait();
    pdl_trigger();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    namespace wm = nvcuda::wmma;
    __shared__ __align__(32) __half keys[128][128], query[16][128];
    __shared__ __align__(32) float dot[8][16][16];
    __shared__ int rid[128], exponent[128];
    __shared__ float weight[32];
    constexpr size_t stride = kv_row_bytes(kKvFp4p, 128);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, y = blockIdx.y;
    const int first = kc ? y * qt : tiles.start[y], count = kc ? min(qt, T - first) : tiles.count[y];
    const uint8_t* base = kc ? kc : tiles.base[y];
    const int start = blockIdx.x * 128, idx = warp * 16 + (lane & 15);
    int widest = 0;
    for (int j = 0; j < count; ++j) {
        int ln, lk;
        rows_at(lim, first + j, ln, lk);
        widest = max(widest, ln);
    }
    for (int j = 0; j < count; ++j) {
        const int t = first + j;
        int ln, lk;
        rows_at(lim, t, ln, lk);
        const float* qr = q + (size_t) t * 4096;
        if (tid < 32) weight[tid] = w[(size_t) t * 64 + tid];
        if (!j || cand) {
            if (tid < 128) {
                const int i = start + tid;
                long long pos = i;
                if (cand) pos = i < n && i / blk < lk ?
                    (long long) cand[(size_t) t * cand_stride + i / blk] * blk + i % blk : -1;
                rid[tid] = i < n && pos >= 0 && pos < (cand ? ln : widest) ? (int) pos : -1;
            }
            __syncthreads();
#pragma unroll 2
            for (int u = 0; u < 8; ++u) {
                const int r = u * 16 + tid / 16, col = tid % 16;
                const int p = rid[r];
                const uint32_t* src = (const uint32_t*) (base + (size_t) max(p, 0) * stride);
                const unsigned sc = __shfl_sync(0xffffffffu, !col && p >= 0 ? src[16] : 0u, 0, 16);
                const unsigned word = p >= 0 ? src[col] : 0u;
                int top = 0, low = 255;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const int e = (sc >> (8 * g)) & 255;
                    top = max(top, e);
                    if (e) low = min(low, e);
                }
                if (!col) exponent[r] = top - low > 23 || top == 255 ? -1 : top;
                const int e = (sc >> (8 * (col / 4))) & 255;
                alignas(16) uint16_t packed[8];
#pragma unroll
                for (int v = 0; v < 8; ++v) packed[v] = index_aligned_half(word >> (4 * v), e, top);
                *(uint4*) &keys[r][col * 8] = *(const uint4*) packed;
            }
        }
        float score = 0.f;
#pragma unroll
        for (int group = 0; group < 2; ++group) {
#pragma unroll
            for (int i = tid; i < 16 * 128; i += 256)
                query[i / 128][i % 128] = __float2half_rn(qr[group * 2048 + i]);
            __syncthreads();
            wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
            wm::fill_fragment(acc, 0.f);
#pragma unroll
            for (int k = 0; k < 128; k += 16) {
                wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> a;
                wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> b;
                wm::load_matrix_sync(a, &query[0][k], 128);
                wm::load_matrix_sync(b, &keys[warp * 16][k], 128);
                wm::mma_sync(acc, a, b, acc);
            }
            wm::store_matrix_sync(&dot[warp][0][0], acc, 16, wm::mem_row_major);
            __syncwarp();
            if (lane < 16) {
                const int top = exponent[idx], p = rid[idx];
#pragma unroll 1
                for (int h = 0; h < 16; ++h) {
                    const int head = group * 16 + h;
                    float v = dot[warp][h][lane] * 0x1p-10f * ue8m0_val(max(top, 0));
                    if (top < 0 && p >= 0) {
                        const uint8_t* row = base + (size_t) p * stride;
                        v = 0.f;
#pragma unroll 1
                        for (int k = 0; k < 128; ++k) {
                            const unsigned code = row[k / 2] >> (4 * (k & 1));
                            v += qr[head * 128 + k] * (e2m1_val14(code) * 16384.f * ue8m0_val(row[64 + k / 32]));
                        }
                    }
                    score += fmaxf(v, 0.f) * weight[head];
                }
            }
            __syncthreads();
        }
        if (lane < 16 && start + idx < n)
            out[(long long) t * os + start + idx] = rid[idx] >= 0 && rid[idx] < ln ? score : -INFINITY;
        __syncthreads();
    }
#endif
}
#endif

template <bool DP, int QT = DP ? 4 : 2>
__global__ void __launch_bounds__(128, 2) index_score_wide_kernel(
    const float* __restrict__ q, const float* __restrict__ w, const uint8_t* kc, const IndexTiles tiles, int T, int n,
    const int* __restrict__ cand, int cand_stride, int blk, Rows lim, float* __restrict__ out, long long out_stride, const IndexQ8* packed) {
    pdl_wait();
    pdl_trigger();
    __shared__ std::conditional_t<DP, IndexQ8, IndexQ32> qs[QT];
    __shared__ float ws[QT][32];
    __shared__ uint16_t lut[DP ? 256 : 1];
    __shared__ uint32_t keys[128][17];  // 16 code words + scales; odd pitch avoids bank conflicts
    __shared__ int gather[128];
    const int tid = threadIdx.x, y = blockIdx.y;
    const int first = kc ? y * QT : tiles.start[y];
    const int count = kc ? min(QT, T - first) : tiles.count[y];
    const uint8_t* base = kc ? kc : tiles.base[y];
    if constexpr (DP) index_v7_lut(lut, tid);
    int widest = 0;
    for (int j = 0; j < count; ++j) {
        const int t = first + j;
        if constexpr (DP) index_load_query(q, packed, t, tid, qs[j].v, qs[j].scale);
        else {
#pragma unroll
            for (int h = 0; h < 32; ++h) qs[j].v[h * 128 + tid] = q[((size_t) t * 32 + h) * 128 + tid];
        }
        if (tid < 32) ws[j][tid] = w[(size_t) t * 64 + tid];
        int ln, lk;
        rows_at(lim, t, ln, lk);
        widest = max(widest, ln);
    }
    __syncthreads();

    // Several tiles per CTA amortize Q loads/quantization at long contexts.
    // No thread exits early, including the masked lanes of a partial tile.
    for (int tile = blockIdx.x; tile * 128 < n; tile += gridDim.x) {
        const int i = tile * 128 + tid;
        int previous = -1;
        for (int j = 0; j < count; ++j) {
            const int t = first + j;
            int ln, lk;
            rows_at(lim, t, ln, lk);
            int p = i;
            if (cand) {
                // A different candidate ordering may map the same column to
                // another key. Reuse only an identical, previously loaded row.
                p = -1;
                if (i < n && i / blk < lk) {
                    const int id = cand[(size_t) t * cand_stride + i / blk];
                    const long long pos = (long long) id * blk + i % blk;
                    if (pos >= 0 && pos < ln) p = (int) pos;
                }
                gather[tid] = p == previous ? -1 : p;
                previous = p;
                __syncthreads();
            }
            if (cand || j == 0) {
                index_load_keys(base, cand ? gather : nullptr, tile * 128, min(widest, n), keys);
                __syncthreads();
            }
            if (i < n) {
                float score = -INFINITY;
                if (p >= 0 && p < ln) {
                    if constexpr (DP) score = index_v7_dot(qs[j].v, qs[j].scale, ws[j], lut, keys[tid]);
                    else score = index_score_fp32(qs[j], ws[j], keys[tid]);
                }
                out[(long long) t * out_stride + i] = score;
            }
            if (cand || j + 1 == count) __syncthreads();  // readers done before next gather
        }
    }
}
// cpu-test]
#endif

// [cpu-test: index-ref
template <int HD, int KF>
__global__ void __launch_bounds__(kThreads) index_score_kernel(const float* __restrict__ q, const float* __restrict__ w,
                                                               const uint8_t* __restrict__ kc,
                                                               KeyRows k_rows, int use_rows, int heads,
                                                               int n,
                                                               const int* __restrict__ cand, int cand_stride, int blk,
                                                               Rows lim, float* __restrict__ out,
                                                               long long out_stride) {
    pdl_wait();
    pdl_trigger();
#if defined(DS4_CUDA_CPU)
    float* const qs = (float*) cuda_cpu::smem();
#else
    extern __shared__ float qs[];   // heads * HD, then heads weights
#endif
    const int t = blockIdx.y;
    const uint8_t* const kb = use_rows ? (const uint8_t*) k_rows.p[t] : kc;   // (#1743: a row's keys, by value)
    for (int i = threadIdx.x; i < heads * HD; i += blockDim.x) qs[i] = q[(size_t) t * heads * HD + i];
    for (int i = threadIdx.x; i < heads; i += blockDim.x) qs[heads * HD + i] = w[(size_t) t * 64 + i];
    __syncthreads();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float* o = out + (long long) t * out_stride;
    int ln, lk;
    rows_at(lim, t, ln, lk);
    int p = i;
    if (cand != nullptr) {
        if (i >= lk * blk) {
            o[i] = -INFINITY;
            return;
        }
        p = cand[(size_t) t * cand_stride + i / blk] * blk + i % blk;
    }
    if (p >= ln) {
        o[i] = -INFINITY;
        return;
    }
    const uint8_t* kr = kb + (size_t) p * kv_row_bytes(KF, HD);
    float acc[32];
#pragma unroll
    for (int h = 0; h < 32; ++h) acc[h] = 0.0f;
#pragma unroll 2
    for (int c = 0; c < HD; c += 8) {
        float kv[8];
        if (KF == kKvFp4p) {   // 8 codes in 4 bytes, the group's power-of-two scale: the values the finish rounded to
            const uint32_t cw = *(const uint32_t*) (kr + c / 2);
            const float ks = ue8m0_val(kr[HD / 2 + c / 32]);
#pragma unroll
            for (int x = 0; x < 8; ++x) kv[x] = e2m1_val14(cw >> (4 * x)) * 16384.0f * ks;   // (any 2^k: exact)
        } else {
            const uint4 raw = *(const uint4*) (kr + c * 2);
            const uint16_t* b = (const uint16_t*) &raw;
#pragma unroll
            for (int x = 0; x < 8; ++x) kv[x] = bf16f(b[x]);
        }
#pragma unroll
        for (int h = 0; h < 32; ++h) {
            if (h >= heads) break;
            const float* qh = qs + h * HD + c;
#pragma unroll
            for (int x = 0; x < 8; ++x) acc[h] += qh[x] * kv[x];
        }
    }
    float s = 0.0f;
#pragma unroll
    for (int h = 0; h < 32; ++h) {
        if (h >= heads) break;
        s += fmaxf(acc[h], 0.0f) * qs[heads * HD + h];
    }
    o[i] = s;
}
// cpu-test]

#if defined(MAYA_USE_HIP)
template <int HD>
__global__ void __launch_bounds__(kThreads) index_score_sdot4_kernel(
    const float* __restrict__ q, const float* __restrict__ w, const uint8_t* __restrict__ kc, int heads, int n,
    const int* __restrict__ cand, int cand_stride, int blk, Rows lim, float* __restrict__ out, long long out_stride) {
    pdl_wait();
    pdl_trigger();
    constexpr int NB = HD / 32;
    extern __shared__ int32_t sdot_smem[];   // qs_i32[heads * NB * 8], q_sc[heads * NB], ws[heads]
    int32_t* qs_i32 = sdot_smem;
    float* q_sc = (float*) (qs_i32 + heads * NB * 8);
    float* ws = q_sc + heads * NB;
    const int t = blockIdx.y;
    const int g8 = threadIdx.x >> 3, lane8 = threadIdx.x & 7;
    for (int blk_id = g8; blk_id < heads * NB; blk_id += (kThreads >> 3)) {
        const int h = blk_id / NB, b = blk_id % NB;
        const float4 v = *(const float4*) (q + ((size_t) t * heads + h) * HD + b * 32 + lane8 * 4);
        float a = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        for (int o = 4; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor(a, o));
        const bool nz = a >= 1.17549435e-38f;
        const int e = nz ? (int) ((__float_as_uint(a) >> 23) & 0xffu) - 126 : 0;
        const float sc = __int_as_float((127 + 4 - e) << 23);
        const uint32_t b0 = (uint8_t) (int8_t) __float2int_rn(v.x * sc);
        const uint32_t b1 = (uint8_t) (int8_t) __float2int_rn(v.y * sc);
        const uint32_t b2 = (uint8_t) (int8_t) __float2int_rn(v.z * sc);
        const uint32_t b3 = (uint8_t) (int8_t) __float2int_rn(v.w * sc);
        qs_i32[blk_id * 8 + lane8] = (int32_t) (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        if (lane8 == 0) q_sc[blk_id] = nz ? __int_as_float((127 + e - 4) << 23) : 0.0f;
    }
    if (threadIdx.x < heads) ws[threadIdx.x] = w[(size_t) t * 64 + threadIdx.x];
    __syncthreads();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float* o = out + (long long) t * out_stride;
    int ln, lk;
    rows_at(lim, t, ln, lk);
    int p = i;
    if (cand != nullptr) {
        if (i >= lk * blk) {
            o[i] = -INFINITY;
            return;
        }
        p = cand[(size_t) t * cand_stride + i / blk] * blk + i % blk;
    }
    if (p >= ln) {
        o[i] = -INFINITY;
        return;
    }
    const uint8_t* kr = kc + (size_t) p * kv_row_bytes(kKvFp4p, HD);
    float acc[32];
#pragma unroll
    for (int h = 0; h < 32; ++h) acc[h] = 0.0f;
    static constexpr int8_t e2m1_lut[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        const uint4 kw = *(const uint4*) (kr + b * 16);
        const uint32_t words[4] = {kw.x, kw.y, kw.z, kw.w};
        int32_t k_i32[8];
#pragma unroll
        for (int w_idx = 0; w_idx < 4; ++w_idx) {
            const uint32_t cw = words[w_idx];
            k_i32[w_idx * 2 + 0] = (int32_t) (
                ((uint32_t) (uint8_t) e2m1_lut[cw & 15u]) |
                (((uint32_t) (uint8_t) e2m1_lut[(cw >> 4) & 15u]) << 8) |
                (((uint32_t) (uint8_t) e2m1_lut[(cw >> 8) & 15u]) << 16) |
                (((uint32_t) (uint8_t) e2m1_lut[(cw >> 12) & 15u]) << 24));
            k_i32[w_idx * 2 + 1] = (int32_t) (
                ((uint32_t) (uint8_t) e2m1_lut[(cw >> 16) & 15u]) |
                (((uint32_t) (uint8_t) e2m1_lut[(cw >> 20) & 15u]) << 8) |
                (((uint32_t) (uint8_t) e2m1_lut[(cw >> 24) & 15u]) << 16) |
                (((uint32_t) (uint8_t) e2m1_lut[(cw >> 28) & 15u]) << 24));
        }
        const float ks = ue8m0_val(kr[HD / 2 + b]) * 0.5f;
#pragma unroll
        for (int h = 0; h < 32; ++h) {
            if (h >= heads) break;
            const int32_t* qp = qs_i32 + (h * NB + b) * 8;
            int32_t dot = 0;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
#if defined(__gfx906__)
                dot = __builtin_amdgcn_sdot4(qp[u], k_i32[u], dot, false);
#else
                const int32_t qa = qp[u], kb = k_i32[u];
                dot += (int32_t) (int8_t) (qa) * (int32_t) (int8_t) (kb) +
                       (int32_t) (int8_t) (qa >> 8) * (int32_t) (int8_t) (kb >> 8) +
                       (int32_t) (int8_t) (qa >> 16) * (int32_t) (int8_t) (kb >> 16) +
                       (int32_t) (int8_t) (qa >> 24) * (int32_t) (int8_t) (kb >> 24);
#endif
            }
            acc[h] += (float) dot * (q_sc[h * NB + b] * ks);
        }
    }
    float s = 0.0f;
#pragma unroll
    for (int h = 0; h < 32; ++h) {
        if (h >= heads) break;
        s += fmaxf(acc[h], 0.0f) * ws[h];
    }
    o[i] = s;
}
#endif

__device__ __forceinline__ uint32_t ord_key(float f) {
    const uint32_t b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// a block's selection over a sequence of n keys (key(i)): the k-th largest by four 8-bit radix passes, then everything
// above it and the first of its ties - placed by a block-wide scan in sequence order (not by atomics: the same rows, in
// the same order, run after run - the sparse attention sums them in that order).  emit(slot, i) takes pick i to its
// slot: LAYOUT 0 (the indexer's) the ones above the k-th in order, then its ties in order; LAYOUT 1 the picks as one run
// in sequence order (a row segment's candidates for topk_merge).  k < n; returns the k-th key
template <int LAYOUT, class Key, class Emit>
__device__ __forceinline__ uint32_t topk_block(int n, int k, Key key, Emit emit) {
    __shared__ unsigned hist[256];
    __shared__ uint32_t prefix_s, mask_s;
    __shared__ int remaining_s;
    __shared__ int warp_gt[32], warp_eq[32], warp_sel[32];
    __shared__ int base_gt, base_eq, base_sel;
    if (threadIdx.x == 0) {
        prefix_s = 0u;
        mask_s = 0u;
        remaining_s = k;
        base_gt = 0;
        base_eq = 0;
        base_sel = 0;
    }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0u;
        __syncthreads();
        const uint32_t prefix = prefix_s, mask = mask_s;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const uint32_t u = key(i);
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 0xffu], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            const int rem = remaining_s;
            int cum = 0;
            for (int d = 255; d >= 0; --d) {
                const int h = (int) hist[d];
                if (cum + h >= rem) {
                    prefix_s = prefix | ((uint32_t) d << shift);
                    mask_s = mask | (0xffu << shift);
                    remaining_s = rem - cum;
                    break;
                }
                cum += h;
            }
        }
        __syncthreads();
    }
    const uint32_t thr = prefix_s;
    const int remaining = remaining_s;
    const int n_gt = k - remaining;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, nw = (int) blockDim.x >> 5;
    for (int i0 = 0; i0 < n; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        const uint32_t u = i < n ? key(i) : 0u;
        const bool gt = i < n && u > thr, eq = i < n && u == thr;
        const unsigned mg = __ballot_sync(0xffffffffu, gt), me = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) {
            warp_gt[wp] = __popc(mg);
            warp_eq[wp] = __popc(me);
        }
        __syncthreads();
        int bg = base_gt, be = base_eq, tg = 0, te = 0;
        for (int w = 0; w < nw; ++w) {
            if (w < wp) {
                bg += warp_gt[w];
                be += warp_eq[w];
            }
            tg += warp_gt[w];
            te += warp_eq[w];
        }
        const unsigned below = (1u << lane) - 1u;
        const int e = be + __popc(me & below);   // (this one's place among the ties)
        if constexpr (LAYOUT == 0) {
            int slot = -1;
            if (gt) slot = bg + __popc(mg & below);
            else if (eq && e < remaining) slot = n_gt + e;
            if (slot >= 0) emit(slot, i);
            __syncthreads();
        } else {
            const bool sel = gt || (eq && e < remaining);
            const unsigned ms = __ballot_sync(0xffffffffu, sel);
            if (lane == 0) warp_sel[wp] = __popc(ms);
            __syncthreads();
            int bs = base_sel, ts = 0;
            for (int w = 0; w < nw; ++w) {
                if (w < wp) bs += warp_sel[w];
                ts += warp_sel[w];
            }
            if (sel) emit(bs + __popc(ms & below), i);
            __syncthreads();
            if (threadIdx.x == 0) base_sel += ts;
        }
        if (threadIdx.x == 0) {
            base_gt += tg;
            base_eq += te;
        }
        __syncthreads();
    }
    return thr;
}

// Maintain a stable list of source positions. After compaction the first k
// already contain enough ties at the floor, so only strictly larger keys enter.
// A dense/adversarial row falls back to the full radix scan after two refills.
__global__ void __launch_bounds__(1024) rolling_topk15(const float* vals, long long stride, Rows r,
                                                       const int* cand, int cand_stride, int blk,
                                                       int* out, int out_stride) {
    pdl_wait();
    pdl_trigger();
    constexpr int cap = 6144, max_k = 2048;
    __shared__ int ids[cap], kept[max_k], counts[32], size;
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int n, k;
    rows_at(r, t, n, k);
    if (n <= 0 || k <= 0) return;
    vals += (long long) t * stride;
    out += (size_t) t * out_stride;
    const int* cd = cand ? cand + (size_t) t * cand_stride : nullptr;
    auto emit = [&](int slot, int i) { out[slot] = cd ? cd[i / blk] * blk + i % blk : i; };
    if (n <= k) {
        for (int i = tid; i < n; i += blockDim.x) emit(i, i);
        return;
    }
    auto full = [&] { topk_block<0>(n, k, [&](int i) { return ord_key(vals[i]); }, emit); };
    if (n < 16384 || k > max_k) { full(); return; }
    for (int i = tid; i < cap; i += blockDim.x) ids[i] = i;
    if (!tid) size = cap;
    __syncthreads();
    auto key = [&](int i) { return ord_key(vals[ids[i]]); };
    uint32_t floor = 0;
    int rounds = 0;
    for (int start = cap; start < n; start += blockDim.x) {
        if (size > cap - (int) blockDim.x) {
            if (++rounds > 2) { full(); return; }
            floor = topk_block<1>(size, k, key, [&](int slot, int i) { kept[slot] = ids[i]; });
            __syncthreads();
            for (int i = tid; i < k; i += blockDim.x) ids[i] = kept[i];
            if (!tid) size = k;
            __syncthreads();
        }
        const int i = start + tid;
        const unsigned mask = __ballot_sync(0xffffffffu, i < n && ord_key(vals[i]) > floor);
        if (!lane) counts[warp] = __popc(mask);
        __syncthreads();
        if (!warp) {
            const int v = counts[lane];
            int scan = v;
            for (int offset = 1; offset < 32; offset <<= 1) {
                const int x = __shfl_up_sync(0xffffffffu, scan, offset);
                if (lane >= offset) scan += x;
            }
            const int base = size;
            __syncwarp();
            counts[lane] = base + scan - v;
            if (lane == 31) size = base + scan;
        }
        __syncthreads();
        if (mask & (1u << lane)) ids[counts[warp] + __popc(mask & ((1u << lane) - 1))] = i;
        __syncthreads();
    }
    // Even when size == k the baseline emits strictly-greater keys before ties.
    topk_block<0>(size, k, key, [&](int slot, int i) { emit(slot, ids[i]); });
}

// a block a row: the k-th largest key by four 8-bit radix passes, then everything above it and enough of its ties
__global__ void __launch_bounds__(1024) topk_kernel(const float* __restrict__ vals, long long stride, Rows r,
                                                    const int* __restrict__ cand, int cand_stride, int blk,
                                                    int* __restrict__ out, int out_stride) {
    pdl_wait();
    pdl_trigger();
    __shared__ unsigned hist[256];
    __shared__ uint32_t prefix_s, mask_s;
    __shared__ int remaining_s;
    __shared__ int cnt_gt, cnt_eq;
    const int t = blockIdx.x;
    int n, k;
    rows_at(r, t, n, k);
    vals += (long long) t * stride;
    out += (size_t) t * out_stride;
    const int* cd = cand != nullptr ? cand + (size_t) t * cand_stride : nullptr;
    if (n <= 0) return;
    if (k >= n) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = cd != nullptr ? cd[i / blk] * blk + i % blk : i;
        return;
    }
    if (threadIdx.x == 0) {
        prefix_s = 0u;
        mask_s = 0u;
        remaining_s = k;
        cnt_gt = 0;
        cnt_eq = 0;
    }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0u;
        __syncthreads();
        const uint32_t prefix = prefix_s, mask = mask_s;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const uint32_t u = ord_key(vals[i]);
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 0xffu], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            const int rem = remaining_s;
            int cum = 0;
            for (int d = 255; d >= 0; --d) {
                const int h = (int) hist[d];
                if (cum + h >= rem) {
                    prefix_s = prefix | ((uint32_t) d << shift);
                    mask_s = mask | (0xffu << shift);
                    remaining_s = rem - cum;
                    break;
                }
                cum += h;
            }
        }
        __syncthreads();
    }
    const uint32_t thr = prefix_s;
    const int remaining = remaining_s;
    const int n_gt = k - remaining;
    // the picks in index order (a scan a pass of 1024 values), so the attention sums them in the same order every run
    // and the ties kept are the lowest positions
    __shared__ int wgt[32], weq[32];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const unsigned below = (1u << lane) - 1u;
    for (int i0 = 0; i0 < n; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        const uint32_t u = i < n ? ord_key(vals[i]) : 0u;
        const bool gt = i < n && u > thr, eq = i < n && u == thr;
        const unsigned bg = __ballot_sync(0xffffffffu, gt), be = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) {
            wgt[wid] = __popc(bg);
            weq[wid] = __popc(be);
        }
        __syncthreads();
        if (wid == 0) {
            const int g0 = lane < nw ? wgt[lane] : 0, e0 = lane < nw ? weq[lane] : 0;
            int gs = g0, es = e0;
            for (int o = 1; o < 32; o <<= 1) {
                const int a = __shfl_up_sync(0xffffffffu, gs, o), b = __shfl_up_sync(0xffffffffu, es, o);
                if (lane >= o) {
                    gs += a;
                    es += b;
                }
            }
            if (lane < nw) {
                wgt[lane] = cnt_gt + gs - g0;
                weq[lane] = cnt_eq + es - e0;
            }
            __syncwarp();
            if (lane == 31) {
                cnt_gt += gs;
                cnt_eq += es;
            }
        }
        __syncthreads();
        int slot = -1;
        if (gt) slot = wgt[wid] + __popc(bg & below);
        else if (eq) {
            const int e = weq[wid] + __popc(be & below);
            if (e < remaining) slot = n_gt + e;
        }
        if (slot >= 0) out[slot] = cd != nullptr ? cd[i / blk] * blk + i % blk : i;
        __syncthreads();
    }
}

// a few rows of many positions (a decode window's): each row in P segments, a block each - its own top k, in position
// order (every one of the row's picks in it is among them: fewer than k of the row's lie above the row's k-th value,
// and its ties there are the segment's first) - then a block a row over the segments' runs, in position order too: the
// picks and the order topk_kernel gives, a row's passes spread over P blocks instead of one
__global__ void __launch_bounds__(1024) topk_seg_kernel(const float* __restrict__ vals, long long stride, Rows r, int P,
                                                        int K, float* __restrict__ sv, int* __restrict__ si,
                                                        int* __restrict__ sn, uint32_t* __restrict__ sk) {
    pdl_wait();
    pdl_trigger();
    const int p = blockIdx.x, t = blockIdx.y;
    int n, k;
    rows_at(r, t, n, k);
    if (n <= 0 || k >= n) return;   // (the merge takes the whole row)
    vals += (long long) t * stride;
    const int S = (n + P - 1) / P, lo = p * S, ns = max(0, min(n, lo + S) - lo);
    float* cv = sv + ((size_t) t * P + p) * K;
    int* ci = si + ((size_t) t * P + p) * K;
    if (ns <= k) {   // (all of it: no floor)
        for (int i = threadIdx.x; i < ns; i += blockDim.x) cv[i] = vals[lo + i], ci[i] = lo + i;
        if (threadIdx.x == 0) sn[t * P + p] = ns, sk[t * P + p] = 0u;
        return;
    }
    const uint32_t kth = topk_block<1>(ns, k, [&](int i) { return ord_key(vals[lo + i]); },
                                       [&](int slot, int i) { cv[slot] = vals[lo + i], ci[slot] = lo + i; });
    if (threadIdx.x == 0) sn[t * P + p] = k, sk[t * P + p] = kth;   // (the row's k-th is at least the segment's)
}
// the merge: only the segments' picks at or above the largest segment's k-th (the row's k-th is at least that) - into
// shared memory in position order, then topk_block over them (all of the candidates when more than kMergeCap pass: with
// 16K-position segments ~3% of a row pass, 8192 of them past 256K positions).  The cap a device takes leaves 4 KB of
// its shared memory a block for the kernel's own (~2 KB: its offsets, topk_block's histogram): 64 KB a block (AMD,
// Turing) gives 7680, 96 KB+ the full 8192 - 8192 x 8 bytes on a 64 KB device failed the launch ("invalid argument"
// from 32,768 positions on, the first rows long enough for the segments).  A smaller cap only sends rows with more
// candidates to the all-candidates way: the same picks.
constexpr int kMergeCap = 8192;
__global__ void __launch_bounds__(1024) topk_merge_kernel(Rows r, int P, int K, const float* __restrict__ sv,
                                                          const int* __restrict__ si, const int* __restrict__ sn,
                                                          const uint32_t* __restrict__ sk, const int* __restrict__ cand,
                                                          int cand_stride, int blk, int* __restrict__ out,
                                                          int out_stride, int cap) {
    pdl_wait();
    pdl_trigger();
    __shared__ int off[kTopkSegMax + 1];
    __shared__ uint32_t floor_s;
    extern __shared__ __align__(16) uint8_t merge_smem[];   // [cap] values, then [cap] positions
    float* mv = (float*) merge_smem;
    int* mi = (int*) (merge_smem + (size_t) cap * 4);
    __shared__ int warp_n[32], base_n;
    const int t = blockIdx.x;
    int n, k;
    rows_at(r, t, n, k);
    out += (size_t) t * out_stride;
    const int* cd = cand != nullptr ? cand + (size_t) t * cand_stride : nullptr;
    if (n <= 0) return;
    if (k >= n) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = cd != nullptr ? cd[i / blk] * blk + i % blk : i;
        return;
    }
    if (threadIdx.x == 0) {
        off[0] = 0;
        uint32_t f = 0u;
        for (int p = 0; p < P; ++p) {
            off[p + 1] = off[p] + sn[t * P + p];
            f = max(f, sk[t * P + p]);
        }
        floor_s = f;
        base_n = 0;
    }
    __syncthreads();
    const float* cv = sv + (size_t) t * P * K;
    const int* ci = si + (size_t) t * P * K;
    const uint32_t fl = floor_s;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, nw = (int) blockDim.x >> 5;
    bool fits = true;
    for (int p = 0; p < P && fits; ++p) {   // (each segment's run in order, the passing ones packed in order)
        const int c = off[p + 1] - off[p];
        for (int j0 = 0; j0 < c; j0 += blockDim.x) {
            const int j = j0 + threadIdx.x;
            const float x = j < c ? cv[(size_t) p * K + j] : 0.0f;
            const bool keep = j < c && ord_key(x) >= fl;
            const unsigned m = __ballot_sync(0xffffffffu, keep);
            if (lane == 0) warp_n[wp] = __popc(m);
            __syncthreads();
            int b = base_n, tot = 0;
            for (int w = 0; w < nw; ++w) {
                if (w < wp) b += warp_n[w];
                tot += warp_n[w];
            }
            const int at = b + __popc(m & ((1u << lane) - 1u));
            if (keep && at < cap) mv[at] = x, mi[at] = ci[(size_t) p * K + j];
            __syncthreads();
            if (threadIdx.x == 0) base_n += tot;
            __syncthreads();
            if (base_n > cap) {
                fits = false;
                break;
            }
        }
    }
    if (fits) {
        topk_block<0>(base_n, k, [&](int i) { return ord_key(mv[i]); }, [&](int slot, int i) {
            const int x = mi[i];
            out[slot] = cd != nullptr ? cd[x / blk] * blk + x % blk : x;
        });
        return;
    }
    auto at = [&](int i) {   // (all of them: candidate i in segment p's run, from off[p])
        int lo = 0, hi = P;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (off[mid] <= i) lo = mid;
            else hi = mid;
        }
        return (size_t) lo * K + (i - off[lo]);
    };
    topk_block<0>(off[P], k, [&](int i) { return ord_key(cv[at(i)]); }, [&](int slot, int i) {
        const int x = ci[at(i)];
        out[slot] = cd != nullptr ? cd[x / blk] * blk + x % blk : x;
    });
}

// [cpu-test: block-max
__global__ void block_max_kernel(const float* __restrict__ score, long long stride, Rows r, int blk,
                                 float* __restrict__ bm, long long bm_stride) {
    pdl_wait();
    pdl_trigger();
    const int b = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, t = blockIdx.y;
    const int lane = threadIdx.x & 31;
    int n, k_;
    rows_at(r, t, n, k_);
    if (b * blk >= n) return;
    const float* p = score + (long long) t * stride + b * blk;
    const int count = min(blk, n - b * blk);
    float m = -INFINITY;
    const int vec = ((uintptr_t) p & 15) ? 0 : count / 4;
    for (int i = lane; i < vec; i += 32) {
        const float4 v = ((const float4*) p)[i];
        m = fmaxf(m, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }
    for (int i = vec * 4 + lane; i < count; i += 32) m = fmaxf(m, p[i]);
    for (int i = 16; i; i >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, i));
    if (lane == 0) bm[(long long) t * bm_stride + b] = b == (n - 1) / blk ? INFINITY : m;
}
// cpu-test]

// ---------------------------------------------------------------- sparse attention, a block a (head, query)
constexpr int kAttTile = 64;

// kContig: query t's selected rows are ckv's rows t * sel_stride .. (the scratch of rows decoded once a query) - read
// without sel, a warp's rows of a tile loaded kPre at a time before their dots (0: as the BF16 kernel); the
// arithmetic the same.  kFin (DS4_FIN_FOLD): the block then applies finish_kernel<false>'s code to its own output
// vector (fin)
template <bool kContig, int kPre = 0, bool kFin = false>
__global__ void __launch_bounds__(kThreads) sparse_attn_kernel(const float* __restrict__ q,
                                                               const uint16_t* __restrict__ win,
                                                               const uint16_t* __restrict__ ckv,
                                                               const int* __restrict__ sel, int sel_stride,
                                                               AttnRows ar, const float* __restrict__ sink, int heads,
                                                               int d, float scale, float* __restrict__ out,
                                                               Finish fin = Finish()) {
    pdl_wait();
    pdl_trigger();
    // d == 512: a thread owns 2 output values, a lane 16 of a row's dot
    const int h = blockIdx.x, t = blockIdx.y;
    int n_win, n_sel, w0;
    if (ar.gen) {
        const long long ta = ar.t0 + t, pa = ar.p0 + ta;
        const long long first = max((long long) ar.win - ar.p0 + ar.lo, ta + 1);   // the window buffer row of max(ar.lo, pa - win + 1)
        w0 = (int) first;
        n_win = (int) (ar.win + ta - first + 1);
        n_sel = ar.R > 0 ? (int) min((long long) ar.kcap, (pa + 1) / ar.R) : 0;
    } else {
        n_win = ar.nwin[t], n_sel = ar.nsel[t], w0 = ar.win0[t];
    }
    const uint16_t* wbase = win + (size_t) w0 * d;
    const int* sl = sel + (size_t) t * sel_stride;
    __shared__ float qs[512];
    __shared__ float sc[kAttTile];
    __shared__ const uint16_t* rows[kAttTile];
    __shared__ float m_run_s, tile_scale_s, den_s;
    for (int i = threadIdx.x; i < d; i += blockDim.x) qs[i] = q[((size_t) t * heads + h) * d + i];
    if (threadIdx.x == 0) {
        m_run_s = -1e30f;
        den_s = 0.0f;
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    float o0 = 0.0f, o1 = 0.0f;
    const int total = n_win + n_sel;
    for (int t0 = 0; t0 < total; t0 += kAttTile) {
        const int nt = min(kAttTile, total - t0);
        if (threadIdx.x < nt) {
            const int j = t0 + threadIdx.x;
            rows[threadIdx.x] = j < n_win ? wbase + (size_t) j * d
                                          : ckv + (kContig ? (size_t) t * sel_stride + (j - n_win) : (size_t) sl[j - n_win]) * d;
        }
        __syncthreads();
        if (kContig && kPre > 0) {   // the warp's rows of the tile (wp, wp + 8, ..), kPre loads at a time, then dots
#pragma unroll
            for (int k0 = 0; k0 < kAttTile / 8; k0 += (kPre > 0 ? kPre : 1)) {
                uint4 ra[kPre > 0 ? kPre : 1], rb[kPre > 0 ? kPre : 1];
#pragma unroll
                for (int k = 0; k < kPre; ++k) {
                    const int jj = wp + 8 * (k0 + k);
                    if (jj < nt) {
                        ra[k] = *(const uint4*) (rows[jj] + lane * 16);
                        rb[k] = *(const uint4*) (rows[jj] + lane * 16 + 8);
                    }
                }
#pragma unroll
                for (int k = 0; k < kPre; ++k) {
                    const int jj = wp + 8 * (k0 + k);
                    if (jj < nt) {
                        const uint16_t* pa = (const uint16_t*) &ra[k];
                        const uint16_t* pb = (const uint16_t*) &rb[k];
                        float s = 0.0f;
#pragma unroll
                        for (int x = 0; x < 8; ++x) s += qs[lane * 16 + x] * bf16f(pa[x]);
#pragma unroll
                        for (int x = 0; x < 8; ++x) s += qs[lane * 16 + 8 + x] * bf16f(pb[x]);
                        s = warp_sum(s);
                        if (lane == 0) sc[jj] = s * scale;
                    }
                }
            }
        } else
            for (int jj = wp; jj < nt; jj += kThreads / 32) {
                const uint16_t* rr = rows[jj];
                const uint4 a = *(const uint4*) (rr + lane * 16);
                const uint4 b = *(const uint4*) (rr + lane * 16 + 8);
                const uint16_t* pa = (const uint16_t*) &a;
                const uint16_t* pb = (const uint16_t*) &b;
                float s = 0.0f;
#pragma unroll
                for (int x = 0; x < 8; ++x) s += qs[lane * 16 + x] * bf16f(pa[x]);
#pragma unroll
                for (int x = 0; x < 8; ++x) s += qs[lane * 16 + 8 + x] * bf16f(pb[x]);
                s = warp_sum(s);
                if (lane == 0) sc[jj] = s * scale;
            }
        __syncthreads();
        if (wp == 0) {
            float m = -INFINITY;
            for (int j = lane; j < nt; j += 32) m = fmaxf(m, sc[j]);
            m = warp_max(m);
            const float m_old = m_run_s;
            const float m_new = fmaxf(m_old, m);
            float s = 0.0f;
            for (int j = lane; j < nt; j += 32) {
                const float p = expf(sc[j] - m_new);
                sc[j] = p;
                s += p;
            }
            s = warp_sum(s);
            __syncwarp();
            if (lane == 0) {
                tile_scale_s = expf(m_old - m_new);
                den_s = den_s * tile_scale_s + s;
                m_run_s = m_new;
            }
        }
        __syncthreads();
        const float cs = tile_scale_s;
        o0 *= cs;
        o1 *= cs;
        const int c = threadIdx.x * 2;
        if (kContig && kPre > 0) {   // (eight rows' loads at once)
#pragma unroll 8
            for (int j = 0; j < nt; ++j) {
                const uint32_t pr = *(const uint32_t*) (rows[j] + c);
                o0 += sc[j] * bf16f((uint16_t) (pr & 0xffffu));
                o1 += sc[j] * bf16f((uint16_t) (pr >> 16));
            }
        } else
            for (int j = 0; j < nt; ++j) {
                const uint32_t pr = *(const uint32_t*) (rows[j] + c);
                o0 += sc[j] * bf16f((uint16_t) (pr & 0xffffu));
                o1 += sc[j] * bf16f((uint16_t) (pr >> 16));
            }
        __syncthreads();
    }
    const float den = den_s + expf(sink[h] - m_run_s);
    const int c = threadIdx.x * 2;
    float* ov = out + ((size_t) t * heads + h) * d;
    ov[c] = o0 / den;
    ov[c + 1] = o1 / den;
    if (kFin) {   // (DS4_FIN_FOLD) the output vector's finish here: finish_kernel<false>'s vector v = t heads + h
        __syncthreads();
        const long long v = (long long) t * heads + h;
        finish_vec<false, 2>(ov, d, fin, fin.rd > 0 ? fin.pos + (int) (v / fin.vpp) * fin.pos_step : 0,   // (d 512:
                             fin.dst != nullptr ? fin.dst + v * fin.dst_stride : nullptr, v);              //  sparse_attn)
    }
}

// ---------------------------------------------------------------- sparse attention over the packed compressed rows
// G heads of one query a block (8 / G warps a head): each pass stages 16 of a tile's rows in shared memory as BF16
// (the window's rows as they are; the packed rows decoded - exact in BF16), once for all G heads, through one 16-byte
// load a thread.  Each head's arithmetic is sparse_attn_kernel's, operation for operation: its tiles of 64 rows, its
// dots by a warp's lanes (16 values each, in order) and the same butterfly, its softmax by one warp the same way, each
// output value's weighted sum by the same thread in row order - the same bits for any G.
constexpr int kStage = 16;   // rows a pass stages (a thread: 32 values of one)

// values part * 32 .. + 32 of a packed compressed row (kKvFp4, 512 values) as BF16 into dst[0 .. 4) (exact: the
// values are E2M1 times an E4M3 scale)
__device__ __forceinline__ void unpack32(const uint8_t* rr, int part, uint4* dst) {
    const uint4 cw = *(const uint4*) (rr + part * 16);   // 32 codes, two scale groups
    const float k0 = e4m3_value(rr[256 + part * 2]) * 16384.0f, k1 = e4m3_value(rr[256 + part * 2 + 1]) * 16384.0f;
    const uint32_t wv[4] = {cw.x, cw.y, cw.z, cw.w};
    uint32_t o[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {   // values 2i, 2i + 1 (the low and the high nibble of byte i)
        const uint32_t b = wv[i >> 2] >> (8 * (i & 3));
        const float ks = i < 8 ? k0 : k1;
        const float lo = e2m1_val14(b) * ks, hi = e2m1_val14(b >> 4) * ks;   // (exact: their BF16 bits)
        o[i] = (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xffff0000u);
    }
    dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
    dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
    dst[2] = make_uint4(o[8], o[9], o[10], o[11]);
    dst[3] = make_uint4(o[12], o[13], o[14], o[15]);
}
// unpack32's dst[k] alone (values part * 32 + k * 8 .. + 8) from its 4 code bytes cw = rr[part * 16 + k * 4 ..] and
// its scale byte sb = rr[256 + part * 2 + k / 2]: the same values, bit for bit
__device__ __forceinline__ uint4 unpack8(uint32_t cw, uint32_t sb) {
    const float ks = e4m3_value((uint8_t) sb) * 16384.0f;
    uint32_t o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t b = cw >> (8 * i);
        const float lo = e2m1_val14(b) * ks, hi = e2m1_val14(b >> 4) * ks;
        o[i] = (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xffff0000u);
    }
    return make_uint4(o[0], o[1], o[2], o[3]);
}

// a few queries' attention (a decode step, a short window): the rows each query selects decoded once to BF16 rows -
// out[t * cap + i] = ckv[sel[t][i]] for i < the query's n_sel - for the BF16 kernel reading them in place (once a
// query, not once a head)
__global__ void __launch_bounds__(kThreads) unpack_sel_kernel(const uint8_t* __restrict__ ckv,
                                                              const int* __restrict__ sel, int sel_stride, AttnRows ar,
                                                              int cap, uint16_t* __restrict__ out) {
    pdl_wait();
    pdl_trigger();
    const int t = blockIdx.y, i = blockIdx.x * kStage + (int) (threadIdx.x >> 4), part = threadIdx.x & 15;
    int n_sel;
    if (ar.gen) {
        const long long pa = ar.p0 + ar.t0 + t;
        n_sel = ar.R > 0 ? (int) min((long long) ar.kcap, (pa + 1) / ar.R) : 0;
    } else {
        n_sel = ar.nsel[t];
    }
    if (i >= n_sel) return;
    const size_t r = (size_t) t * cap + i;
    unpack32(ckv + (size_t) sel[(size_t) t * sel_stride + i] * kv_row_bytes(kKvFp4, 512), part, (uint4*) (out + r * 512 + part * 32));
}
// (DS4_MULTI_ATTN) the same for rows of several conversations: row t's selection from its own cache c.ckv[t]
__global__ void __launch_bounds__(kThreads) unpack_sel_rows_kernel(const AttnCkv c, const int* __restrict__ sel,
                                                                   int sel_stride, AttnRows ar, int cap,
                                                                   uint16_t* __restrict__ out) {
    pdl_wait();
    pdl_trigger();
    const int t = blockIdx.y, i = blockIdx.x * kStage + (int) (threadIdx.x >> 4), part = threadIdx.x & 15;
    if (i >= ar.nsel[t]) return;
    const size_t r = (size_t) t * cap + i;
    unpack32((const uint8_t*) c.ckv[t] + (size_t) sel[(size_t) t * sel_stride + i] * kv_row_bytes(kKvFp4, 512), part,
             (uint4*) (out + r * 512 + part * 32));
}

// Permute 16-byte vectors within each row. Both staging and consuming accesses
// use this bijection; values, reduction order and the LDS footprint are unchanged.
template <bool Swizzle>
__device__ __forceinline__ int attn_tile_offset(int row, int col) {
    if constexpr (Swizzle) {
        const int v = col >> 3;
        const int p = ((v >> 2) | ((v & 3) << 4)) ^ ((v & 3) << 1);
        return row * 512 + p * 8 + (col & 7);
    }
    return row * 512 + col;
}

template <int G, bool Swizzle = false>
__global__ void __launch_bounds__(kThreads) sparse_attn_packed_kernel(const float* __restrict__ q,
                                                                      const uint16_t* __restrict__ win,
                                                                      const uint8_t* __restrict__ ckv,
                                                                      const int* __restrict__ sel, int sel_stride,
                                                                      AttnRows ar, const float* __restrict__ sink,
                                                                      int heads, float scale, float* __restrict__ out) {
    pdl_wait();
    pdl_trigger();
    constexpr int d = 512, W = 8 / G;   // (kThreads / 32 warps)
    const int hb = blockIdx.x * G, t = blockIdx.y;
    int n_win, n_sel, w0;
    if (ar.gen) {
        const long long ta = ar.t0 + t, pa = ar.p0 + ta;
        const long long first = max((long long) ar.win - ar.p0 + ar.lo, ta + 1);
        w0 = (int) first;
        n_win = (int) (ar.win + ta - first + 1);
        n_sel = ar.R > 0 ? (int) min((long long) ar.kcap, (pa + 1) / ar.R) : 0;
    } else {
        n_win = ar.nwin[t], n_sel = ar.nsel[t], w0 = ar.win0[t];
    }
    const uint16_t* wbase = win + (size_t) w0 * d;
    const int* sl = sel + (size_t) t * sel_stride;
    const size_t crow = kv_row_bytes(kKvFp4, d);
    __shared__ __align__(16) uint16_t tile[kStage * d];
    __shared__ float sc[G][kAttTile];
    __shared__ const uint8_t* rows[kAttTile];
    __shared__ float m_run_s[G], tile_scale_s[G], den_s[G];
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, gw = wp / W, wr = wp % W;
    float qr[16];   // this lane's 16 values of its warp's head
#pragma unroll
    for (int x = 0; x < 16; ++x) qr[x] = q[((size_t) t * heads + hb + gw) * d + lane * 16 + x];
    if (threadIdx.x < G) {
        m_run_s[threadIdx.x] = -1e30f;
        den_s[threadIdx.x] = 0.0f;
    }
    float o0[G], o1[G];
#pragma unroll
    for (int g = 0; g < G; ++g) o0[g] = o1[g] = 0.0f;
    const int c = threadIdx.x * 2;
    const int sr = threadIdx.x >> 4, part = threadIdx.x & 15;   // the staging: a thread's row and 32 values
    // rows [s0, s0 + n) of the tile at t0 into tile[] as BF16
    auto stage = [&](int t0, int s0, int n) {
        if (sr >= n) return;
        const int j = s0 + sr;
        if constexpr (Swizzle) {
            uint4 decoded[4];
            if (t0 + j < n_win) {
                const uint4* src = (const uint4*) (rows[j] + part * 64);
#pragma unroll
                for (int i = 0; i < 4; ++i) decoded[i] = src[i];
            } else {
                unpack32(rows[j], part, decoded);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
                *(uint4*) (tile + attn_tile_offset<true>(sr, part * 32 + i * 8)) = decoded[i];
            return;
        }
        uint4* dst = (uint4*) (tile + sr * d + part * 32);
        if (t0 + j < n_win) {   // a window row: BF16 already
            const uint4* src = (const uint4*) (rows[j] + part * 64);
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
            dst[3] = src[3];
            return;
        }
        unpack32(rows[j], part, dst);
    };
    const int total = n_win + n_sel;
    for (int t0 = 0; t0 < total; t0 += kAttTile) {
        const int nt = min(kAttTile, total - t0);
        if (threadIdx.x < nt) {
            const int j = t0 + threadIdx.x;
            rows[threadIdx.x] = j < n_win ? (const uint8_t*) (wbase + (size_t) j * d) : ckv + (size_t) sl[j - n_win] * crow;
        }
        __syncthreads();
        for (int s0 = 0; s0 < nt; s0 += kStage) {   // the dots
            const int n = min(kStage, nt - s0);
            stage(t0, s0, n);
            __syncthreads();
#if !defined(MAYA_USE_HIP)   // (HIP leaves a loop with shuffles and a remainder rolled anyway)
#pragma unroll 2
#endif
            for (int r = wr; r < n; r += W) {   // (two rows' chains at once)
                const uint16_t* vr = tile + attn_tile_offset<Swizzle>(r, lane * 16);
                const uint4 a = *(const uint4*) vr;
                const uint4 b = *(const uint4*) (tile + attn_tile_offset<Swizzle>(r, lane * 16 + 8));
                const uint16_t* pa = (const uint16_t*) &a;
                const uint16_t* pb = (const uint16_t*) &b;
                float s = 0.0f;
#pragma unroll
                for (int x = 0; x < 8; ++x) s += qr[x] * bf16f(pa[x]);
#pragma unroll
                for (int x = 0; x < 8; ++x) s += qr[8 + x] * bf16f(pb[x]);
                s = warp_sum(s);
                if (lane == 0) sc[gw][s0 + r] = s * scale;
            }
            __syncthreads();
        }
        if (wp < G) {   // head wp's softmax over the tile
            float* scg = sc[wp];
            float m = -INFINITY;
            for (int j = lane; j < nt; j += 32) m = fmaxf(m, scg[j]);
            m = warp_max(m);
            const float m_old = m_run_s[wp];
            const float m_new = fmaxf(m_old, m);
            float s = 0.0f;
            for (int j = lane; j < nt; j += 32) {
                const float p = expf(scg[j] - m_new);
                scg[j] = p;
                s += p;
            }
            s = warp_sum(s);
            __syncwarp();
            if (lane == 0) {
                tile_scale_s[wp] = expf(m_old - m_new);
                den_s[wp] = den_s[wp] * tile_scale_s[wp] + s;
                m_run_s[wp] = m_new;
            }
        }
        __syncthreads();
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float cs = tile_scale_s[g];
            o0[g] *= cs;
            o1[g] *= cs;
        }
        for (int s0 = 0; s0 < nt; s0 += kStage) {   // the weighted sums
            const int n = min(kStage, nt - s0);
            stage(t0, s0, n);
            __syncthreads();
            for (int r = 0; r < n; ++r) {
                const uint32_t pr = *(const uint32_t*) (tile + attn_tile_offset<Swizzle>(r, c));
                const float v0 = bf16f((uint16_t) (pr & 0xffffu)), v1 = bf16f((uint16_t) (pr >> 16));
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    o0[g] += sc[g][s0 + r] * v0;
                    o1[g] += sc[g][s0 + r] * v1;
                }
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const float den = den_s[g] + expf(sink[hb + g] - m_run_s[g]);
        float* ov = out + ((size_t) t * heads + hb + g) * d;
        ov[c] = o0[g] / den;
        ov[c + 1] = o1[g] / den;
    }
}

// ---------------------------------------------------------------- (w7sparse) the few-queries path in one pass
#if !defined(MAYA_USE_HIP)
// [cpu-test: v2
#include "ds4_sparse_v2.cuh"

// Pass cache addresses by value. Each query keeps its own selection and window offset.
__global__ void __launch_bounds__(kV2Threads, 2) sparse_v2_rows_kernel(
    const float* __restrict__ q, const uint16_t* __restrict__ win, AttnCkv c, const int* __restrict__ sel,
    int sel_stride, AttnRows ar, int heads, int S, float scale, float* __restrict__ part) {
    v2_attention(q, win, static_cast<const uint8_t*>(c.ckv[blockIdx.z]), sel, sel_stride, ar, heads, S, scale, part);
}
__global__ void __launch_bounds__(kV2_256_Threads, 2) sparse_v2_256_rows_kernel(
    const float* __restrict__ q, const uint16_t* __restrict__ win, AttnCkv c, const int* __restrict__ sel,
    int sel_stride, AttnRows ar, int heads, int S, float scale, float* __restrict__ part) {
    v2_attention_256(q, win, static_cast<const uint8_t*>(c.ckv[blockIdx.z]), sel, sel_stride, ar, heads, S, scale, part);
}
__global__ void __launch_bounds__(kV7SkThreads, 1) sparse_v7_splitk_rows_kernel(
    const float* __restrict__ q, const uint16_t* __restrict__ win, AttnCkv c, const int* __restrict__ sel,
    int sel_stride, AttnRows ar, int heads, int S, float scale, float* __restrict__ part) {
    v7_splitk_attention(q, win, static_cast<const uint8_t*>(c.ckv[blockIdx.z]), sel, sel_stride, ar, heads, S, scale, part);
}
__global__ void __launch_bounds__(kV7Fp16Threads, 2) sparse_v7_fp16_rows_kernel(
    const float* __restrict__ q, const uint16_t* __restrict__ win, AttnCkv c, const int* __restrict__ sel,
    int sel_stride, AttnRows ar, int heads, int S, float scale, float* __restrict__ part) {
    v7_fp16_attention(q, win, static_cast<const uint8_t*>(c.ckv[blockIdx.z]), sel, sel_stride, ar, heads, S, scale, part);
}
template <class W, bool V8 = false>
__global__ void __launch_bounds__(kV7Fp16Threads, 2) sparse_v2_pair_kernel(
    const float* __restrict__ q, W win,
#if defined(__grid_constant__)
    __grid_constant__  // Dynamic ckv[z] lookup directly from the launch, no 128-byte private copy.
#endif
    const AttnCkv c, const int* __restrict__ sel, int sel_stride,
    AttnRows ar, int heads, float scale, float* __restrict__ part) {
    const auto* rows = static_cast<const uint8_t*>(c.ckv[blockIdx.z]);
    if constexpr (V8) v8_fp16_attention<true>(q, win, rows, sel, sel_stride, ar, heads, 16, scale, part);
    else v7_fp16_attention<true>(q, win, rows, sel, sel_stride, ar, heads, 16, scale, part);
}

__global__ void __launch_bounds__(kV7Fp16Threads, 2) sparse_online_prefill_kernel(
    const float* q, const uint16_t* win, const uint8_t* ckv, const int* sel, int stride,
    AttnRows ar, const float* sink, int heads, float scale, float* out) {
    v7_fp16_attention<false, true>(q, win, ckv, sel, stride, ar, heads, 1, scale, out, sink);
}
__global__ void __launch_bounds__(kV7Fp16Threads, 2) sparse_v8_fp16_rows_kernel(
    const float* __restrict__ q, const uint16_t* __restrict__ win, AttnCkv c, const int* __restrict__ sel,
    int sel_stride, AttnRows ar, int heads, int S, float scale, float* __restrict__ part) {
    v8_fp16_attention(q, win, static_cast<const uint8_t*>(c.ckv[blockIdx.z]), sel, sel_stride, ar, heads, S, scale, part);
}
// cpu-test]
#endif

// ---------------------------------------------------------------- sparse attention on RDNA 3 / 4's matrix cores
// kAttnWmma: 16 heads of one query a block; each tile of 16 selected rows staged once as BF16 (as the packed kernel),
// the dots and the weighted sums as v_wmma_f32_16x16x16_bf16 with the query and the probabilities each a BF16 high
// and low part (two products: ~16 bits of mantissa), the rows exact.  Warp w: the dots over dimensions w * 64 .. + 64
// (the warps' parts summed in shared memory, in warp order), the online softmax a thread a (head, row), then output
// dimensions w * 64 .. + 64 (A: lane m and m + 16 hold head m's 16 values; B: lane n and n + 16 column n's; D's
// element i: head 2i + lane / 16 on gfx11, 8 * (lane / 16) + i on gfx12; column lane % 16). gfx12 takes only
// dimensions 8 * (lane / 16) .. + 7 of each operand, rather than gfx11's duplicated 16-value operands.
#if defined(MAYA_USE_HIP) && (defined(__GFX11__) || defined(__GFX12__))
#define DS4_ATTN_WMMA 1
typedef short ds4_s16 __attribute__((ext_vector_type(16)));
typedef float ds4_f8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ ds4_f8 attn_wmma(ds4_s16 a, ds4_s16 b, ds4_f8 c) {
#if defined(__GFX12__)
    using s8 = short __attribute__((ext_vector_type(8)));
    const int k0 = (threadIdx.x & 31) / 16 * 8;
    s8 aa, bb;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        aa[i] = a[k0 + i];
        bb[i] = b[k0 + i];
    }
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(aa, bb, c);
#else
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#endif
}
__device__ __forceinline__ int attn_wmma_row(int i, int hi) {
#if defined(__GFX12__)
    return 8 * hi + i;
#else
    return 2 * i + hi;
#endif
}
// a block's barrier for its shared memory alone (the kernel's global loads are each thread's own: they need not land
// at it - the next tile's stay in flight under this tile's sums)
__device__ __forceinline__ void lds_sync() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
#endif
__device__ __forceinline__ uint16_t f2bf_rn(float x) {   // (round to nearest even; no NaN in these values)
    uint32_t u = __float_as_uint(x);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
// G > 1 (a prompt chunk on gfx11): G of those groups of 16 heads a block (kThreads a group), each tile of rows
// staged once for all G (a thread a quarter or half of a row part's 32 values, its bytes loaded a tile ahead) - every
// group's arithmetic the G = 1 kernel's, operation for operation, on the same tile (the same bits).  PAD (gfx11): the
// tile's rows PAD values apart beyond 512 and the probabilities' rows 4 apart beyond 16, so the dots' 16-byte reads
// and the weighted sums' reads of 16 heads' probabilities fall on distinct banks (the same values: the same bits)
template <int G, int PAD = 0>
__global__ void __launch_bounds__(kThreads * G) sparse_attn_wmma_kernel(const float* __restrict__ q,
                                                                        const uint16_t* __restrict__ win,
                                                                        const uint8_t* __restrict__ ckv,
                                                                        const int* __restrict__ sel, int sel_stride,
                                                                        AttnRows ar, const float* __restrict__ sink,
                                                                        int heads, float scale, float* __restrict__ out) {
    pdl_wait();
    pdl_trigger();
#if defined(DS4_ATTN_WMMA)
    static_assert(G == 1 || G == 2 || G == 4, "a row part's 4 x 8 values split over the G groups");
    constexpr int d = 512, R = 16, DS = d + PAD, PS = PAD ? R + 4 : R;   // (DS, PS: the row strides)
    const int g = G == 1 ? 0 : (int) (threadIdx.x / kThreads), lt = G == 1 ? (int) threadIdx.x : (int) (threadIdx.x % kThreads);
    const int hb = (blockIdx.x * G + g) * R, t = blockIdx.y;
    int n_win, n_sel, w0;
    if (ar.gen) {
        const long long ta = ar.t0 + t, pa = ar.p0 + ta;
        const long long first = max((long long) ar.win - ar.p0 + ar.lo, ta + 1);
        w0 = (int) first;
        n_win = (int) (ar.win + ta - first + 1);
        n_sel = ar.R > 0 ? (int) min((long long) ar.kcap, (pa + 1) / ar.R) : 0;
    } else {
        n_win = ar.nwin[t], n_sel = ar.nsel[t], w0 = ar.win0[t];
    }
    const uint16_t* wbase = win + (size_t) w0 * d;
    const int* sl = sel + (size_t) t * sel_stride;
    const size_t crow = kv_row_bytes(kKvFp4, d);
    __shared__ __align__(16) uint16_t tile[R * DS];
    __shared__ float sp_[G][kThreads / 32][R * R];
    __shared__ float pr_[G][R * PS];
    __shared__ const uint8_t* rows[R];
    __shared__ float m_run_[G][R], den_[G][R], tsc_[G][R];
    float(*sp)[R * R] = sp_[g];
    float* pr = pr_[g];
    float *m_run = m_run_[g], *den = den_[g], *tsc = tsc_[g];
    const int lane = lt & 31, wp = lt >> 5, m16 = lane & 15, hi = lane >> 4;
    ds4_s16 qa[4], qb[4];   // A of the dots: head hb + m16, dimensions wp * 64 + kk * 16 .. + 15
    {
        const float* qh = q + ((size_t) t * heads + hb + m16) * d + wp * 64;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
#pragma unroll
            for (int e = 0; e < 16; ++e) {
                const float v = qh[kk * 16 + e];
                const uint16_t h = f2bf_rn(v);
                qa[kk][e] = (short) h;
                qb[kk][e] = (short) f2bf_rn(v - bf16f(h));
            }
    }
    if (lt < R) {
        m_run[lt] = -1e30f;
        den[lt] = 0.0f;
    }
    ds4_f8 acc[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) acc[nt] = ds4_f8{};
    const int sr = lt >> 4, part = lt & 15;   // the staging: a thread's row and 32 values (G > 1: 32 / G of them)
    const int total = n_win + n_sel;
    // G > 1: a thread's uint4s k = g * KQ .. + KQ of its row part, their bytes loaded a tile ahead (a window row's
    // values, or a packed row's code bytes in .x and scale byte in .y; nk: 0 past the rows - zeros -, 1 window, 2 packed)
    constexpr int KQ = 4 / G;
    uint4 nx[KQ];
    int nk = 0;
    auto fetch = [&](int f0) {
        const int j = f0 + sr;
        nk = j >= total ? 0 : j < n_win ? 1 : 2;
        if (nk == 1) {
            const uint4* src = (const uint4*) ((const uint8_t*) (wbase + (size_t) j * d) + part * 64);
#pragma unroll
            for (int kq = 0; kq < KQ; ++kq) nx[kq] = src[g * KQ + kq];
        } else if (nk == 2) {
            const uint8_t* rr = ckv + (size_t) sl[j - n_win] * crow;
#pragma unroll
            for (int kq = 0; kq < KQ; ++kq) {
                const int k = g * KQ + kq;
                nx[kq].x = *(const uint32_t*) (rr + part * 16 + k * 4);
                nx[kq].y = rr[256 + part * 2 + (k >> 1)];
            }
        }
    };
    auto sync = [] {   // (G > 1: shared memory's barrier alone - the next tile's loads stay in flight)
        if constexpr (G > 1) lds_sync();
        else __syncthreads();
    };
    if constexpr (G > 1) fetch(0);
    for (int t0 = 0; t0 < total; t0 += R) {
        const int n = min(R, total - t0);
        if constexpr (G > 1) {   // this tile from the registers (its readers before: done at the loop's last barrier)
            uint4* dst = (uint4*) (tile + sr * DS + part * 32);
#pragma unroll
            for (int kq = 0; kq < KQ; ++kq)
                dst[g * KQ + kq] = nk == 0 ? make_uint4(0u, 0u, 0u, 0u) : nk == 1 ? nx[kq] : unpack8(nx[kq].x, nx[kq].y);
            sync();
            if (t0 + R < total) fetch(t0 + R);   // (the next tile's loads in flight under this one's sums)
        } else {
            if (threadIdx.x < n) {
                const int j = t0 + threadIdx.x;
                rows[threadIdx.x] = j < n_win ? (const uint8_t*) (wbase + (size_t) j * d) : ckv + (size_t) sl[j - n_win] * crow;
            }
            __syncthreads();
            uint4* dst = (uint4*) (tile + sr * DS + part * 32);
            if (sr >= n) {
                dst[0] = dst[1] = dst[2] = dst[3] = make_uint4(0u, 0u, 0u, 0u);
            } else if (t0 + sr < n_win) {
                const uint4* src = (const uint4*) (rows[sr] + part * 64);
                dst[0] = src[0];
                dst[1] = src[1];
                dst[2] = src[2];
                dst[3] = src[3];
            } else {
                unpack32(rows[sr], part, dst);
            }
            __syncthreads();
        }
        ds4_f8 s = {};
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {   // B: row m16, dimensions wp * 64 + kk * 16 .. + 15
            const uint4* kr = (const uint4*) (tile + m16 * DS + wp * 64 + kk * 16);
            const uint4 x0 = kr[0], x1 = kr[1];
            const uint32_t w[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
            ds4_s16 kb;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                kb[2 * e] = (short) (w[e] & 0xffffu);
                kb[2 * e + 1] = (short) (w[e] >> 16);
            }
            s = attn_wmma(qa[kk], kb, s);
            s = attn_wmma(qb[kk], kb, s);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) sp[wp][attn_wmma_row(i, hi) * R + m16] = s[i];
        sync();
        {   // thread (head e / 16, row e % 16): the tile's score, the head's running max and denominator
            const int e = lt, h = e >> 4, r = e & 15;
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < kThreads / 32; ++w) v += sp[w][e];
            v = r < n ? v * scale : -INFINITY;
            float mx = v;
#pragma unroll
            for (int k = 8; k >= 1; k >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, k));
            const float m_old = m_run[h], m_new = fmaxf(m_old, mx);
            const float p = r < n ? expf(v - m_new) : 0.0f;
            float sum = p;
#pragma unroll
            for (int k = 8; k >= 1; k >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, k);
            pr[h * PS + r] = p;
            if (r == 0) {   // (the head's 16 lanes read m_run above, in this same instruction stream)
                const float ts = expf(m_old - m_new);
                tsc[h] = ts;
                den[h] = den[h] * ts + sum;
                m_run[h] = m_new;
            }
        }
        sync();
        ds4_s16 pa, pb;   // A of the weighted sums: head m16's probabilities of the tile's rows
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float p = pr[m16 * PS + r];
            const uint16_t h = f2bf_rn(p);
            pa[r] = (short) h;
            pb[r] = (short) f2bf_rn(p - bf16f(h));
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {   // B: output dimension wp * 64 + nt * 16 + m16 of the tile's rows
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[nt][i] *= tsc[attn_wmma_row(i, hi)];
            const uint16_t* vc = tile + wp * 64 + nt * 16 + m16;
            ds4_s16 vb;
#pragma unroll
            for (int r = 0; r < R; ++r) vb[r] = (short) vc[r * DS];
            acc[nt] = attn_wmma(pa, vb, acc[nt]);
            acc[nt] = attn_wmma(pb, vb, acc[nt]);
        }
        sync();
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = attn_wmma_row(i, hi);
            const float dn = den[h] + expf(sink[hb + h] - m_run[h]);
            out[((size_t) t * heads + hb + h) * d + wp * 64 + nt * 16 + m16] = acc[nt][i] / dn;
        }
#endif
}

// ---------------------------------------------------------------- sparse attention on Ampere's tensor cores
// The RDNA 3 kernel's twin for sm_80 and newer (mma.sync m16n8k16: BF16 in, F32 out).  The same tiles of 16 rows
// staged once as BF16 (the row stride padded to 520 values: ldmatrix's eight rows on distinct banks), the same split
// of the query and the probabilities into a BF16 high and a low part (two products: ~16 bits of mantissa, the rows
// exact), warp w's dots over dimensions w * 64 .. + 64 summed in shared memory in warp order, the online softmax a
// thread a (head, row), then warp w's output dimensions w * 64 .. + 64.  Fragments (g = lane / 4, c = lane % 4):
// A rows are heads g and g + 8, columns 2c, 2c + 1 (+ 8, + 9); B by ldmatrix from the tile - as it lies for the
// dots' K (a tile row is a column of B), transposed for the weighted sums' V; D's four values: heads g and g + 8 at
// columns 2c, 2c + 1.  Within rounding of the FP32 kernels and of the RDNA 3 kernel (the same arithmetic, the
// products and sums in a different order).
#if !defined(MAYA_USE_HIP)
__device__ __forceinline__ void mma_ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
#else
    (void) p;
    r0 = r1 = r2 = r3 = 0u;
#endif
}
__device__ __forceinline__ void mma_ldsm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
#else
    (void) p;
    r0 = r1 = r2 = r3 = 0u;
#endif
}
// d += A (16 x 16 BF16, row) * B (16 x 8 BF16, col), F32 accumulation
__device__ __forceinline__ void mma_bf16(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) d;
    (void) a;
    (void) b0;
    (void) b1;
#endif
}
// two F32 values as a BF16 pair's high parts and low parts (the lower-indexed value in the low half)
__device__ __forceinline__ void split_bf16x2(float2 v, uint32_t& hi, uint32_t& lo) {
    const uint16_t h0 = f2bf_rn(v.x), h1 = f2bf_rn(v.y);
    hi = (uint32_t) h0 | ((uint32_t) h1 << 16);
    lo = (uint32_t) f2bf_rn(v.x - bf16f(h0)) | ((uint32_t) f2bf_rn(v.y - bf16f(h1)) << 16);
}
__global__ void __launch_bounds__(kThreads) sparse_attn_mma_kernel(const float* __restrict__ q,
                                                                   const uint16_t* __restrict__ win,
                                                                   const uint8_t* __restrict__ ckv,
                                                                   const int* __restrict__ sel, int sel_stride,
                                                                   AttnRows ar, const float* __restrict__ sink,
                                                                   int heads, float scale, float* __restrict__ out) {
    pdl_wait();
    pdl_trigger();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int d = 512, R = 16, dp = d + 8;   // (the tile's row stride: 1040 bytes)
    const int hb = blockIdx.x * R, t = blockIdx.y;
    int n_win, n_sel, w0;
    if (ar.gen) {
        const long long ta = ar.t0 + t, pa = ar.p0 + ta;
        const long long first = max((long long) ar.win - ar.p0 + ar.lo, ta + 1);
        w0 = (int) first;
        n_win = (int) (ar.win + ta - first + 1);
        n_sel = ar.R > 0 ? (int) min((long long) ar.kcap, (pa + 1) / ar.R) : 0;
    } else {
        n_win = ar.nwin[t], n_sel = ar.nsel[t], w0 = ar.win0[t];
    }
    const uint16_t* wbase = win + (size_t) w0 * d;
    const int* sl = sel + (size_t) t * sel_stride;
    const size_t crow = kv_row_bytes(kKvFp4, d);
    __shared__ __align__(16) uint16_t tile[R * dp];
    __shared__ float sp[kThreads / 32][R * R];
    __shared__ __align__(16) float pr[R * R];
    __shared__ const uint8_t* rows[R];
    __shared__ float m_run[R], den[R], tsc[R];
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, g = lane >> 2, c2 = (lane & 3) * 2;
    uint32_t qa[4][4], qb[4][4];   // A of the dots, k-step kk: heads hb + g, + 8; dimensions wp * 64 + kk * 16 + c2 ..
    {
        const float* q0 = q + ((size_t) t * heads + hb + g) * d + wp * 64 + c2;
        const float* q1 = q0 + (size_t) 8 * d;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            split_bf16x2(*(const float2*) (q0 + kk * 16), qa[kk][0], qb[kk][0]);
            split_bf16x2(*(const float2*) (q1 + kk * 16), qa[kk][1], qb[kk][1]);
            split_bf16x2(*(const float2*) (q0 + kk * 16 + 8), qa[kk][2], qb[kk][2]);
            split_bf16x2(*(const float2*) (q1 + kk * 16 + 8), qa[kk][3], qb[kk][3]);
        }
    }
    if (threadIdx.x < R) {
        m_run[threadIdx.x] = -1e30f;
        den[threadIdx.x] = 0.0f;
    }
    __syncthreads();
    float acc[8][4];   // the weighted sums: n-tile nt = dimensions wp * 64 + nt * 8 + c2, + 1 of heads hb + g, + 8
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    const int sr = threadIdx.x >> 4, part = threadIdx.x & 15;   // the staging: a thread's row and 32 values
    // ldmatrix row addresses: the dots' K - matrices (rows 0-7, dims + 0), (rows 0-7, + 8), (rows 8-15, + 0),
    // (rows 8-15, + 8) of a k-step; the sums' V (transposed) - (rows 0-7, dims + 0), (rows 8-15, + 0),
    // (rows 0-7, + 8), (rows 8-15, + 8) of a pair of n-tiles
    const uint16_t* kb = tile + ((lane & 7) + ((lane >> 4) << 3)) * dp + wp * 64 + ((lane >> 3) & 1) * 8;
    const uint16_t* vb = tile + (lane & 15) * dp + wp * 64 + (lane >> 4) * 8;
    const int total = n_win + n_sel;
    for (int t0 = 0; t0 < total; t0 += R) {
        const int n = min(R, total - t0);
        if (threadIdx.x < n) {
            const int j = t0 + threadIdx.x;
            rows[threadIdx.x] = j < n_win ? (const uint8_t*) (wbase + (size_t) j * d) : ckv + (size_t) sl[j - n_win] * crow;
        }
        __syncthreads();
        {
            uint4* dst = (uint4*) (tile + sr * dp + part * 32);
            if (sr >= n) {
                dst[0] = dst[1] = dst[2] = dst[3] = make_uint4(0u, 0u, 0u, 0u);
            } else if (t0 + sr < n_win) {
                const uint4* src = (const uint4*) (rows[sr] + part * 64);
                dst[0] = src[0];
                dst[1] = src[1];
                dst[2] = src[2];
                dst[3] = src[3];
            } else {
                unpack32(rows[sr], part, dst);
            }
        }
        __syncthreads();
        float s[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};   // n-tile (rows 0-7, 8-15)
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint32_t b0, b1, b2, b3;
            mma_ldsm_x4(b0, b1, b2, b3, kb + kk * 16);
            mma_bf16(s[0], qa[kk], b0, b1);
            mma_bf16(s[0], qb[kk], b0, b1);
            mma_bf16(s[1], qa[kk], b2, b3);
            mma_bf16(s[1], qb[kk], b2, b3);
        }
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int r0 = nt * 8 + c2;
            sp[wp][g * R + r0] = s[nt][0];
            sp[wp][g * R + r0 + 1] = s[nt][1];
            sp[wp][(g + 8) * R + r0] = s[nt][2];
            sp[wp][(g + 8) * R + r0 + 1] = s[nt][3];
        }
        __syncthreads();
        {   // thread (head e / 16, row e % 16): the tile's score, the head's running max and denominator
            const int e = threadIdx.x, h = e >> 4, r = e & 15;
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < kThreads / 32; ++w) v += sp[w][e];
            v = r < n ? v * scale : -INFINITY;
            float mx = v;
#pragma unroll
            for (int k = 8; k >= 1; k >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, k));
            const float m_old = m_run[h], m_new = fmaxf(m_old, mx);
            const float p = r < n ? expf(v - m_new) : 0.0f;
            float sum = p;
#pragma unroll
            for (int k = 8; k >= 1; k >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, k);
            pr[e] = p;
            if (r == 0) {   // (the head's 16 lanes read m_run above, in this same instruction stream)
                const float ts = expf(m_old - m_new);
                tsc[h] = ts;
                den[h] = den[h] * ts + sum;
                m_run[h] = m_new;
            }
        }
        __syncthreads();
        uint32_t pa[4], pb[4];   // A of the weighted sums: heads g, g + 8's probabilities of rows c2, + 1, + 8, + 9
        split_bf16x2(*(const float2*) (pr + g * R + c2), pa[0], pb[0]);
        split_bf16x2(*(const float2*) (pr + (g + 8) * R + c2), pa[1], pb[1]);
        split_bf16x2(*(const float2*) (pr + g * R + c2 + 8), pa[2], pb[2]);
        split_bf16x2(*(const float2*) (pr + (g + 8) * R + c2 + 8), pa[3], pb[3]);
        const float ts0 = tsc[g], ts1 = tsc[g + 8];
#pragma unroll
        for (int np = 0; np < 4; ++np) {   // n-tiles 2 np, 2 np + 1
            uint32_t b0, b1, b2, b3;
            mma_ldsm_x4_t(b0, b1, b2, b3, vb + np * 16);
            float* a0 = acc[2 * np];
            float* a1 = acc[2 * np + 1];
            a0[0] *= ts0, a0[1] *= ts0, a0[2] *= ts1, a0[3] *= ts1;
            a1[0] *= ts0, a1[1] *= ts0, a1[2] *= ts1, a1[3] *= ts1;
            mma_bf16(a0, pa, b0, b1);
            mma_bf16(a0, pb, b0, b1);
            mma_bf16(a1, pa, b2, b3);
            mma_bf16(a1, pb, b2, b3);
        }
        __syncthreads();
    }
    const float dn0 = den[g] + expf(sink[hb + g] - m_run[g]);
    const float dn1 = den[g + 8] + expf(sink[hb + g + 8] - m_run[g + 8]);
    float* o0 = out + ((size_t) t * heads + hb + g) * d + wp * 64 + c2;
    float* o1 = o0 + (size_t) 8 * d;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        *(float2*) (o0 + nt * 8) = make_float2(acc[nt][0] / dn0, acc[nt][1] / dn0);
        *(float2*) (o1 + nt * 8) = make_float2(acc[nt][2] / dn1, acc[nt][3] / dn1);
    }
#else
    (void) q, (void) win, (void) ckv, (void) sel, (void) sel_stride, (void) ar, (void) sink, (void) heads, (void) scale, (void) out;
#endif
}
#endif   // !MAYA_USE_HIP

// [cpu-test: ring
// the ring's rows are kKvFp8: E4M3 codes, a UE8M0 scale per 32 (decoded: exactly the BF16 values they were made from)
// a window buffer's row (dst) of position p: the ring's row decoded, zeros before position 0
__device__ __forceinline__ void ring_row_to_ext(const uint8_t* __restrict__ ring, uint16_t* __restrict__ dst, long long p,
                                                int n, int d) {
    const uint8_t* row = ring + (size_t) (p >= 0 ? p % n : 0) * kv_row_bytes(kKvFp8, d);
    for (int e = threadIdx.x; e < d; e += blockDim.x)
        dst[e] = p >= 0 ? f2bf16(e4m3_value(row[e]) * ue8m0_val(row[d + e / 32])) : (uint16_t) 0;
}
__global__ void ring_to_ext_kernel(const uint8_t* __restrict__ ring, uint16_t* __restrict__ ext, long long p0, int n,
                                   int d) {
    pdl_wait();
    pdl_trigger();
    const int r = blockIdx.x;
    ring_row_to_ext(ring, ext + (size_t) r * d, p0 - n + r, n, d);
}
// (DS4_MULTI_ATTN) block (r, k): run k's row r, into its block of the shared buffer
__global__ void ring_to_ext_runs_kernel(const RingRuns rr, uint16_t* __restrict__ ext, int n, int d) {
    pdl_wait();
    pdl_trigger();
    const int r = blockIdx.x, k = blockIdx.y;
    ring_row_to_ext(rr.ring[k], ext + ((size_t) rr.e0[k] + r) * d, rr.p0[k] - n + r, n, d);
}

// a window row's BF16 values (FP8 roundings: each an E4M3 value times its group's power of two) as E4M3 codes at the
// smallest power-of-two scale 2^k their group fits under (max |v| <= 448 * 2^k = 1.75 * 2^(8 + k)): never above the
// rounding's own scale, so each v / 2^k is that E4M3 value times a power of two >= 1, at most 448 - an E4M3 value again.
// Row t of a window of T (src: its window buffer row), the ring's row it replaces to backup's row t first
__device__ __forceinline__ void ext_row_to_ring(const uint16_t* __restrict__ src, uint8_t* __restrict__ ring,
                                                long long p0, int n, int T, int t, int d, uint8_t* __restrict__ backup) {
    if (T - t > n) return;   // overwritten by a later row of the window anyway
    const size_t rb = kv_row_bytes(kKvFp8, d);
    uint8_t* row = ring + (size_t) ((p0 + t) % n) * rb;
    if (backup != nullptr) {
        uint8_t* dst_b = backup + (size_t) t * rb;
        if ((rb & 15u) == 0 && (((uintptr_t) row | (uintptr_t) dst_b) & 15u) == 0) {
            const size_t n16 = rb >> 4;
            for (size_t i = threadIdx.x; i < n16; i += blockDim.x)
                reinterpret_cast<uint4*>(dst_b)[i] = reinterpret_cast<const uint4*>(row)[i];
        } else {
            for (size_t i = threadIdx.x; i < rb; i += blockDim.x) dst_b[i] = row[i];
        }
        __syncthreads();
    }
    for (int e0 = 0; e0 < d; e0 += blockDim.x) {   // (d a multiple of 32: a warp's 32 values one group)
        const int e = e0 + (int) threadIdx.x;
        const float v = e < d ? bf16f(src[e]) : 0.0f;
        uint32_t a = __float_as_uint(v) & 0x7fffffffu;   // (the magnitudes' order as bits)
        for (int o = 16; o > 0; o >>= 1) a = max(a, (uint32_t) __shfl_xor_sync(0xffffffffu, a, o));
        const int k = a == 0u ? 0 : (int) (a >> 23) - 135 + ((a & 0x7fffffu) > 0x600000u ? 1 : 0);
        if (e >= d) continue;
        row[e] = (uint8_t) e4m3_code(v, k);
        if ((e & 31) == 0) row[d + e / 32] = (uint8_t) (k + 127);
    }
}
__global__ void __launch_bounds__(kThreads) ext_to_ring_kernel(const uint16_t* __restrict__ ext,
                                                               uint8_t* __restrict__ ring, long long p0, int n, int T,
                                                               int d, uint8_t* __restrict__ backup) {
    pdl_wait();
    pdl_trigger();
    const int t = blockIdx.x;
    ext_row_to_ring(ext + (size_t) (n + t) * d, ring, p0, n, T, t, d, backup);
}
// (DS4_KV_ONE) attn_core's ring_to_ext, the window's KV rows' finish and ext_to_ring in one launch of n blocks: block r
// reads the ring's row r into ext (ring_to_ext_kernel's), and a block r < T then finishes KV row r into ext row n + r
// (finish_kernel<false>'s, f.dst) and writes that row into the ring at p0 + r (ext_to_ring_kernel's) - the slot it read
// first, so a barrier between each step; the three kernels' functions on the same rows: the same bits, two launches
// fewer
// kDirect (TLLX_LIVE_direct_ring: the attention reads the ring itself): the window's old rows are not unpacked into ext -
// T blocks for the new rows (through their ext rows, as ever), then q's
template <int kMaxJ, bool kDirect, bool kQPack = false>
__global__ void __launch_bounds__(kThreads) kv_rows_kernel(uint8_t* ring, uint16_t* __restrict__ ext, long long p0, int n,
                                                           int d, float* x, int len, long long stride, Finish f, int T,
                                                           uint8_t* __restrict__ backup, float* qx, long long qstride,
                                                           Finish fq) {
    pdl_wait();
    pdl_trigger();
    const int r = blockIdx.x, nw = kDirect ? T : n;
    if (r >= nw) {   // (DS4_FIN_FOLD) a block past the window's: q's vector r - nw, finish_kernel<false>'s code
        if constexpr (kQPack) {
            // (Wave 9A, TLLX_LIVE_kv_pack=1) 8 Q-RoPE heads per 256-thread CTA (all 8 warps active vs 1/8; nq % 8 == 0, fq.rd == 64)
            const long long v = (long long) (r - nw) * 8 + (threadIdx.x >> 5);
            const int pos = fq.pos + (int) (v / fq.vpp) * fq.pos_step;
            const int i = (int) (threadIdx.x & 31);
            float* vp = qx + v * qstride + (len - fq.rd);
            const float a = vp[2 * i], b = vp[2 * i + 1];
            const float ang = (float) pos * fq.freqs[i];
            const float c = cosf(ang);
            const float sn = fq.inverse ? -sinf(ang) : sinf(ang);
            vp[2 * i] = a * c - b * sn;
            vp[2 * i + 1] = a * sn + b * c;
            return;
        }
        const long long v = r - nw;
        const int pos = fq.rd > 0 ? fq.pos + (int) (v / fq.vpp) * fq.pos_step : 0;
        // (Wave 8) RoPE-only fast path for Q: touches only the last fq.rd (64) floats instead of all 512 (8x less HBM2, bit-exact)
        if (fq.w == nullptr && fq.quant == 0 && fq.dst == nullptr && fq.q8 == nullptr && fq.rd > 0 &&
            ((len - fq.rd) & 1) == 0) {
            const int pairs = fq.rd >> 1;
            if ((int) threadIdx.x < pairs) {
                float* vp = qx + v * qstride + (len - fq.rd);
                const int i = (int) threadIdx.x;
                const float a = vp[2 * i], b = vp[2 * i + 1];
                const float ang = (float) pos * fq.freqs[i];
                const float c = cosf(ang);
                const float sn = fq.inverse ? -sinf(ang) : sinf(ang);
                vp[2 * i] = a * c - b * sn;
                vp[2 * i + 1] = a * sn + b * c;
            }
            return;
        }
        finish_vec<false, kMaxJ>(qx + v * qstride, len, fq, pos,
                                 fq.dst != nullptr ? fq.dst + v * fq.dst_stride : nullptr, v);
        return;
    }
    if constexpr (!kDirect) {
        ring_row_to_ext(ring, ext + (size_t) r * d, p0 - n + r, n, d);
        if (r >= T) return;
        __syncthreads();   // (the ring's row r read before it is replaced)
    }
    finish_vec<false, kMaxJ>(x + (long long) r * stride, len, f, f.rd > 0 ? f.pos + (r / f.vpp) * f.pos_step : 0,
                      f.dst != nullptr ? f.dst + (long long) r * f.dst_stride : nullptr, r);
    __syncthreads();   // (ext row n + r written before it is read)
    ext_row_to_ring(ext + (size_t) (n + r) * d, ring, p0, n, T, r, d, backup);
}
// Every block owns exactly the ring slot it may replace. p0-n+r and
// p0+r coincide modulo n. No other run shares this conversation's ring.
// kDirect: as kv_rows_kernel's, a grid of the longest run's rows
template <int kMaxJ, bool kDirect>
__global__ void __launch_bounds__(kThreads) kv_rows_runs_kernel(RingRuns rr, int n, int d, float* x, Finish f) {
    pdl_wait();
    pdl_trigger();
    const int r = blockIdx.x, k = blockIdx.y;
    uint16_t* ext = f.dst + (size_t) rr.e0[k] * d;
    if constexpr (!kDirect) ring_row_to_ext(rr.ring[k], ext + (size_t) r * d, rr.p0[k] - n + r, n, d);
    if (r >= rr.T[k]) return;
    if constexpr (!kDirect) __syncthreads();
    const int t = rr.e0[k] - k * n + r;   // packed inputs exclude the rings
    uint16_t* dst = ext + (size_t) (n + r) * d;
    finish_vec<false, kMaxJ>(x + (size_t) t * d, d, f, (int) (rr.p0[k] + r), dst, t);
    __syncthreads();
    ext_row_to_ring(dst, rr.ring[k], rr.p0[k], n, rr.T[k], r, d, rr.bak[k]);
}
// cpu-test]
// (DS4_MULTI_ATTN) block (t, k): run k's row t (past its rows: nothing)
__global__ void __launch_bounds__(kThreads) ext_to_ring_runs_kernel(const RingRuns rr, const uint16_t* __restrict__ ext,
                                                                    int n, int d) {
    pdl_wait();
    pdl_trigger();
    const int t = blockIdx.x, k = blockIdx.y;
    if (t >= rr.T[k]) return;
    ext_row_to_ring(ext + ((size_t) rr.e0[k] + n + t) * d, rr.ring[k], rr.p0[k], n, rr.T[k], t, d, rr.bak[k]);
}

__global__ void ring_restore_kernel(uint8_t* __restrict__ ring, const uint8_t* __restrict__ backup, long long p0, int n,
                                    int keep, size_t rb) {
    pdl_wait();
    pdl_trigger();
    const int t = keep + blockIdx.x;
    uint8_t* row = ring + (size_t) ((p0 + t) % n) * rb;
    for (size_t i = threadIdx.x; i < rb; i += blockDim.x) row[i] = backup[(size_t) t * rb + i];
}
__global__ void ring_restore_batch_kernel(const RingBatch b, long long p0, int n, int keep, size_t rb) {
    pdl_wait();
    pdl_trigger();
    const int t = keep + blockIdx.x, li = blockIdx.y;
    uint8_t* row = b.ring[li] + (size_t) ((p0 + t) % n) * rb;
    const uint8_t* src = b.bak[li] + (size_t) t * rb;
    for (size_t i = threadIdx.x; i < rb; i += blockDim.x) row[i] = src[i];
}

__global__ void comp_restore_batch_kernel(const CompBatch b, long long p0, int keep, int d) {
    pdl_wait();
    pdl_trigger();
    const int li = blockIdx.x, R = b.ratio[li];
    for (int i = threadIdx.x; i < R * d; i += blockDim.x) {
        const int slot = i / d, e = i % d;
        float kv = b.snap[li][i], sc = b.snap[li][(size_t) R * d + i];   // (the last kept row at the slot, else the snapshot)
        for (int t = 0; t < keep; ++t)
            if ((int) ((p0 + t) % R) == slot) {
                kv = b.kv[li][(size_t) t * d + e];
                sc = b.score[li][(size_t) t * d + e];
            }
        b.kv_state[li][i] = kv;
        b.score_state[li][i] = sc;
    }
}

__global__ void hc_mean_kernel(const float* __restrict__ h, int hc, int dim, float* __restrict__ out,
                               long long out_stride) {
    pdl_wait();
    pdl_trigger();
    const int e = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (e >= dim) return;
    float a = 0.0f;
    for (int s = 0; s < hc; ++s) a += h[((size_t) t * hc + s) * dim + e];
    out[(long long) t * out_stride + e] = a / (float) hc;
}

__global__ void iota_rows_kernel(int* out, int n, int stride) {
    pdl_wait();
    pdl_trigger();
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[(size_t) t * stride + i] = i;
}
__global__ void iota_rows_at_kernel(int* out, IotaRows r, int stride) {
    pdl_wait();
    pdl_trigger();
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < r.n[t]; i += blockDim.x) out[(size_t) t * stride + i] = r.base[t] + i;
}

// a warp a vocabulary row: E[*tok] (shared memory) . H[v]
__global__ void __launch_bounds__(kThreads) markov_kernel(float* __restrict__ logits, const uint16_t* __restrict__ E,
                                                          const uint16_t* __restrict__ H, const int* __restrict__ tok,
                                                          int V, int R) {
    pdl_wait();
    pdl_trigger();
    extern __shared__ float er[];
    const uint16_t* erow = E + (size_t) (*tok) * R;
    for (int i = threadIdx.x; i < R; i += blockDim.x) er[i] = bf16f(erow[i]);
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int v = blockIdx.x * (kThreads / 32) + (threadIdx.x >> 5);
    if (v >= V) return;
    const uint16_t* hr = H + (size_t) v * R;
    float a = 0.0f;
    for (int c = lane * 8; c < R; c += 32 * 8) {
        const uint4 q = *(const uint4*) (hr + c);
        const __half2* hp = (const __half2*) &q;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(hp[i]);
            a += f.x * er[c + 2 * i] + f.y * er[c + 2 * i + 1];
        }
    }
    a = warp_sum(a);
    if (lane == 0) logits[v] += a;
}

// (DS4_MARKOV_Q8) the same bias from the markov head as Q8_0 blocks (ds4_markov_q8.hpp: 34 bytes, an F16 scale and 32
// int8; a row R / 32 blocks, only 2-byte aligned): lane l takes values 8 l .. 8 l + 7 of each 256, a quarter of one
// block - its 8 codes against E's row in F32, then times the block's scale.  Half the bytes markov_kernel reads; the
// sums differ from the F16 head's by the quantisation (the drafts may change, the verified tokens do not).  One row's
// code for markov_q8_kernel and markov_share_q8_kernel, so a head group's shares give the whole rows' bits
__device__ __forceinline__ float markov_row_q8(const uint8_t* __restrict__ hr, const float* er, int R, int lane) {
    float a = 0.0f;
    for (int c = lane * 8; c < R; c += 32 * 8) {
        const uint8_t* blk = hr + (size_t) (c >> 5) * 34;
        const float d = __half2float(__ushort_as_half(*(const uint16_t*) blk));
        const uint16_t* q = (const uint16_t*) (blk + 2 + (c & 31));
        float t = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint16_t v = q[i];
            t = fmaf((float) (int8_t) (v & 0xffu), er[c + 2 * i], t);
            t = fmaf((float) (int8_t) (v >> 8), er[c + 2 * i + 1], t);
        }
        a = fmaf(d, t, a);
    }
    return warp_sum(a);
}
__global__ void __launch_bounds__(kThreads) markov_q8_kernel(float* __restrict__ logits, const uint16_t* __restrict__ E,
                                                             const uint8_t* __restrict__ Hq,
                                                             const int* __restrict__ tok, int V, int R) {
    pdl_wait();
    pdl_trigger();
    extern __shared__ float er[];
    const uint16_t* erow = E + (size_t) (*tok) * R;
    for (int i = threadIdx.x; i < R; i += blockDim.x) er[i] = bf16f(erow[i]);
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int v = blockIdx.x * (kThreads / 32) + (threadIdx.x >> 5);
    if (v >= V) return;
    const float a = markov_row_q8(Hq + (size_t) v * (size_t) (R / 32) * 34, er, R, lane);
    if (lane == 0) logits[v] += a;
}

// ---------------------------------------------------------------- the markov bias over a head group (markov_share)
// a member's rows [v0, v0 + vn) of the bias (markov_kernel's sums, the prev token's E row already on the device, BF16)
__global__ void __launch_bounds__(kThreads) markov_share_kernel(float* __restrict__ logits,
                                                                const uint16_t* __restrict__ H,
                                                                const uint16_t* __restrict__ erow, int vn, int R) {
    pdl_wait();
    pdl_trigger();
    extern __shared__ float er[];
    for (int i = threadIdx.x; i < R; i += blockDim.x) er[i] = bf16f(erow[i]);
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int v = blockIdx.x * (kThreads / 32) + (threadIdx.x >> 5);
    if (v >= vn) return;
    const uint16_t* hr = H + (size_t) v * R;
    float a = 0.0f;
    for (int c = lane * 8; c < R; c += 32 * 8) {
        const uint4 q = *(const uint4*) (hr + c);
        const __half2* hp = (const __half2*) &q;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(hp[i]);
            a += f.x * er[c + 2 * i] + f.y * er[c + 2 * i + 1];
        }
    }
    a = warp_sum(a);
    if (lane == 0) logits[v] += a;
}
// (DS4_MARKOV_Q8) a member's rows of the bias from its rows of the Q8_0 head (markov_q8_kernel's sums)
__global__ void __launch_bounds__(kThreads) markov_share_q8_kernel(float* __restrict__ logits,
                                                                   const uint8_t* __restrict__ Hq,
                                                                   const uint16_t* __restrict__ erow, int vn, int R) {
    pdl_wait();
    pdl_trigger();
    extern __shared__ float er[];
    for (int i = threadIdx.x; i < R; i += blockDim.x) er[i] = bf16f(erow[i]);
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int v = blockIdx.x * (kThreads / 32) + (threadIdx.x >> 5);
    if (v >= vn) return;
    const float a = markov_row_q8(Hq + (size_t) v * (size_t) (R / 32) * 34, er, R, lane);
    if (lane == 0) logits[v] += a;
}
// (TLLX_LIVE_mk_sample) batched markov_share_q8 over 1..4 conversations at once: reads each Q8_0 block of Hq once
__global__ void __launch_bounds__(kThreads) markov_share_q8_multi_kernel(const MkMultiArgs a,
                                                                         const uint8_t* __restrict__ Hq, int vn,
                                                                         int R) {
    pdl_wait();
    pdl_trigger();
    extern __shared__ float er[];
    for (int u = 0; u < a.na; ++u) {
        const uint16_t* src = a.erow[u];
        float* dst = er + (size_t) u * R;
        for (int i = threadIdx.x; i < R; i += blockDim.x) dst[i] = bf16f(src[i]);
    }
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int v = blockIdx.x * (kThreads / 32) + (threadIdx.x >> 5);
    if (v >= vn) return;
    const uint8_t* hr = Hq + (size_t) v * (size_t) (R / 32) * 34;
    float acc[8] = {};
    for (int c = lane * 8; c < R; c += 32 * 8) {
        const uint8_t* blk = hr + (size_t) (c >> 5) * 34;
        const float d = __half2float(__ushort_as_half(*(const uint16_t*) blk));
        const uint16_t* q = (const uint16_t*) (blk + 2 + (c & 31));
        float w0[4], w1[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint16_t val = q[i];
            w0[i] = (float) (int8_t) (val & 0xffu);
            w1[i] = (float) (int8_t) (val >> 8);
        }
        for (int u = 0; u < a.na; ++u) {
            const float* eu = er + (size_t) u * R + c;
            float t = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                t = fmaf(w0[i], eu[2 * i], t);
                t = fmaf(w1[i], eu[2 * i + 1], t);
            }
            acc[u] = fmaf(d, t, acc[u]);
        }
    }
    for (int u = 0; u < a.na; ++u) {
        const float s = warp_sum(acc[u]);
        if (lane == 0) a.logits[u][v] += s;
    }
}
#if !defined(MAYA_USE_HIP)
// (Wave 4, TLLX_LIVE_mk_dp4a=1) Q8_0-quantized erow in shared memory + Volta native 4xINT8 __dp4a for markov_share_q8.
// Draft-only speculative bias (verified 100% losslessly by trunk): 4x faster arithmetic than scalar FP32 unpack.
__global__ void __launch_bounds__(kThreads) markov_share_q8_dp4a_kernel(float* __restrict__ logits,
                                                                        const uint8_t* __restrict__ Hq,
                                                                        const uint16_t* __restrict__ erow, int vn,
                                                                        int R) {
    pdl_wait();
    pdl_trigger();
    extern __shared__ unsigned char mk_smem[];   // int8_t eq[R], float ed[R/32]
    int8_t* eq = (int8_t*) mk_smem;
    float* ed = (float*) (mk_smem + ((size_t) R + 15) / 16 * 16);
    const int nb = R / 32, wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int b = wid; b < nb; b += kThreads / 32) {
        const float val = bf16f(erow[b * 32 + lane]);
        float am = fabsf(val);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        const float sc = am / 127.0f;
        eq[b * 32 + lane] = (int8_t) (am > 0.0f ? __float2int_rn(val / sc) : 0);
        if (lane == 0) ed[b] = sc;
    }
    __syncthreads();
    const int v = (int) blockIdx.x * (kThreads / 32) + wid;
    if (v >= vn) return;
    const uint8_t* hr = Hq + (size_t) v * (size_t) nb * 34;
    float a = 0.0f;
    for (int c = lane * 8; c < R; c += 32 * 8) {
        const int b = c >> 5;
        const uint8_t* blk = hr + (size_t) b * 34;
        const float d = __half2float(__ushort_as_half(*(const uint16_t*) blk)) * ed[b];
        const uint16_t* q = (const uint16_t*) (blk + 2 + (c & 31));
        const int w0 = (int) ((uint32_t) q[0] | ((uint32_t) q[1] << 16));
        const int w1 = (int) ((uint32_t) q[2] | ((uint32_t) q[3] << 16));
        const int2 ev = *(const int2*) (eq + c);
        const int dot = __dp4a(w0, ev.x, __dp4a(w1, ev.y, 0));
        a = fmaf(d, (float) dot, a);
    }
    a = warp_sum(a);
    if (lane == 0) logits[v] += a;
}
__global__ void __launch_bounds__(kThreads) markov_share_q8_multi_dp4a_kernel(const MkMultiArgs a,
                                                                              const uint8_t* __restrict__ Hq, int vn,
                                                                              int R) {
    pdl_wait();
    pdl_trigger();
    extern __shared__ unsigned char mk_smem[];   // int8_t eq[na][R], float ed[na][R/32]
    const int nb = R / 32, wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const size_t eq_bytes = ((size_t) a.na * (size_t) R + 15) / 16 * 16;
    int8_t* eq = (int8_t*) mk_smem;
    float* ed = (float*) (mk_smem + eq_bytes);
    for (int u = 0; u < a.na; ++u) {
        const uint16_t* src = a.erow[u];
        for (int b = wid; b < nb; b += kThreads / 32) {
            const float val = bf16f(src[b * 32 + lane]);
            float am = fabsf(val);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            const float sc = am / 127.0f;
            eq[(size_t) u * R + b * 32 + lane] = (int8_t) (am > 0.0f ? __float2int_rn(val / sc) : 0);
            if (lane == 0) ed[(size_t) u * nb + b] = sc;
        }
    }
    __syncthreads();
    const int v = (int) blockIdx.x * (kThreads / 32) + wid;
    if (v >= vn) return;
    const uint8_t* hr = Hq + (size_t) v * (size_t) nb * 34;
    float acc[8] = {};
    for (int c = lane * 8; c < R; c += 32 * 8) {
        const int b = c >> 5;
        const uint8_t* blk = hr + (size_t) b * 34;
        const float dh = __half2float(__ushort_as_half(*(const uint16_t*) blk));
        const uint16_t* q = (const uint16_t*) (blk + 2 + (c & 31));
        const int w0 = (int) ((uint32_t) q[0] | ((uint32_t) q[1] << 16));
        const int w1 = (int) ((uint32_t) q[2] | ((uint32_t) q[3] << 16));
        for (int u = 0; u < a.na; ++u) {
            const int2 ev = *(const int2*) (eq + (size_t) u * R + c);
            const int dot = __dp4a(w0, ev.x, __dp4a(w1, ev.y, 0));
            acc[u] = fmaf(dh * ed[(size_t) u * nb + b], (float) dot, acc[u]);
        }
    }
    for (int u = 0; u < a.na; ++u) {
        const float s = warp_sum(acc[u]);
        if (lane == 0) a.logits[u][v] += s;
    }
}
#endif
// (TLLX_LIVE_mk_sample) shard top-k selection matching sampler.cu's exact composite order (ordered(val) << 32) | ~id
__device__ __forceinline__ void draft_topk_row(const float* __restrict__ row, int vn, int v0, int k_req,
                                                          MkTopkSlot* slot, unsigned seq) {
    pdl_wait();
    pdl_trigger();
    const int k = min(min(k_req, kMkTopkMax), vn);
    if (k <= 0) {
        if (threadIdx.x == 0) {
            slot->count = 0;
            __threadfence_system();
            *(volatile unsigned*) &slot->seq = seq;
        }
        return;
    }
    constexpr int kBins = 2048, kCap = 1024;
    __shared__ unsigned int pool[kBins + 1024];
    __shared__ unsigned int sh_prefix, sh_remaining, sh_ncand, sh_tie_base, sh_ncoarse;
    __shared__ int sh_bin;
    unsigned int* coarse = pool;
    unsigned int* ccand_u = pool;
    int* ccand_i = (int*) pool + kCap;
    unsigned int* hist = pool;
    unsigned int* cand_u = pool + 256;
    int* cand_i = (int*) pool + 256 + kMkTopkMax;
    unsigned int* scan = pool + kBins;

    for (int b = threadIdx.x; b < kBins; b += blockDim.x) coarse[b] = 0u;
    if (threadIdx.x == 0) sh_ncoarse = 0u;
    __syncthreads();
    for (int v = threadIdx.x; v < vn; v += blockDim.x) atomicAdd(&coarse[mk_ordered(row[v]) >> 21], 1u);
    __syncthreads();
    {
        const int nt = (int) blockDim.x, per = (kBins + nt - 1) / nt;
        const int b_hi = kBins - 1 - (int) threadIdx.x * per;
        unsigned int mine = 0u;
        for (int j = 0; j < per && b_hi - j >= 0; ++j) mine += coarse[b_hi - j];
        scan[threadIdx.x] = mine;
        __syncthreads();
        for (int off = 1; off < nt; off <<= 1) {
            const unsigned int add = (int) threadIdx.x >= off ? scan[threadIdx.x - off] : 0u;
            __syncthreads();
            scan[threadIdx.x] += add;
            __syncthreads();
        }
        unsigned int above = scan[threadIdx.x] - mine;
        if (above < (unsigned int) k && above + mine >= (unsigned int) k) {
            for (int j = 0; j < per && b_hi - j >= 0; ++j) {
                above += coarse[b_hi - j];
                if (above >= (unsigned int) k) { sh_bin = b_hi - j; sh_tie_base = above; break; }
            }
        }
        __syncthreads();
    }
    const int bin = sh_bin;
    if (sh_tie_base <= (unsigned int) kCap) {
        for (int v = threadIdx.x; v < vn; v += blockDim.x) {
            const unsigned int u = mk_ordered(row[v]);
            if ((int) (u >> 21) >= bin) {
                const unsigned int at = atomicAdd(&sh_ncoarse, 1u);
                if (at < (unsigned int) kCap) { ccand_u[at] = u; ccand_i[at] = v; }
            }
        }
        __syncthreads();
        const int nc = (int) min(sh_ncoarse, (unsigned int) kCap);
        for (int i = threadIdx.x; i < nc; i += blockDim.x) {
            const unsigned int ui = ccand_u[i];
            const int ii = ccand_i[i];
            int r = 0;
            for (int j = 0; j < nc && r < k; ++j) {
                const unsigned int uj = ccand_u[j];
                r += uj > ui || (uj == ui && ccand_i[j] < ii);
            }
            if (r < k) {
                slot->val[r] = row[ii];
                slot->id[r] = v0 + ii;
            }
        }
    } else {
        if (threadIdx.x == 0) {
            sh_prefix = 0u;
            sh_remaining = (unsigned int) k;
            sh_ncand = 0u;
        }
        unsigned int mask = 0u;
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - 8 * pass;
            for (int b = threadIdx.x; b < 256; b += blockDim.x) hist[b] = 0u;
            __syncthreads();
            const unsigned int prefix = sh_prefix;
            for (int v = threadIdx.x; v < vn; v += blockDim.x) {
                const unsigned int u = mk_ordered(row[v]);
                if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 255u], 1u);
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                unsigned int cum = 0u, rem = sh_remaining;
                int d = 255;
                for (; d > 0; --d) {
                    if (cum + hist[d] >= rem) break;
                    cum += hist[d];
                }
                sh_remaining = rem - cum;
                sh_prefix = prefix | ((unsigned int) d << shift);
            }
            mask |= 255u << shift;
            __syncthreads();
        }
        const unsigned int T = sh_prefix;
        const unsigned int need = sh_remaining;
        for (int v = threadIdx.x; v < vn; v += blockDim.x) {
            const unsigned int u = mk_ordered(row[v]);
            if (u > T) {
                const unsigned int at = atomicAdd(&sh_ncand, 1u);
                if (at < (unsigned int) kMkTopkMax) { cand_u[at] = u; cand_i[at] = v; }
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) sh_tie_base = sh_ncand;
        {
            const int nt = (int) blockDim.x;
            const int chunk = (vn + nt - 1) / nt;
            const int lo = (int) threadIdx.x * chunk, hi = min(vn, lo + chunk);
            unsigned int mine = 0u;
            for (int v = lo; v < hi; ++v) mine += mk_ordered(row[v]) == T;
            scan[threadIdx.x] = mine;
            __syncthreads();
            for (int off = 1; off < nt; off <<= 1) {
                const unsigned int add = (int) threadIdx.x >= off ? scan[threadIdx.x - off] : 0u;
                __syncthreads();
                scan[threadIdx.x] += add;
                __syncthreads();
            }
            unsigned int rank = scan[threadIdx.x] - mine;
            for (int v = lo; v < hi && rank < need; ++v)
                if (mk_ordered(row[v]) == T) {
                    const unsigned int at = sh_tie_base + rank;
                    if (at < (unsigned int) kMkTopkMax) { cand_u[at] = T; cand_i[at] = v; }
                    ++rank;
                }
        }
        __syncthreads();
        if ((int) threadIdx.x < k) {
            const unsigned int ui = cand_u[threadIdx.x];
            const int ii = cand_i[threadIdx.x];
            int r = 0;
            for (int j = 0; j < k; ++j) {
                const unsigned int uj = cand_u[j];
                r += uj > ui || (uj == ui && cand_i[j] < ii);
            }
            slot->val[r] = row[ii];
            slot->id[r] = v0 + ii;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        slot->count = k;
        __threadfence_system();
        *(volatile unsigned*) &slot->seq = seq;
    }
}
__global__ void __launch_bounds__(1024) topk_share_kernel(const float* __restrict__ row, int vn, int v0, int k_req,
                                                          MkTopkSlot* slot, unsigned seq) {
    draft_topk_row(row, vn, v0, k_req, slot, seq);
}
__global__ void __launch_bounds__(1024) topk_share_dyn_kernel(const float* __restrict__ row, int vn, int v0, int k_req,
                                                              MkTopkSlot* slot, const unsigned* p_seq) {
    draft_topk_row(row, vn, v0, k_req, slot, *p_seq);
}

// (Wave 9C, #22, TLLX_LIVE_topk_fast=1) 16-SM 2-stage bit-exact topk_share:
// Stage 1 runs 16 blocks x 256 threads (~4,040 logits/block instead of 64,640 on 1 SM), writing each chunk's exact
// local top-k into 8 KB device scratch. Stage 2 merges the <= 1,024 candidates into slot, bit-identical to topk_share_kernel.
constexpr int kTopkFastBlocks = 16;
__global__ void __launch_bounds__(256) topk_share_p1_kernel(const float* __restrict__ row, int vn, int k,
                                                            uint64_t* __restrict__ out) {
    pdl_wait();
    pdl_trigger();
    const int nblk = (int) gridDim.x, bid = (int) blockIdx.x, tid = (int) threadIdx.x;
    const int lo = (int) (((long long) bid * vn) / nblk), hi = (int) (((long long) (bid + 1) * vn) / nblk);
    constexpr int kBins = 512, kCap = 512;
    __shared__ unsigned int coarse[kBins], scan[256], ccand_u[kCap], hist[256], cand_u[kMkTopkMax];
    __shared__ int ccand_i[kCap], cand_i[kMkTopkMax];
    __shared__ unsigned int sh_prefix, sh_remaining, sh_ncand, sh_tie_base, sh_ncoarse;
    __shared__ int sh_bin;

    for (int b = tid; b < kBins; b += 256) coarse[b] = 0u;
    if (tid == 0) { sh_ncoarse = 0u; sh_bin = 0; sh_tie_base = 0u; }
    __syncthreads();
    for (int v = lo + tid; v < hi; v += 256) atomicAdd(&coarse[mk_ordered(row[v]) >> 23], 1u);
    __syncthreads();
    {
        const int b_hi = kBins - 1 - tid * 2;
        unsigned int mine = coarse[b_hi] + coarse[b_hi - 1];
        scan[tid] = mine;
        __syncthreads();
        for (int off = 1; off < 256; off <<= 1) {
            const unsigned int add = tid >= off ? scan[tid - off] : 0u;
            __syncthreads();
            scan[tid] += add;
            __syncthreads();
        }
        unsigned int above = scan[tid] - mine;
        if (above < (unsigned int) k && above + mine >= (unsigned int) k) {
            if (above + coarse[b_hi] >= (unsigned int) k) {
                sh_bin = b_hi;
                sh_tie_base = above + coarse[b_hi];
            } else {
                sh_bin = b_hi - 1;
                sh_tie_base = above + mine;
            }
        }
        __syncthreads();
    }
    const int bin = sh_bin;
    uint64_t* const dst = out + (size_t) bid * k;
    if (sh_tie_base <= (unsigned int) kCap) {
        for (int v = lo + tid; v < hi; v += 256) {
            const unsigned int u = mk_ordered(row[v]);
            if ((int) (u >> 23) >= bin) {
                const unsigned int at = atomicAdd(&sh_ncoarse, 1u);
                if (at < (unsigned int) kCap) { ccand_u[at] = u; ccand_i[at] = v; }
            }
        }
        __syncthreads();
        const int nc = (int) min(sh_ncoarse, (unsigned int) kCap);
        for (int i = tid; i < nc; i += 256) {
            const unsigned int ui = ccand_u[i];
            const int ii = ccand_i[i];
            int r = 0;
            for (int j = 0; j < nc && r < k; ++j) {
                const unsigned int uj = ccand_u[j];
                r += uj > ui || (uj == ui && ccand_i[j] < ii);
            }
            if (r < k) dst[r] = ((uint64_t) ui << 32) | (uint32_t) ii;
        }
    } else {
        if (tid == 0) { sh_prefix = 0u; sh_remaining = (unsigned int) k; sh_ncand = 0u; }
        unsigned int mask = 0u;
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - 8 * pass;
            hist[tid] = 0u;
            __syncthreads();
            const unsigned int prefix = sh_prefix;
            for (int v = lo + tid; v < hi; v += 256) {
                const unsigned int u = mk_ordered(row[v]);
                if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 255u], 1u);
            }
            __syncthreads();
            if (tid == 0) {
                unsigned int cum = 0u, rem = sh_remaining;
                int d = 255;
                for (; d > 0; --d) {
                    if (cum + hist[d] >= rem) break;
                    cum += hist[d];
                }
                sh_remaining = rem - cum;
                sh_prefix = prefix | ((unsigned int) d << shift);
            }
            mask |= 255u << shift;
            __syncthreads();
        }
        const unsigned int T = sh_prefix;
        const unsigned int need = sh_remaining;
        for (int v = lo + tid; v < hi; v += 256) {
            const unsigned int u = mk_ordered(row[v]);
            if (u > T) {
                const unsigned int at = atomicAdd(&sh_ncand, 1u);
                if (at < (unsigned int) kMkTopkMax) { cand_u[at] = u; cand_i[at] = v; }
            }
        }
        __syncthreads();
        if (tid == 0) sh_tie_base = sh_ncand;
        {
            const int sub = (hi - lo + 255) / 256;
            const int slo = lo + tid * sub, shi = min(hi, slo + sub);
            unsigned int mine = 0u;
            for (int v = slo; v < shi; ++v) mine += mk_ordered(row[v]) == T;
            scan[tid] = mine;
            __syncthreads();
            for (int off = 1; off < 256; off <<= 1) {
                const unsigned int add = tid >= off ? scan[tid - off] : 0u;
                __syncthreads();
                scan[tid] += add;
                __syncthreads();
            }
            unsigned int rank = scan[tid] - mine;
            for (int v = slo; v < shi && rank < need; ++v)
                if (mk_ordered(row[v]) == T) {
                    const unsigned int at = sh_tie_base + rank;
                    if (at < (unsigned int) kMkTopkMax) { cand_u[at] = T; cand_i[at] = v; }
                    ++rank;
                }
        }
        __syncthreads();
        if (tid < k) {
            const unsigned int ui = cand_u[tid];
            const int ii = cand_i[tid];
            int r = 0;
            for (int j = 0; j < k; ++j) {
                const unsigned int uj = cand_u[j];
                r += uj > ui || (uj == ui && cand_i[j] < ii);
            }
            dst[r] = ((uint64_t) ui << 32) | (uint32_t) ii;
        }
    }
}

__device__ __forceinline__ void topk_share_p2_row(const uint64_t* __restrict__ in, const float* __restrict__ row,
                                                  int n_tot, int v0, int k, MkTopkSlot* slot, unsigned seq) {
    pdl_wait();
    pdl_trigger();
    const int tid = (int) threadIdx.x;
    __shared__ unsigned int su[kTopkFastBlocks * kMkTopkMax];
    __shared__ int si[kTopkFastBlocks * kMkTopkMax];
    for (int i = tid; i < n_tot; i += 256) {
        const uint64_t e = in[i];
        su[i] = (unsigned int) (e >> 32);
        si[i] = (int) (uint32_t) (e & 0xffffffffu);
    }
    __syncthreads();
    for (int i = tid; i < n_tot; i += 256) {
        const unsigned int ui = su[i];
        const int ii = si[i];
        int r = 0;
        for (int j = 0; j < n_tot && r < k; ++j) {
            const unsigned int uj = su[j];
            r += uj > ui || (uj == ui && si[j] < ii);
        }
        if (r < k) {
            slot->val[r] = row[ii];
            slot->id[r] = v0 + ii;
        }
    }
    __syncthreads();
    if (tid == 0) {
        slot->count = k;
        __threadfence_system();
        *(volatile unsigned*) &slot->seq = seq;
    }
}
__global__ void __launch_bounds__(256) topk_share_p2_kernel(const uint64_t* __restrict__ in, const float* __restrict__ row,
                                                            int n_tot, int v0, int k, MkTopkSlot* slot, unsigned seq) {
    topk_share_p2_row(in, row, n_tot, v0, k, slot, seq);
}
__global__ void __launch_bounds__(256) topk_share_p2_dyn_kernel(const uint64_t* __restrict__ in,
                                                                const float* __restrict__ row, int n_tot, int v0, int k,
                                                                MkTopkSlot* slot, const unsigned* p_seq) {
    topk_share_p2_row(in, row, n_tot, v0, k, slot, *p_seq);
}
// (TLLX_LIVE_mk_sample) merge nm <= 4 shards' top-k lists, run exact sample_draft epilogue, broadcast pick, load E[pick]
__device__ __forceinline__ void draft_pick_row(const MkTopkSlot* slots, int nm, unsigned seq,
                                                                 const MarkSampleParams p,
                                                                 maya::kernels::SpecList* ql, int* tok,
                                                                 unsigned* bcast_slot, const uint16_t* E,
                                                                 uint16_t* erow, int R, double* scratch) {
    pdl_wait();
    __shared__ int cnts[4];
    __shared__ int offs[4];
    __shared__ int total_nc;
    __shared__ float cand_v[256];
    __shared__ unsigned int cand_u[256];
    __shared__ int cand_i[256];
    __shared__ float sel_val[kMkTopkMax];
    __shared__ int sel_ids[kMkTopkMax];
    __shared__ int s_pick;
    if ((int) threadIdx.x < nm) {
        while ((int) (*(volatile const unsigned*) &slots[threadIdx.x].seq - seq) < 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            __nanosleep(32);
#endif
        }
        __threadfence_system();
        int c = *(volatile const int*) &slots[threadIdx.x].count;
        if (c < 0) c = 0;
        if (c > kMkTopkMax) c = kMkTopkMax;
        cnts[threadIdx.x] = c;
    }
    __syncthreads();
    pdl_trigger();
    if (threadIdx.x == 0) {
        int tot = 0;
        for (int m = 0; m < nm; ++m) {
            offs[m] = tot;
            tot += cnts[m];
        }
        total_nc = tot;
    }
    __syncthreads();
    for (int m = 0; m < nm; ++m) {
        const int c = cnts[m];
        if ((int) threadIdx.x < c) {
            const float v = *(volatile const float*) &slots[m].val[threadIdx.x];
            const int id = *(volatile const int*) &slots[m].id[threadIdx.x];
            const int dst = offs[m] + (int) threadIdx.x;
            cand_v[dst] = v;
            cand_u[dst] = mk_ordered(v);
            cand_i[dst] = id;
        }
    }
    __syncthreads();
    const int nc = total_nc;
    const int eff_k = mk_effective_k(p.top_k, nc);
    if ((int) threadIdx.x < nc) {
        const unsigned int ui = cand_u[threadIdx.x];
        const int ii = cand_i[threadIdx.x];
        int r = 0;
        for (int j = 0; j < nc && r < eff_k; ++j) {
            const unsigned int uj = cand_u[j];
            r += uj > ui || (uj == ui && cand_i[j] < ii);
        }
        if (r < eff_k) {
            sel_ids[r] = ii;
            sel_val[r] = cand_v[threadIdx.x];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int pick = eff_k > 0 ? mk_sample_epilogue(sel_ids, sel_val, eff_k, p, &ql->n, ql->ids, ql->p, scratch) : 0;
        s_pick = pick;
        *tok = pick;
        if (bcast_slot != nullptr) {
            bcast_slot[1] = (unsigned) pick;
            __threadfence_system();
            *(volatile unsigned*) (bcast_slot + 2) = seq;
        }
    }
    __syncthreads();
    const int pick = s_pick;
#if defined(MAYA_USE_HIP)
    for (int i = threadIdx.x; i < R; i += blockDim.x) erow[i] = E[(size_t) pick * R + i];
#else
    for (int i = threadIdx.x; i < R; i += blockDim.x) erow[i] = __ldcv(E + (size_t) pick * R + i);
#endif
}
__global__ void __launch_bounds__(256) markov_sample_pick_kernel(const MkTopkSlot* slots, int nm, unsigned seq,
                                                                 const MarkSampleParams p,
                                                                 maya::kernels::SpecList* ql, int* tok,
                                                                 unsigned* bcast_slot, const uint16_t* E,
                                                                 uint16_t* erow, int R) {
    double weights[kMkTopkMax];
    draft_pick_row(slots, nm, seq, p, ql, tok, bcast_slot, E, erow, R, weights);
}
__global__ void __launch_bounds__(256, 1) markov_sample_pick_dyn_kernel(const MkTopkSlot* slots, int nm,
                                                                        const unsigned* p_seq,
                                                                        const MarkSampleParams* p_mp,
                                                                        maya::kernels::SpecList* ql, int* tok,
                                                                        unsigned* bcast_slot, const uint16_t* E,
                                                                        uint16_t* erow, int R) {
    __shared__ double weights[kMkTopkMax];
    draft_pick_row(slots, nm, *p_seq, *p_mp, ql, tok, bcast_slot, E, erow, R, weights);
}
// (TLLX_LIVE_mk_sample) non-lead member receives lead's sampled pick and loads E[pick] into erow
__device__ __forceinline__ void draft_follow_row(const unsigned* bcast_slot, unsigned seq, int* tok,
                                                            const uint16_t* E, uint16_t* erow, int R) {
    pdl_wait();
    __shared__ int s_pick;
    if (threadIdx.x == 0) {
        while ((int) (*(volatile const unsigned*) (bcast_slot + 2) - seq) < 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            __nanosleep(32);
#endif
        }
        const int pick = (int) *(volatile const unsigned*) (bcast_slot + 1);
        s_pick = pick;
        if (tok != nullptr) *tok = pick;
    }
    __syncthreads();
    pdl_trigger();
    const int pick = s_pick;
#if defined(MAYA_USE_HIP)
    for (int i = threadIdx.x; i < R; i += blockDim.x) erow[i] = E[(size_t) pick * R + i];
#else
    for (int i = threadIdx.x; i < R; i += blockDim.x) erow[i] = __ldcv(E + (size_t) pick * R + i);
#endif
}
__global__ void __launch_bounds__(256) markov_follow_kernel(const unsigned* bcast_slot, unsigned seq, int* tok,
                                                            const uint16_t* E, uint16_t* erow, int R) {
    draft_follow_row(bcast_slot, seq, tok, E, erow, R);
}
__global__ void __launch_bounds__(256) markov_follow_dyn_kernel(const unsigned* bcast_slot, const unsigned* p_seq,
                                                                int* tok, const uint16_t* E, uint16_t* erow, int R) {
    draft_follow_row(bcast_slot, *p_seq, tok, E, erow, R);
}
__global__ void __launch_bounds__(1024) draft_topk_kernel(const MkDrawBatch a, const float* logits, int stride,
                                                         int vn, int v0, MkTopkSlot* slots, int nm, unsigned seq) {
    const int u = blockIdx.x, r = a.row[u];
    draft_topk_row(logits + (size_t) r * stride, vn, v0, mk_effective_k(a.params[u].top_k, vn),
                   slots + r * nm, seq);
}
// Two or three blocks in the entire grid. Keep the sampler's doubles in registers over occupancy.
__global__ void __launch_bounds__(256, 1) draft_pick_kernel(const MkDrawBatch a, const MkTopkSlot* slots, int nm,
                                                        unsigned seq, maya::kernels::SpecList* lists, int* tok,
                                                        unsigned* bcast, const uint16_t* E, uint16_t* erow, int R) {
    __shared__ double weights[kMkTopkMax];   // one sampler per block
    const int u = blockIdx.x, r = a.row[u];
    draft_pick_row(slots + r * nm, nm, seq, a.params[u], lists + a.list[u], tok + a.token[u],
                   bcast + r * nm * 4, E, erow + a.embed[u] * R, R, weights);
}
__global__ void __launch_bounds__(256) draft_follow_kernel(const MkDrawBatch a, int nm, unsigned seq, int* tok,
                                                          const unsigned* bcast, const uint16_t* E, uint16_t* erow, int R) {
    const int u = blockIdx.x;
    draft_follow_row(bcast + a.row[u] * nm * 4, seq, tok + a.token[u], E, erow + a.embed[u] * R, R);
}
// the share's argmax (the greedy sampler's rule: the larger value, on a tie the lower index) -> slot {value, v0 + i,
// seq}, the seq last
__device__ __forceinline__ void argmax_share_row(const float* __restrict__ row, int vn, int v0,
                                                 unsigned* slot, unsigned seq) {
    pdl_wait();
    pdl_trigger();
    __shared__ float sv[32];
    __shared__ int si[32];
    float bv = __int_as_float(0xff800000);
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < vn; i += blockDim.x) {
        const float x = row[i];
        if (x > bv) bv = x, bi = i;   // (ascending: the lowest index of a tie stays)
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
    }
    if ((threadIdx.x & 31) == 0) sv[threadIdx.x >> 5] = bv, si[threadIdx.x >> 5] = bi;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < (int) (blockDim.x >> 5); ++w)
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) bv = sv[w], bi = si[w];
        slot[0] = __float_as_uint(bv);
        slot[1] = (unsigned) (v0 + (bi == 0x7fffffff ? 0 : bi));
        __threadfence_system();
        *(volatile unsigned*) (slot + 2) = seq;
    }
}
__global__ void __launch_bounds__(1024) argmax_share_kernel(const float* __restrict__ row, int vn, int v0,
                                                           unsigned* slot, unsigned seq) {
    argmax_share_row(row, vn, v0, slot, seq);
}
__global__ void __launch_bounds__(1024) argmax_share_dyn_kernel(const float* __restrict__ row, int vn, int v0,
                                                               unsigned* slot, const unsigned* p_seq) {
    argmax_share_row(row, vn, v0, slot, *p_seq);
}
// every member's share argmax of this step (slots nm apart) -> the global one into *tok, and its E row (host-mapped
// BF16 [V][R]) into erow for the next step's bias
__device__ __forceinline__ void markov_pick_row(const unsigned* slots, int nm, unsigned seq, int* tok,
                                                const uint16_t* E, uint16_t* erow, int R) {
    pdl_wait();
    __shared__ int pick;
    __shared__ float sv[256];
    __shared__ int si[256];
    if ((int) threadIdx.x < nm) {   // (each member's slot read by a thread of its own: host memory, a PCIe round trip each)
        while ((int) (*(volatile const unsigned*) (slots + (size_t) threadIdx.x * 4 + 2) - seq) < 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            __nanosleep(32);
#endif
        }
        sv[threadIdx.x] = __uint_as_float(*(volatile const unsigned*) (slots + (size_t) threadIdx.x * 4));
        si[threadIdx.x] = (int) *(volatile const unsigned*) (slots + (size_t) threadIdx.x * 4 + 1);
    }
    __syncthreads();
    pdl_trigger();   // (after the spin, as wait_seq_kernel's)
    if (threadIdx.x == 0) {
        float bv = __int_as_float(0xff800000);
        int bi = 0x7fffffff;
        for (int m = 0; m < nm; ++m) {   // (members in vocabulary order: a tie keeps the lower index)
            const float v = sv[m];
            const int i = si[m];
            if (v > bv || (v == bv && i < bi)) bv = v, bi = i;
        }
        pick = bi;
        *tok = bi;
    }
    __syncthreads();
#if defined(MAYA_USE_HIP)   // (E is fixed once loaded: a plain load is as fresh)
    for (int i = threadIdx.x; i < R; i += blockDim.x) erow[i] = E[(size_t) pick * R + i];
#else
    for (int i = threadIdx.x; i < R; i += blockDim.x) erow[i] = __ldcv(E + (size_t) pick * R + i);
#endif
}
__global__ void markov_pick_kernel(const unsigned* slots, int nm, unsigned seq, int* tok, const uint16_t* E,
                                   uint16_t* erow, int R) {
    markov_pick_row(slots, nm, seq, tok, E, erow, R);
}
__global__ void __launch_bounds__(256) markov_pick_dyn_kernel(const unsigned* slots, int nm, const unsigned* p_seq,
                                                              int* tok, const uint16_t* E, uint16_t* erow, int R) {
    markov_pick_row(slots, nm, *p_seq, tok, E, erow, R);
}

__global__ void __launch_bounds__(1024) confidence_kernel(const float* __restrict__ x, const uint16_t* __restrict__ E,
                                                          const int* __restrict__ tok, const float* __restrict__ w,
                                                          int dim, int R, float* __restrict__ out) {
    pdl_wait();
    pdl_trigger();
    const int t = blockIdx.x;
    const float* xt = x + (size_t) t * dim;
    const uint16_t* er = E + (size_t) tok[t] * R;
    float a = 0.0f;
    for (int i = threadIdx.x; i < dim + R; i += blockDim.x) a += w[i] * (i < dim ? xt[i] : bf16f(er[i - dim]));
    a = block_sum(a);
    if (threadIdx.x == 0) out[t] = 1.0f / (1.0f + expf(-a));
}

// ---------------------------------------------------------------- engram
__global__ void engram_dequant_kernel(const uint8_t* __restrict__ rows, const uint8_t* __restrict__ scales, int hd,
                                      float* __restrict__ out, int fmt) {
    pdl_wait();
    pdl_trigger();
    const int r = blockIdx.x;
    if (fmt != 0) {   // (ggml Q6_K / IQ4_NL / Q5_K blocks at the row's start: eg_block_value)
        for (int e = threadIdx.x; e < hd; e += blockDim.x)
            out[(size_t) r * hd + e] = eg_block_value(rows + (size_t) r * hd, e, fmt);
        return;
    }
    for (int e = threadIdx.x; e < hd; e += blockDim.x) {
        const float hv = e4m3_value(rows[(size_t) r * hd + e]);
        const uint8_t sb = scales[(size_t) r * (hd / 32) + e / 32];
        const float s = sb == 0xffu ? __int_as_float(0x7fc00000) : (sb == 0 ? 5.877471754111438e-39f
                                                                            : __uint_as_float((uint32_t) sb << 23));
        out[(size_t) r * hd + e] = hv * s;
    }
}

__global__ void __launch_bounds__(1024) engram_gate_kernel(float* __restrict__ h, const float* __restrict__ kv,
                                                           const float* __restrict__ w, int hc, int dim, float eps) {
    pdl_wait();
    pdl_trigger();
    const int k = blockIdx.x, t = blockIdx.y;
    float* hk = h + ((size_t) t * hc + k) * dim;
    const float* kvt = kv + (size_t) t * (hc + 1) * dim;
    const float* key = kvt + (size_t) k * dim;
    const float* val = kvt + (size_t) hc * dim;
    const float* wk = w + (size_t) k * dim;
    float sh = 0.0f, sk = 0.0f, sd = 0.0f;
    for (int e = threadIdx.x; e < dim; e += blockDim.x) {
        const float hv = hk[e], kv_ = key[e];
        sh += hv * hv;
        sk += kv_ * kv_;
        sd += hv * wk[e] * kv_;
    }
    sh = block_sum(sh);
    sk = block_sum(sk);
    sd = block_sum(sd);
    const float rstd = rsqrtf(sh / (float) dim + eps) * rsqrtf(sk / (float) dim + eps);
    const float dot = sd * rstd * rsqrtf((float) dim);
    const float sq = copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot);
    const float gate = 1.0f / (1.0f + expf(-sq));
    for (int e = threadIdx.x; e < dim; e += blockDim.x) hk[e] = hk[e] + gate * val[e];
}

__global__ void gather_kernel(const float* __restrict__ x, Gather g, int cols, float* __restrict__ out) {
    pdl_wait();
    pdl_trigger();
    const int r = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < cols) out[(size_t) r * cols + c] = x[(size_t) g.src[r] * cols + c];
}

// bytes [col0, col0 + width) of each row of a matrix `pitch` bytes a row, side by side into out (`width` bytes a row) -
// a byte at a time: any alignment (a GGUF type's blocks of 110 or 98 bytes)
__global__ void gather_cols_kernel(const uint8_t* __restrict__ src, size_t pitch, size_t col0, size_t width,
                                   uint8_t* __restrict__ out) {
    pdl_wait();
    pdl_trigger();
    const size_t r = blockIdx.y;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < width; i += (size_t) gridDim.x * blockDim.x)
        out[r * width + i] = src[r * pitch + col0 + i];
}

__global__ void combine_kernel(const float* __restrict__ ed, const float* __restrict__ cpu,
                               const float* __restrict__ sh, Combine cm, int dim, float* __restrict__ out) {
    pdl_wait();
    pdl_trigger();
    const int e = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (e >= dim) return;
    float a = 0.0f;
    for (int j = 0; j < cm.n[t]; ++j) a += cm.w[t][j] * ed[(size_t) cm.row[t][j] * dim + e];
    if (cpu != nullptr && cm.cpu[t]) a += cpu[(size_t) t * dim + e];
    if (sh != nullptr) a += sh[(size_t) t * dim + e];
    out[(size_t) t * dim + e] = a;
}

// [cpu-test: route-keep
// MAYA_DS4_RESIDENT_SKIP_W / _TOPK (CHANGES THE ANSWERS - Turbo; 0 = off): which of a token's k routed experts the
// decode keeps, wherever they live (VRAM too).  Rank = the weight order (sc, ties by pick order).  Dropped: a pick whose
// share of the route's weights is below rs_w, or whose rank is >= rs_k (rs_k > 0); the top-1 is always kept.  The kept
// weights are renormalised (DeepSeek's route weights sum to route_scale).  keep: the bit of each kept pick.
__device__ __forceinline__ unsigned route_keep(const float* sc, const int* pick, int k, float s, float rs_w, int rs_k,
                                               float& s_keep) {
    unsigned m = (k >= 32) ? 0xffffffffu : ((1u << k) - 1u);
    s_keep = s;
    if ((rs_w <= 0.0f && rs_k <= 0) || k < 2) return m;
    m = 0u;
    float sk = 0.0f;
    for (int r = 0; r < k; ++r) {
        const float v = sc[pick[r]];
        int rank = 0;
        for (int q = 0; q < k; ++q) {
            const float u = sc[pick[q]];
            rank += (q != r) && (u > v || (u == v && q < r));
        }
        const bool keep = rank == 0 || ((rs_k <= 0 || rank < rs_k) && !(rs_w > 0.0f && v < rs_w * s));
        if (keep) m |= 1u << r, sk += v;
    }
    s_keep = sk;
    return m;
}
// cpu-test]

// DS4_ROUTE_PRIOR (CHANGES THE ANSWERS; 0 = off, the kernel as it was): an expert vram[] holds (this GPU's VRAM table,
// the one plan_ptr is made from) gains `prior` on the biased score its pick is taken from - sqrt(softplus(logit)) +
// bias - so a near tie goes to the resident expert and fewer picks reach the CPU lane.  The weights stay the router's:
// sc of the picked experts, normalised over them to route_scale as before
__global__ void __launch_bounds__(512) route_publish_kernel(const float* __restrict__ logits,
                                                            const float* __restrict__ bias, int n, int k,
                                                            float route_scale, const unsigned long long* __restrict__ vram,
                                                            const float* __restrict__ x, int dim, int* idx, float* w,
                                                            unsigned long long* plan_ptr, Req* req,
                                                            const float* __restrict__ bias_vl, unsigned vl,
                                                            int* cpu_any, float rs_w, int rs_k,
                                                            unsigned* count, float prior, int x_vec, int x_fp16 = 0) {
    pdl_wait();
    pdl_trigger();
    __shared__ float sc[1024], bs[1024];
    __shared__ float bv[32];
    __shared__ int bi[32];
    __shared__ int pick[16];
    __shared__ int on_cpu;
    const int t = blockIdx.x;
    logits += (size_t) t * 1024;
    if (bias_vl != nullptr && ((vl >> t) & 1u)) bias = bias_vl;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float l = logits[i];
        const float sp = l > 20.0f ? l : log1pf(expf(l));
        sc[i] = sqrtf(sp);
        bs[i] = sc[i] + bias[i];
        if (prior > 0.0f && vram[i] != 0ull) bs[i] += prior;   // (DS4_ROUTE_PRIOR: the selection only, sc stays)
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    unsigned nf = 0u;   // (thread 0's: the picks that found no finite score)
    for (int r = 0; r < k; ++r) {
        float best = -FLT_MAX;
        int bix = 0x7fffffff;
        for (int i = threadIdx.x; i < n; i += blockDim.x)
            if (bs[i] > best || (bs[i] == best && i < bix)) best = bs[i], bix = i;
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bix, o);
            if (ov > best || (ov == best && oi < bix)) best = ov, bix = oi;
        }
        if (lane == 0) bv[wp] = best, bi[wp] = bix;
        __syncthreads();
        if (threadIdx.x == 0) {
            float b = -FLT_MAX;
            int ix = 0x7fffffff;
            for (int q = 0; q < (int) (blockDim.x >> 5); ++q)
                if (bv[q] > b || (bv[q] == b && bi[q] < ix)) b = bv[q], ix = bi[q];
            if (ix >= n) ix = 0, nf |= 1u << r;   // (no finite score left in the row: a pick in bounds, no weight)
            pick[r] = ix;
            bs[ix] = -FLT_MAX;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int r = 0; r < k; ++r) s += ((nf >> r) & 1u) ? 0.0f : sc[pick[r]];
        int cpu = 0;
        float sk;
        const unsigned keep = route_keep(sc, pick, k, s, rs_w, rs_k, sk) & ~nf;   // (a pick with no score: dropped)
        for (int r = 0; r < k; ++r) {
            const bool kept = (keep >> r) & 1u;   // (a dropped pick: no weight, off the device, not on the CPU lane)
            const float wv = kept ? sc[pick[r]] / (sk + 1e-20f) * route_scale : 0.0f;
            idx[(size_t) t * kPicks + r] = pick[r];
            w[(size_t) t * kPicks + r] = wv;
            plan_ptr[(size_t) t * kPicks + r] = kept ? vram[pick[r]] : 0ull;
            cpu |= kept && vram[pick[r]] == 0ull;
            if (count != nullptr && kept) atomicAdd(count + pick[r], 1u);   // (the profile's routes: the lane's rule)
            if (req != nullptr) {
                req->ids[t][r] = kept ? pick[r] : -1;
                req->w[t][r] = wv;
            }
        }
        on_cpu = cpu;
        if (cpu && cpu_any != nullptr) atomicOr(cpu_any, 1);
    }
    // the token's FFN input to the host only where the CPU lane reads it (a pick of its on the CPU lane): each row
    // 20 KB over PCIe, where most windows have none
    __syncthreads();
    if (req != nullptr && on_cpu) {
        if (x_fp16 && (dim & 3) == 0 && ((uintptr_t) req->x[t] & 15u) == 0 && ((uintptr_t) x & 15u) == 0) {
            const int d4 = dim >> 2;
            const float4* xs = (const float4*) (x + (size_t) t * dim);
            uint2* xd = (uint2*) req->x[t];
            for (int i = threadIdx.x; i < d4; i += blockDim.x) xd[i] = x_to_h4(xs[i]);
        } else if (x_vec && (dim & 3) == 0 && ((uintptr_t) req->x[t] & 15u) == 0 && ((uintptr_t) x & 15u) == 0) {
            const int d4 = dim >> 2;
            const float4* xs = (const float4*) (x + (size_t) t * dim);
            float4* xd = (float4*) req->x[t];
            for (int i = threadIdx.x; i < d4; i += blockDim.x) xd[i] = xs[i];
        } else {
            for (int i = threadIdx.x; i < dim; i += blockDim.x) req->x[t][i] = x[(size_t) t * dim + i];
        }
    }
}

// a later layer's m likely picks (route_kernel's choice from its logits) into req->ahead[t][off ..)
__global__ void __launch_bounds__(512) route_ahead_kernel(const float* __restrict__ logits,
                                                          const float* __restrict__ bias, int n, int m, Req* req,
                                                          int off) {
    pdl_wait();
    pdl_trigger();
    __shared__ float bs[1024];
    __shared__ float bv[32];
    __shared__ int bi[32];
    const int t = blockIdx.x;
    logits += (size_t) t * 1024;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float l = logits[i];
        const float sp = l > 20.0f ? l : log1pf(expf(l));
        bs[i] = sqrtf(sp) + bias[i];
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    for (int r = 0; r < m; ++r) {
        float best = -FLT_MAX;
        int bix = 0x7fffffff;
        for (int i = threadIdx.x; i < n; i += blockDim.x)
            if (bs[i] > best || (bs[i] == best && i < bix)) best = bs[i], bix = i;
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bix, o);
            if (ov > best || (ov == best && oi < bix)) best = ov, bix = oi;
        }
        if (lane == 0) bv[wp] = best, bi[wp] = bix;
        __syncthreads();
        if (threadIdx.x == 0) {
            float b = -FLT_MAX;
            int ix = 0x7fffffff;
            for (int q = 0; q < (int) (blockDim.x >> 5); ++q)
                if (bv[q] > b || (bv[q] == b && bi[q] < ix)) b = bv[q], ix = bi[q];
            req->ahead[t][off + r] = ix < n ? ix : -1;
            if (ix < n) bs[ix] = -FLT_MAX;
        }
        __syncthreads();
    }
}

// (DS4_ROUTE_FUSE, a decoded token: T 1) route_publish_kernel and route_ahead_kernel as the two blocks of one launch -
// block 0 the first's code for token 0 (ids / w / x of the request, idx / w / plan_ptr), block 1 the second's
// (ahead[0][off ..)): disjoint writes, read the same way; publish_kernel follows in a launch of its own, as
// route_publish launches it.  (=2, a window's T rows: the pair a row, t = blockIdx.y, both logits rows 1024 apart as
// the old kernels read them.)  The old kernels stay as they are: route_fuse_check (ds4_model.cu) compares the two
// [cpu-test: route-pair
// (DS4_PUB_FOLD) a route_pair block's end: every thread's stores ordered system-wide, then the block counts itself; the
// launch's last block (2 T of them) publishes as publish_kernel does - na, T, a system fence, then seq - and zeroes the
// count for the next launch
__device__ __forceinline__ void route_pair_arrive(const RoutePair& a) {
    if (a.pub_cnt == nullptr) return;
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x != 0) return;
    const unsigned total = gridDim.x * gridDim.y;
    if (atomicAdd(a.pub_cnt, 1u) != total - 1u) return;
    __threadfence_system();
    a.req->na[0] = a.na0;
    a.req->na[1] = a.na1;
    a.req->x_fmt = a.x_fp16;
    a.req->T = a.T;
    __threadfence_system();
    *(volatile unsigned*) &a.req->seq = a.seq;
    *(volatile unsigned*) a.pub_cnt = 0u;
}
// (Wave 12, TLLX_LIVE_pub_fold=2) ... and that last block then groups the window's plan by expert, as the launch after
// it would (glm_fast.cu's moe_win_group_par_kernel, a thread an entry: the same groups in the same order, the same
// members in entry order), so moe_win_group's launch goes too.  The request is published before: the lane never waits
// for the grouping.  Every row's plan was stored before its block counted itself, behind a system fence, and is read
// here behind the count and a fence - past the L1, which may hold nothing of it anyway (no block reads the plan)
constexpr int kRouteEnt = kWin * kPicks;
__device__ __forceinline__ void route_pair_arrive_group(const RoutePair& a) {
    __shared__ int last;
    __shared__ unsigned long long sp[kRouteEnt];
    __shared__ int first[kRouteEnt];
    if (a.req != nullptr) __threadfence_system();
    else __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned total = gridDim.x * gridDim.y;
        last = atomicAdd(a.pub_cnt, 1u) == total - 1u ? 1 : 0;
        if (last) {
            if (a.req != nullptr) {
                __threadfence_system();
                a.req->na[0] = a.na0;
                a.req->na[1] = a.na1;
                a.req->x_fmt = a.x_fp16;
                a.req->T = a.T;
                __threadfence_system();
                *(volatile unsigned*) &a.req->seq = a.seq;
            } else {
                __threadfence();
            }
            *(volatile unsigned*) a.pub_cnt = 0u;
        }
    }
    __syncthreads();
    if (!last) return;
    const int ne = a.T * kPicks;
    for (int e = threadIdx.x; e < ne; e += blockDim.x) {
        unsigned long long p = 0ull;
        if (e % kPicks < a.k) p = ((const volatile unsigned long long*) a.plan_ptr)[e];
        sp[e] = p;
    }
    __syncthreads();
    for (int e = threadIdx.x; e < ne; e += blockDim.x) {
        const unsigned long long p = sp[e];
        int f = -1;   // the entry's group: its plan's first entry
        if (p != 0ull) {
            f = e;
            for (int j = 0; j < e; ++j)
                if (sp[j] == p) {
                    f = j;
                    break;
                }
        }
        first[e] = f;
    }
    __syncthreads();
    for (int e = threadIdx.x; e < ne; e += blockDim.x) {
        const int f = first[e];
        if (f >= 0) {
            int start = 0, pos = 0, g = 0;   // the entries of the groups before this one, its members before e, its number
            for (int j = 0; j < ne; ++j) start += first[j] >= 0 && first[j] < f;
            for (int j = 0; j < e; ++j) pos += first[j] == f, g += first[j] == j;
            a.grp_ent[start + pos] = e;
            if (f == e) {
                a.grp_ptr[g] = sp[e];
                a.grp_start[g] = start;
            }
        }
    }
    if (threadIdx.x == 0) {
        int ng = 0, tot = 0;
        for (int j = 0; j < ne; ++j) {
            ng += first[j] == j;
            tot += first[j] >= 0;
        }
        a.grp_start[ng] = tot;
        *a.n_groups = ng;
    }
}
template <bool GRP>
__device__ __forceinline__ void route_pair_end(const RoutePair& a) {
    if constexpr (GRP) route_pair_arrive_group(a);
    else route_pair_arrive(a);
}
template <bool GRP>
__device__ __forceinline__ void route_pair_body(const RoutePair& a) {
    if (blockIdx.x == 0) {
        __shared__ float sc[1024], bs[1024];
        __shared__ float bv[32];
        __shared__ int bi[32];
        __shared__ int pick[16];
        __shared__ int on_cpu;
        const int t = blockIdx.y, n = a.n, k = a.k;
        const float* logits = a.logits + (size_t) t * 1024;
        const float* bias = a.bias;
        if (a.bias_vl != nullptr && ((a.vl >> t) & 1u)) bias = a.bias_vl;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const float l = logits[i];
            const float sp = l > 20.0f ? l : log1pf(expf(l));
            sc[i] = sqrtf(sp);
            bs[i] = sc[i] + bias[i];
            if (a.prior > 0.0f && a.vram[i] != 0ull) bs[i] += a.prior;   // (route_publish_kernel's prior)
        }
        __syncthreads();
        const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
        unsigned nf = 0u;   // (thread 0's: the picks that found no finite score)
        if (a.warp_topk) {   // (DS4_ROUTE_WARP: warp 0 alone, the same rule - the largest score, then the lowest index)
            if (wp == 0)
                for (int r = 0; r < k; ++r) {
                    float best = -FLT_MAX;
                    int bix = 0x7fffffff;
                    for (int i = lane; i < n; i += 32)
                        if (bs[i] > best || (bs[i] == best && i < bix)) best = bs[i], bix = i;
                    for (int o = 16; o > 0; o >>= 1) {
                        const float ov = __shfl_xor_sync(0xffffffffu, best, o);
                        const int oi = __shfl_xor_sync(0xffffffffu, bix, o);
                        if (ov > best || (ov == best && oi < bix)) best = ov, bix = oi;
                    }
                    if (lane == 0) {
                        int ix = bix;
                        if (ix >= n) ix = 0, nf |= 1u << r;
                        pick[r] = ix;
                        bs[ix] = -FLT_MAX;
                    }
                    __syncwarp();
                }
            __syncthreads();
        } else
        for (int r = 0; r < k; ++r) {
            float best = -FLT_MAX;
            int bix = 0x7fffffff;
            for (int i = threadIdx.x; i < n; i += blockDim.x)
                if (bs[i] > best || (bs[i] == best && i < bix)) best = bs[i], bix = i;
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, best, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bix, o);
                if (ov > best || (ov == best && oi < bix)) best = ov, bix = oi;
            }
            if (lane == 0) bv[wp] = best, bi[wp] = bix;
            __syncthreads();
            if (threadIdx.x == 0) {
                float b = -FLT_MAX;
                int ix = 0x7fffffff;
                for (int q = 0; q < (int) (blockDim.x >> 5); ++q)
                    if (bv[q] > b || (bv[q] == b && bi[q] < ix)) b = bv[q], ix = bi[q];
                if (ix >= n) ix = 0, nf |= 1u << r;   // (no finite score left in the row: a pick in bounds, no weight)
                pick[r] = ix;
                bs[ix] = -FLT_MAX;
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            float s = 0.0f;
            for (int r = 0; r < k; ++r) s += ((nf >> r) & 1u) ? 0.0f : sc[pick[r]];
            int cpu = 0;
            float sk;
            const unsigned keep = route_keep(sc, pick, k, s, a.rs_w, a.rs_k, sk) & ~nf;   // (a pick with no score: dropped)
            for (int r = 0; r < k; ++r) {
                const bool kept = (keep >> r) & 1u;
                const float wv = kept ? sc[pick[r]] / (sk + 1e-20f) * a.route_scale : 0.0f;
                a.idx[(size_t) t * kPicks + r] = pick[r];
                a.w[(size_t) t * kPicks + r] = wv;
                a.plan_ptr[(size_t) t * kPicks + r] = kept ? a.vram[pick[r]] : 0ull;
                cpu |= kept && a.vram[pick[r]] == 0ull;
                if (a.req != nullptr) {
                    a.req->ids[t][r] = kept ? pick[r] : -1;
                    a.req->w[t][r] = wv;
                }
            }
            on_cpu = cpu;
        }
        __syncthreads();
        if (a.req != nullptr && on_cpu && a.x_sent == 0) {
            if (a.x_fp16 && (a.dim & 3) == 0 && ((uintptr_t) a.req->x[t] & 15u) == 0 && ((uintptr_t) a.x & 15u) == 0) {
                const int d4 = a.dim >> 2;
                const float4* xs = (const float4*) (a.x + (size_t) t * a.dim);
                uint2* xd = (uint2*) a.req->x[t];
                for (int i = threadIdx.x; i < d4; i += blockDim.x) xd[i] = x_to_h4(xs[i]);
            } else if (a.x_vec && (a.dim & 3) == 0 && ((uintptr_t) a.req->x[t] & 15u) == 0 && ((uintptr_t) a.x & 15u) == 0) {
                const int d4 = a.dim >> 2;
                const float4* xs = (const float4*) (a.x + (size_t) t * a.dim);
                float4* xd = (float4*) a.req->x[t];
                for (int i = threadIdx.x; i < d4; i += blockDim.x) xd[i] = xs[i];
            } else {
                for (int i = threadIdx.x; i < a.dim; i += blockDim.x) a.req->x[t][i] = a.x[(size_t) t * a.dim + i];
            }
        }
        route_pair_end<GRP>(a);
        return;
    }
    __shared__ float bs[1024];
    __shared__ float bv[32];
    __shared__ int bi[32];
    const int t = blockIdx.y, n = a.a_n, m = a.m, off = a.off;
    const float* logits = a.a_logits + (size_t) t * 1024;
    const float* bias = a.a_bias;
    Req* req = a.req;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float l = logits[i];
        const float sp = l > 20.0f ? l : log1pf(expf(l));
        bs[i] = sqrtf(sp) + bias[i];
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    if (a.warp_topk) {   // (DS4_ROUTE_WARP: as block 0's)
        if (wp == 0)
            for (int r = 0; r < m; ++r) {
                float best = -FLT_MAX;
                int bix = 0x7fffffff;
                for (int i = lane; i < n; i += 32)
                    if (bs[i] > best || (bs[i] == best && i < bix)) best = bs[i], bix = i;
                for (int o = 16; o > 0; o >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, best, o);
                    const int oi = __shfl_xor_sync(0xffffffffu, bix, o);
                    if (ov > best || (ov == best && oi < bix)) best = ov, bix = oi;
                }
                if (lane == 0) {
                    req->ahead[t][off + r] = bix < n ? bix : -1;
                    if (bix < n) bs[bix] = -FLT_MAX;
                }
                __syncwarp();
            }
        route_pair_end<GRP>(a);
        return;
    }
    for (int r = 0; r < m; ++r) {
        float best = -FLT_MAX;
        int bix = 0x7fffffff;
        for (int i = threadIdx.x; i < n; i += blockDim.x)
            if (bs[i] > best || (bs[i] == best && i < bix)) best = bs[i], bix = i;
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bix, o);
            if (ov > best || (ov == best && oi < bix)) best = ov, bix = oi;
        }
        if (lane == 0) bv[wp] = best, bi[wp] = bix;
        __syncthreads();
        if (threadIdx.x == 0) {
            float b = -FLT_MAX;
            int ix = 0x7fffffff;
            for (int q = 0; q < (int) (blockDim.x >> 5); ++q)
                if (bv[q] > b || (bv[q] == b && bi[q] < ix)) b = bv[q], ix = bi[q];
            req->ahead[t][off + r] = ix < n ? ix : -1;
            if (ix < n) bs[ix] = -FLT_MAX;
        }
        __syncthreads();
    }
    route_pair_end<GRP>(a);
}
__global__ void __launch_bounds__(512) route_pair_kernel(const RoutePair a) { route_pair_body<false>(a); }
__global__ void __launch_bounds__(512) route_pair_group_kernel(const RoutePair a) { route_pair_body<true>(a); }

__global__ void publish_kernel(Req* req, int T, unsigned seq, int na0, int na1, Resp* resp, int* cpu_any,
                               const unsigned* host_done, int x_fmt = 0) {
    pdl_wait();
    pdl_trigger();
    __threadfence_system();
    req->na[0] = na0;
    req->na[1] = na1;
    req->x_fmt = x_fmt;
    req->T = T;
    __threadfence_system();
    *(volatile unsigned*) &req->seq = seq;
    if (resp == nullptr || cpu_any == nullptr) return;
    const int any = *(volatile int*) cpu_any;
    *cpu_any = 0;
    if (any || (int) (seq - *(volatile const unsigned*) host_done) >= kRing / 2) return;
    for (int t = 0; t < T; ++t) resp->cpu[t] = 0, resp->pmask[t] = 0;
    __threadfence_system();
    *(volatile unsigned*) &resp->seq = seq;
}
// cpu-test]

__global__ void wait_seq_kernel(const unsigned* seq_ptr, unsigned seq) {
    pdl_wait();
    if (threadIdx.x != 0) return;
    while (*(volatile const unsigned*) seq_ptr != seq) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        __nanosleep(200);
#endif
    }
    __threadfence_system();
    pdl_trigger();   // (only now: a kernel waiting behind a spin could hold the multiprocessors its flag's writer needs)
}

// (DS4_ATTN_PF) wait_seq_pf: wait_seq_kernel's wait in block 0, a read ahead in the others (ds4_kernels.cuh).  stop
// is read with each step's loads (issued after them, waited for with them) so the step does not wait for it alone;
// stop[1] is the sink
__global__ void __launch_bounds__(256) wait_seq_pf_kernel(const unsigned* seq_ptr, unsigned seq, const PfSet pf,
                                                          unsigned* stop, unsigned tok) {
    pdl_wait();
    if (blockIdx.x == 0) {
        if (threadIdx.x != 0) return;
        while (*(volatile const unsigned*) seq_ptr != seq) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            __nanosleep(200);
#endif
        }
        __threadfence_system();
        *(volatile unsigned*) stop = tok;
        pdl_trigger();   // (as wait_seq_kernel's)
        return;
    }
    constexpr int U = 8;
    const size_t st = (size_t) (gridDim.x - 1) * blockDim.x, t0 = (size_t) (blockIdx.x - 1) * blockDim.x + threadIdx.x;
    uint32_t acc = 0u;
    if (*(volatile const unsigned*) stop == tok) return;   // (the answer was in before this block started)
    for (int k = 0; k < pf.nr; ++k) {
        const uint4* p = pf.p[k];
        const size_t n = pf.n[k];
        for (size_t i = t0; i < n; i += U * st) {
            uint4 v[U];
#pragma unroll
            for (int u = 0; u < U; ++u) v[u] = i + u * st < n ? p[i + u * st] : make_uint4(0u, 0u, 0u, 0u);
            const unsigned sv = *(volatile const unsigned*) stop;
#pragma unroll
            for (int u = 0; u < U; ++u) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
            if (sv == tok) goto done;
        }
    }
done:
    if (acc == 0x9e3779b9u) atomicAdd(stop + 1, 1u);
}

__global__ void __launch_bounds__(256) helper_take_kernel(const Req* req, unsigned seq, int k, int dim,
                                                          const unsigned long long* __restrict__ tab, int n,
                                                          unsigned long long* plan, float* w, float* x, unsigned* ack,
                                                          const unsigned* quit) {
    __shared__ int live;
    if (threadIdx.x == 0) {   // (the request in host-mapped memory: read as the host's answers are, volatile)
        unsigned v;
        while ((int) ((v = *(volatile const unsigned*) &req->seq) - seq) < 0 && *(volatile const unsigned*) quit == 0u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            __nanosleep(200);
#endif
        }
        __threadfence_system();
        live = v == seq;
    }
    __syncthreads();
    const volatile Req* r = req;
    const int T = live ? min(max(r->T, 1), kWin) : 0;
    for (int j = threadIdx.x; j < kWin * kPicks; j += blockDim.x) {
        const int t = j / kPicks, i = j % kPicks;
        unsigned long long p = 0ull;
        if (t < T && i < k) {
            const int e = r->ids[t][i];
            if (e >= 0 && e < n) p = tab[e];
        }
        plan[j] = p;
        w[j] = p != 0ull ? r->w[t][i] : 0.0f;
    }
    for (int j = threadIdx.x; j < T * dim; j += blockDim.x) x[j] = r->x[j / dim][j % dim];
    __syncthreads();
    if (threadIdx.x == 0 && live) {
        __threadfence_system();
        *(volatile unsigned*) ack = seq;
    }
}

__global__ void signal_seq_kernel(unsigned* flag, unsigned seq) {
    __threadfence_system();
    *(volatile unsigned*) flag = seq;
}

__global__ void init_pre_kernel(float* pre, int T) {
    pdl_wait();
    pdl_trigger();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < T * 8) pre[i] = (i % 8) == 0 ? 1.0f : 0.0f;
}


// a segment's copy unit: 16 bytes where its ends and its size allow, else 4, else 1 (the packed FP4 index keys' rows
// are 68 bytes: a window's rows start and end off the 16)
__host__ __device__ __forceinline__ size_t xfer_unit(const Xfer& x, int i) {
    const size_t a = (size_t) x.src[i] | (size_t) x.dst[i] | x.bytes[i];
    return (a & 15) == 0 ? 16 : (a & 3) == 0 ? 4 : 1;
}
__host__ __device__ __forceinline__ size_t xfer_units(const Xfer& x) {
    size_t total = 0;
    for (int i = 0; i < x.n; ++i) total += x.bytes[i] / xfer_unit(x, i);
    return total;
}

// the hand-offs through host-mapped memory: a grid-stride copy of the segments (a unit a thread), then (put, flag
// given) the last block to finish sets the flag after a system fence; a get first waits for the flag
__device__ __forceinline__ void xfer_copy(const Xfer& x, bool from_host) {
    const size_t total = xfer_units(x);
    for (size_t q = (size_t) blockIdx.x * blockDim.x + threadIdx.x; q < total; q += (size_t) gridDim.x * blockDim.x) {
        size_t r = q;
        int i = 0;
        while (r >= x.bytes[i] / xfer_unit(x, i)) r -= x.bytes[i] / xfer_unit(x, i), ++i;
        const size_t u = xfer_unit(x, i);
        if (u == 16) {
            const uint4* src = (const uint4*) x.src[i] + r;
            ((uint4*) x.dst[i])[r] = from_host ? ld_fresh(src) : *src;
        } else if (u == 4) {
            const unsigned* src = (const unsigned*) x.src[i] + r;
            ((unsigned*) x.dst[i])[r] = from_host ? ld_fresh(src) : *src;
        } else {
            const unsigned char* src = (const unsigned char*) x.src[i] + r;
            ((unsigned char*) x.dst[i])[r] = from_host ? ld_fresh_byte(src) : *src;
        }
    }
}

__global__ void __launch_bounds__(kThreads) xfer_put_kernel(const Xfer x, unsigned* flag, unsigned seq, unsigned* cnt) {
    pdl_wait();
    pdl_trigger();
    xfer_copy(x, false);
    if (flag == nullptr) return;
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(cnt, 1u) == gridDim.x - 1) {
        *cnt = 0u;
        __threadfence_system();
        *(volatile unsigned*) flag = seq;
    }
}

// [cpu-test: wait
__device__ __forceinline__ void wait_at_least(const unsigned* flag, unsigned seq) {
    while ((int) (*(volatile const unsigned*) flag - seq) < 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        __nanosleep(100);
#endif
    }
}

// ar2_kernel's words: until the other member's word shows piece `want` (seq << 12 | k + 1) of this all-reduce, or a later
// piece of it.  No word of a later all-reduce can stand there: the other member writes a slot again only after this one
// read it.  Every other word is an old one.  (wait_at_least's signed order took a word 2^19 all-reduces old for a later
// one: a window launches only as many blocks as its rows need, so the words past them stand still, and after some three
// minutes of small windows - one conversation decoding - the first larger one went on at once and summed rows the other
// member had not written yet.)
template <bool kBackoff = false>
__device__ __forceinline__ void wait_piece(unsigned* flag, unsigned want, bool last) {
    const unsigned left = 4096u - (want & 4095u);   // (the pieces from this one to the all-reduce's last possible)
    unsigned ns = 100u;
    while (*(volatile const unsigned*) flag - want >= left) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        __nanosleep(ns);
        if constexpr (kBackoff) {
            if (ns < 800u) ns <<= 1;
        }
#else
        (void) ns;
#endif
    }
    // One consumer per word. Retire even blocks that may be inactive for
    // the next 2^20 generations. The following collective joins both ranks
    // before this slot can be reused, so no later publication can be lost.
    if (last) {
        *(volatile unsigned*) flag = 0;
        __threadfence_system();
    }
}

// cpu-test]
__global__ void __launch_bounds__(kThreads) xfer_get_kernel(const Xfer x, const unsigned* flag, unsigned seq) {
    pdl_wait();
    if (threadIdx.x == 0) wait_at_least(flag, seq);
    __syncthreads();
    pdl_trigger();   // (after the wait, as wait_seq_kernel's)
    xfer_copy(x, true);
}

// [cpu-test: xfer-one
// A block stays in one row. Select the widest safe unit independently
// for each row, including odd pitches and unaligned byte tails.
template<bool Get>
__device__ __forceinline__ void xfer_copy_1(const unsigned char* src, unsigned char* dst, size_t bytes) {
    const size_t a = (size_t) src | (size_t) dst | bytes;
    const unsigned unit = !(a & 15) ? 16 : !(a & 3) ? 4 : 1;
    for (size_t i = ((size_t) blockIdx.x * blockDim.x + threadIdx.x) * unit; i < bytes;
         i += (size_t) gridDim.x * blockDim.x * unit) {
        if (unit == 16) {
            const auto* p = (const uint4*) (src + i);
            *(uint4*) (dst + i) = Get ? ld_fresh(p) : *p;
        } else if (unit == 4) {
            const auto* p = (const unsigned*) (src + i);
            *(unsigned*) (dst + i) = Get ? ld_fresh(p) : *p;
        } else dst[i] = Get ? ld_fresh_byte(src + i) : src[i];
    }
}

__global__ void __launch_bounds__(kThreads) xfer_put_1_kernel(const unsigned char* src, size_t sp,
        unsigned char* dst, size_t dp, size_t bytes, unsigned* flag, unsigned seq, unsigned* cnt) {
    pdl_wait();
    pdl_trigger();
    xfer_copy_1<false>(src + blockIdx.y * sp, dst + blockIdx.y * dp, bytes);
    __threadfence_system();
    __syncthreads();
    if (!threadIdx.x && atomicAdd(cnt, 1u) == gridDim.x * gridDim.y - 1) {
        *cnt = 0;
        __threadfence_system();
        *(volatile unsigned*) flag = seq;
    }
}

__global__ void __launch_bounds__(kThreads) xfer_get_1_kernel(const unsigned char* src, size_t sp,
        unsigned char* dst, size_t dp, size_t bytes, const unsigned* flag, unsigned seq) {
    pdl_wait();
    if (!threadIdx.x) wait_at_least(flag, seq);
    __syncthreads();
    pdl_trigger();
    xfer_copy_1<true>(src + blockIdx.y * sp, dst + blockIdx.y * dp, bytes);
}

// cpu-test]

// (TLLX_LIVE_index_tp2) Bit-exact TP2 50/50 full-scan indexer pack / block-max / merge / gather kernels.
__global__ void __launch_bounds__(1024) topk_tp2_pack_direct_kernel(
    const float* __restrict__ vals, long long stride, Rows loc, int idx_off, IndexTp2 ix, int mi, unsigned seq) {
    pdl_wait();
    const int slot = (int) (seq % (unsigned) ix.slots);
    if (seq > (unsigned) ix.slots && threadIdx.x == 0)
        wait_at_least(ix.ack[1 - mi] + (size_t) slot * 32, seq - (unsigned) ix.slots);
    __syncthreads();
    const int t = blockIdx.x;
    const int n = loc.n[t], k = loc.k[t];
    float* dv = ix.val[mi] + ((size_t) slot * ix.max_t + (size_t) t) * ix.max_k;
    int* di = ix.idx[mi] + ((size_t) slot * ix.max_t + (size_t) t) * ix.max_k;
    int* dcnt = ix.cnt[mi] + (size_t) slot * ix.max_t + (size_t) t;
    uint32_t* dkth = ix.kth[mi] + (size_t) slot * ix.max_t + (size_t) t;
    if (n <= 0 || k <= 0) {
        if (threadIdx.x == 0) *dcnt = 0, *dkth = 0u;
        return;
    }
    const float* row = vals + (long long) t * stride;
    if (n <= k) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) dv[i] = row[i], di[i] = idx_off + i;
        if (threadIdx.x == 0) *dcnt = n, *dkth = 0u;
        return;
    }
    const uint32_t kth = topk_block<1>(n, k, [&](int i) { return ord_key(row[i]); },
                                       [&](int sl, int i) { dv[sl] = row[i], di[sl] = idx_off + i; });
    if (threadIdx.x == 0) *dcnt = k, *dkth = kth;
}

__global__ void __launch_bounds__(1024) topk_tp2_pack_seg_kernel(
    const float* __restrict__ vals, long long stride, Rows loc, int idx_off, int P, int K,
    const float* __restrict__ sv, const int* __restrict__ si, const int* __restrict__ sn,
    const uint32_t* __restrict__ sk, int cap, IndexTp2 ix, int mi, unsigned seq) {
    pdl_wait();
    const int slot = (int) (seq % (unsigned) ix.slots);
    if (seq > (unsigned) ix.slots && threadIdx.x == 0)
        wait_at_least(ix.ack[1 - mi] + (size_t) slot * 32, seq - (unsigned) ix.slots);
    __syncthreads();
    __shared__ int off[kTopkSegMax + 1];
    __shared__ uint32_t floor_s;
    extern __shared__ __align__(16) uint8_t pack_smem[];
    float* mv = (float*) pack_smem;
    int* mi_arr = (int*) (pack_smem + (size_t) cap * 4);
    __shared__ int warp_n[32], base_n;
    const int t = blockIdx.x;
    const int n = loc.n[t], k = loc.k[t];
    float* dv = ix.val[mi] + ((size_t) slot * ix.max_t + (size_t) t) * ix.max_k;
    int* di = ix.idx[mi] + ((size_t) slot * ix.max_t + (size_t) t) * ix.max_k;
    int* dcnt = ix.cnt[mi] + (size_t) slot * ix.max_t + (size_t) t;
    uint32_t* dkth = ix.kth[mi] + (size_t) slot * ix.max_t + (size_t) t;
    if (n <= 0 || k <= 0) {
        if (threadIdx.x == 0) *dcnt = 0, *dkth = 0u;
        return;
    }
    if (n <= k) {
        const float* row = vals + (long long) t * stride;
        for (int i = threadIdx.x; i < n; i += blockDim.x) dv[i] = row[i], di[i] = idx_off + i;
        if (threadIdx.x == 0) *dcnt = n, *dkth = 0u;
        return;
    }
    if (threadIdx.x == 0) {
        off[0] = 0;
        uint32_t f = 0u;
        for (int p = 0; p < P; ++p) {
            off[p + 1] = off[p] + sn[t * P + p];
            f = max(f, sk[t * P + p]);
        }
        floor_s = f;
        base_n = 0;
    }
    __syncthreads();
    const float* cv = sv + (size_t) t * P * K;
    const int* ci = si + (size_t) t * P * K;
    const uint32_t fl = floor_s;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, nw = (int) blockDim.x >> 5;
    bool fits = true;
    for (int p = 0; p < P && fits; ++p) {
        const int c = off[p + 1] - off[p];
        for (int j0 = 0; j0 < c; j0 += blockDim.x) {
            const int j = j0 + threadIdx.x;
            const float x = j < c ? cv[(size_t) p * K + j] : 0.0f;
            const bool keep = j < c && ord_key(x) >= fl;
            const unsigned m = __ballot_sync(0xffffffffu, keep);
            if (lane == 0) warp_n[wp] = __popc(m);
            __syncthreads();
            int b = base_n, tot = 0;
            for (int w = 0; w < nw; ++w) {
                if (w < wp) b += warp_n[w];
                tot += warp_n[w];
            }
            const int at = b + __popc(m & ((1u << lane) - 1u));
            if (keep && at < cap) mv[at] = x, mi_arr[at] = ci[(size_t) p * K + j];
            __syncthreads();
            if (threadIdx.x == 0) base_n += tot;
            __syncthreads();
            if (base_n > cap) {
                fits = false;
                break;
            }
        }
    }
    uint32_t kth = 0u;
    if (fits) {
        kth = topk_block<1>(base_n, k, [&](int i) { return ord_key(mv[i]); },
                            [&](int sl, int i) { dv[sl] = mv[i], di[sl] = mi_arr[i] + idx_off; });
    } else {
        auto at = [&](int i) {
            int lo = 0, hi = P;
            while (hi - lo > 1) {
                const int mid = (lo + hi) >> 1;
                if (off[mid] <= i) lo = mid;
                else hi = mid;
            }
            return (size_t) lo * K + (i - off[lo]);
        };
        kth = topk_block<1>(off[P], k, [&](int i) { return ord_key(cv[at(i)]); },
                            [&](int sl, int i) { const size_t p = at(i); dv[sl] = cv[p], di[sl] = ci[p] + idx_off; });
    }
    if (threadIdx.x == 0) *dcnt = k, *dkth = kth;
}

__global__ void block_max_range_kernel(const float* __restrict__ score, long long stride, Rows loc, Rows glob, int blk,
                                       int idx_off, float* __restrict__ bm, long long bm_stride) {
    pdl_wait();
    pdl_trigger();
    const int b = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, t = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int n = loc.n[t];
    if (b * blk >= n) return;
    const float* p = score + (long long) t * stride + b * blk;
    const int count = min(blk, n - b * blk);
    float m = -INFINITY;
    const int vec = ((uintptr_t) p & 15) ? 0 : count / 4;
    for (int i = lane; i < vec; i += 32) {
        const float4 v = ((const float4*) p)[i];
        m = fmaxf(m, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }
    for (int i = vec * 4 + lane; i < count; i += 32) m = fmaxf(m, p[i]);
    for (int i = 16; i; i >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, i));
    if (lane == 0) {
        const int g_blk = idx_off / blk + b;
        const int pin_blk = (glob.n[t] - 1) / blk;
        bm[(long long) t * bm_stride + b] = g_blk == pin_blk ? INFINITY : m;
    }
}

__global__ void __launch_bounds__(1024) topk_tp2_merge_kernel(
    Rows glob, IndexTp2 ix, int mi, unsigned seq, int* __restrict__ out, int out_stride) {
    pdl_wait();
    const int slot = (int) (seq % (unsigned) ix.slots);
    if (threadIdx.x == 0) wait_at_least(ix.flag[1 - mi] + (size_t) slot * 32, seq);
    __syncthreads();
    extern __shared__ __align__(16) uint8_t merge2_smem[];
    const int cap = 2 * ix.max_k;
    float* mv = (float*) merge2_smem;
    int* mi_arr = (int*) (merge2_smem + (size_t) cap * 4);
    __shared__ int c_s[2], warp_n[32], base_n;
    __shared__ uint32_t floor_s;
    const int t = blockIdx.x;
    const int n = glob.n[t], k = glob.k[t];
    out += (size_t) t * out_stride;
    if (n <= 0 || k <= 0) return;
    if (k >= n) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = i;
        return;
    }
    const size_t t_idx = (size_t) slot * ix.max_t + (size_t) t;
    if (threadIdx.x == 0) {
        c_s[0] = ld_fresh(ix.cnt[0] + t_idx);
        c_s[1] = ld_fresh(ix.cnt[1] + t_idx);
        const uint32_t f0 = ld_fresh(ix.kth[0] + t_idx);
        const uint32_t f1 = ld_fresh(ix.kth[1] + t_idx);
        floor_s = max(f0, f1);
        base_n = 0;
    }
    __syncthreads();
    const uint32_t fl = floor_s;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, nw = (int) blockDim.x >> 5;
    for (int r = 0; r < 2; ++r) {
        const int c = c_s[r];
        const float* sv = ix.val[r] + t_idx * ix.max_k;
        const int* si = ix.idx[r] + t_idx * ix.max_k;
        for (int j0 = 0; j0 < c; j0 += blockDim.x) {
            const int j = j0 + threadIdx.x;
            const float x = j < c ? ld_fresh(sv + j) : 0.0f;
            const bool keep = j < c && ord_key(x) >= fl;
            const unsigned m = __ballot_sync(0xffffffffu, keep);
            if (lane == 0) warp_n[wp] = __popc(m);
            __syncthreads();
            int b = base_n, tot = 0;
            for (int w = 0; w < nw; ++w) {
                if (w < wp) b += warp_n[w];
                tot += warp_n[w];
            }
            const int at = b + __popc(m & ((1u << lane) - 1u));
            if (keep && at < cap) mv[at] = x, mi_arr[at] = ld_fresh(si + j);
            __syncthreads();
            if (threadIdx.x == 0) base_n += tot;
            __syncthreads();
        }
    }
    topk_block<0>(base_n, k, [&](int i) { return ord_key(mv[i]); }, [&](int sl, int i) { out[sl] = mi_arr[i]; });
}

__global__ void bm_tp2_gather_kernel(IndexTp2 ix, int slot, Rows glob, int blk, int mid_blk,
                                     float* __restrict__ bm_out, long long bm_stride) {
    pdl_wait();
    pdl_trigger();
    const int b = (int) (blockIdx.x * blockDim.x + threadIdx.x), t = (int) blockIdx.y;
    const int nb = (glob.n[t] + blk - 1) / blk;
    if (b >= nb) return;
    const size_t t_idx = (size_t) slot * ix.max_t + (size_t) t;
    const float v = b < mid_blk ? ld_fresh(ix.bm[0] + t_idx * ix.max_bm + b)
                                : ld_fresh(ix.bm[1] + t_idx * ix.max_bm + (b - mid_blk));
    bm_out[(long long) t * bm_stride + b] = v;
}

__global__ void wait_flags_kernel(const unsigned* flags, int n, int stride, unsigned seq) {
    pdl_wait();
    if (threadIdx.x != 0) return;
    for (int i = 0; i < n; ++i) wait_at_least(flags + (size_t) i * stride, seq);
    __threadfence_system();
    pdl_trigger();   // (after the wait, as wait_seq_kernel's)
}
// a batch of table entries: *pairs[2i] = pairs[2i + 1] (the expert cache's recent slots, between windows)
__global__ void tab_set_kernel(const unsigned long long* __restrict__ pairs, int n) {
    pdl_wait();
    pdl_trigger();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) *(unsigned long long*) pairs[2 * i] = pairs[2 * i + 1];
}
__global__ void set_flag_kernel(unsigned* flag, unsigned v) {
    pdl_wait();
    pdl_trigger();
    __threadfence_system();
    *(volatile unsigned*) flag = v;
}

// (Wave 9B, #8, DS4_EG_TP2=1) 100% bit-exact TP=2 Engram gate exchange:
// pack computes this rank's 2 scalar gates (identical reduction to engram_gate_kernel) and writes (2 gates + half V) to
// host-mapped eg.buf[mi][slot]; apply waits for peer's flag, loads all 4 gates + full V (reading peer's half once per
// token across all 4 streams), and applies hk[e] = hk[e] + gate * val[e], then signals eg.ack[mi][slot].
__global__ void __launch_bounds__(1024) engram_gate_tp2_pack_kernel(
    const float* __restrict__ h, const float* __restrict__ my_k, const float* __restrict__ my_v,
    const float* __restrict__ w, int hc, int dim, float eps, EngramTp2 eg, int mi, unsigned seq, unsigned* cnt) {
    pdl_wait();
    const int b = (int) blockIdx.x, t = (int) blockIdx.y, half_d = dim >> 1;
    const int slot = (int) (seq % (unsigned) eg.slots);
    if (seq > (unsigned) eg.slots && threadIdx.x == 0)
        wait_at_least(eg.ack[1 - mi] + (size_t) slot * 32, seq - (unsigned) eg.slots);
    __syncthreads();
    float* dst = eg.buf[mi] + (size_t) slot * eg.slot_stride + (size_t) t * eg.stride;
    if (b < 2) {
        const int k = mi * 2 + b;
        const float* hk = h + ((size_t) t * hc + k) * dim;
        const float* key = my_k + ((size_t) t * 2 + b) * dim;
        const float* wk = w + (size_t) k * dim;
        float sh = 0.0f, sk = 0.0f, sd = 0.0f;
        for (int e = (int) threadIdx.x; e < dim; e += (int) blockDim.x) {
            const float hv = hk[e], kv_ = key[e];
            sh += hv * hv;
            sk += kv_ * kv_;
            sd += hv * wk[e] * kv_;
        }
        sh = block_sum(sh);
        sk = block_sum(sk);
        sd = block_sum(sd);
        if (threadIdx.x == 0) {
            const float rstd = rsqrtf(sh / (float) dim + eps) * rsqrtf(sk / (float) dim + eps);
            const float dot = sd * rstd * rsqrtf((float) dim);
            const float sq = copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot);
            dst[b] = 1.0f / (1.0f + expf(-sq));
        }
    } else {
        const float4* src4 = reinterpret_cast<const float4*>(my_v + (size_t) t * half_d);
        float4* dst4 = reinterpret_cast<float4*>(dst + 4);
        const int n4 = half_d >> 2;
        for (int i = (int) threadIdx.x; i < n4; i += (int) blockDim.x) dst4[i] = src4[i];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(cnt, 1u) == gridDim.x * gridDim.y - 1) {
        *cnt = 0u;
        __threadfence_system();
        *(volatile unsigned*) (eg.flag[mi] + (size_t) slot * 32) = seq;
    }
}

__global__ void __launch_bounds__(1024) engram_gate_tp2_apply_kernel(
    float* __restrict__ h, const float* __restrict__ my_v, int hc, int dim, EngramTp2 eg, int mi, unsigned seq,
    unsigned* ack_cnt, bool vec) {
    pdl_wait();
    const int t = (int) blockIdx.x, half_d = dim >> 1;
    const int slot = (int) (seq % (unsigned) eg.slots);
    if (threadIdx.x == 0) wait_at_least(eg.flag[1 - mi] + (size_t) slot * 32, seq);
    __syncthreads();
    const float* my_src = eg.buf[mi] + (size_t) slot * eg.slot_stride + (size_t) t * eg.stride;
    const float* peer_src = eg.buf[1 - mi] + (size_t) slot * eg.slot_stride + (size_t) t * eg.stride;
    const float mg0 = ld_fresh(my_src + 0), mg1 = ld_fresh(my_src + 1);
    const float pg0 = ld_fresh(peer_src + 0), pg1 = ld_fresh(peer_src + 1);
    const float g0 = mi == 0 ? mg0 : pg0;
    const float g1 = mi == 0 ? mg1 : pg1;
    const float g2 = mi == 0 ? pg0 : mg0;
    const float g3 = mi == 0 ? pg1 : mg1;
    float* ht = h + (size_t) t * hc * dim;
    const float* v_own = my_v + (size_t) t * half_d;
    const float* v_peer = peer_src + 4;
    int done = 0;
    if (vec && !(dim & 3) && !(((uintptr_t) ht | (uintptr_t) v_own | (uintptr_t) v_peer) & 15u)) {
        // Never cross the ownership boundary with a vector. When a half is
        // misaligned, finish from that boundary with the scalar loop.
        done = half_d % 4 ? half_d & ~3 : dim;
        const float gates[] = {g0, g1, g2, g3};
        for (int e = 4 * (int) threadIdx.x; e < done; e += 4 * (int) blockDim.x) {
            const int owner = e >= half_d, off = e - owner * half_d;
            const float4 v = owner == mi ? *(const float4*) (v_own + off) : ld_fresh_v((const float4*) (v_peer + off));
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float4* dst = (float4*) (ht + i * dim + e);
                float4 a = *dst;
                a.x += gates[i] * v.x;
                a.y += gates[i] * v.y;
                a.z += gates[i] * v.z;
                a.w += gates[i] * v.w;
                *dst = a;
            }
        }
    }
    for (int e = done + (int) threadIdx.x; e < dim; e += (int) blockDim.x) {
        const bool mine = mi == 0 ? (e < half_d) : (e >= half_d);
        const float val = mine ? v_own[e - mi * half_d] : ld_fresh(v_peer + (e - (1 - mi) * half_d));
        ht[0 * dim + e] = ht[0 * dim + e] + g0 * val;
        ht[1 * dim + e] = ht[1 * dim + e] + g1 * val;
        ht[2 * dim + e] = ht[2 * dim + e] + g2 * val;
        ht[3 * dim + e] = ht[3 * dim + e] + g3 * val;
    }
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(ack_cnt, 1u) == gridDim.x - 1) {
        *ack_cnt = 0u;
        __threadfence_system();
        *(volatile unsigned*) (eg.ack[mi] + (size_t) slot * 32) = seq;
    }
}

// three members or more: a reduce-scatter and an all-gather in one launch, a block a contiguous range of the row cut
// in nm chunks.  The block puts its range of this member's partial out and flags it; once every member's flag of the
// range is up it sums chunk mi of the range in member order (ar_sum_kernel's sums, bit for bit), puts that out and
// flags it; once every member's sum flag is up it reads the other chunks' sums.  Each member reads about two rows over
// PCIe whatever nm is, where every member reading every other row grows with nm
__global__ void __launch_bounds__(kThreads) ar_rs_kernel(float* x, int n4, float* rows, float* sums, size_t stride,
                                                        unsigned* bflags, int nm, int mi, int slot, int slots,
                                                        unsigned seq) {
    pdl_wait();   // (no pdl_trigger: it waits for the other members mid-kernel - wait_seq_kernel's rule)
    float4* x4 = (float4*) x;
    const int per = (n4 + (int) gridDim.x - 1) / (int) gridDim.x;
    const int lo = blockIdx.x * per, hi = min(n4, lo + per), cs = (hi - lo + nm - 1) / nm;
    auto rflag = [&](int m) { return bflags + (((size_t) m * slots + slot) * kArBlocks + blockIdx.x) * 8; };
    auto sflag = [&](int m) {
        return bflags + ((((size_t) nm + m) * slots + slot) * kArBlocks + blockIdx.x) * 8;
    };
    auto row = [&](int m) { return (float4*) (rows + ((size_t) m * slots + slot) * stride); };
    float4* sum = (float4*) (sums + (size_t) slot * stride);
    if (lo < hi) {
        float4* mine = row(mi);
        for (int q = lo + threadIdx.x; q < hi; q += blockDim.x) mine[q] = x4[q];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *(volatile unsigned*) rflag(mi) = seq;
    if ((int) threadIdx.x < nm && (int) threadIdx.x != mi) wait_at_least(rflag(threadIdx.x), seq);
    __syncthreads();
    const int c0 = min(hi, lo + mi * cs), c1 = min(hi, c0 + cs);
    for (int q = c0 + threadIdx.x; q < c1; q += blockDim.x) {
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int m = 0; m < nm; ++m) {
            const float4 p = m == mi ? x4[q] : ld_fresh(row(m) + q);
            if (m == 0) v = p;
            else {
                v.x = __fadd_rn(v.x, p.x);
                v.y = __fadd_rn(v.y, p.y);
                v.z = __fadd_rn(v.z, p.z);
                v.w = __fadd_rn(v.w, p.w);
            }
        }
        sum[q] = v;
        x4[q] = v;
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *(volatile unsigned*) sflag(mi) = seq;
    if ((int) threadIdx.x < nm && (int) threadIdx.x != mi) wait_at_least(sflag(threadIdx.x), seq);
    __syncthreads();
    for (int q = lo + threadIdx.x; q < hi; q += blockDim.x)
        if (q < c0 || q >= c1) x4[q] = ld_fresh(sum + q);
}

// ar_rs_kernel with the rows and the sums in FP16 (DS4_AR_F16): half the bytes over PCIe.  Every member's partial is
// rounded to FP16 (the owner's too), summed in F32 in member order, the sum rounded to FP16 - and every member, the
// owner too, takes that rounded sum, so the members' copies of the stream stay the same
// [cpu-test: half4
__device__ __forceinline__ uint2 to_h4(float4 v) {
    const __half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
    return make_uint2(*(const unsigned*) &a, *(const unsigned*) &b);
}
__device__ __forceinline__ float4 from_h4(uint2 u) {
    const float2 a = __half22float2(*(const __half2*) &u.x), b = __half22float2(*(const __half2*) &u.y);
    return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ float4 sat4(float4 v) {   // (FP16's range: a partial past it saturates instead of inf)
    const float m = 65504.0f;
    return make_float4(fminf(fmaxf(v.x, -m), m), fminf(fmaxf(v.y, -m), m), fminf(fmaxf(v.z, -m), m), fminf(fmaxf(v.w, -m), m));
}
// cpu-test]
// (Wave 9B, #12, TLLX_LIVE_dhand_f16=1) DSpark FP16 hand-off kernels (halves PCIe-x8 traffic for h and x; pre stays F32)
__global__ void __launch_bounds__(kThreads) dhand_put_f16_kernel(
    const float* __restrict__ src, uint16_t* __restrict__ dst_h16, int n4,
    const float* __restrict__ pre_src, float* __restrict__ pre_dst, int n_pre,
    unsigned* flag, unsigned seq, unsigned* cnt) {
    pdl_wait();
    pdl_trigger();
    const float4* s4 = reinterpret_cast<const float4*>(src);
    uint2* d2 = reinterpret_cast<uint2*>(dst_h16);
    for (int q = (int) blockIdx.x * blockDim.x + threadIdx.x; q < n4; q += (int) gridDim.x * blockDim.x)
        d2[q] = to_h4(sat4(s4[q]));
    if (pre_src != nullptr && pre_dst != nullptr && blockIdx.x == 0)
        for (int i = (int) threadIdx.x; i < n_pre; i += (int) blockDim.x) pre_dst[i] = pre_src[i];
    if (flag == nullptr) return;
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(cnt, 1u) == gridDim.x - 1) {
        *cnt = 0u;
        __threadfence_system();
        *(volatile unsigned*) flag = seq;
    }
}
__global__ void __launch_bounds__(kThreads) dhand_get_f16_kernel(
    const uint16_t* __restrict__ src_h16, float* __restrict__ dst, int n4,
    const float* __restrict__ pre_src, float* __restrict__ pre_dst, int n_pre,
    const unsigned* flag, unsigned seq) {
    pdl_wait();
    if (threadIdx.x == 0) wait_at_least(flag, seq);
    __syncthreads();
    pdl_trigger();
    const uint2* s2 = reinterpret_cast<const uint2*>(src_h16);
    float4* d4 = reinterpret_cast<float4*>(dst);
    for (int q = (int) blockIdx.x * blockDim.x + threadIdx.x; q < n4; q += (int) gridDim.x * blockDim.x)
        d4[q] = from_h4(ld_fresh_v(s2 + q));
    if (pre_src != nullptr && pre_dst != nullptr && blockIdx.x == 0)
        for (int i = (int) threadIdx.x; i < n_pre; i += (int) blockDim.x) pre_dst[i] = ld_fresh(pre_src + i);
}
__global__ void __launch_bounds__(kThreads) ar_rs16_kernel(float* x, int n4, float* rows, float* sums, size_t stride,
                                                          unsigned* bflags, int nm, int mi, int slot, int slots,
                                                          unsigned seq) {
    pdl_wait();   // (no pdl_trigger: it waits for the other members mid-kernel - wait_seq_kernel's rule)
    float4* x4 = (float4*) x;
    const int per = (n4 + (int) gridDim.x - 1) / (int) gridDim.x;
    const int lo = blockIdx.x * per, hi = min(n4, lo + per), cs = (hi - lo + nm - 1) / nm;
    auto rflag = [&](int m) { return bflags + (((size_t) m * slots + slot) * kArBlocks + blockIdx.x) * 8; };
    auto sflag = [&](int m) {
        return bflags + ((((size_t) nm + m) * slots + slot) * kArBlocks + blockIdx.x) * 8;
    };
    auto row = [&](int m) { return (uint2*) (rows + ((size_t) m * slots + slot) * stride); };   // (FP16: half a row)
    uint2* sum = (uint2*) (sums + (size_t) slot * stride);
    if (lo < hi) {
        uint2* mine = row(mi);
        for (int q = lo + threadIdx.x; q < hi; q += blockDim.x) mine[q] = to_h4(sat4(x4[q]));
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *(volatile unsigned*) rflag(mi) = seq;
    if ((int) threadIdx.x < nm && (int) threadIdx.x != mi) wait_at_least(rflag(threadIdx.x), seq);
    __syncthreads();
    const int c0 = min(hi, lo + mi * cs), c1 = min(hi, c0 + cs);
    for (int q = c0 + threadIdx.x; q < c1; q += blockDim.x) {
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int m = 0; m < nm; ++m) {
            const uint2 u = m == mi ? to_h4(sat4(x4[q])) : ld_fresh(row(m) + q);
            const float4 p = from_h4(u);
            if (m == 0) v = p;
            else {
                v.x = __fadd_rn(v.x, p.x);
                v.y = __fadd_rn(v.y, p.y);
                v.z = __fadd_rn(v.z, p.z);
                v.w = __fadd_rn(v.w, p.w);
            }
        }
        const uint2 s16 = to_h4(sat4(v));
        sum[q] = s16;
        x4[q] = from_h4(s16);
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *(volatile unsigned*) sflag(mi) = seq;
    if ((int) threadIdx.x < nm && (int) threadIdx.x != mi) wait_at_least(sflag(threadIdx.x), seq);
    __syncthreads();
    for (int q = lo + threadIdx.x; q < hi; q += blockDim.x)
        if (q < c0 || q >= c1) x4[q] = from_h4(ld_fresh(sum + q));
}

// allreduce_dma's pieces: this member's partial as FP16 (ar_rs16's rounding), its slice's sum from the members' FP16
// partials in member order, and the other slices' sums back to F32
__global__ void ar_to16_kernel(const float4* __restrict__ x, int n4, uint2* __restrict__ h) {
    pdl_wait();
    pdl_trigger();
    for (int q = blockIdx.x * blockDim.x + threadIdx.x; q < n4; q += gridDim.x * blockDim.x) h[q] = to_h4(sat4(x[q]));
}
__global__ void ar_sum16_kernel(float4* x, uint2* own, const uint2* __restrict__ peers, size_t pstride, int nm, int mi,
                                int q0, int q1) {
    pdl_wait();
    pdl_trigger();
    for (int q = q0 + blockIdx.x * blockDim.x + threadIdx.x; q < q1; q += gridDim.x * blockDim.x) {
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int m = 0; m < nm; ++m) {
            const float4 p = from_h4(m == mi ? own[q] : peers[(size_t) m * pstride + (q - q0)]);
            if (m == 0) v = p;
            else {
                v.x = __fadd_rn(v.x, p.x);
                v.y = __fadd_rn(v.y, p.y);
                v.z = __fadd_rn(v.z, p.z);
                v.w = __fadd_rn(v.w, p.w);
            }
        }
        const uint2 s16 = to_h4(sat4(v));
        own[q] = s16;
        x[q] = from_h4(s16);
    }
}
// (the H2D side by the SMs' loads from host memory, the copy engine left to the experts' streaming: a set's sums do
// not queue behind its batches) - the others' partials of slice [q0, q1) read in place, every member's at once
__global__ void ar_sum16_zc_kernel(float4* x, uint2* own, const uint2* rows, size_t rstride, int nm, int mi, int q0,
                                   int q1) {
    pdl_wait();
    pdl_trigger();
    for (int q = q0 + blockIdx.x * blockDim.x + threadIdx.x; q < q1; q += gridDim.x * blockDim.x) {
        uint2 u[8];
#pragma unroll
        for (int m = 0; m < 8; ++m)
            if (m < nm) u[m] = m == mi ? own[q] : ld_fresh(rows + (size_t) m * rstride + q);
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m >= nm) break;
            const float4 p = from_h4(u[m]);
            if (m == 0) v = p;
            else {
                v.x = __fadd_rn(v.x, p.x);
                v.y = __fadd_rn(v.y, p.y);
                v.z = __fadd_rn(v.z, p.z);
                v.w = __fadd_rn(v.w, p.w);
            }
        }
        const uint2 s16 = to_h4(sat4(v));
        own[q] = s16;
        x[q] = from_h4(s16);
    }
}
__global__ void ar_from16_zc_kernel(float4* x, const uint2* hsum, int n4, int q0, int q1, int r0 = 0) {
    pdl_wait();
    pdl_trigger();
    for (int q = r0 + blockIdx.x * blockDim.x + threadIdx.x; q < n4; q += gridDim.x * blockDim.x)
        if (q < q0 || q >= q1) x[q] = from_h4(ld_fresh(hsum + q));
}
// allreduce_dma's FP32 wire (DS4_AR_F16=0): ar_sum16_zc_kernel and ar_from16_zc_kernel with the partials as they are,
// summed in member order (ar_rs_kernel's arithmetic) - this member's from x, the others' read in place from host memory
__global__ void ar_sum_zc_kernel(float4* x, const float4* rows, size_t rstride, int nm, int mi, int q0, int q1) {
    pdl_wait();
    pdl_trigger();
    for (int q = q0 + blockIdx.x * blockDim.x + threadIdx.x; q < q1; q += gridDim.x * blockDim.x) {
        float4 u[8];
#pragma unroll
        for (int m = 0; m < 8; ++m)
            if (m < nm) u[m] = m == mi ? x[q] : ld_fresh(rows + (size_t) m * rstride + q);
        float4 v = u[0];
#pragma unroll
        for (int m = 1; m < 8; ++m) {
            if (m >= nm) break;
            v.x = __fadd_rn(v.x, u[m].x);
            v.y = __fadd_rn(v.y, u[m].y);
            v.z = __fadd_rn(v.z, u[m].z);
            v.w = __fadd_rn(v.w, u[m].w);
        }
        x[q] = v;
    }
}
__global__ void ar_from_zc_kernel(float4* x, const float4* hsum, int n4, int q0, int q1, int r0) {
    pdl_wait();
    pdl_trigger();
    for (int q = r0 + blockIdx.x * blockDim.x + threadIdx.x; q < n4; q += gridDim.x * blockDim.x)
        if (q < q0 || q >= q1) x[q] = ld_fresh(hsum + q);
}

__global__ void ar_from16_kernel(float4* x, const uint2* __restrict__ h, int n4, int q0, int q1) {
    pdl_wait();
    pdl_trigger();
    for (int q = blockIdx.x * blockDim.x + threadIdx.x; q < n4; q += gridDim.x * blockDim.x)
        if (q < q0 || q >= q1) x[q] = from_h4(h[q]);
}

// x[i] = the members' partials summed in member order (this member's from x, the others' from their host rows)
__global__ void __launch_bounds__(kThreads) ar_sum_kernel(float* x, int n4, const float* peers, size_t stride,
                                                         const unsigned* flags, int nm, int mi, int slot, int slots,
                                                         unsigned seq) {
    pdl_wait();   // (no pdl_trigger: it waits for the other members mid-kernel - wait_seq_kernel's rule)
    if (threadIdx.x == 0)
        for (int m = 0; m < nm; ++m)
            if (m != mi) wait_at_least(flags + ((size_t) m * slots + slot) * 32, seq);
    __syncthreads();
    for (int q = blockIdx.x * blockDim.x + threadIdx.x; q < n4; q += gridDim.x * blockDim.x) {
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int m = 0; m < nm; ++m) {
            const float4 p = m == mi ? ((const float4*) x)[q]
                                     : ld_fresh((const float4*) (peers + ((size_t) m * slots + slot) * stride) + q);
            if (m == 0) v = p;
            else {
                v.x = __fadd_rn(v.x, p.x);
                v.y = __fadd_rn(v.y, p.y);
                v.z = __fadd_rn(v.z, p.z);
                v.w = __fadd_rn(v.w, p.w);
            }
        }
        ((float4*) x)[q] = v;
    }
}


#if defined(MAYA_USE_HIP) || defined(DS4_CUDA_PEER_AR)
__global__ void __launch_bounds__(kThreads) ar_peer_kernel(float* x, int n4, PeerAr a, int mi, unsigned seq) {
    __shared__ int ready;
    if (threadIdx.x == 0) ready = (*reinterpret_cast<volatile unsigned*>(a.error) & 1u) == 0;
    __syncthreads();
    if (!ready) return; // a previous timed-out call poisons all subsequently queued calls
    const int slot = int(seq & 1u);
    float4* peer = reinterpret_cast<float4*>(a.peer_recv + size_t(slot) * a.stride);
    const float4* received = reinterpret_cast<const float4*>(a.recv + size_t(slot) * a.stride);
    for (int q = blockIdx.x * blockDim.x + threadIdx.x; q < n4; q += gridDim.x * blockDim.x)
        peer[q] = reinterpret_cast<const float4*>(x)[q];
    // Every producer's stores must reach the peer before this block publishes completion.
    __threadfence_system();
    __syncthreads();
    const size_t fi = (size_t(slot) * kPeerArBlocks + blockIdx.x) * kPeerArFlagStride;
    if (threadIdx.x == 0) {
        *reinterpret_cast<volatile unsigned*>(a.peer_flags + fi) = seq;
        __threadfence_system();
        // Core cycle counters may move backwards on this hardware; use the steady clock.
        const uint64_t begin = uint64_t(wall_clock64());
        ready = 1;
        unsigned observed;
        while (int((observed = *reinterpret_cast<const volatile unsigned*>(a.flags + fi)) - seq) < 0) {
            const uint64_t elapsed = uint64_t(wall_clock64()) - begin;
            if (elapsed >= a.timeout_ticks) {
                if ((atomicOr(a.error, 1u) & 1u) == 0 && a.failure != nullptr) {
                    a.failure->sequence = seq;
                    a.failure->observed = observed;
                    a.failure->block = blockIdx.x;
                    a.failure->n4 = unsigned(n4);
                    a.failure->rank = unsigned(mi);
                    a.failure->elapsed_ticks = elapsed;
                    a.failure->timeout_ticks = a.timeout_ticks;
                    a.failure->captured = 1;
                }
                ready = 0;
                break;
            }
        }
        __threadfence_system();
    }
    __syncthreads();
    if (!ready) return;
    for (int q = blockIdx.x * blockDim.x + threadIdx.x; q < n4; q += gridDim.x * blockDim.x) {
        const float4 local = reinterpret_cast<const float4*>(x)[q];
        const float4 remote = ld_fresh(received + q);
        const float4 left = mi == 0 ? local : remote;
        const float4 right = mi == 0 ? remote : local;
        reinterpret_cast<float4*>(x)[q] = make_float4(__fadd_rn(left.x, right.x), __fadd_rn(left.y, right.y),
                                                    __fadd_rn(left.z, right.z), __fadd_rn(left.w, right.w));
    }
}
#endif

// two members (DS4_AR2, a chunk's all-reduces): the put and the sums pipelined.  Each block cuts its contiguous range
// of the row in pieces of kAr2Piece float4s, puts piece k out, flags it (its progress word: seq << 12 | k + 1, after a
// system fence) and then sums piece k - 1 - so a member's link carries its rows out while it reads the other's in,
// where xfer_put sent the whole row out before ar_sum_kernel read any in.  The other's rows come in 16 bytes a lane
// (ld_fresh_v).  The sums are ar_sum_kernel's: member 0's partial plus member 1's (__fadd_rn), bit for bit.  F16
// (DS4_AR2=2): both partials rounded to FP16 (saturating) on the wire - this member's own too - and summed in F32 in
// member order, so both members' copies stay the same; half the bytes.  A slot is written again two seqs on, after the
// other member read it: its kernel for that seq ended before it put the next one, which this member's next waited for
// (allreduce's argument).  np < 4096 (n4 < 2^31 over 64 blocks of kAr2Piece), so progress words never reach the next
// seq
// [cpu-test: ar2
// (DS4_AR_POST / DS4_LATE_POST) hc_post_kernel's expression for the four values v of row t at e0 .. e0 + 3 (e0 a multiple
// of 4).  With hc 4 a thread's residuals are four 16-byte loads and its outputs four 16-byte stores, the loops unrolled -
// the fused kernels run a block per 1024 values of a row, so the scalar form (64 dependent loads a thread) was a
// latency chain on a few multiprocessors.  Each value is hc_post_kernel's as gfx1100 runs it (its ISA: v_mul post y,
// then v_fmac comb res in j order), written out - the product rounded alone (__fmul_rn), then an fma a term
// (__fmaf_rn): unrolled, the plain expression let the compiler round comb_0 res_0 first and fold post y into it,
// other bits (2 Dec: the --bench first answer's drafts changed)
__device__ __forceinline__ void hc_post4(const float4 v, int t, int e0, const HcPost& hp) {
    const float* rr = hp.res + (size_t) t * hp.hc * hp.dim + e0;
    float* oo = hp.out + (size_t) t * hp.hc * hp.dim + e0;
    const float* pp = hp.post + (size_t) t * 8;
    const float* cc = hp.comb + (size_t) t * 64;
    if (hp.hc == 4) {
        float4 r[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) r[j] = *(const float4*) (rr + (size_t) j * hp.dim);
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const float pk = pp[kk];
            float4 a = make_float4(__fmul_rn(pk, v.x), __fmul_rn(pk, v.y), __fmul_rn(pk, v.z), __fmul_rn(pk, v.w));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float c = cc[j * 4 + kk];
                a.x = __fmaf_rn(c, r[j].x, a.x);
                a.y = __fmaf_rn(c, r[j].y, a.y);
                a.z = __fmaf_rn(c, r[j].z, a.z);
                a.w = __fmaf_rn(c, r[j].w, a.w);
            }
            *(float4*) (oo + (size_t) kk * hp.dim) = a;
        }
        return;
    }
    const float vv[4] = {v.x, v.y, v.z, v.w};
    for (int u = 0; u < 4; ++u)
        for (int kk = 0; kk < hp.hc; ++kk) {
            float acc = __fmul_rn(pp[kk], vv[u]);
            for (int j = 0; j < hp.hc; ++j) acc = __fmaf_rn(cc[j * hp.hc + kk], rr[(size_t) j * hp.dim + u], acc);
            oo[(size_t) kk * hp.dim + u] = acc;
        }
}
// The copy engines have already exchanged the rounded partials. Keep ar2_kernel's
// member order and FP32 result (ar_sum16_kernel would round the sum again).
#if !defined(MAYA_USE_HIP)
template <bool Post>
__global__ void ar2dup_sum_kernel(float4* x, const uint2* tx, const uint2* rx, int q0, int q1, int mi, HcPost hp) {
    for (int q = q0 + blockIdx.x * blockDim.x + threadIdx.x; q < q1; q += gridDim.x * blockDim.x) {
        const float4 a = from_h4(tx[q]), b = from_h4(rx[q]);
        const float4 p = mi == 0 ? a : b, r = mi == 0 ? b : a;
        const float4 v = make_float4(__fadd_rn(p.x, r.x), __fadd_rn(p.y, r.y), __fadd_rn(p.z, r.z), __fadd_rn(p.w, r.w));
        x[q] = v;
        if constexpr (Post) {
            const int t = (4 * q) / hp.dim;
            hc_post4(v, t, 4 * q - t * hp.dim, hp);
        }
    }
}
#endif
template <bool F16, bool kPost = false, bool kBackoff = false>
__global__ void __launch_bounds__(kThreads) ar2_kernel(float* x, int n4, float* rows, size_t stride, unsigned* pflags,
                                                      int mi, int slot, int slots, unsigned seq,
                                                      HcPost hp = HcPost()) {
    float4* x4 = (float4*) x;
    const int per = (n4 + (int) gridDim.x - 1) / (int) gridDim.x;
    const int lo = min(n4, (int) blockIdx.x * per), hi = min(n4, lo + per);
    const int np = (hi - lo + kAr2Piece - 1) / kAr2Piece;
    auto flag = [&](int m) { return pflags + (((size_t) m * slots + slot) * kAr2Blocks + blockIdx.x) * 16; };
    float* mine = rows + ((size_t) mi * slots + slot) * stride;
    const float* other = rows + ((size_t) (1 - mi) * slots + slot) * stride;
    const unsigned base = seq << 12;
    for (int k = 0; k <= np; ++k) {
        if (k < np) {   // put piece k
            const int q1 = min(hi, lo + (k + 1) * kAr2Piece);
            for (int q = lo + k * kAr2Piece + (int) threadIdx.x; q < q1; q += blockDim.x) {
                if (F16) ((uint2*) mine)[q] = to_h4(sat4(x4[q]));
                else ((float4*) mine)[q] = x4[q];
            }
            __threadfence_system();
            __syncthreads();
            if (threadIdx.x == 0) *(volatile unsigned*) flag(mi) = base + (unsigned) k + 1u;
        }
        if (k > 0) {   // sum piece k - 1, once the other member flagged it
            if (threadIdx.x == 0) wait_piece<kBackoff>(flag(1 - mi), base + (unsigned) k, k == np);
            __syncthreads();
            const int q1 = min(hi, lo + k * kAr2Piece);
            for (int q = lo + (k - 1) * kAr2Piece + (int) threadIdx.x; q < q1; q += blockDim.x) {
                const float4 a = F16 ? from_h4(to_h4(sat4(x4[q]))) : x4[q];
                const float4 b =
                    F16 ? from_h4(ld_fresh_v((const uint2*) other + q)) : ld_fresh_v((const float4*) other + q);
                const float4 p = mi == 0 ? a : b, r = mi == 0 ? b : a;
                const float4 v = make_float4(__fadd_rn(p.x, r.x), __fadd_rn(p.y, r.y), __fadd_rn(p.z, r.z),
                                             __fadd_rn(p.w, r.w));
                x4[q] = v;
                if (kPost) {   // (DS4_AR_POST) hc_post_kernel's expression on each of the four sums (dim % 4 == 0)
                    const int t = (4 * q) / hp.dim;
                    hc_post4(v, t, 4 * q - t * hp.dim, hp);
                }
            }
        }
    }
}

// (TLLX_LIVE_ar2_one) ar2_kernel's exchange of a decode window's few rows by nx blocks of 512 threads (one, unless asked
// for more), FP16 on the wire.  ar2_kernel cuts such a window into a block a 256 float4s - 15 for three rows - and each
// fences its writes to the host's memory, writes a flag over PCIe and polls the other member's: here that happens nx
// times.  A thread takes up to eight 16-byte pairs of float4s: its own rows rounded once and kept, the other member's
// asked for all together before the first is used - one trip over the link, not one a pair.  Flags, slots, sequence and
// sums are ar2_kernel's (its blocks 0 .. nx - 1), bit for bit.
// kPost: the blocks from nx on are hc_post's, a thread a float4 as ar2_kernel<.., true> had them, on other
// multiprocessors - one block's could not move the residual streams in the time the exchange saves.  They wait in the
// device's memory for the nx words sig[b] = seq, set once block b's sums are written.  Blocks go out in order, so the
// exchanging ones are never behind waiting ones.
template <bool kPost, bool kBackoff = false>
__global__ void __launch_bounds__(kAr2OneThreads) ar2_one_kernel(float* x, int n4, float* rows, size_t stride,
                                                                 unsigned* pflags, int mi, int slot, int slots,
                                                                 unsigned seq, int nx, unsigned* sig, HcPost hp) {
    float4* x4 = (float4*) x;
    const int b = blockIdx.x, tid = threadIdx.x;
    if (kPost && b >= nx) {
        if (tid == 0)
            for (int e = 0; e < nx; ++e)
                while (*(volatile const unsigned*) (sig + e) != seq) {}
        __syncthreads();
        __threadfence();
        const int q = (b - nx) * kAr2OneThreads + tid;
        if (q >= n4) return;
        const int t = (4 * q) / hp.dim;
        hc_post4(ld_fresh_v((const float4*) x4 + q), t, 4 * q - t * hp.dim, hp);
        return;
    }
    const int np = n4 / 2, per = (np + nx - 1) / nx, lo = min(np, b * per), hi = min(np, lo + per);
    uint4* mine = (uint4*) (rows + ((size_t) mi * slots + slot) * stride);
    const uint4* other = (const uint4*) (rows + ((size_t) (1 - mi) * slots + slot) * stride);
    auto flag = [&](int m) { return pflags + (((size_t) m * slots + slot) * kAr2Blocks + b) * 16; };
    const unsigned want = (seq << 12) + 1u;
    constexpr int M = kAr2OneMax / 2 / kAr2OneThreads;   // pairs a thread at most
    uint4 own[M], in[M];
#pragma unroll
    for (int g = 0; g < M; g += 4) {   // (four pairs' reads in flight at once)
        float4 u[4], v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int p = lo + tid + (g + i) * kAr2OneThreads;
            if (p < hi) u[i] = x4[2 * p], v[i] = x4[2 * p + 1];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int p = lo + tid + (g + i) * kAr2OneThreads;
            if (p < hi) {
                const uint2 a = to_h4(sat4(u[i])), c = to_h4(sat4(v[i]));
                own[g + i] = make_uint4(a.x, a.y, c.x, c.y);
                mine[p] = own[g + i];
            }
        }
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        *(volatile unsigned*) flag(mi) = want;
        wait_piece<kBackoff>(flag(1 - mi), want, true);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < M; ++i) {
        const int p = lo + tid + i * kAr2OneThreads;
        if (p < hi) in[i] = ld_fresh_v(other + p);
    }
    const auto sum = [&](uint2 a, uint2 o) {   // (member 0's partial plus member 1's)
        const float4 p = from_h4(mi == 0 ? a : o), r = from_h4(mi == 0 ? o : a);
        return make_float4(__fadd_rn(p.x, r.x), __fadd_rn(p.y, r.y), __fadd_rn(p.z, r.z), __fadd_rn(p.w, r.w));
    };
#pragma unroll
    for (int i = 0; i < M; ++i) {
        const int p = lo + tid + i * kAr2OneThreads;
        if (p < hi) {
            x4[2 * p] = sum(make_uint2(own[i].x, own[i].y), make_uint2(in[i].x, in[i].y));
            x4[2 * p + 1] = sum(make_uint2(own[i].z, own[i].w), make_uint2(in[i].z, in[i].w));
        }
    }
    if constexpr (kPost) {
        __threadfence();
        __syncthreads();
        if (tid == 0) *(volatile unsigned*) (sig + b) = seq;
    }
}

// cpu-test]
// a thread a (token, value): every stream's value read before any is written
__global__ void hc_post_inplace_kernel(const float* __restrict__ y, float* h, const float* __restrict__ post,
                                       const float* __restrict__ comb, int dim, int hc) {
    pdl_wait();
    pdl_trigger();
    const int e = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (e >= dim) return;
    float* r = h + (size_t) t * hc * dim;
    float rv[8];
    for (int j = 0; j < hc; ++j) rv[j] = r[(size_t) j * dim + e];
    const float yv = y[(size_t) t * dim + e];
    for (int k = 0; k < hc; ++k) {
        float a = post[(size_t) t * 8 + k] * yv;
        for (int j = 0; j < hc; ++j) a += comb[(size_t) t * 64 + j * hc + k] * rv[j];
        r[(size_t) k * dim + e] = a;
    }
}

// Match gemv_f16_rows_kernel's 8 elements per lane and hc_mix_scale_kernel's
// 4 elements per thread. Stage each input tile once for all output warps.
__global__ void __launch_bounds__(kThreads) hc_mix_f16_fused_kernel(
    const uint16_t* __restrict__ fn, const float* __restrict__ h, int k, int n, float eps, float* mixes, int ld) {
    pdl_wait();
    pdl_trigger();
    constexpr int tile = 4096;
    __shared__ float4 buf[tile / 4];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, t = blockIdx.x;
    const float* x = h + (size_t) t * k;
    float ss = 0.0f, acc[4] = {};
    for (int base = 0; base < k; base += tile) {
        const int len = min(tile, k - base);
        for (int c = tid * 4; c < len; c += kThreads * 4) {
            const float4 hv = *(const float4*) (x + base + c);
            buf[c / 4] = hv;
            ss += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
        }
        __syncthreads();
        for (int c = lane * 8; c < len; c += 32 * 8) {
            const float4 a = buf[c / 4], b = buf[c / 4 + 1];
            const float xv[] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int m = warp + 8 * r;
                if (m >= n) continue;
                const uint4 q = *(const uint4*) (fn + (size_t) m * k + base + c);
                const __half2* hp = (const __half2*) &q;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f = __half22float2(hp[i]);
                    acc[r] += f.x * xv[2 * i] + f.y * xv[2 * i + 1];
                }
            }
        }
        __syncthreads();
    }
    const float inv = rsqrtf(block_sum(ss) / (float) k + eps);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float sum = warp_sum(acc[r]);
        if (lane == 0 && warp + 8 * r < n) mixes[(size_t) t * ld + warp + 8 * r] = sum * inv;
    }
}

__global__ void __launch_bounds__(kThreads) hc_mix_scale_kernel(const float* __restrict__ h, int hcdim, int n_mix,
                                                                float eps, float* mixes) {
    pdl_wait();
    pdl_trigger();
    const int t = blockIdx.x;
    const float* x = h + (size_t) t * hcdim;
    float ss = 0.0f;
    for (int k = threadIdx.x * 4; k < hcdim; k += kThreads * 4) {
        const float4 hv = *(const float4*) (x + k);
        ss += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
    }
    ss = block_sum(ss);
    const float inv = rsqrtf(ss / (float) hcdim + eps);
    if (threadIdx.x < n_mix) mixes[(size_t) t * 32 + threadIdx.x] *= inv;
}

__global__ void engram_dequant_tok_kernel(const uint8_t* __restrict__ src, size_t per, int cols, int hd,
                                          float* __restrict__ out, int fmt) {
    pdl_wait();
    pdl_trigger();
    const int r = blockIdx.x, t = r / cols, c = r - t * cols;
    const uint8_t* rows = src + (size_t) t * per + (size_t) c * hd;
    const uint8_t* scales = src + (size_t) t * per + (size_t) cols * hd + (size_t) c * (hd / 32);
    if (fmt != 0) {   // (ggml Q6_K / IQ4_NL / Q5_K blocks at the row's start: eg_block_value)
        for (int e = threadIdx.x; e < hd; e += blockDim.x)
            out[(size_t) r * hd + e] = eg_block_value(rows, e, fmt);
        return;
    }
    for (int e = threadIdx.x; e < hd; e += blockDim.x) {
        const float hv = e4m3_value(rows[e]);
        const uint8_t sb = scales[e / 32];
        const float s = sb == 0xffu ? __int_as_float(0x7fc00000) : (sb == 0 ? 5.877471754111438e-39f
                                                                            : __uint_as_float((uint32_t) sb << 23));
        out[(size_t) r * hd + e] = hv * s;
    }
}

// a block a virtual slot: its picks counted (sort pass 1), or (fill) placed in token order by a block-wide scan
template <bool FILL>
__global__ void __launch_bounds__(kThreads) moe_sort_kernel(const int* __restrict__ idx, int T, int k,
                                                            const int* __restrict__ vs, int* bounds, int* row_tok,
                                                            int* pos) {
    pdl_wait();
    pdl_trigger();
    const int slot = blockIdx.x;
    __shared__ int warp_n[kThreads / 32];
    __shared__ int base_s;
    if (threadIdx.x == 0) base_s = FILL ? bounds[slot] : 0;
    __syncthreads();
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const int n = T * k;
    for (int q0 = 0; q0 < n; q0 += kThreads) {
        const int q = q0 + threadIdx.x;
        const int t = q / k, i = q - t * k;
        const bool hit = q < n && vs[idx[(size_t) t * kPicks + i]] == slot;
        const unsigned m = __ballot_sync(0xffffffffu, hit);
        if (lane == 0) warp_n[wp] = __popc(m);
        __syncthreads();
        int before = 0, total = 0;
        for (int w = 0; w < kThreads / 32; ++w) {
            if (w < wp) before += warp_n[w];
            total += warp_n[w];
        }
        if (FILL && hit) {
            const int r = base_s + before + __popc(m & ((1u << lane) - 1u));
            row_tok[r] = t;
            pos[(size_t) t * kPicks + i] = r;
        }
        __syncthreads();
        if (threadIdx.x == 0) base_s += total;
        __syncthreads();
    }
    if (!FILL && threadIdx.x == 0) bounds[slot + 1] = base_s;   // (the counts; the scan makes them bounds)
}

__global__ void bounds_scan_kernel(int* bounds, int n_vs) {   // one thread: bounds[0] = 0, bounds[s + 1] += bounds[s]
    pdl_wait();
    pdl_trigger();
    if (threadIdx.x != 0) return;
    bounds[0] = 0;
    for (int s = 0; s < n_vs; ++s) bounds[s + 1] += bounds[s];
}

__global__ void moe_combine_kernel(float* acc, const float* __restrict__ y, const int* __restrict__ pos,
                                   const float* __restrict__ w, int k, int r0, int r1, int dim) {
    pdl_wait();
    pdl_trigger();
    const int e = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (e >= dim) return;
    bool any = false;   // (a token without rows here leaves acc unread: a chunk's set covers a few of its tokens)
    for (int i = 0; i < k; ++i) {
        const int r = pos[(size_t) t * kPicks + i];
        any = any || (r >= r0 && r < r1);
    }
    if (!any) return;
    float a = acc[(size_t) t * dim + e];
    for (int i = 0; i < k; ++i) {
        const int r = pos[(size_t) t * kPicks + i];
        if (r < r0 || r >= r1) continue;
        a = __fmaf_rn(w[(size_t) t * kPicks + i], y[(size_t) (r - r0) * dim + e], a);
    }
    acc[(size_t) t * dim + e] = a;
}

// (Wave 11A, Opus R6) Vectorized float4 + row_tok-driven moe_combine: launches only (r1 - r0) active rows instead of
// T tokens (eliminates 96-98% empty blocks on streamed prefill batches). For tokens with multiple picks inside [r0, r1),
// only the minimum row r_me processes all picks in exact i = 0..k-1 order -> 100% race-free and bit-identical.
__global__ void moe_combine_rowtok_kernel(float* __restrict__ acc, const float* __restrict__ y,
                                          const int* __restrict__ pos, const float* __restrict__ w,
                                          const int* __restrict__ row_tok, int k, int r0, int r1, int dim) {
    pdl_wait();
    pdl_trigger();
    const int r_me = r0 + (int) blockIdx.y;
    const int q = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    __shared__ int s_tok, s_cnt, s_off[kPicks];
    __shared__ float s_w[kPicks];
    if (threadIdx.x == 0) {
        const int t = row_tok[r_me];
        s_tok = t;
        int cnt = 0;
        bool earlier = false;
        for (int i = 0; i < k; ++i) {
            const int r = pos[(size_t) t * kPicks + i];
            if (r >= r0 && r < r_me) {
                earlier = true;
                break;
            }
            if (r >= r0 && r < r1) {
                s_off[cnt] = r - r0;
                s_w[cnt] = w[(size_t) t * kPicks + i];
                ++cnt;
            }
        }
        s_cnt = earlier ? 0 : cnt;
    }
    __syncthreads();
    const int cnt = s_cnt;
    if (cnt == 0 || q * 4 >= dim) return;
    const int t = s_tok;
    const size_t dim4 = (size_t) (dim >> 2);
    float4* const dst = reinterpret_cast<float4*>(acc) + (size_t) t * dim4 + q;
    float4 a = *dst;
    for (int c = 0; c < cnt; ++c) {
        const float wi = s_w[c];
        const float4 yv = (reinterpret_cast<const float4*>(y) + (size_t) s_off[c] * dim4)[q];
        a.x = __fmaf_rn(wi, yv.x, a.x);
        a.y = __fmaf_rn(wi, yv.y, a.y);
        a.z = __fmaf_rn(wi, yv.z, a.z);
        a.w = __fmaf_rn(wi, yv.w, a.w);
    }
    *dst = a;
}

__global__ void moe_combine_vec_kernel(float* __restrict__ acc, const float* __restrict__ y,
                                       const int* __restrict__ pos, const float* __restrict__ w,
                                       int k, int r0, int r1, int dim) {
    pdl_wait();
    pdl_trigger();
    const int t = (int) blockIdx.y;
    const int q = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    __shared__ int s_cnt, s_off[kPicks];
    __shared__ float s_w[kPicks];
    if (threadIdx.x == 0) {
        int cnt = 0;
        for (int i = 0; i < k; ++i) {
            const int r = pos[(size_t) t * kPicks + i];
            if (r >= r0 && r < r1) {
                s_off[cnt] = r - r0;
                s_w[cnt] = w[(size_t) t * kPicks + i];
                ++cnt;
            }
        }
        s_cnt = cnt;
    }
    __syncthreads();
    const int cnt = s_cnt;
    if (cnt == 0 || q * 4 >= dim) return;
    const size_t dim4 = (size_t) (dim >> 2);
    float4* const dst = reinterpret_cast<float4*>(acc) + (size_t) t * dim4 + q;
    float4 a = *dst;
    for (int c = 0; c < cnt; ++c) {
        const float wi = s_w[c];
        const float4 yv = (reinterpret_cast<const float4*>(y) + (size_t) s_off[c] * dim4)[q];
        a.x = __fmaf_rn(wi, yv.x, a.x);
        a.y = __fmaf_rn(wi, yv.y, a.y);
        a.z = __fmaf_rn(wi, yv.z, a.z);
        a.w = __fmaf_rn(wi, yv.w, a.w);
    }
    *dst = a;
}

// logprob_rows: one block a row.  A value is the row's logit after the penalties (the window's ids marked in a shared
// bitmap, as the sampler marks them; only a marked id counts its window).  Each thread keeps its stride's running
// log-sum-exp and its k best in order (LpStride, ds4_logprobs.hpp); the block merges the sums, then takes the k best of
// the threads' lists a round at a time (each round's winner is the head of its own thread's list, which moves on)
constexpr int kLpThreads = 256;

__global__ void __launch_bounds__(kLpThreads) logprob_rows_kernel(const float* __restrict__ logits, int V,
                                                                  const int* __restrict__ hist, int h, float repeat,
                                                                  float freq, float present, const int* __restrict__ ids,
                                                                  int k, LogprobRow* __restrict__ out) {
    extern __shared__ unsigned lp_bits[];
    __shared__ float sm[32], ss[32];
    __shared__ int si[32];
    __shared__ float lse_sh, wv_sh;
    __shared__ int wi_sh;
    const int t = blockIdx.x, tid = threadIdx.x, nt = blockDim.x, lane = tid & 31, w = tid >> 5, nw = nt >> 5;
    const float* l = logits + (size_t) t * V;
    const int* hr = hist != nullptr && h > 0 ? hist + (size_t) t * h : nullptr;
    if (hr != nullptr) {
        for (int i = tid; i < (V + 31) >> 5; i += nt) lp_bits[i] = 0u;
        __syncthreads();
        for (int i = tid; i < h; i += nt)
            if (hr[i] >= 0 && hr[i] < V) atomicOr(&lp_bits[hr[i] >> 5], 1u << (hr[i] & 31));
        __syncthreads();
    }
    const auto val = [&](int v) {
        float x = l[v];
        if (hr != nullptr && ((lp_bits[v >> 5] >> (v & 31)) & 1u)) {
            int c = 0;
            for (int i = 0; i < h; ++i) c += hr[i] == v;
            x = lp_penalized(x, c, repeat, freq, present);
        }
        return x;
    };
    LpStride st;
    for (int v = tid; v < V; v += nt) st.push(val(v), v, k);
    float m = st.m, s = st.s;
    for (int o = 16; o > 0; o >>= 1) lse_merge(m, s, __shfl_xor_sync(0xffffffffu, m, o), __shfl_xor_sync(0xffffffffu, s, o));
    if (lane == 0) sm[w] = m, ss[w] = s;
    __syncthreads();
    if (tid == 0) {
        for (int i = 1; i < nw; ++i) lse_merge(m, s, sm[i], ss[i]);
        lse_sh = m == -INFINITY ? -INFINITY : m + logf(s);
    }
    __syncthreads();
    const float lse = lse_sh;
    LogprobRow& o = out[t];
    if (tid == 0) {
        const int id = ids[t];
        o.id = id;
        o.lp = id >= 0 && id < V ? val(id) - lse : __int_as_float(0x7fc00000);
    }
    int n = 0, hp = 0;
    for (; n < k; ++n) {
        float bv = hp < st.tn ? st.tv[hp] : -INFINITY;
        int bi = hp < st.tn ? st.ti[hp] : 0x7fffffff;
        for (int q = 16; q > 0; q >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, q);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, q);
            if (lp_before(ov, oi, bv, bi)) bv = ov, bi = oi;
        }
        if (lane == 0) sm[w] = bv, si[w] = bi;
        __syncthreads();
        if (tid == 0) {
            for (int i = 1; i < nw; ++i)
                if (lp_before(sm[i], si[i], bv, bi)) bv = sm[i], bi = si[i];
            wv_sh = bv, wi_sh = bi;
        }
        __syncthreads();
        bv = wv_sh, bi = wi_sh;
        if (bi == 0x7fffffff) break;   // (every finite value listed)
        if (tid == 0) o.top[n] = bi, o.top_lp[n] = bv - lse;
        if (hp < st.tn && st.ti[hp] == bi) ++hp;   // (an id is in one thread's stride only)
    }
    if (tid == 0) o.n = n;
}

// [cpu-test: cdiv
int cdiv(int a, int b) { return (a + b - 1) / b; }
// cpu-test]

}  // namespace

bool pdl_on() {
#if defined(MAYA_USE_HIP)
    return false;
#else
    static const bool env = [] {
        const char* v = std::getenv("DS4_PDL");
        return v == nullptr || std::atoi(v) != 0;
    }();
    static std::atomic<int> known[64];   // 0: not asked yet, 1: no, 2: yes
    int dev = 0;
    if (!env || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int k = known[dev].load(std::memory_order_relaxed);
    if (k == 0) {
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            cudaGetLastError();
            major = 0;
        }
        k = major >= 9 ? 2 : 1;
        known[dev].store(k, std::memory_order_relaxed);
    }
    return k == 2;
#endif
}

// MAYA_DS4_RESIDENT_SKIP_W / MAYA_DS4_RESIDENT_TOPK (MAYA_ names alias them), read once; 0 = off
// [cpu-test: route-switches
namespace {
struct ResidentSkip {
    float w;
    int k;
};
struct ResidentSkipLive {
    std::atomic<float> w{0.0f};
    std::atomic<int> k{0};
    ResidentSkipLive() {
        if (const char* v = std::getenv("MAYA_DS4_RESIDENT_SKIP_W")) w.store(std::max(0.0f, std::min(0.9f, (float) std::atof(v))), std::memory_order_relaxed);
        if (const char* v = std::getenv("MAYA_DS4_RESIDENT_TOPK")) k.store(std::max(0, std::min(kPicks, std::atoi(v))), std::memory_order_relaxed);
    }
};
ResidentSkipLive& resident_skip_live() {
    static ResidentSkipLive live;
    return live;
}
ResidentSkip resident_skip() {
    ResidentSkipLive& live = resident_skip_live();
    return ResidentSkip{live.w.load(std::memory_order_relaxed), live.k.load(std::memory_order_relaxed)};
}
}  // namespace

void set_resident_skip(float w, int k) {
    ResidentSkipLive& live = resident_skip_live();
    live.w.store(std::max(0.0f, std::min(0.9f, w)), std::memory_order_relaxed);
    live.k.store(std::max(0, std::min(kPicks, k)), std::memory_order_relaxed);
}

namespace {
std::atomic<bool> g_route_vec{false};
std::atomic<bool> g_route_pub_fp16{false};
std::atomic<int> g_route_pub_fold{0};   // (Wave 12, TLLX_LIVE_pub_fold)
}  // namespace

void route_vec_set(bool on) { g_route_vec.store(on, std::memory_order_relaxed); }
void route_pub_fp16_set(bool on) { g_route_pub_fp16.store(on, std::memory_order_relaxed); }
void route_pub_fold_set(int mode) { g_route_pub_fold.store(mode, std::memory_order_relaxed); }
// cpu-test]

void route_publish(const float* logits, const float* bias, int n, int k, int T, float route_scale,
                   const unsigned long long* vram, const float* x, int dim, int* idx, float* w,
                   unsigned long long* plan_ptr, Req* req, unsigned seq, cudaStream_t s, const float* bias_vl,
                   unsigned vl, int na0, int na1, Resp* resp, int* cpu_any, const unsigned* host_done,
                   unsigned* count, float prior) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: req - the mailbox's ring slot - and the request's sequence)
    if (req == nullptr || host_done == nullptr) resp = nullptr;
    if (resp == nullptr) cpu_any = nullptr;
    const ResidentSkip rs = resident_skip();
    const int x_vec = g_route_vec.load(std::memory_order_relaxed) ? 1 : 0;
    const int x_fp16 = g_route_pub_fp16.load(std::memory_order_relaxed) && (dim & 3) == 0 ? 1 : 0;
    pdl_launch(route_publish_kernel, T, 512, 0, s, logits, bias, n, k, route_scale, vram, x, dim, idx, w, plan_ptr, req,
               vl != 0 ? bias_vl : nullptr, vl, cpu_any, rs.w, rs.k, count, prior > 0.0f ? prior : 0.0f, x_vec, x_fp16);
    if (req != nullptr) pdl_launch(publish_kernel, 1, 1, 0, s, req, T, seq, na0, na1, resp, cpu_any, host_done, x_fp16);
}
void route_ahead(const float* logits, const float* bias, int n, int m, int T, Req* req, int off, cudaStream_t s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: req - the mailbox's ring slot)
    if (req != nullptr && m > 0 && T > 0 && n <= 1024 && off + m <= kAhead)
        pdl_launch(route_ahead_kernel, T, 512, 0, s, logits, bias, n, m, req, off);
}
// [cpu-test: route-pair-host
bool route_pair(const RoutePair& a, cudaStream_t s, bool* grouped) {
    if (grouped != nullptr) *grouped = false;
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: the mailbox's ring slot and the request's sequence, both inside)
    const bool single = a.a_logits == nullptr;
    if ((a.req == nullptr && !single) || a.n < 1 || a.n > 1024 || a.k < 1 || a.k > kPicks ||
        (!single && (a.a_n < 1 || a.a_n > 1024 || a.m < 1 || a.off < 0 || a.off + a.m > kAhead)) ||
        a.dim < 1 || a.dim > kMaxDim || a.T < 1 || a.T > kWin)
        return false;
    RoutePair b = a;
    const ResidentSkip rs = resident_skip();
    b.rs_w = rs.w, b.rs_k = rs.k;
    static const int warp_env = [] {   // DS4_ROUTE_WARP=1 (opt-in): each block's top k by one warp, the same picks
        const char* e = std::getenv("DS4_ROUTE_WARP");
        return e != nullptr && std::atoi(e) == 1 ? 1 : 0;
    }();
    b.warp_topk = warp_env;
    b.x_vec = g_route_vec.load(std::memory_order_relaxed) ? 1 : 0;
    b.x_fp16 = g_route_pub_fp16.load(std::memory_order_relaxed) && (b.dim & 3) == 0 ? 1 : 0;
    static const int pub_env = [] {   // DS4_PUB_FOLD=1 (opt-in): route_pair's last block publishes, no publish launch
        const char* e = std::getenv("DS4_PUB_FOLD");
        return e != nullptr && std::atoi(e) == 1 ? 1 : 0;
    }();
    // (TLLX_LIVE_pub_fold: -1 off, 0 the environment's, 1 on, 2 on with the grouping; a graph keeps the launches it was
    //  captured with, so the environment's there)
#if defined(DS4_CUDA_CPU)
    const int fold = g_route_pub_fold.load(std::memory_order_relaxed);
#else
    const int fold = graphs::t_mode == graphs::Mode::kEager ? g_route_pub_fold.load(std::memory_order_relaxed) : 0;
#endif
    if (fold < 0 || (fold == 0 && !pub_env)) b.pub_cnt = nullptr;
    const bool grp = fold == 2 && grouped != nullptr && b.pub_cnt != nullptr && b.grp_ptr != nullptr &&
                     b.grp_start != nullptr && b.grp_ent != nullptr && b.n_groups != nullptr;
    if (a.req == nullptr && !grp) return false;
    const dim3 grid(single ? 1u : 2u, (unsigned) b.T);
    if (grp) raw_launch(route_pair_group_kernel, grid, 512, 0, s, b);
    else raw_launch(route_pair_kernel, grid, 512, 0, s, b);
    if (cudaGetLastError() != cudaSuccess) return false;   // (a routing that did not go in is never published)
    if (grp) *grouped = true;
    if (b.pub_cnt != nullptr) return true;   // (DS4_PUB_FOLD: published by the launch's last block)
    raw_launch(publish_kernel, 1, 1, 0, s, a.req, a.T, a.seq, a.na0, a.na1, (Resp*) nullptr, (int*) nullptr,
               (const unsigned*) nullptr, b.x_fp16);
    return cudaGetLastError() == cudaSuccess;
}
// cpu-test]
void wait_seq(const unsigned* seq_ptr, unsigned seq, cudaStream_t s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: the answer's ring slot and the sequence it must reach)
    pdl_launch(wait_seq_kernel, 1, 32, 0, s, seq_ptr, seq);
}
void wait_seq_pf(const unsigned* seq_ptr, unsigned seq, const PfSet& pf, unsigned* stop, unsigned tok, int blocks,
                 cudaStream_t s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: the answer's ring slot and the sequence it must reach)
    pdl_launch(wait_seq_pf_kernel, 1 + std::max(1, blocks), 256, 0, s, seq_ptr, seq, pf, stop, tok);
}
// DS4_MOE_LATE_PART: a row's host answer (the CPU lane's / helper's weighted sum) added after the group's all-reduce,
// where the combine added it to the lead's partial before it - out[t] += part[t] for every row the answer flags, one
// F32 add, so every member that runs it on the same sums keeps the same bits
// (the answer is read as the combine kernels read it after their wait: plain loads - wait_seq_kernel's system fence
//  came first - 16 bytes a lane, the row's flag once a block: the reads cross the link, so their count is what costs)
__global__ void add_part_rows_kernel(float* out, int n4, const float* part, size_t stride, const int* flag) {
    pdl_wait();
    pdl_trigger();
    const int t = blockIdx.y;
    __shared__ int on;
    if (threadIdx.x == 0) on = flag[t];
    __syncthreads();
    if (on == 0) return;
    float4* o = reinterpret_cast<float4*>(out) + (size_t) t * n4;
    const float* pr = part + (size_t) t * stride;
    for (int q = blockIdx.x * blockDim.x + threadIdx.x; q < n4; q += gridDim.x * blockDim.x) {
        const float4 a = o[q];
        const float4 b = on == 2 ? from_h4(reinterpret_cast<const uint2*>(pr)[q]) : reinterpret_cast<const float4*>(pr)[q];
        o[q] = make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y), __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
    }
}
// (DS4_LATE_POST) add_part_rows_kernel's threads and loads - a float4 of row t a thread, 16-byte reads of the answer -
// then hc_post_kernel's expression on each of the four sums (or the row's own values where the answer has none) into
// hp.out, and the sums into out as before: the same bits, hc_post's launch gone.  (333's DS4_PART_POST read the
// answer 4 bytes a thread and lost its launch to the slower reads)
__global__ void late_post_kernel(float* out, int n4, const float* part, size_t stride, const int* flag, HcPost hp) {
    pdl_wait();
    pdl_trigger();
    const int t = blockIdx.y;
    __shared__ int on;
    if (threadIdx.x == 0) on = flag[t];
    __syncthreads();
    float4* o = reinterpret_cast<float4*>(out) + (size_t) t * n4;
    const float* pr = part + (size_t) t * stride;
    for (int q = blockIdx.x * blockDim.x + threadIdx.x; q < n4; q += gridDim.x * blockDim.x) {
        float4 v = o[q];
        if (on != 0) {
            const float4 b = on == 2 ? from_h4(reinterpret_cast<const uint2*>(pr)[q]) : reinterpret_cast<const float4*>(pr)[q];
            v = make_float4(__fadd_rn(v.x, b.x), __fadd_rn(v.y, b.y), __fadd_rn(v.z, b.z), __fadd_rn(v.w, b.w));
            o[q] = v;
        }
        hc_post4(v, t, 4 * q, hp);
    }
}
bool late_post(float* out, int T, int dim, const float* part, size_t stride, const int* flag, const HcPost& hp,
               cudaStream_t s) {
    if (T < 1 || dim % 4 != 0 || hp.dim != dim || hp.hc < 1 || hp.hc > 8 || hp.res == nullptr || hp.out == nullptr)
        return false;
    // (MAYA_DS4_GRAPHS: part and flag are the answer's ring slot - resps[slot], a slot a window - the late path's
    //  site moves with it and the replay re-feeds it; the static contract baked the first window's slot and every
    //  replay after read a stale one's answer - the DEBUG probe's find, a GSM8K flip now and then and a production
    //  serve's ring turning fast)
    graphs::Dyn dyn;
    pdl_launch(late_post_kernel, dim3(std::max(1, cdiv(dim / 4, kThreads)), T), kThreads, 0, s, out, dim / 4, part, stride,
               flag, hp);
    return true;
}
void add_part_rows(float* out, int T, int dim, const float* part, size_t stride, const int* flag, cudaStream_t s) {
    // (dim and stride multiples of 4, out and part 16-byte aligned: a decode row's [D] floats, Resp's part rows)
    // (as late_post's: part / flag are the answer's ring slot, a slot a window under graphs)
    if (T > 0) {
        graphs::Dyn dyn;
        pdl_launch(add_part_rows_kernel, dim3(std::max(1, cdiv(dim / 4, kThreads)), T), kThreads, 0, s, out, dim / 4,
                   part, stride, flag);
    }
}
void helper_take(const Req* req, unsigned seq, int k, int dim, const unsigned long long* tab, int n,
                 unsigned long long* plan, float* w, float* x, unsigned* ack, const unsigned* quit, cudaStream_t s) {
    helper_take_kernel<<<1, 256, 0, s>>>(req, seq, k, dim, tab, n, plan, w, x, ack, quit);
}
void signal_seq(unsigned* flag, unsigned seq, cudaStream_t s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: the flag's sequence; the helper path never runs under graphs, the mark
    signal_seq_kernel<<<1, 1, 0, s>>>(flag, seq);   //  costs nothing and keeps the story straight)
}
void init_pre(float* pre, int T, cudaStream_t s) { pdl_launch(init_pre_kernel, cdiv(T * 8, 128), 128, 0, s, pre, T); }

void embed(const uint16_t* rows, int T, float* h, int dim, int hc, cudaStream_t s) {
    pdl_launch(embed_kernel, dim3(cdiv(dim, kThreads), T), kThreads, 0, s, rows, h, dim, hc);
}

// [cpu-test: finish-host
// (tiers_check) the kernels for a vector length and a ratio, or - a GPU where one gave other bits - the general ones
static std::atomic<bool> g_tiers{true};
static bool tiers_on() { return g_tiers.load(std::memory_order_relaxed); }
static int tier_of(int len) { return tiers_on() ? fin_tier(len) : kFinMax; }

void finish(float* x, int n_vec, int len, long long stride, const Finish& f, cudaStream_t s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: f.pos - the window's RoPE position - and its packed-row destinations)
    if (len > kFinMax * kThreads) {
        std::fprintf(stderr, "ds4 finish: a vector of %d values is more than %d\n", len, kFinMax * kThreads);
        return;
    }
    if (n_vec <= 0) return;
    if (f.q8 != nullptr &&
        (f.q8d == nullptr || len % 32 != 0 || stride != len || f.dst != nullptr || f.pdst != nullptr)) {
        std::fprintf(stderr, "ds4 finish: int8 rows of %d values (stride %lld) not covered\n", len, stride);
        return;
    }
    if (f.pdst != nullptr) {
        if (f.quant < kKvFp8 || f.quant > kKvFp4p || len % 32 != 0) {
            std::fprintf(stderr, "ds4 finish: packed rows of quant %d, %d values not covered\n", f.quant, len);
            return;
        }
        switch (tier_of(len)) {
            case 2: pdl_launch(finish_kernel<true, 2>, n_vec, kThreads, 0, s, x, len, stride, f); break;
            case 5: pdl_launch(finish_kernel<true, 5>, n_vec, kThreads, 0, s, x, len, stride, f); break;
            default: pdl_launch(finish_kernel<true, kFinMax>, n_vec, kThreads, 0, s, x, len, stride, f);
        }
        return;
    }
#if !defined(MAYA_USE_HIP) && !defined(DS4_CUDA_CPU)
    if (w15::get(w15::index_rope_sincos) && f.vpp > 1 && f.rd > 0 && f.rd <= 128 && f.rd <= len &&
        !(len & 1) && !(f.rd & 1) && len <= 512) {
        const bool only = !f.w && !f.quant && !f.dst && !f.q8;
        pdl_launch(only ? finish_sincos_kernel<true> : finish_sincos_kernel<false>, cdiv(n_vec, f.vpp),
                   kThreads, 0, s, x, n_vec, len, stride, f, FinishRows{}, false);
        return;
    }
#endif
    if (f.w == nullptr && f.quant == 0 && f.dst == nullptr && f.q8 == nullptr && f.vpp >= 1 && f.rd > 0 && f.rd < len &&
        ((len - f.rd) & 1) == 0 && (f.rd & 1) == 0) {
        const unsigned blocks = (unsigned) ((n_vec + (kThreads / 32) - 1) / (kThreads / 32));
        pdl_launch(finish_rope_only_kernel, blocks, kThreads, 0, s, x, n_vec, len, stride, f);
        return;
    }
    switch (tier_of(len)) {
        case 2: pdl_launch(finish_kernel<false, 2>, n_vec, kThreads, 0, s, x, len, stride, f); break;
        case 5: pdl_launch(finish_kernel<false, 5>, n_vec, kThreads, 0, s, x, len, stride, f); break;
        default: pdl_launch(finish_kernel<false, kFinMax>, n_vec, kThreads, 0, s, x, len, stride, f);
    }
}
bool finish_rows(float* x, int n_vec, int len, long long stride, const Finish& f, const FinishRows& r, cudaStream_t s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: every row's own position)
    if (len > kFinMax * kThreads || f.pdst != nullptr || f.q8 != nullptr || f.vpp < 1 || n_vec > kWin * f.vpp) {
        std::fprintf(stderr, "ds4 finish_rows: %d vectors of %d values (%d a row) not covered\n", n_vec, len, f.vpp);
        return false;
    }
    if (n_vec <= 0) return true;
#if !defined(MAYA_USE_HIP) && !defined(DS4_CUDA_CPU)
    if (w15::get(w15::index_rope_sincos) && f.vpp > 1 && f.rd > 0 && f.rd <= 128 && f.rd <= len &&
        !(len & 1) && !(f.rd & 1) && len <= 512) {
        const bool only = !f.w && !f.quant && !f.dst && !f.q8;
        pdl_launch(only ? finish_sincos_kernel<true> : finish_sincos_kernel<false>, cdiv(n_vec, f.vpp),
                   kThreads, 0, s, x, n_vec, len, stride, f, r, true);
        return true;
    }
#endif
    switch (tier_of(len)) {
        case 2: pdl_launch(finish_rows_kernel<2>, n_vec, kThreads, 0, s, x, len, stride, f, r); break;
        case 5: pdl_launch(finish_rows_kernel<5>, n_vec, kThreads, 0, s, x, len, stride, f, r); break;
        default: pdl_launch(finish_rows_kernel<kFinMax>, n_vec, kThreads, 0, s, x, len, stride, f, r);
    }
    return true;
}
// cpu-test]

void hc_mix(const float* h, const float* fn, int hcdim, int n_mix, int T, float eps, float* mixes, cudaStream_t s) {
    pdl_launch(hc_mix_kernel<float>, dim3(n_mix, T), kThreads, 0, s, h, fn, hcdim, eps, mixes);
}
void hc_mix(const float* h, const uint16_t* fn, int hcdim, int n_mix, int T, float eps, float* mixes, cudaStream_t s) {
    pdl_launch(hc_mix_kernel<uint16_t>, dim3(n_mix, T), kThreads, 0, s, h, fn, hcdim, eps, mixes);
}
void hc_split(const float* mixes, const float* scale, const float* base, int hc, int iters, float hc_eps, int T,
              float* pre, float* post, float* comb, cudaStream_t s) {
    pdl_launch(hc_split_kernel, T, 32, 0, s, mixes, scale, base, hc, iters, hc_eps, pre, post, comb);
}
void hc_mix_split(const float* h, const float* fn, int hcdim, int n_mix, int T, float eps, float* mixes, unsigned* cnt,
                  const float* scale, const float* base, int hc, int iters, float hc_eps, float* pre, float* post,
                  float* comb, cudaStream_t s) {
    pdl_launch(hc_mix_split_kernel<float>, dim3(n_mix, T), kThreads, 0, s, h, fn, hcdim, eps, mixes, cnt, scale, base, hc,
               iters, hc_eps, pre, post, comb);
}
void hc_mix_split(const float* h, const uint16_t* fn, int hcdim, int n_mix, int T, float eps, float* mixes, unsigned* cnt,
                  const float* scale, const float* base, int hc, int iters, float hc_eps, float* pre, float* post,
                  float* comb, cudaStream_t s) {
    pdl_launch(hc_mix_split_kernel<uint16_t>, dim3(n_mix, T), kThreads, 0, s, h, fn, hcdim, eps, mixes, cnt, scale, base, hc,
               iters, hc_eps, pre, post, comb);
}
void hc_pre_norm(const float* h, const float* mix, const float* w, int dim, int hc, int T, float eps, float* x,
                 cudaStream_t s) {
    pdl_launch(hc_pre_norm_kernel, T, 1024, 0, s, h, mix, w, dim, hc, eps, x);
}
void hc_post(const float* y, const float* res, const float* post, const float* comb, int dim, int hc, int T,
             float* out, cudaStream_t s) {
    pdl_launch(hc_post_kernel, dim3(cdiv(dim * hc, kThreads), T), kThreads, 0, s, y, res, post, comb, dim, hc, out);
}

void hc_post_inplace(const float* y, float* h, const float* post, const float* comb, int dim, int hc, int T,
                     cudaStream_t s) {
    pdl_launch(hc_post_inplace_kernel, dim3(cdiv(dim, kThreads), T), kThreads, 0, s, y, h, post, comb, dim, hc);
}
void project_out(float* y, const float* r, float scale, int dim, int T, cudaStream_t s) {
    if (T > 0) raw_launch(project_out_kernel, T, 1024, 0, s, y, r, scale, dim);
}
void hc_mix_f16_fused(const uint16_t* fn_h, const float* h, int hcd, int n_mix, int T, float eps,
                      float* mixes, int mixes_ld, cudaStream_t s) {
    if (T > 0) pdl_launch(hc_mix_f16_fused_kernel, T, kThreads, 0, s, fn_h, h, hcd, n_mix, eps, mixes, mixes_ld);
}

bool hc_mix_f16_fused_check(int dev, cudaStream_t s, std::string& err) {
    const check::OnDevice on(dev);
    if (!on.ok) return err = "HC mix: no device", false;
    for (int k : {5128, 20480}) {
        constexpr int n = 24, T = 5;
        check::Twins t(s);
        int h = t.floats(k * T, 1.25f), y = t.floats(T * 32, 1.f, true);
        int w = t.add<uint16_t>(k * n, false, [&] { return (uint16_t) ((t.bits() & 0x83ff) | 0x3400); });
        if (!t.ok()) return err = "HC mix: no scratch", false;
        gemv_f16_rows(t.at<uint16_t>(w, 0), t.at<float>(h, 0), k, n, k, T, 1.f, t.at<float>(y, 0), 32, s);
        hc_mix_scale(t.at<float>(h, 0), k, n, T, 1e-6f, t.at<float>(y, 0), s);
        hc_mix_f16_fused(t.at<uint16_t>(w, 1), t.at<float>(h, 1), k, n, T, 1e-6f, t.at<float>(y, 1), 32, s);
        if (cudaGetLastError() != cudaSuccess || !t.same()) return err = "HC mix: different bits or launch failed", false;
    }
    return true;
}

template <typename TW>
static bool router_t16_twins(cudaStream_t s) {
    constexpr int n = 17, k = 5120, ld = 20;
    check::Twins t(s);
    int w = t.add<TW>(2 * n * k, false, [&] {
        if constexpr (std::is_same_v<TW, float>) return t.noise(.25f);
        else return (uint16_t) ((t.bits() & 0x807f) | 0x3e00);
    });
    int x = t.floats(16 * k, 1.f), y = t.floats(3 * 16 * ld, 2.f, true);
    if (!t.ok()) return false;
    for (int T = 9; T <= 16; ++T) {
        for (int i = 0; i < 2; ++i) {
            auto* W = t.at<TW>(w, i);
            auto* out = t.at<float>(y, i);
            auto* X = t.at<float>(x, i);
            pdl_launch(i ? gemv_f32_nt_kernel<TW, 16> : gemv_f32_nt_kernel<TW, 8>,
                       dim3(3, 2 - i), kThreads, 0, s, W, X, n, k, T, out, ld, (float*) nullptr, size_t(0), 0);
            raw_launch(i ? gemv_f32_pair_nt_kernel<TW, 16> : gemv_f32_pair_nt_kernel<TW, 8>,
                       dim3(6, 2 - i), kThreads, 0, s, W, n, out + 16 * ld, W + n * k, n, out + 32 * ld,
                       X, k, T, ld, (float*) nullptr, size_t(0), 0);
        }
        if (cudaGetLastError() != cudaSuccess || !t.same()) return false;
    }
    return true;
}
bool router_t16_check(int dev, cudaStream_t s, std::string& err) {
    const check::OnDevice on(dev);
    if (on.ok && router_t16_twins<uint16_t>(s) && router_t16_twins<float>(s)) return true;
    return err = "router T=9..16: different bits or launch failed", false;
}

void hc_mix_scale(const float* h, int hcdim, int n_mix, int T, float eps, float* mixes, cudaStream_t s) {
    pdl_launch(hc_mix_scale_kernel, T, kThreads, 0, s, h, hcdim, n_mix, eps, mixes);
}
void hc_split_pre_norm(const HcFuse& a, cudaStream_t s, int T) {
    raw_launch(hc_split_pre_norm_kernel, dim3(2, (unsigned) std::max(1, T)), 1024, 0, s, a);
}
static std::atomic<int> g_hc_msn_mode{0};
void hc_msn_mode_set(int mode) { g_hc_msn_mode.store(mode, std::memory_order_relaxed); }
void hc_msn_wide_set(bool on) { g_hc_msn_mode.store(on ? 2 : 0, std::memory_order_relaxed); }
bool hc_msn_q8k_ok(int dim, int hc, int T) {   // (the launches hc_msn makes for this shape take HcMsn's kq)
    const int mode = g_hc_msn_mode.load(std::memory_order_relaxed);
    return mode >= 2 && hc == 4 && dim > 0 && dim % 256 == 0 && dim <= 8 * 1024 && T > 0 && T <= kWin;
}
template <typename Tfn, bool kQ8K>
static void hc_msn_launch(const HcMsn& a, const Tfn* fn, int mode, cudaStream_t s, int T) {
    if (mode == 3 && T <= kWin) {
        const int per = T <= 4 ? 4 : 8;
        const unsigned blocks = (unsigned) (a.n_mix * ((T + per - 1) / per) + T);
        if (per == 4) pdl_launch(hc_msn_batch_kernel<Tfn, 4, kQ8K>, blocks, kThreads, 0, s, a, fn, T);
        else pdl_launch(hc_msn_batch_kernel<Tfn, 8, kQ8K>, blocks, kThreads, 0, s, a, fn, T);
    } else if (mode >= 2 || a.n_mix == 24)   // 25 CTAs/token; m=0 publishes the one input norm
        pdl_launch(hc_msn_wide_kernel<Tfn, kQ8K>, dim3((unsigned) T, (unsigned) (a.n_mix + 1)), kThreads, 0, s, a, fn);
    else pdl_launch(hc_msn_kernel<Tfn>, dim3((a.n_mix + 3) / 4 + 1, T), 1024, 0, s, a, fn);
}
bool hc_msn(const HcMsn& a, cudaStream_t s, int T) {
    if (T <= 0) return false;
    const int mode = g_hc_msn_mode.load(std::memory_order_relaxed);
    const bool k = a.kq != nullptr && a.kd != nullptr && a.f.q != nullptr && hc_msn_q8k_ok(a.f.dim, a.f.hc, T);
    if (a.fn_h != nullptr) {
        if (k) hc_msn_launch<uint16_t, true>(a, a.fn_h, mode, s, T);
        else hc_msn_launch<uint16_t, false>(a, a.fn_h, mode, s, T);
    } else if (k) hc_msn_launch<float, true>(a, a.fn, mode, s, T);
    else hc_msn_launch<float, false>(a, a.fn, mode, s, T);
    return k;
}
void engram_dequant_tok(const uint8_t* src, size_t per, int cols, int T, int hd, float* out, cudaStream_t s, int fmt) {
    if (T > 0) pdl_launch(engram_dequant_tok_kernel, T * cols, kThreads, 0, s, src, per, cols, hd, out, fmt);
}
void moe_sort(const int* idx, int T, int k, const int* vs, int n_vs, int* bounds, int* row_tok, int* pos,
              cudaStream_t s) {
    pdl_launch(moe_sort_kernel<false>, n_vs, kThreads, 0, s, idx, T, k, vs, bounds, row_tok, pos);
    pdl_launch(bounds_scan_kernel, 1, 32, 0, s, bounds, n_vs);
    pdl_launch(moe_sort_kernel<true>, n_vs, kThreads, 0, s, idx, T, k, vs, bounds, row_tok, pos);
}
// (DS4_LANE_PARITY) the prompt path's expert sum in exact fixed point: each pick's w y (exact in F64) times 2^32,
// rounded to an integer once, summed in int64 - an exact, order-free sum, so the sets' order (VRAM slots first, then
// the streamed ones as they land: the placement's) no longer changes a bit of it; moe_x_finish adds it to acc after the
// layer's last set
__global__ void moe_combine_x_kernel(long long* acc, const float* __restrict__ y, const int* __restrict__ pos,
                                     const float* __restrict__ w, int k, int r0, int r1, int dim) {
    pdl_wait();
    pdl_trigger();
    const int e = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (e >= dim) return;
    long long a = 0;
    bool any = false;
    for (int i = 0; i < k; ++i) {
        const int r = pos[(size_t) t * kPicks + i];
        if (r < r0 || r >= r1) continue;
        const double p = (double) w[(size_t) t * kPicks + i] * (double) y[(size_t) (r - r0) * dim + e];
        a += __double2ll_rn(p * 4294967296.0);
        any = true;
    }
    if (any) acc[(size_t) t * dim + e] += a;
}
__global__ void moe_x_finish_kernel(float* acc, const long long* __restrict__ acc64, size_t n) {
    pdl_wait();
    pdl_trigger();
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    acc[i] = __fadd_rn(acc[i], __double2float_rn((double) acc64[i] * 2.3283064365386962890625e-10));
}
void moe_combine_x(long long* acc, const float* y, const int* pos, const float* w, int T, int k, int r0, int r1,
                   int dim, cudaStream_t s) {
    if (r1 > r0 && T > 0)
        pdl_launch(moe_combine_x_kernel, dim3(cdiv(dim, kThreads), T), kThreads, 0, s, acc, y, pos, w, k, r0, r1, dim);
}
void moe_x_finish(float* acc, const long long* acc64, size_t n, cudaStream_t s) {
    if (n > 0) pdl_launch(moe_x_finish_kernel, (unsigned) ((n + kThreads - 1) / kThreads), kThreads, 0, s, acc, acc64, n);
}
// (DS4_CHUNK_CPU_MAX) rows summed elsewhere (the CPU lane's) into the experts' sum: acc += y, or with the exact sum
// (acc64, DS4_LANE_PARITY) acc64 += round(y 2^32) as moe_combine_x adds a pick's w y - moe_x_finish adds it after
__global__ void add_rows_into_kernel(float* acc, long long* acc64, const float* __restrict__ y, size_t n) {
    pdl_wait();
    pdl_trigger();
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (acc64 != nullptr) acc64[i] += __double2ll_rn((double) y[i] * 4294967296.0);
    else acc[i] += y[i];
}
void add_rows_into(float* acc, long long* acc64, const float* y, size_t n, cudaStream_t s) {
    if (n > 0) pdl_launch(add_rows_into_kernel, (unsigned) ((n + kThreads - 1) / kThreads), kThreads, 0, s, acc, acc64, y, n);
}
void moe_combine(float* acc, const float* y, const int* pos, const float* w, int T, int k, int r0, int r1, int dim,
                 cudaStream_t s, const int* row_tok) {
    if (r1 <= r0 || T <= 0) return;
    const bool vec4 = (dim & 3) == 0 && k <= kPicks &&
                      (((uintptr_t) acc & 15u) == 0) && (((uintptr_t) y & 15u) == 0);
    if (vec4 && row_tok != nullptr && (r1 - r0) < T) {
        pdl_launch(moe_combine_rowtok_kernel, dim3(cdiv(dim >> 2, kThreads), r1 - r0), kThreads, 0, s,
                   acc, y, pos, w, row_tok, k, r0, r1, dim);
    } else if (vec4) {
        pdl_launch(moe_combine_vec_kernel, dim3(cdiv(dim >> 2, kThreads), T), kThreads, 0, s,
                   acc, y, pos, w, k, r0, r1, dim);
    } else {
        pdl_launch(moe_combine_kernel, dim3(cdiv(dim, kThreads), T), kThreads, 0, s,
                   acc, y, pos, w, k, r0, r1, dim);
    }
}

void gemv_f16(const uint16_t* W, const float* x, int n, int k, int T, float alpha, float* y, cudaStream_t s) {
    pdl_launch(gemv_f16_kernel, dim3(cdiv(n, kThreads / 32), T), kThreads, 0, s, W, x, n, k, alpha, y);
}
#if defined(MAYA_USE_HIP)
// DS4_PROMPT_F16 (ds4_model.cu's prompt_f16): float c overwrites halves 2c and 2c + 1, so
// a row is walked from its end in blocks of 256 values: a block's halves read into registers, the block synced, then its
// floats written - they only cover halves of blocks already read
__device__ unsigned long long g_widen_bad = 0;
__global__ void __launch_bounds__(kThreads) widen_rows_f16_kernel(float* y0, int n, size_t ldy, int count_bad) {
    float* y = y0 + (size_t) blockIdx.x * ldy;
    const uint16_t* h = (const uint16_t*) y;
    const int nb = (n + kThreads - 1) / kThreads;
    for (int b = nb - 1; b >= 0; --b) {
        const int c = b * kThreads + (int) threadIdx.x;
        const float v = c < n ? __half2float(__ushort_as_half(h[c])) : 0.0f;
        if (count_bad && c < n && !isfinite(v)) atomicAdd(&g_widen_bad, 1ull);
        __syncthreads();
        if (c < n) y[c] = v;
        __syncthreads();
    }
}
void widen_rows_f16(float* y, int n, size_t ldy, int rows, cudaStream_t s, int count_bad) {
    if (rows > 0) pdl_launch(widen_rows_f16_kernel, dim3((unsigned) rows), kThreads, 0, s, y, n, ldy, count_bad);
}
unsigned long long widen_bad_take() {
    unsigned long long bad = 0;
    const unsigned long long zero = 0;
    if (hipMemcpyFromSymbol(&bad, HIP_SYMBOL(g_widen_bad), sizeof bad) != hipSuccess) return 0;
    if (bad != 0) (void) hipMemcpyToSymbol(HIP_SYMBOL(g_widen_bad), &zero, sizeof zero);
    return bad;
}
#endif
void gemv_f16_rows(const uint16_t* W, const float* x, size_t ldx, int n, int k, int T, float alpha, float* y, size_t ldy,
                   cudaStream_t s) {
    if (T > 0)
        pdl_launch(gemv_f16_rows_kernel, dim3(cdiv(n, kThreads / 32), cdiv(T, kRowsT)), kThreads, 0, s, W, x, ldx, n, k, T, alpha,
                   y, ldy);
}

// DS4_ROUTER_ROWS (upstream #1140): 1 (unset) the rows kernel for every T > 1, 2 a decode window's rows (T <= kWin) on
// the one-token kernel, 0 the one-token kernel for every T - read once for gemv_f32_t and gemv_f32_pair_t
static std::atomic<int> g_router_rows{-1};
void router_rows_set(int v) { g_router_rows.store(v, std::memory_order_relaxed); }
static int router_rows_env() {
    const int lv = g_router_rows.load(std::memory_order_relaxed);
    if (lv >= 0) return lv;
    static const int v = [] {
        const char* e = std::getenv("DS4_ROUTER_ROWS");
        return e != nullptr ? std::atoi(e) : 1;
    }();
    return v;
}
template <typename TW>
static bool gemv_f32_pair_t(const TW* W0, int n0, float* y0, const TW* W1, int n1, float* y1, const float* x, int k,
                            cudaStream_t s, int T, int ldy, float* xdst = nullptr, size_t xpitch = 0,
                            bool* x_copied = nullptr) {
    if (x_copied != nullptr) *x_copied = false;
    if (n0 < 1 || n1 < 1 || k < 4 || k % 4 != 0 || T < 1 || T > kWin || (T > 1 && ldy < std::max(n0, n1)))
        return false;
    const int b0 = (int) cdiv(n0, kThreads / 32), b1 = (int) cdiv(n1, kThreads / 32);
    // (DS4_X_EARLY: x's rows into xdst by extra blocks; 16-byte rows only)
    const int rows_env = router_rows_env();
    const bool xc = xdst != nullptr && ((uintptr_t) xdst & 15u) == 0 && xpitch % 4 == 0 && ((uintptr_t) x & 15u) == 0 &&
                    (T == 1 || rows_env == 0 || rows_env == 2 || rows_env == 3);
    const int bx = xc ? (int) cdiv(k / 4, kThreads) : 0;
    const int xfp = xc && g_route_pub_fp16.load(std::memory_order_relaxed) ? 1 : 0;
    if (x_copied != nullptr) *x_copied = xc;
    if (T == 1)
        raw_launch(gemv_f32_pair_kernel<TW>, b0 + b1 + bx, kThreads, 0, s, W0, n0, y0, W1, n1, y1, x, k,
                   xc ? xdst : nullptr, xpitch, xfp);
    else if (rows_env == 3) {
        const int nt = T <= 8 ? T : (T <= 16 && w15::get(w15::index_router_t16) ? 16 : 8);
        const dim3 grid(b0 + b1 + bx, cdiv(T, nt));
        float* xd = xc ? xdst : nullptr;
        switch (nt) {
        case 2: raw_launch(gemv_f32_pair_nt_kernel<TW, 2>, grid, kThreads, 0, s, W0, n0, y0, W1, n1, y1, x, k, T, ldy, xd, xpitch, xfp); break;
        case 3: raw_launch(gemv_f32_pair_nt_kernel<TW, 3>, grid, kThreads, 0, s, W0, n0, y0, W1, n1, y1, x, k, T, ldy, xd, xpitch, xfp); break;
        case 4: raw_launch(gemv_f32_pair_nt_kernel<TW, 4>, grid, kThreads, 0, s, W0, n0, y0, W1, n1, y1, x, k, T, ldy, xd, xpitch, xfp); break;
        case 5: raw_launch(gemv_f32_pair_nt_kernel<TW, 5>, grid, kThreads, 0, s, W0, n0, y0, W1, n1, y1, x, k, T, ldy, xd, xpitch, xfp); break;
        case 6: raw_launch(gemv_f32_pair_nt_kernel<TW, 6>, grid, kThreads, 0, s, W0, n0, y0, W1, n1, y1, x, k, T, ldy, xd, xpitch, xfp); break;
        case 7: raw_launch(gemv_f32_pair_nt_kernel<TW, 7>, grid, kThreads, 0, s, W0, n0, y0, W1, n1, y1, x, k, T, ldy, xd, xpitch, xfp); break;
        case 16: raw_launch(gemv_f32_pair_nt_kernel<TW, 16>, grid, kThreads, 0, s, W0, n0, y0, W1, n1, y1, x, k, T, ldy, xd, xpitch, xfp); break;
        default: raw_launch(gemv_f32_pair_nt_kernel<TW, 8>, grid, kThreads, 0, s, W0, n0, y0, W1, n1, y1, x, k, T, ldy, xd, xpitch, xfp); break;
        }
    } else if (rows_env == 0 || rows_env == 2)   // (DS4_ROUTER_ROWS 2 / 0: T <= kWin here)
        raw_launch(gemv_f32_pair_tok_kernel<TW>, dim3(b0 + b1 + bx, T), kThreads, 0, s, W0, n0, y0, W1, n1, y1, x, k,
                   ldy, xc ? xdst : nullptr, xpitch, xfp);
    else   // (=1, a window's rows)
        raw_launch(gemv_f32_pair_rows_kernel<TW>, dim3(b0 + b1, cdiv(T, kGemvT)), kThreads, 0, s, W0, n0, y0, W1, n1,
                   y1, x, k, T, ldy);
    return cudaGetLastError() == cudaSuccess;
}
template <typename TW>
static void gemv_f32_t(const TW* W, const float* x, int n, int k, int T, float* y, int ldy, cudaStream_t s,
                       float* xdst = nullptr, size_t xpitch = 0, bool* x_copied = nullptr) {
    if (x_copied != nullptr) *x_copied = false;
    // DS4_ROUTER_ROWS=2: a decode window's rows (T <= kWin) take the one-token kernel on a grid of T rows of blocks.
    // DS4_ROUTER_ROWS=3 (Wave 4): T-specialized single-W-read register kernel for 2 <= T <= kWin.
    const int rows_env = router_rows_env();
    const bool xc = xdst != nullptr && k >= 4 && k % 4 == 0 && ((uintptr_t) xdst & 15u) == 0 && xpitch % 4 == 0 &&
                    ((uintptr_t) x & 15u) == 0 && (T == 1 || (T <= kWin && (rows_env == 0 || rows_env == 2 || rows_env == 3)));
    const int bx = xc ? (int) cdiv(k / 4, kThreads) : 0;
    const int xfp = xc && g_route_pub_fp16.load(std::memory_order_relaxed) ? 1 : 0;
    if (x_copied != nullptr) *x_copied = xc;
    float* xd = xc ? xdst : nullptr;
    if (T >= 2 && T <= kWin && rows_env == 3) {
        const int nt = T <= 8 ? T : (w15::get(w15::index_router_t16) ? 16 : 8);
        const dim3 grid(cdiv(n, kThreads / 32) + bx, cdiv(T, nt));
        switch (nt) {
        case 2: pdl_launch(gemv_f32_nt_kernel<TW, 2>, grid, kThreads, 0, s, W, x, n, k, T, y, ldy, xd, xpitch, xfp); break;
        case 3: pdl_launch(gemv_f32_nt_kernel<TW, 3>, grid, kThreads, 0, s, W, x, n, k, T, y, ldy, xd, xpitch, xfp); break;
        case 4: pdl_launch(gemv_f32_nt_kernel<TW, 4>, grid, kThreads, 0, s, W, x, n, k, T, y, ldy, xd, xpitch, xfp); break;
        case 5: pdl_launch(gemv_f32_nt_kernel<TW, 5>, grid, kThreads, 0, s, W, x, n, k, T, y, ldy, xd, xpitch, xfp); break;
        case 6: pdl_launch(gemv_f32_nt_kernel<TW, 6>, grid, kThreads, 0, s, W, x, n, k, T, y, ldy, xd, xpitch, xfp); break;
        case 7: pdl_launch(gemv_f32_nt_kernel<TW, 7>, grid, kThreads, 0, s, W, x, n, k, T, y, ldy, xd, xpitch, xfp); break;
        case 16: pdl_launch(gemv_f32_nt_kernel<TW, 16>, grid, kThreads, 0, s, W, x, n, k, T, y, ldy, xd, xpitch, xfp); break;
        default: pdl_launch(gemv_f32_nt_kernel<TW, 8>, grid, kThreads, 0, s, W, x, n, k, T, y, ldy, xd, xpitch, xfp); break;
        }
        return;
    }
    if (T == 1 || (T > 0 && (rows_env == 0 || (rows_env == 2 && T <= kWin))))
        pdl_launch(gemv_f32_kernel<TW>, dim3(cdiv(n, kThreads / 32) + bx, T), kThreads, 0, s, W, x, n, k, y, ldy, xd, xpitch, xfp);
    else if (T > 1)
        pdl_launch(gemv_f32_rows_kernel<TW>, dim3(cdiv(n, kThreads / 32), cdiv(T, kGemvT)), kThreads, 0, s, W, x, n, k,
                   T, y, ldy);
}
bool gemv_f32_pair(const float* W0, int n0, float* y0, const float* W1, int n1, float* y1, const float* x, int k,
                   cudaStream_t s, int T, int ldy, float* xdst, size_t xpitch, bool* x_copied) {
    return gemv_f32_pair_t(W0, n0, y0, W1, n1, y1, x, k, s, T, ldy, xdst, xpitch, x_copied);
}
void gemv_f32(const float* W, const float* x, int n, int k, int T, float* y, int ldy, cudaStream_t s) {
    gemv_f32_t(W, x, n, k, T, y, ldy, s);
}
void gemv_f32(GateW W, const float* x, int n, int k, int T, float* y, int ldy, cudaStream_t s,
              float* xdst, size_t xpitch, bool* x_copied) {
    if (W.h != nullptr) gemv_f32_t(W.h, x, n, k, T, y, ldy, s, xdst, xpitch, x_copied);
    else gemv_f32_t(W.f, x, n, k, T, y, ldy, s, xdst, xpitch, x_copied);
}
bool gemv_f32_pair(GateW W0, int n0, float* y0, GateW W1, int n1, float* y1, const float* x, int k, cudaStream_t s,
                   int T, int ldy, float* xdst, size_t xpitch, bool* x_copied) {
    if (x_copied != nullptr) *x_copied = false;
    if ((W0.h != nullptr) == (W1.h != nullptr))
        return W0.h != nullptr ? gemv_f32_pair_t(W0.h, n0, y0, W1.h, n1, y1, x, k, s, T, ldy, xdst, xpitch, x_copied)
                               : gemv_f32_pair_t(W0.f, n0, y0, W1.f, n1, y1, x, k, s, T, ldy, xdst, xpitch, x_copied);
    // (one router BF16, the other F32: each its own launch - a row's code and so its bits are the pair's)
    if (n0 < 1 || n1 < 1 || k < 4 || k % 4 != 0 || T < 1 || T > kWin || (T > 1 && ldy < std::max(n0, n1)))
        return false;
    gemv_f32(W0, x, n0, k, T, y0, T > 1 ? ldy : n0, s);
    gemv_f32(W1, x, n1, k, T, y1, T > 1 ? ldy : n1, s);
    return cudaGetLastError() == cudaSuccess;
}

void route(const float* logits, const float* bias, int n, int k, int T, float route_scale, int* idx, float* w,
           cudaStream_t s, const float* bias_vl, const VlBits* vl, const int* vs, int pv_n, float prior) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: the host-routed path's, too - it never runs under graphs, the mark costs nothing)
    static const VlBits none = {};
    if (prior > 0.0f && vs != nullptr)   // (DS4_PROMPT_ROUTE_PRIOR)
        pdl_launch(route_kernel<true>, T, 512, 0, s, logits, bias, n, k, route_scale, idx, w,
                   vl != nullptr ? bias_vl : nullptr, vl != nullptr ? *vl : none, vs, pv_n, prior);
    else
        pdl_launch(route_kernel<false>, T, 512, 0, s, logits, bias, n, k, route_scale, idx, w,
                   vl != nullptr ? bias_vl : nullptr, vl != nullptr ? *vl : none, (const int*) nullptr, 0, 0.0f);
}
void prompt_skip_light(int* idx, float* w, int T, int k, int n, const int* vs, int v0, int v1, float w_min,
                       int keep_min, int* dropped, cudaStream_t s) {
    if (T < 1 || k < 1 || k > kPicks || n < 1 || n > 1024 || v1 <= v0) return;
    pdl_launch(prompt_skip_light_kernel, 1, 1024, 0, s, idx, w, T, k, n, vs, v0, v1, w_min, std::max(1, keep_min),
               dropped);
}
void clear_picks(int* idx, float* w, int* pos, int T, int k0, int k1, cudaStream_t s) {
    k0 = std::max(0, k0);
    k1 = std::min(kPicks, k1);
    if (T < 1 || k1 <= k0) return;
    const int n = T * (k1 - k0);
    pdl_launch(clear_picks_kernel, cdiv(n, kThreads), kThreads, 0, s, idx, w, pos, T, k0, k1);
}
void prompt_skip_singleton(int* idx, float* w, int T, int k, int n, const int* vs, int v0, int v1, int max_toks,
                           float w_min, int keep_min, int* dropped, cudaStream_t s) {
    if (T < 1 || k < 1 || k > kPicks || n < 1 || n > 1024 || v1 <= v0 || max_toks < 1) return;
    pdl_launch(prompt_skip_singleton_kernel, 1, 1024, 0, s, idx, w, T, k, n, vs, v0, v1, max_toks, w_min,
               std::max(1, keep_min), dropped);
}

void swiglu(const float* g, const float* u, int n, float lim, float* h, cudaStream_t s) {
    if (n > 0) pdl_launch(swiglu_kernel, cdiv(n, kThreads), kThreads, 0, s, g, u, n, lim, h);
}
bool swiglu_q8(const float* g, const float* u, int n, float lim, float* h, int8_t* q, float* qd, cudaStream_t s,
               int row_len, int q8_planes) {
    if (n % 32 != 0 || q == nullptr || qd == nullptr) return false;
    if (q8_planes != 0 && (row_len <= 0 || row_len % 256 != 0 || n % row_len != 0)) return false;
    if (n > 0) raw_launch(swiglu_q8_kernel, cdiv(n, kThreads), kThreads, 0, s, g, u, n, lim, h, q, qd, row_len, q8_planes);
    return true;
}
bool copy_regions(const CopyRegions& r, cudaStream_t s) {
    if (r.n < 1 || r.n > 4) return false;
    size_t most = 0;
    for (int k = 0; k < r.n; ++k) {
        if (r.bytes[k] % 4 != 0 || (uintptr_t) r.dst[k] % 4 != 0 || (uintptr_t) r.src[k] % 4 != 0) return false;
        most = std::max(most, r.bytes[k] / 4);
    }
    const unsigned bx = (unsigned) std::max<size_t>(1, std::min<size_t>(64, (most + kThreads - 1) / kThreads));
    raw_launch(copy_regions_kernel, dim3(bx, (unsigned) r.n), kThreads, 0, s, r);
    return true;
}

// [cpu-test: compress-host
void compress_win(const float* kv, const float* score, float* kv_state, float* score_state, int ratio, int p0, int T,
                  int d, const float* w, float eps, float* latent, cudaStream_t s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: p0 - the compressor's window position)
    const int r = tiers_on() ? ratio : 0;
    const int rem = ratio > 1 && p0 >= 0 ? (p0 % ratio) : 0;
    const int ng = ratio > 1 && p0 >= 0 && T > 0 ? (rem + T) / ratio : 0;
#if defined(DS4_CUDA_CPU)
    const bool par_ok = ng >= 2 && T >= ratio && d <= 1024;
#else
    const bool par_ok = ng >= 2 && T >= ratio && d <= 1024 && graphs::t_mode == graphs::Mode::kEager;
#endif
    if (par_ok) {
        const auto go_par = [&](auto kern) {
            pdl_launch(kern, (unsigned) ng, 512, 0, s, kv, score, kv_state, score_state, ratio, rem, d, w, eps, latent);
        };
        if (r == 2) go_par(compress_groups_kernel<2>);
        else if (r == 4) go_par(compress_groups_kernel<4>);
        else if (r == 8) go_par(compress_groups_kernel<8>);
        else if (r == 16) go_par(compress_groups_kernel<16>);
        else go_par(compress_groups_kernel<0>);
        pdl_launch(compress_state_tail_kernel, (unsigned) ratio, 512, 0, s, kv, score, kv_state, score_state, ratio, p0, T, d);
        return;
    }
    const auto go = [&](auto kern) {
        pdl_launch(kern, 1, 512, 0, s, kv, score, kv_state, score_state, ratio, p0, T, d, w, eps, latent);
    };
    if (r == 2) go(compress_kernel<2>);
    else if (r == 4) go(compress_kernel<4>);
    else if (r == 8) go(compress_kernel<8>);
    else if (r == 16) go(compress_kernel<16>);
    else go(compress_kernel<0>);
}
// cpu-test]

// [cpu-test: index-ref-host
void index_score_ref(const float* q, const float* w, const void* k, int heads, int T, int n, const int* cand, int cand_stride,
                     int blk, const Rows& lim, float* out, long long out_stride, cudaStream_t s) {
    pdl_launch(index_score_kernel<128, kKvFp4p>, dim3(cdiv(n, kThreads), T), kThreads, (size_t) (heads * 128 + heads) * sizeof(float),
               s, q, w, (const uint8_t*) k, KeyRows{}, 0, heads, n, cand, cand_stride, blk, lim, out, out_stride);
}

#if !defined(MAYA_USE_HIP)
#if !defined(DS4_CUDA_CPU)
static void index_v7_tc_launch(const float* q, const float* w, const void* k, const KeyRows& rows, int T, int n,
                               const int* cand, int st, int blk, const Rows& lim, float* out, long long os, cudaStream_t s) {
    const int qt = std::min(16, std::max(4, T));
    IndexTiles tiles{};
    int ny = 0;
    if (k) ny = cdiv(T, qt);
    else for (int t = 0; t < T;) {
        const int first = t++;
        while (t < T && t - first < qt && rows.p[t] == rows.p[first]) ++t;
        tiles.start[ny] = (uint8_t) first;
        tiles.count[ny] = (uint8_t) (t - first);
        tiles.base[ny++] = (const uint8_t*) rows.p[first];
    }
    pdl_launch(index_v7_tc_kernel, dim3(cdiv(n, 128), ny), 256, 0, s, q, w, (const uint8_t*) k, tiles, T, qt, n,
               cand, st, blk, lim, out, os);
}
#endif
static void index_score_wide(int mode, const float* q, const float* w, const void* k, const KeyRows& rows,
                             int T, int n, const int* cand, int cand_stride, int blk, const Rows& lim,
                             float* out, long long out_stride, cudaStream_t s, IndexQ8* scratch = nullptr, bool clamp = false) {
    if (mode == 2 && scratch) pdl_launch(index_prequant_kernel, T, 128, 0, s, q, scratch, clamp);
    // By-value launch parameters, including every conversation's device address.
    // A six-token solo verification window fits in 38 KiB. Read each key
    // tile once for all six; retain the smaller tiles for prefill and multi.
    const bool solo6 = mode == 2 && k && !lim.gen && T > 4 && T <= 6;
    const int qt = solo6 ? 6 : mode == 2 ? 4 : 2;
    IndexTiles tiles{};
    int ny = 0;
    if (k) ny = cdiv(T, qt);
    else {
        for (int t = 0; t < T;) {
            const int first = t++;
            while (t < T && t - first < qt && rows.p[t] == rows.p[first]) ++t;
            tiles.start[ny] = (uint8_t) first;
            tiles.count[ny] = (uint8_t) (t - first);
            tiles.base[ny++] = (const uint8_t*) rows.p[first];
        }
    }
    // Aim for at least 4 CTAs per SM across the grid, at most eight
    // iterations per CTA. Short rows stay fully parallel.
    const int nx = cdiv(n, 128);
    const int gx = std::min(nx, std::max(cdiv(320, ny), cdiv(nx, 8)));
    const auto kernel = solo6 ? index_score_wide_kernel<true, 6> :
                        mode == 2 ? index_score_wide_kernel<true> : index_score_wide_kernel<false>;
    pdl_launch(kernel,
               dim3(gx, ny), 128, 0, s, q, w, (const uint8_t*) k, tiles, T, n, cand, cand_stride, blk, lim, out, out_stride, scratch);
}
#endif
// cpu-test]

bool index_v7_tc_check(int dev, cudaStream_t s, std::string& err) {
#if !defined(MAYA_USE_HIP) && !defined(DS4_CUDA_CPU)
    const check::OnDevice on(dev);
    int major = 0;
    if (!on.ok || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || major < 7)
        return err = "FP16 WMMA unavailable", false;
    // Dyadic operands whose complete dots are exact in FP32 isolate the
    // unpack, tile layout, candidate indexing and masking from MMA rounding.
    for (int T : {6, 19}) for (bool gather : {false, true}) {
        constexpr int keys = 259, blk = 32, st = 9, pitch = 303;
        constexpr int kb = (int) kv_row_bytes(kKvFp4p, 128);
        const int n = gather ? blk * st : keys;
        check::Twins t(s);
        int q = t.add<float>(T * 4096, false, [&] { return (int(t.bits() % 9) - 4) * .125f; });
        int w = t.floats(64 * T, .2f);
        int i = 0;
        int k = t.add<uint8_t>(2 * keys * kb, false, [&] {
            const int j = i++;
            if (j % kb < 64) return (uint8_t) t.bits();
            if ((j / kb) % 17 == 0) return (uint8_t) (j % kb == 64 ? 89 : 128);
            return (uint8_t) (t.bits() % 7 ? 123 + t.bits() % 7 : 0);
        });
        int c = t.add<int>(T * st, false, [&] { return int(t.bits() % st); });
        int y = t.floats(T * pitch, 1.f, true);
        if (!t.ok()) return err = "index WMMA: no scratch", false;
        const auto* base = t.at<uint8_t>(k, 0);
        const auto* qr = t.at<float>(q, 0);
        const auto* wr = t.at<float>(w, 0);
        const auto* cd = gather ? t.at<int>(c, 0) : nullptr;
        KeyRows rows{};
        Rows lim{};
        const bool prefill_case = T > 16;
        if (prefill_case) {
            lim.gen = gather ? 2 : 1;
            lim.R = 4, lim.p0 = keys * 4 - T, lim.blk = blk, lim.kcap = 64, lim.ccap = st;
        } else for (int r = 0; r < T; ++r) {
            rows.p[r] = base + (r >= 4 ? keys * kb : 0);
            lim.n[r] = r == 1 ? 0 : keys - 3 * r;
            lim.k[r] = st - r % 3;
        }
        for (int r = 0; r < T; ++r) {
            Rows one = lim;
            if (prefill_case) one.p0 += r;
            else one.n[0] = lim.n[r], one.k[0] = lim.k[r];
            index_score_ref(qr + r * 4096, wr + r * 64, prefill_case ? base : rows.p[r], 32, 1, n,
                            cd ? cd + r * st : nullptr, st, blk, one, t.at<float>(y, 0) + r * pitch, pitch, s);
        }
        index_v7_tc_launch(qr, wr, prefill_case ? base : nullptr, rows, T, n, cd, st, blk, lim, t.at<float>(y, 1), pitch, s);
        if (cudaGetLastError() != cudaSuccess || !t.same()) return err = "index WMMA: score or mask mismatch", false;
    }
    return true;
#else
    return err = "index WMMA requires CUDA", false;
#endif
}

static std::atomic<int> g_index_v7{0};
void index_v7_set(int mode) { g_index_v7.store(mode < 0 ? 0 : mode > 3 ? 3 : mode, std::memory_order_relaxed); }
static std::atomic<int> g_index_v7_wide{0};
void index_v7_wide_set(int mode) { g_index_v7_wide.store(mode == 1 || mode == 2 ? mode : 0, std::memory_order_relaxed); }

void index_score(const float* q, const float* w, const void* k, int heads, int hd, int T, int n, const int* cand,
                 int cand_stride, int blk, const Rows& lim, float* out, long long out_stride, cudaStream_t s,
                 int kfmt, bool tc, bool tile128, IndexQ8* scratch) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: lim - the rows the query sees - and the grid its length sets)
    if (hd != 128 || heads > 32 || (kfmt != kKvFp4p && kfmt != kKvBf16)) {
        std::fprintf(stderr, "ds4 index_score: %d heads of %d (keys %d) not covered\n", heads, hd, kfmt);
        return;
    }
    if (n <= 0) return;
#if !defined(MAYA_USE_HIP) && !defined(DS4_CUDA_CPU)
    const int v7tc = w15::get(w15::index_v7_tc);
    if (v7tc && (T > 16 || v7tc == 2) && T > 0 && heads == 32 && kfmt == kKvFp4p) {
        index_v7_tc_launch(q, w, k, KeyRows{}, T, n, cand, cand_stride, blk, lim, out, out_stride, s);
        return;
    }
#endif
    // The tensor cores' kernel (RDNA 3 / 3.5: its WMMAs) sums the same exact products in another order than the CUDA
    // cores' one: the last bits differ and a long greedy run's tokens part after a while, the quality is the same
    // (perplexity 7.5366 both on 4 x 1024 tokens; a Gorgon Halo, DeepSeek EXL3 2.25: KL to the full-precision model 0.1649
    // against 0.1661, the same top token 91.08 / 91.07%) and long prompts read faster (+3 / +6 / +10% at 8K / 32K / 64K).
    // HIP: on by default on gfx11 (RDNA 3; gfx12 / RDNA 4 opt-in with DS4_INDEX_TC_GFX12=1; other archs keep the CUDA
    // cores' kernel), DS4_INDEX_TC=0 turns it off.
    // CUDA: opt-in, DS4_INDEX_TC=1 (compute capability 8.0+).
    static const int tc_env = [] {
        const char* e = std::getenv("DS4_INDEX_TC");
        return e == nullptr ? -1 : std::atoi(e) != 0 ? 1 : 0;
    }();
#if defined(MAYA_USE_HIP)
    static const bool tc_ok = tc_env != 0;
    if (tc_env == 0 && tc && kfmt == kKvFp4p) {
        static std::atomic<bool> said{false};
        if (!said.exchange(true)) std::fprintf(stderr, "ds4: the indexer's scores on the CUDA cores' kernel (DS4_INDEX_TC=0)\n");
    }
#else
    static const bool tc_ok = tc_env == 1;
#endif
    if (tc && tc_ok && kfmt == kKvFp4p) {   // (the tensor cores: a block a tile, looping, ~2 blocks an SM)
        static std::atomic<uint64_t> opted{0}, capable{0};   // (capable: compute capability 8.0+, CUDA - mma's int8; gfx11)
        static int sms[64] = {};
        int dev = 0;
        cudaGetDevice(&dev);
        if (!(opted.load(std::memory_order_relaxed) >> dev & 1u)) {
            int major = 0;
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
#if !defined(MAYA_USE_HIP)
            if (major >= 8) {
                cudaFuncSetAttribute(index_score_tc_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) index_tc_smem<1>());
                cudaFuncSetAttribute(index_score_tc_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) index_tc_smem<2>());
                cudaFuncSetAttribute(index_score_tc_kernel<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) index_tc_smem<3>());
                cudaFuncSetAttribute(index_score_tc_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) index_tc_smem<4>());
                cudaFuncSetAttribute(index_score_tc_kernel<5>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) index_tc_smem<5>());
                cudaFuncSetAttribute(index_score_tc_kernel<6>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) index_tc_smem<6>());
                capable.fetch_or(1ull << dev);
                std::fprintf(stderr, "ds4: CUDA%d indexer scores on int8 tensor cores (DS4_INDEX_TC=1)\n", dev);
            } else {
                std::fprintf(stderr, "ds4: CUDA%d indexer scores on CUDA cores (DS4_INDEX_TC=1 needs compute capability 8.0+)\n", dev);
            }
#else
            (void) major;
            cudaDeviceProp p{};   // (RDNA 3/4: the same kernel on its WMMAs - its shared memory below 64 KB, no attribute)
            // (RDNA 4 / gfx12: opt-in, DS4_INDEX_TC_GFX12=1 - its own _gfx12 WMMA path; off it keeps the portable kernel)
            const char* g12 = std::getenv("DS4_INDEX_TC_GFX12");
            const bool gfx12_on = g12 && std::atoi(g12) == 1;
            if (cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                (std::strncmp(p.gcnArchName, "gfx11", 5) == 0 || (gfx12_on && std::strncmp(p.gcnArchName, "gfx12", 5) == 0))) {
                capable.fetch_or(1ull << dev);
                std::fprintf(stderr, "ds4: GPU%d (%s) the indexer's scores on the WMMAs (%s; DS4_INDEX_TC=0: off)\n", dev,
                             p.gcnArchName, std::strncmp(p.gcnArchName, "gfx12", 5) == 0 ? "DS4_INDEX_TC_GFX12=1"
                             : tc_env == 1 ? "DS4_INDEX_TC=1" : "the default on RDNA 3");
            }
#endif
            cudaDeviceGetAttribute(&sms[dev & 63], cudaDevAttrMultiProcessorCount, dev);
            opted.fetch_or(1ull << dev);
        }
        // queries a block: 1 with candidates (each its own rows); else a decode window's all (up to 6), a slab's 4
#if defined(MAYA_USE_HIP)
        // (RDNA 3: a window of 5 or 6 queries in one block - 10 or 12 head tiles' accumulators a lane - ties or loses to
        //  the CUDA cores' kernel, measured on an RX 7900 XTX; it goes as two blocks of up to 3 queries instead)
        const int qt = cand != nullptr ? 1 : T <= 4 ? T : T <= 6 ? 3 : 4;
#else
        const int qt = cand != nullptr ? 1 : T <= 6 ? T : 4;
#endif
        if (capable.load(std::memory_order_relaxed) >> dev & 1u) {   // (else the CUDA cores' kernel below)
            const int qg = (T + qt - 1) / qt, ntiles = (n + 127) / 128;
            const int gx = std::max(1, std::min(ntiles, 2 * sms[dev & 63] / qg));
            const uint8_t* kp = (const uint8_t*) k;
            switch (qt) {
            case 1: index_tc_launch<1>(gx, qg, s, q, w, kp, heads, n, T, cand, cand_stride, blk, lim, out, out_stride, ntiles); break;
            case 2: index_tc_launch<2>(gx, qg, s, q, w, kp, heads, n, T, cand, cand_stride, blk, lim, out, out_stride, ntiles); break;
            case 3: index_tc_launch<3>(gx, qg, s, q, w, kp, heads, n, T, cand, cand_stride, blk, lim, out, out_stride, ntiles); break;
            case 5: index_tc_launch<5>(gx, qg, s, q, w, kp, heads, n, T, cand, cand_stride, blk, lim, out, out_stride, ntiles); break;
            case 6: index_tc_launch<6>(gx, qg, s, q, w, kp, heads, n, T, cand, cand_stride, blk, lim, out, out_stride, ntiles); break;
            default: index_tc_launch<4>(gx, qg, s, q, w, kp, heads, n, T, cand, cand_stride, blk, lim, out, out_stride, ntiles); break;
            }
            return;
        }
    }
#if !defined(MAYA_USE_HIP)
    const int iv7 = g_index_v7.load(std::memory_order_relaxed);
    const int wide = g_index_v7_wide.load(std::memory_order_relaxed);
    if (wide && iv7 >= 2 && kfmt == kKvFp4p && heads == 32 &&
        (lim.gen != 0 || (wide == 2 && T > 1 && T <= kWin && (iv7 == 2 || scratch)))) {
        index_score_wide(wide, q, w, k, KeyRows{}, T, n, cand, cand_stride, blk, lim, out, out_stride, s, scratch,
                         !lim.gen && iv7 == 3);
        return;
    }
    if (iv7 > 0 && kfmt == kKvFp4p && heads == 32 && hd == 128 && T <= kWin) {
        if (iv7 >= 2 && scratch) pdl_launch(index_prequant_kernel, T, 128, 0, s, q, scratch, iv7 == 3);
        if (iv7 == 3) {
            pdl_launch(index_score_dp4a_v7_3_kernel, dim3(cdiv(n, 128), T), 128, 0, s, q, w, (const uint8_t*) k, n,
                       cand, cand_stride, blk, lim, out, out_stride, scratch);
            return;
        }
        if (iv7 == 2) {
            pdl_launch(index_score_dp4a_v7_kernel, dim3(cdiv(n, 128), T), 128, 0, s, q, w, (const uint8_t*) k, n,
                       cand, cand_stride, blk, lim, out, out_stride, scratch);
            return;
        }
        static std::atomic<int> iv7_prep[64];
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64 && !iv7_prep[dev].load(std::memory_order_relaxed)) {
            cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(s, &st) == cudaSuccess && st == cudaStreamCaptureStatusNone) {
                (void) cudaFuncSetAttribute(index_score_v7_wmma_kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                            (int) cudaSharedmemCarveoutMaxShared);
                cudaGetLastError();
                iv7_prep[dev].store(1, std::memory_order_relaxed);
            }
        }
        pdl_launch(index_score_v7_wmma_kernel, dim3(cdiv(n, 128), T), kThreads, 0, s, q, w, (const uint8_t*) k, n,
                   cand, cand_stride, blk, lim, out, out_stride);
        return;
    }
    if (tile128 && kfmt == kKvFp4p && heads == 32 && T <= 8) {
        pdl_launch(index_score_tile128_kernel, dim3(cdiv(n, 128), T), 128, 0, s, q, w, (const uint8_t*) k,
                   n, cand, cand_stride, blk, lim, out, out_stride);
        return;
    }
#endif
    const dim3 grid(cdiv(n, kThreads), T);
#if defined(MAYA_USE_HIP)
    if (kfmt == kKvFp4p && hd == 128 && heads > 0 && heads <= 32) {
        static const bool sdot4_env = [] {
            const char* e = std::getenv("DS4_INDEX_SDOT4");
            return e != nullptr && std::atoi(e) != 0;
        }();
        if (sdot4_env) {
            static std::atomic<uint64_t> sdot4_checked{0}, sdot4_cap{0};
            int dev = 0;
            cudaGetDevice(&dev);
            if (!(sdot4_checked.load(std::memory_order_relaxed) >> dev & 1u)) {
                cudaDeviceProp p{};
                if (cudaGetDeviceProperties(&p, dev) == cudaSuccess && std::strncmp(p.gcnArchName, "gfx906", 6) == 0) {
                    sdot4_cap.fetch_or(1ull << dev);
                    std::fprintf(stderr, "ds4: GPU%d (%s) the indexer's scores on sdot4 int8 (DS4_INDEX_SDOT4=1)\n", dev,
                                 p.gcnArchName);
                }
                sdot4_checked.fetch_or(1ull << dev);
            }
            if (sdot4_cap.load(std::memory_order_relaxed) >> dev & 1u) {
                const size_t sdot_smem = (size_t) (heads * (hd / 4 + hd / 32) + heads) * sizeof(float);
                pdl_launch(index_score_sdot4_kernel<128>, grid, kThreads, sdot_smem, s, q, w, (const uint8_t*) k, heads,
                           n, cand, cand_stride, blk, lim, out, out_stride);
                return;
            }
        }
    }
#endif
    const size_t smem = (size_t) (heads * hd + heads) * sizeof(float);
    if (kfmt == kKvFp4p)
        pdl_launch(index_score_kernel<128, kKvFp4p>, grid, kThreads, smem, s, q, w, (const uint8_t*) k, KeyRows{}, 0,
                   heads, n, cand, cand_stride, blk, lim, out, out_stride);
    else
        pdl_launch(index_score_kernel<128, kKvBf16>, grid, kThreads, smem, s, q, w, (const uint8_t*) k, KeyRows{}, 0,
                   heads, n, cand, cand_stride, blk, lim, out, out_stride);
}

// whether the tensor cores' index_score kernel is on here (its one base the rows variant does not take)
bool index_rows_ok() {
    static const int tc_env = [] {
        const char* e = std::getenv("DS4_INDEX_TC");
        return e == nullptr ? -1 : std::atoi(e) != 0 ? 1 : 0;
    }();
#if defined(MAYA_USE_HIP)
    static const bool tc_ok = tc_env != 0;
#else
    static const bool tc_ok = tc_env == 1;
#endif
    return !tc_ok;
}

// index_score over the rows of several conversations (k_rows.p[t] that row's conversation's keys) - the
// portable kernel or the opt-in tiled kernel. false: the tensor
// cores' kernel on (its one base), or the shapes not covered - the caller its per-run calls
bool index_score_rows(const float* q, const float* w, const KeyRows& k_rows, int heads, int hd, int T, int n,
                      const int* cand, int cand_stride, int blk, const Rows& lim, float* out, long long out_stride,
                      cudaStream_t s, int kfmt, IndexQ8* scratch) {
    if (hd != 128 || heads > 32 || (kfmt != kKvFp4p && kfmt != kKvBf16)) {
        std::fprintf(stderr, "ds4 index_score_rows: %d heads of %d (keys %d) not covered\n", heads, hd,
                     kfmt);
        return false;
    }
    if (n <= 0 || T < 1 || T > kWin) return false;
#if !defined(MAYA_USE_HIP) && !defined(DS4_CUDA_CPU)
    if (w15::get(w15::index_v7_tc) == 2 && heads == 32 && kfmt == kKvFp4p) {
        graphs::Dyn dyn;
        index_v7_tc_launch(q, w, nullptr, k_rows, T, n, cand, cand_stride, blk, lim, out, out_stride, s);
        return true;
    }
#endif
    if (!index_rows_ok()) return false;   // (the tensor cores' kernel one base only)
#if !defined(MAYA_USE_HIP)
    const int wide = g_index_v7_wide.load(std::memory_order_relaxed);
    if (wide && g_index_v7.load(std::memory_order_relaxed) >= 2 && kfmt == kKvFp4p && heads == 32) {
        graphs::Dyn dyn;
        index_score_wide(wide, q, w, nullptr, k_rows, T, n, cand, cand_stride, blk, lim, out, out_stride, s, scratch);
        return true;
    }
#endif
    const size_t smem = (size_t) (heads * hd + heads) * sizeof(float);
    const dim3 grid(cdiv(n, kThreads), T);
    if (kfmt == kKvFp4p)
        pdl_launch(index_score_kernel<128, kKvFp4p>, grid, kThreads, smem, s, q, w, nullptr,
                   k_rows, 1, heads, n, cand, cand_stride, blk, lim, out, out_stride);
    else
        pdl_launch(index_score_kernel<128, kKvBf16>, grid, kThreads, smem, s, q, w, nullptr,
                   k_rows, 1, heads, n, cand, cand_stride, blk, lim, out, out_stride);
    return true;
}

void topk(const float* vals, long long stride, int T, const Rows& r, const int* cand, int cand_stride, int blk,
          int* out, int out_stride, cudaStream_t s, const TopkScratch* sc) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: r - the rows the query sees - and the grid its length sets)
    if (sc != nullptr && T <= sc->T) {   // (a few long rows: spread over segments)
        int nmax = 0, kmax = 0;
        for (int t = 0; t < T; ++t) {
            int n = 0, k = 0;
            if (r.gen == 0) n = r.n[t], k = r.k[t];
            else {
                const int nn = (int) ((r.p0 + t + 1) / r.R), cb = std::min(r.ccap, (nn + r.blk - 1) / r.blk);
                switch (r.gen) {
                case 1: n = nn, k = std::min(r.kcap, nn); break;
                case 2: n = nn, k = cb; break;
                case 3: n = cb * r.blk, k = std::min(r.kcap, nn); break;
                default: n = (nn + r.blk - 1) / r.blk, k = r.kcap; break;
                }
            }
            nmax = std::max(nmax, n), kmax = std::max(kmax, k);
        }
        if (nmax >= kTopkSegMin && kmax <= sc->K) {
            const int P = std::min(sc->P, std::max(2, (nmax + kTopkSeg - 1) / kTopkSeg));
            pdl_launch(topk_seg_kernel, dim3(P, T), 1024, 0, s, vals, stride, r, P, sc->K, sc->val, sc->idx, sc->cnt, sc->kth);
            static std::atomic<int> merge_cap[64];   // (each device's cap, its shared memory opted in; 0: not yet)
            int dev = 0;
            cudaGetDevice(&dev);
            int cap = merge_cap[dev & 63].load(std::memory_order_relaxed);
            if (cap == 0) {
                int optin = 0;
                cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
                cap = std::max(1024, std::min(kMergeCap, (optin - 4096) / 8)) & ~31;
                cudaFuncSetAttribute(topk_merge_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, cap * 8);
                merge_cap[dev & 63].store(cap, std::memory_order_relaxed);
            }
            pdl_launch(topk_merge_kernel, T, 1024, (size_t) cap * 8, s, r, P, sc->K, sc->val, sc->idx, sc->cnt, sc->kth, cand,
                       cand_stride, blk, out, out_stride, cap);
            return;
        }
    }
    if (DS4_OPT15(TOPK) && !sc && (r.gen == 1 || r.gen == 3) && stride >= 16384 &&
        (r.p0 + T) / r.R >= 16384 && (r.gen != 3 || (long long) r.ccap * r.blk >= 16384)) {
        pdl_launch(rolling_topk15, T, 1024, 0, s, vals, stride, r, cand, cand_stride, blk, out, out_stride);
        if (!DS4_OPT15(CHECK)) return;
        // Test the actual remapped IDs, including the precise order of all ties.
        std::vector<int> got((size_t) T * out_stride), ref(got.size());
        auto read = [&](std::vector<int>& v) {
            if (cudaMemcpyAsync(v.data(), out, v.size() * sizeof(int), cudaMemcpyDeviceToHost, s) != cudaSuccess ||
                cudaStreamSynchronize(s) != cudaSuccess) {
                std::fprintf(stderr, "opt15 topk read failed\n");
                std::abort();
            }
        };
        read(got);
        pdl_launch(topk_kernel, T, 1024, 0, s, vals, stride, r, cand, cand_stride, blk, out, out_stride);
        read(ref);
        for (int t = 0; t < T; ++t) {
            const size_t j = (size_t) t * out_stride;
            const int count = std::min(r.kcap, (int) ((r.p0 + t + 1) / r.R));
            if (std::memcmp(&got[j], &ref[j], count * sizeof(int))) {
                std::fprintf(stderr, "opt15 topk mismatch pos=%lld gen=%d\n", (long long) r.p0 + t, r.gen);
                std::abort();
            }
        }
        static std::atomic<bool> said{false};
        if (!said.exchange(true)) std::fprintf(stderr, "opt15 topk reference comparison active\n");
        return;
    }
    pdl_launch(topk_kernel, T, 1024, 0, s, vals, stride, r, cand, cand_stride, blk, out, out_stride);
}

void cand_blocks(const float* score, long long stride, int T, const Rows& r, int blk, float* bm, long long bm_stride,
                 int* out, int out_stride, cudaStream_t s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: r - the blocks the query sees)
    int nb_max = 1;
    Rows rb = r;
    if (r.gen != 0) {   // (a chunk: the widest query's blocks, made on the device per query)
        rb.gen = 4;
        rb.blk = blk;
        nb_max = cdiv((int) ((r.p0 + T) / r.R), blk);
    } else
        for (int t = 0; t < T; ++t) {
            rb.n[t] = cdiv(r.n[t], blk);
            rb.k[t] = r.k[t];
            nb_max = rb.n[t] > nb_max ? rb.n[t] : nb_max;
        }
    pdl_launch(block_max_kernel, dim3(cdiv(nb_max, kThreads / 32), T), kThreads, 0, s, score, stride, r, blk, bm, bm_stride);
    topk(bm, bm_stride, T, rb, nullptr, 0, 1, out, out_stride, s);
}

static void topk_tp2_pack_only(const float* vals, long long stride, int T, const Rows& global_r, const Rows& local_r,
                               int idx_off, int blk, bool cand_src, const IndexTp2& ix, int mi, unsigned seq,
                               cudaStream_t s, const TopkScratch* sc) {
    int nmax = 0, kmax = 0;
    for (int t = 0; t < T; ++t) nmax = std::max(nmax, local_r.n[t]), kmax = std::max(kmax, local_r.k[t]);
    if (sc != nullptr && T <= sc->T && nmax >= kTopkSegMin && kmax <= sc->K) {
        const int P = std::min(sc->P, std::max(2, (nmax + kTopkSeg - 1) / kTopkSeg));
        pdl_launch(topk_seg_kernel, dim3(P, T), 1024, 0, s, vals, stride, local_r, P, sc->K, sc->val, sc->idx,
                   sc->cnt, sc->kth);
        static std::atomic<int> pack_cap[64];
        int dev = 0;
        cudaGetDevice(&dev);
        int cap = pack_cap[dev & 63].load(std::memory_order_relaxed);
        if (cap == 0) {
            int optin = 0;
            cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
            cap = std::max(1024, std::min(kMergeCap, (optin - 4096) / 8)) & ~31;
            cudaFuncSetAttribute(topk_tp2_pack_seg_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, cap * 8);
            pack_cap[dev & 63].store(cap, std::memory_order_relaxed);
        }
        pdl_launch(topk_tp2_pack_seg_kernel, T, 1024, (size_t) cap * 8, s, vals, stride, local_r, idx_off, P, sc->K,
                   sc->val, sc->idx, sc->cnt, sc->kth, cap, ix, mi, seq);
    } else {
        pdl_launch(topk_tp2_pack_direct_kernel, T, 1024, 0, s, vals, stride, local_r, idx_off, ix, mi, seq);
    }
    const int slot = (int) (seq % (unsigned) ix.slots);
    if (cand_src && nmax > 0) {
        const int nb_loc = cdiv(nmax, blk);
        pdl_launch(block_max_range_kernel, dim3(cdiv(nb_loc, kThreads / 32), T), kThreads, 0, s, vals, stride, local_r,
                   global_r, blk, idx_off, ix.bm[mi] + (size_t) slot * ix.max_t * ix.max_bm, (long long) ix.max_bm);
    }
    raw_launch(set_flag_kernel, 1, 1, 0, s, ix.flag[mi] + (size_t) slot * 32, seq);
    win_submit(s);
}

static void topk_tp2_merge_only(int T, const Rows& global_r, int mid_blk, int blk, bool cand_src, const IndexTp2& ix,
                                int mi, unsigned seq, int* topk_out, int topk_stride, float* bm_out,
                                long long bm_stride, cudaStream_t s) {
    const int slot = (int) (seq % (unsigned) ix.slots);
    const size_t smem = (size_t) (2 * ix.max_k) * 8;
    pdl_launch(topk_tp2_merge_kernel, T, 1024, smem, s, global_r, ix, mi, seq, topk_out, topk_stride);
    if (cand_src) {
        int nb_max = 1;
        for (int t = 0; t < T; ++t) nb_max = std::max(nb_max, cdiv(global_r.n[t], blk));
        pdl_launch(bm_tp2_gather_kernel, dim3(cdiv(nb_max, kThreads), T), kThreads, 0, s, ix, slot, global_r, blk,
                   mid_blk, bm_out, bm_stride);
    }
    raw_launch(set_flag_kernel, 1, 1, 0, s, ix.ack[mi] + (size_t) slot * 32, seq);
    win_submit(s);
}

void topk_tp2_exchange(const float* vals, long long stride, int T, const Rows& global_r, const Rows& local_r,
                       int idx_off, int mid_blk, int blk, bool cand_src, const IndexTp2& ix, int mi, unsigned seq,
                       int* topk_out, int topk_stride, float* bm_out, long long bm_stride, cudaStream_t s,
                       const TopkScratch* sc) {
    graphs::Dyn dyn;
    topk_tp2_pack_only(vals, stride, T, global_r, local_r, idx_off, blk, cand_src, ix, mi, seq, s, sc);
    topk_tp2_merge_only(T, global_r, mid_blk, blk, cand_src, ix, mi, seq, topk_out, topk_stride, bm_out, bm_stride, s);
}

bool index_tp2_check(int dev, cudaStream_t s, const TopkScratch* sc, std::string& err) {
#if !defined(MAYA_USE_HIP) && !defined(DS4_CUDA_CPU)
    const check::OnDevice on(dev);
    if (!on.ok) return err = "index_tp2: no device", false;
    constexpr int T = 4, K = 640, blk = 64, bm_cap = 1536;
    const int cases[2][6] = {
        // {max_n, mid, n0, n1, n2, n3}
        {20000, 10240, 20000, 12800, 4096, 19999},    // exercises direct pack kernel (< kTopkSegMin)
        {72000, 36864, 72000, 45000, 12000, 71999},   // exercises segmented pack kernel (>= kTopkSegMin)
    };
    const int max_alloc_n = 72000;
    std::vector<float> h_scores((size_t) T * max_alloc_n);
    uint64_t rng = 0x517cc1b727220a95ull;
    for (size_t i = 0; i < h_scores.size(); ++i) {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        const uint32_t r = (uint32_t) (rng >> 32);
        h_scores[i] = (r & 15u) == 0 ? (float) ((r >> 4) & 31u) * 0.25f : (float) ((int32_t) r) * 1e-9f;
    }
    float *d_scores = nullptr, *d_bm_ref = nullptr, *d_bm_got = nullptr;
    int *d_tk_ref = nullptr, *d_tk_got = nullptr, *d_cd_ref = nullptr, *d_cd_got = nullptr;
    IndexTp2 ix{};
    ix.slots = 2; ix.max_t = T; ix.max_k = K; ix.max_bm = bm_cap;
    auto cleanup = [&] {
        if (d_scores) cudaFree(d_scores);
        if (d_bm_ref) cudaFree(d_bm_ref);
        if (d_bm_got) cudaFree(d_bm_got);
        if (d_tk_ref) cudaFree(d_tk_ref);
        if (d_tk_got) cudaFree(d_tk_got);
        if (d_cd_ref) cudaFree(d_cd_ref);
        if (d_cd_got) cudaFree(d_cd_got);
        for (int r = 0; r < 2; ++r) {
            if (ix.val[r]) cudaFreeHost(ix.val[r]);
            if (ix.idx[r]) cudaFreeHost(ix.idx[r]);
            if (ix.cnt[r]) cudaFreeHost(ix.cnt[r]);
            if (ix.kth[r]) cudaFreeHost(ix.kth[r]);
            if (ix.bm[r]) cudaFreeHost(ix.bm[r]);
            if (ix.flag[r]) cudaFreeHost(ix.flag[r]);
            if (ix.ack[r]) cudaFreeHost(ix.ack[r]);
        }
    };
    auto ok_a = [&](cudaError_t rc) { return rc == cudaSuccess; };
    bool alloc = ok_a(cudaMalloc(&d_scores, h_scores.size() * 4)) &&
                 ok_a(cudaMalloc(&d_bm_ref, (size_t) T * bm_cap * 4)) &&
                 ok_a(cudaMalloc(&d_bm_got, (size_t) T * bm_cap * 4)) &&
                 ok_a(cudaMalloc(&d_tk_ref, (size_t) T * K * 4)) &&
                 ok_a(cudaMalloc(&d_tk_got, (size_t) T * K * 4)) &&
                 ok_a(cudaMalloc(&d_cd_ref, (size_t) T * 128 * 4)) &&
                 ok_a(cudaMalloc(&d_cd_got, (size_t) T * 128 * 4));
    for (int r = 0; r < 2 && alloc; ++r) {
        alloc = ok_a(cudaHostAlloc(&ix.val[r], (size_t) ix.slots * T * K * 4, cudaHostAllocMapped)) &&
                ok_a(cudaHostAlloc(&ix.idx[r], (size_t) ix.slots * T * K * 4, cudaHostAllocMapped)) &&
                ok_a(cudaHostAlloc(&ix.cnt[r], (size_t) ix.slots * T * 4, cudaHostAllocMapped)) &&
                ok_a(cudaHostAlloc(&ix.kth[r], (size_t) ix.slots * T * 4, cudaHostAllocMapped)) &&
                ok_a(cudaHostAlloc(&ix.bm[r], (size_t) ix.slots * T * bm_cap * 4, cudaHostAllocMapped)) &&
                ok_a(cudaHostAlloc(&ix.flag[r], (size_t) ix.slots * 32 * 4, cudaHostAllocMapped)) &&
                ok_a(cudaHostAlloc(&ix.ack[r], (size_t) ix.slots * 32 * 4, cudaHostAllocMapped));
        if (alloc) {
            std::memset(ix.flag[r], 0, (size_t) ix.slots * 32 * 4);
            std::memset(ix.ack[r], 0, (size_t) ix.slots * 32 * 4);
        }
    }
    if (!alloc) { cleanup(); return err = "index_tp2: check alloc failed", false; }
    cudaMemcpyAsync(d_scores, h_scores.data(), h_scores.size() * 4, cudaMemcpyHostToDevice, s);
    std::vector<int> tk_ref((size_t) T * K), tk_got((size_t) T * K), cd_ref((size_t) T * 128), cd_got((size_t) T * 128);
    for (int ci = 0; ci < 2; ++ci) {
        const int max_n = cases[ci][0], mid = cases[ci][1], mid_blk = mid / blk;
        const unsigned seq = (unsigned) (ci + 1);
        Rows glob{}, loc0{}, loc1{}, cr{}, rb{};
        for (int t = 0; t < T; ++t) {
            const int nt = cases[ci][2 + t];
            glob.n[t] = nt; glob.k[t] = std::min(K, nt);
            loc0.n[t] = std::min(nt, mid); loc0.k[t] = std::min(K, loc0.n[t]);
            loc1.n[t] = std::max(0, nt - mid); loc1.k[t] = std::min(K, loc1.n[t]);
            cr.n[t] = nt; cr.k[t] = 64;
            rb.n[t] = cdiv(nt, blk); rb.k[t] = 64;
        }
        topk(d_scores, max_n, T, glob, nullptr, 0, 1, d_tk_ref, K, s, sc);
        cand_blocks(d_scores, max_n, T, cr, blk, d_bm_ref, bm_cap, d_cd_ref, 128, s);
        topk_tp2_pack_only(d_scores, max_n, T, glob, loc0, 0, blk, true, ix, 0, seq, s, sc);
        topk_tp2_pack_only(d_scores + mid, max_n, T, glob, loc1, mid, blk, true, ix, 1, seq, s, sc);
        topk_tp2_merge_only(T, glob, mid_blk, blk, true, ix, 0, seq, d_tk_got, K, d_bm_got, bm_cap, s);
        topk_tp2_merge_only(T, glob, mid_blk, blk, true, ix, 1, seq, d_tk_got, K, d_bm_got, bm_cap, s);
        topk(d_bm_got, bm_cap, T, rb, nullptr, 0, 1, d_cd_got, 128, s);
        cudaMemcpyAsync(tk_ref.data(), d_tk_ref, tk_ref.size() * 4, cudaMemcpyDeviceToHost, s);
        cudaMemcpyAsync(tk_got.data(), d_tk_got, tk_got.size() * 4, cudaMemcpyDeviceToHost, s);
        cudaMemcpyAsync(cd_ref.data(), d_cd_ref, cd_ref.size() * 4, cudaMemcpyDeviceToHost, s);
        cudaMemcpyAsync(cd_got.data(), d_cd_got, cd_got.size() * 4, cudaMemcpyDeviceToHost, s);
        const bool sync_ok = cudaStreamSynchronize(s) == cudaSuccess && cudaGetLastError() == cudaSuccess;
        if (!sync_ok) { cleanup(); return err = "index_tp2: kernel launch or sync failed", false; }
        for (int t = 0; t < T; ++t) {
            if (std::memcmp(tk_ref.data() + (size_t) t * K, tk_got.data() + (size_t) t * K, (size_t) glob.k[t] * 4) != 0) {
                cleanup();
                return err = "index_tp2: topk mismatch case " + std::to_string(ci) + " row " + std::to_string(t), false;
            }
            if (std::memcmp(cd_ref.data() + (size_t) t * 128, cd_got.data() + (size_t) t * 128, 64 * 4) != 0) {
                cleanup();
                return err = "index_tp2: cand_blocks mismatch case " + std::to_string(ci) + " row " + std::to_string(t), false;
            }
        }
    }
    cleanup();
    return true;
#else
    (void) dev; (void) s; (void) sc;
    return err = "index_tp2: CUDA only", false;
#endif
}

// the multiprocessors of the current device (cached a device)
static int sm_count() {
    static std::atomic<int> cached[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) dev = 0;
    int v = cached[dev].load(std::memory_order_relaxed);
    if (v <= 0) {
        if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || v <= 0) v = 1;
        cached[dev].store(v, std::memory_order_relaxed);
    }
    return v;
}

// sparse_attn_wmma_kernel's device: an RDNA 3 / 4 GPU (gfx11 / gfx12), unless DS4_ATTN_WMMA=0 (cached a device)
// ---------------------------------------------------------------- sparse attention on Volta / Turing's tensor cores
// A prompt chunk on a V100 (sm_70) or an RTX 20 (sm_75), whose tensor cores take FP16 only (no BF16, no int8 on sm_70):
// a block 16 heads of one query, its rows (window + selected, at most kV7Max) through wmma 16x16x16 in three phases -
// 1. every row's scores (S = Q K^T) into shared memory, 2. the softmax exactly in FP32 (no running rescale: all the
// scores are there), 3. O = P V.  FP16's range is made to fit by powers of two (exact): the key / value rows times 2^-4
// (the compressed rows reach ~2e5; FP16 stops at 65504), each head's query to a largest value of ~2^12, the
// probabilities times 2^14; the query and the probabilities as FP16 high + low parts (22 bits each, against the FP32 of
// the packed kernel and the BF16 high + low of the Ampere one), the rows exact (BF16 / FP4 x E4M3 values: within FP16's
// 11 bits).  The packed kernel's FP32 per row; here the tensor cores' sums.
// [cpu-test: v7
constexpr int kV7Threads = 512;   // 16 warps: one block fills a V100's shared memory, so the warps come from the block
constexpr int kV7Max = 640, kV7LdQ = 520, kV7LdK = 40, kV7LdS = kV7Max + 8, kV7Rows1 = 256, kV7RowsV = 32;
constexpr float kV7RowScale = 0.0625f, kV7PScale = 16384.0f;
constexpr size_t kV7RegA = (size_t) 2 * 16 * kV7LdQ * 2;           // Q high / low; later the V rows, then O (floats)
constexpr size_t kV7RegB = (size_t) kV7Rows1 * kV7LdK * 2;         // phase 1's key rows, 32 values a pass
constexpr size_t kV7RegC = (size_t) 16 * kV7LdS * 4;               // S (floats); later P high / low (halves)
constexpr size_t kV7Smem = kV7RegA + kV7RegB + kV7RegC;
static_assert(kV7RegA >= (size_t) kV7RowsV * kV7LdQ * 2 && kV7RegA >= (size_t) 16 * 512 * 4, "region A");
static_assert(kV7RegC >= (size_t) 2 * 16 * kV7LdS * 2, "region C");
static_assert(kV7Smem <= 96 * 1024, "a V100's shared memory");
// (DS4_V7_WSYNC, live: WS - phase 1's steps synchronised by each warp alone. A warp writes and reads only its own 16 key
//  rows of Ks there, so the two block barriers a step become warp barriers; Q is shared, so one block barrier before
//  the steps. The same loads, MMAs and stores in the same order: the same bits)
// (Wave 12, TLLX_LIVE_v7_h2 - kH2: a compressed row's values unpacked two at a time in FP16.  CI's sm_70 code took 143
//  instructions a 16 values, 16 of them F2F.F16.F32 conversions, and phase 1 is bound by issue - about 370 a step and
//  warp, 16 warps on 4 schedulers.  A code's sign and three magnitude bits at FP16's bits 15 and 11 .. 9 are v 2^-14
//  (e2m1_val14's bits: FP16's subnormals and exponent rule are E2M1's), so v k 2^-4 = (v 2^-14 x 2^10) x k: v 2^-4 has two
//  significant bits and lies in {0} or 2^-5 .. 6/16, its product with a scale k (4 bits, 2^-9 .. 448) has six and lies in
//  2^-14 .. 168 - normal FP16 values both, so neither HMUL2 rounds: the FP32 path's bits.  No register more is kept)
__device__ __forceinline__ __half2 v7_fp4_pair(uint32_t two, __half2 up, __half2 k) {   // codes 0 and 1 of `two`
    union {
        uint32_t u;
        __half2 h;
    } c;
    c.u = (two & 0xfu) | ((two << 12) & 0xf0000u);   // (each masked alone: the codes past these two are in `two` too)
    c.u = ((c.u << 9) & 0x0e000e00u) | ((c.u << 12) & 0x80008000u);
    return __hmul2(__hmul2(c.h, up), k);
}
template <bool WS, bool kSinglePass = false, bool kH2 = false>
__global__ void __launch_bounds__(kV7Threads, 1) sparse_attn_v7_kernel(const float* __restrict__ q,
                                                                       const uint16_t* __restrict__ win,
                                                                       const uint8_t* __restrict__ ckv,
                                                                       const int* __restrict__ sel, int sel_stride,
                                                                       AttnRows ar, const float* __restrict__ sink,
                                                                       int heads, float scale, float* __restrict__ out) {
    pdl_wait();
    pdl_trigger();
#if !defined(MAYA_USE_HIP) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
    namespace wm = nvcuda::wmma;
    constexpr int d = 512, NW = kV7Threads / 32;
#if defined(DS4_CUDA_CPU)   // (tests/cuda_cpu: a launch's dynamic shared memory)
    unsigned char* const v7_smem = cuda_cpu::smem();
#else
    extern __shared__ __align__(32) unsigned char v7_smem[];
#endif
    __half* Qh = (__half*) v7_smem;
    __half* Ql = Qh + 16 * kV7LdQ;
    __half* Vs = (__half*) v7_smem;                        // (phase 3: region A)
    float* Os = (float*) v7_smem;                          // (the end: region A)
    __half* Ks = (__half*) (v7_smem + kV7RegA);
    float* S = (float*) (v7_smem + kV7RegA + kV7RegB);
    __half* Ph = (__half*) (v7_smem + kV7RegA + kV7RegB);   // (after the softmax: region C)
    __half* Pl = Ph + 16 * kV7LdS;
    __shared__ float qf[16], den_s[16];
    const int hb = blockIdx.x * 16, t = blockIdx.y;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int n_win, n_sel, w0;
    if (ar.gen) {
        const long long ta = ar.t0 + t, pa = ar.p0 + ta;
        const long long first = max((long long) ar.win - ar.p0 + ar.lo, ta + 1);
        w0 = (int) first;
        n_win = (int) (ar.win + ta - first + 1);
        n_sel = ar.R > 0 ? (int) min((long long) ar.kcap, (pa + 1) / ar.R) : 0;
    } else {
        n_win = ar.nwin[t], n_sel = ar.nsel[t], w0 = ar.win0[t];
    }
    const int total = n_win + n_sel;   // (<= kV7Max: the caller's check)
    const uint16_t* wbase = win + (size_t) w0 * d;
    const int* sl = sel + (size_t) t * sel_stride;
    const size_t crow = kv_row_bytes(kKvFp4, d);
    {   // head `warp`'s query: to a largest value of ~2^12, as FP16 high + low (guarded for heads % 8 == 0, e.g. 40:24)
        if (hb + warp < heads) {
            const float* qr = q + ((size_t) t * heads + hb + warp) * d;
            float a = 0.0f;
            for (int c = lane; c < d; c += 32) a = fmaxf(a, fabsf(qr[c]));
            for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
            const int e = a > 0.0f ? (int) ((__float_as_uint(a) >> 23) & 0xffu) - 127 : 0;
            const float up = ldexpf(1.0f, 12 - e);
            for (int c = lane; c < d; c += 32) {
                const float v = qr[c] * up;
                const __half hi = __float2half_rn(v);
                Qh[warp * kV7LdQ + c] = hi;
                if constexpr (!kSinglePass) Ql[warp * kV7LdQ + c] = __float2half_rn(v - __half2float(hi));
            }
            if (lane == 0) qf[warp] = scale / (up * kV7RowScale);   // (S as computed -> the scaled score)
        } else {
            for (int c = lane; c < d; c += 32) {
                Qh[warp * kV7LdQ + c] = __float2half_rn(0.0f);
                if constexpr (!kSinglePass) Ql[warp * kV7LdQ + c] = __float2half_rn(0.0f);
            }
            if (lane == 0) qf[warp] = 0.0f;
        }
    }
    // row j's values [v0, v0 + N): fetched into registers (in flight while the tensor cores work), then as FP16 times
    // 2^-4 into shared memory; zeros past the rows.  N 16 (phase 1) or 32 (phase 3)
    struct Raw {
        uint4 a[4];
        uint32_t sc;
        int kind;   // 0 none, 1 a window row (BF16), 2 a compressed row (FP4 codes, E4M3 scales a 16 values)
    };
    auto fetch = [&](int j, int v0, int N, Raw& r) {
        if (j >= total) {
            r.kind = 0;
        } else if (j < n_win) {
            const uint4* src = (const uint4*) (wbase + (size_t) j * d + v0);
            r.kind = 1;
            for (int i = 0; i < N / 8; ++i) r.a[i] = src[i];
        } else {
            const uint8_t* rr = ckv + (size_t) sl[j - n_win] * crow;
            r.kind = 2;
            if (N == 32) {
                r.a[0] = *(const uint4*) (rr + v0 / 2);
                r.sc = (uint32_t) rr[256 + v0 / 16] | ((uint32_t) rr[256 + v0 / 16 + 1] << 8);
            } else {
                const uint2 c = *(const uint2*) (rr + v0 / 2);
                r.a[0] = make_uint4(c.x, c.y, 0u, 0u);
                r.sc = rr[256 + v0 / 16];
            }
        }
    };
    auto put = [&](const Raw& r, int N, __half* dst) {   // (8 values a 16-byte store: fewer and wider stores)
        union H8 {
            uint4 v;
            __half2 h[4];
        };
        if (r.kind == 1) {
            const uint16_t* bv = (const uint16_t*) r.a;
            for (int g = 0; g < N; g += 8) {
                H8 u;
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    u.h[i] = __floats2half2_rn(bf16f(bv[g + 2 * i]) * kV7RowScale, bf16f(bv[g + 2 * i + 1]) * kV7RowScale);
                *(uint4*) (dst + g) = u.v;
            }
        } else if (kH2 && r.kind == 2) {
            const __half up1 = __float2half_rn(1024.0f);
            const __half ka = __half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) (r.sc & 0xffu), __NV_E4M3)),
                         kb = N == 32 ? __half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) (r.sc >> 8), __NV_E4M3)) : ka;
            const __half2 up = __halves2half2(up1, up1), k0 = __halves2half2(ka, ka), k1 = __halves2half2(kb, kb);
            const uint32_t wv[4] = {r.a[0].x, r.a[0].y, r.a[0].z, r.a[0].w};
#pragma unroll
            for (int g = 0; g < N / 8; ++g) {   // (a word: 8 codes, 8 values)
                H8 u;
#pragma unroll
                for (int i = 0; i < 4; ++i) u.h[i] = v7_fp4_pair(wv[g] >> (8 * i), up, g < 2 ? k0 : k1);
                *(uint4*) (dst + 8 * g) = u.v;
            }
        } else if (r.kind == 2) {   // (unpack32's values: exact in BF16 and in FP16)
            const float k0 = e4m3_value((uint8_t) (r.sc & 0xffu)) * (16384.0f * kV7RowScale),
                        k1 = e4m3_value((uint8_t) (r.sc >> 8)) * (16384.0f * kV7RowScale);
            const uint32_t wv[4] = {r.a[0].x, r.a[0].y, r.a[0].z, r.a[0].w};
            for (int g = 0; g < N / 8; ++g) {   // (a word: 8 codes, 8 values)
                const float ks = g < 2 ? k0 : k1;
                H8 u;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t b = wv[g] >> (8 * i);
                    u.h[i] = __floats2half2_rn(e2m1_val14(b) * ks, e2m1_val14(b >> 4) * ks);
                }
                *(uint4*) (dst + 8 * g) = u.v;
            }
        } else {
            for (int i = 0; i < N; i += 8) *(uint4*) (dst + i) = make_uint4(0u, 0u, 0u, 0u);
        }
    };
    // 1. the scores: a round of 256 rows, a warp 16 of them, the 512 values in passes of 32 (a step: a pass of a
    // round; its rows fetched during the step before)
    {
        constexpr int P1 = d / 32;
        const int steps = (total + kV7Rows1 - 1) / kV7Rows1 * P1;
        wm::fragment<wm::accumulator, 16, 16, 16, float> acc, accl;   // (the low parts' own chain)
        wm::fill_fragment(acc, 0.0f);
        if constexpr (!kSinglePass) wm::fill_fragment(accl, 0.0f);
        if (WS) __syncthreads();   // (every warp's Q row written before any warp reads Q)
        Raw rw;
        if (steps > 0) fetch(tid >> 1, (tid & 1) * 16, 16, rw);
        for (int st = 0; st < steps; ++st) {
            const int r0 = st / P1 * kV7Rows1, kc = st % P1 * 32;
            if (WS) __syncwarp();
            else __syncthreads();   // (the step before's MMAs done with Ks)
            put(rw, 16, Ks + (tid >> 1) * kV7LdK + (tid & 1) * 16);
            if (WS) __syncwarp();
            else __syncthreads();
            if (st + 1 < steps) fetch((st + 1) / P1 * kV7Rows1 + (tid >> 1), (st + 1) % P1 * 32 + (tid & 1) * 16, 16, rw);
            if (r0 + warp * 16 < total) {
#pragma unroll
                for (int kk = 0; kk < 32; kk += 16) {
                    wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> ah;
                    wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> b;
                    wm::load_matrix_sync(ah, Qh + kc + kk, kV7LdQ);
                    wm::load_matrix_sync(b, Ks + warp * 16 * kV7LdK + kk, kV7LdK);
                    wm::mma_sync(acc, ah, b, acc);
                    if constexpr (!kSinglePass) {
                        wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> al;
                        wm::load_matrix_sync(al, Ql + kc + kk, kV7LdQ);
                        wm::mma_sync(accl, al, b, accl);
                    }
                }
            }
            if (kc == d - 32) {
                if (r0 + warp * 16 < total) {
                    if constexpr (!kSinglePass) {
#pragma unroll
                        for (int i = 0; i < acc.num_elements; ++i) acc.x[i] += accl.x[i];
                    }
                    wm::store_matrix_sync(S + r0 + warp * 16, acc, kV7LdS, wm::mem_row_major);
                }
                wm::fill_fragment(acc, 0.0f);
                if constexpr (!kSinglePass) wm::fill_fragment(accl, 0.0f);
            }
        }
    }
    __syncthreads();
    // 2. the softmax of head `warp`, FP32: a lane its 20 columns in registers (S's room becomes P's)
    constexpr int PL = kV7Max / 32;
    float pv[PL];
    {
        float m = -INFINITY;
#pragma unroll
        for (int i = 0; i < PL; ++i) {
            const int j = lane + 32 * i;
            pv[i] = j < total ? S[warp * kV7LdS + j] * qf[warp] : -INFINITY;
            m = fmaxf(m, pv[i]);
        }
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < PL; ++i) {
            pv[i] = lane + 32 * i < total ? expf(pv[i] - m) : 0.0f;
            s += pv[i];
        }
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) den_s[warp] = hb + warp < heads ? s + expf(sink[hb + warp] - m) : 1.0f;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < PL; ++i) {
        const int j = lane + 32 * i;
        const float v = pv[i] * kV7PScale;
        const __half hi = __float2half_rn(v);
        Ph[warp * kV7LdS + j] = hi;
        if constexpr (!kSinglePass) Pl[warp * kV7LdS + j] = __float2half_rn(v - __half2float(hi));
    }
    if (lane < kV7LdS - kV7Max) {
        Ph[warp * kV7LdS + kV7Max + lane] = __float2half_rn(0.0f);
        if constexpr (!kSinglePass) Pl[warp * kV7LdS + kV7Max + lane] = __float2half_rn(0.0f);
    }
    // 3. O = P V: a round of 32 rows; a warp its 32 of the 512 columns (2 accumulators, and 2 for the low parts)
    wm::fragment<wm::accumulator, 16, 16, 16, float> o[2], ol[2];
    for (int f = 0; f < 2; ++f) {
        wm::fill_fragment(o[f], 0.0f);
        if constexpr (!kSinglePass) wm::fill_fragment(ol[f], 0.0f);
    }
    {
        const int r = tid >> 4, v0 = (tid & 15) * 32;
        Raw rv;
        if (total > 0) fetch(r, v0, 32, rv);
        for (int r0 = 0; r0 < total; r0 += kV7RowsV) {
            __syncthreads();   // (the V rows' room free: the last round's MMAs / phase 2's writes done)
            put(rv, 32, Vs + r * kV7LdQ + v0);
            __syncthreads();
            if (r0 + kV7RowsV < total) fetch(r0 + kV7RowsV + r, v0, 32, rv);
#pragma unroll
            for (int rt = 0; rt < kV7RowsV; rt += 16) {
                if (r0 + rt >= total) break;
                wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> ah;
                wm::load_matrix_sync(ah, Ph + r0 + rt, kV7LdS);
                wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> al;
                if constexpr (!kSinglePass) wm::load_matrix_sync(al, Pl + r0 + rt, kV7LdS);
#pragma unroll
                for (int f = 0; f < 2; ++f) {
                    wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::row_major> b;
                    wm::load_matrix_sync(b, Vs + rt * kV7LdQ + warp * 32 + f * 16, kV7LdQ);
                    wm::mma_sync(o[f], ah, b, o[f]);
                    if constexpr (!kSinglePass) wm::mma_sync(ol[f], al, b, ol[f]);
                }
            }
        }
    }
    __syncthreads();
    for (int f = 0; f < 2; ++f) {
        if constexpr (!kSinglePass) {
#pragma unroll
            for (int i = 0; i < o[f].num_elements; ++i) o[f].x[i] += ol[f].x[i];
        }
        wm::store_matrix_sync(Os + warp * 32 + f * 16, o[f], 512, wm::mem_row_major);
    }
    __syncthreads();
    for (int i = tid; i < 16 * d; i += kV7Threads) {
        const int h = i / d, c = i % d;
        if (hb + h < heads) out[((size_t) t * heads + hb + h) * d + c] = Os[i] / (kV7RowScale * kV7PScale) / den_s[h];
    }
#else
    __trap();
#endif
}
// cpu-test]
static std::atomic<bool> g_v7_h2{false};
void set_v7_h2(bool on) { g_v7_h2.store(on, std::memory_order_relaxed); }
static std::atomic<bool> g_v7_wsync{false};
void set_v7_wsync(bool on) { g_v7_wsync.store(on, std::memory_order_relaxed); }
static std::atomic<bool> g_pp_sparse_fp16{false};
void set_pp_sparse_fp16(bool on) { g_pp_sparse_fp16.store(on, std::memory_order_relaxed); }
// sparse_attn_v7_kernel's device: compute capability 7.x (V100, RTX 20) on CUDA, unless DS4_ATTN_V7=0
static bool attn_v7_now() {
#if !defined(MAYA_USE_HIP)
    static const bool off = std::getenv("DS4_ATTN_V7") != nullptr && std::atoi(std::getenv("DS4_ATTN_V7")) == 0;
    static std::atomic<int> known[64];
    int dev = 0;
    if (off || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int v = known[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        cudaDeviceProp p{};
        v = cudaGetDeviceProperties(&p, dev) == cudaSuccess && p.major == 7 &&
                    cudaFuncSetAttribute(sparse_attn_v7_kernel<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         (int) kV7Smem) == cudaSuccess &&
                    cudaFuncSetAttribute(sparse_attn_v7_kernel<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         (int) kV7Smem) == cudaSuccess &&
                    cudaFuncSetAttribute(sparse_attn_v7_kernel<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         (int) kV7Smem) == cudaSuccess &&
                    cudaFuncSetAttribute(sparse_attn_v7_kernel<true, true, true>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kV7Smem) == cudaSuccess
                ? 2 : 1;
        cudaGetLastError();
        if (v == 2) std::fprintf(stderr, "ds4: CUDA%d prompt attention on the tensor cores (sm_%d%d, FP16)\n", dev, p.major, p.minor);
        known[dev].store(v, std::memory_order_relaxed);
    }
    return v == 2;
#else
    return false;
#endif
}

static bool attn_wmma_now() {
#if defined(MAYA_USE_HIP)
    static const bool off = std::getenv("DS4_ATTN_WMMA") != nullptr && std::atoi(std::getenv("DS4_ATTN_WMMA")) == 0;
    static std::atomic<int> known[64];   // 0: not asked yet, 1: no, 2: yes
    int dev = 0;
    if (off || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int v = known[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        cudaDeviceProp p{};
        v = cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                    (std::strncmp(p.gcnArchName, "gfx11", 5) == 0 || std::strncmp(p.gcnArchName, "gfx12", 5) == 0)
                ? 2 : 1;
        known[dev].store(v, std::memory_order_relaxed);
    }
    return v == 2;
#else
    return false;
#endif
}
// sparse_attn_wmma_kernel's form: 0 the plain one (16 heads a block), 1 its padded rows, 4 the padded rows with 4 groups
// of 16 heads a block (one staged tile for all 64).  gfx11: 4 from kAttnShareT queries (64 heads), else 1 (Radeon 8065S,
// Maya-XS at 32K: the kernel's time -41 % with 4, -35 % with 1; the same bits); gfx12: 0 (not measured).
// DS4_ATTN_SHARE=0|1|4 forces one (the device's arch cached a device)
constexpr int kAttnShareT = 64;   // (fewer queries: a quarter of the blocks would leave the GPU idle)
static int attn_wmma_mode(int heads, int T) {
#if defined(MAYA_USE_HIP)
    static const int forced = std::getenv("DS4_ATTN_SHARE") != nullptr ? std::atoi(std::getenv("DS4_ATTN_SHARE")) : -1;
    static std::atomic<int> known[64];   // 0: not asked yet, 1: not gfx11, 2: gfx11
    int mode = 0, dev = 0;
    if (forced >= 0) {
        mode = forced >= 2 ? 4 : forced;
    } else {
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 0;
        int v = known[dev].load(std::memory_order_relaxed);
        if (v == 0) {
            cudaDeviceProp p{};
            v = cudaGetDeviceProperties(&p, dev) == cudaSuccess && std::strncmp(p.gcnArchName, "gfx11", 5) == 0 ? 2 : 1;
            known[dev].store(v, std::memory_order_relaxed);
        }
        mode = v == 2 ? (T >= kAttnShareT ? 4 : 1) : 0;
    }
    return mode == 4 && heads % 64 != 0 ? 1 : mode;
#else
    (void) heads, (void) T;
    return 0;
#endif
}


// sparse_attn_mma_kernel's device: an Ampere or newer GPU (sm_80+), unless DS4_ATTN_MMA=0 (cached a device; the
// first yes a line on stderr)
static bool attn_mma_now() {
#if !defined(MAYA_USE_HIP)
    static const bool off = std::getenv("DS4_ATTN_MMA") != nullptr && std::atoi(std::getenv("DS4_ATTN_MMA")) == 0;
    static std::atomic<int> known[64];   // 0: not asked yet, 1: no, 2: yes
    int dev = 0;
    if (off || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int v = known[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        cudaDeviceProp p{};
        v = cudaGetDeviceProperties(&p, dev) == cudaSuccess && p.major >= 8 ? 2 : 1;
        if (v == 2) std::fprintf(stderr, "ds4: CUDA%d prompt attention on the tensor cores (sm_%d%d)\n", dev, p.major, p.minor);
        known[dev].store(v, std::memory_order_relaxed);
    }
    return v == 2;
#else
    return false;
#endif
}

// the few-queries path's scratch takes T queries of sel_stride rows
static bool attn_scr_fits(int T, int sel_stride, const AttnScratch* scr) {
    return scr != nullptr && scr->rows != nullptr && T <= scr->max_t && sel_stride <= scr->cap;
}
bool attn_few(int T, int sel_stride, const AttnScratch* scr) {
    return T <= kAttnScratchT && attn_scr_fits(T, sel_stride, scr);
}

// [cpu-test: v2-host
static std::atomic<int> g_sparse_v2_mode{1};
void sparse_v2_mode_set(int mode) { g_sparse_v2_mode.store(mode < 1 ? 1 : mode > 5 ? 5 : mode, std::memory_order_relaxed); }

static std::atomic<bool> g_sparse_v2_pair{false};
void sparse_v2_pair_set(bool on) { g_sparse_v2_pair.store(on, std::memory_order_relaxed); }

static std::atomic<int> g_v2_splits_live{0};
void sparse_v2_splits_set(int splits) {
    g_v2_splits_live.store(splits >= 1 && splits <= 64 ? splits : 0, std::memory_order_relaxed);
}

#if !defined(MAYA_USE_HIP)
// (w7sparse) DS4_SPARSE_V2_BLOCKS: the blocks sparse_v2_kernel aims at (splits = that / (heads / 16 x queries), at most
// what the scratch holds); read once, default 240 (three a multiprocessor of a V100's 80)
// DS4_SPARSE_V2_SPLITS=N (1..64, 0/unset: by T): a fixed split count, deterministic per token (see v2_splits);
// TLLX_LIVE_v2_splits=N overrides it live (clamped by scr->v2_floats in v2_splits).
static int v2_fixed_splits() {
    static const int n = [] {
        const char* v = std::getenv("DS4_SPARSE_V2_SPLITS");
        const int k = v != nullptr ? std::atoi(v) : 0;
        const int r = k >= 1 && k <= kV2MaxSplits ? k : 0;
        if (r) std::fprintf(stderr, "ds4: DS4_SPARSE_V2_SPLITS=%d: sparse attention v2 with a fixed split count\n", r);
        return r;
    }();
    const int live = g_v2_splits_live.load(std::memory_order_relaxed);
    return live > 0 ? live : n;
}
static int v2_blocks() {
    static const int b = [] {
        const char* v = std::getenv("DS4_SPARSE_V2_BLOCKS");
        const int n = v != nullptr ? std::atoi(v) : 0;
        return n >= 1 && n <= 4096 ? n : 240;
    }();
    return b;
}
// its shared memory (37 KB a block, two a multiprocessor) as the carveout's preference, once a device (a hint; not
// while a stream captures).  Form: 0 solo, 1 rows, 2 ring, 3 paired buffer, 4 paired ring
template <int Form = 0>
static void v2_prep(cudaStream_t s, int mode = 1) {
    static std::atomic<int> done[64];
    const int bit = 1 << (mode + 6 * Form);
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64 || (done[dev].load(std::memory_order_relaxed) & bit))
        return;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &st) != cudaSuccess || st != cudaStreamCaptureStatusNone) {
        cudaGetLastError();
        return;
    }
    const auto most = [&](auto* kern) {
        if (mode == 3) (void) cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kV7SkSmem);
        else if (mode == 4 || mode == 5)
            (void) cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kV7Fp16Smem);
        (void) cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, (int) cudaSharedmemCarveoutMaxShared);
    };
    if constexpr (Form == 4) most(mode == 5 ? sparse_v2_pair_kernel<RingWin, true> : sparse_v2_pair_kernel<RingWin>);
    else if constexpr (Form == 3) most(mode == 5 ? sparse_v2_pair_kernel<const uint16_t*, true> : sparse_v2_pair_kernel<const uint16_t*>);
    else if constexpr (Form == 2) {
        if (mode == 5) most(sparse_v8_fp16_ring_kernel);
        else if (mode == 4) most(sparse_v7_fp16_ring_kernel);
        else if (mode == 3) most(sparse_v7_splitk_ring_kernel);
        else if (mode == 2) most(sparse_v2_256_ring_kernel);
        else most(sparse_v2_ring_kernel);
    } else if constexpr (Form == 1) {
        if (mode == 5) most(sparse_v8_fp16_rows_kernel);
        else if (mode == 4) most(sparse_v7_fp16_rows_kernel);
        else if (mode == 3) most(sparse_v7_splitk_rows_kernel);
        else if (mode == 2) most(sparse_v2_256_rows_kernel);
        else most(sparse_v2_rows_kernel);
    } else {
        if (mode == 5) most(sparse_v8_fp16_kernel);
        else if (mode == 4) most(sparse_v7_fp16_kernel);
        else if (mode == 3) most(sparse_v7_splitk_kernel);
        else if (mode == 2) most(sparse_v2_256_kernel);
        else most(sparse_v2_kernel);
    }
    cudaGetLastError();
    std::fprintf(stderr, "ds4: CUDA%d sparse attention v2 mode=%d (%s, %d blocks%s)\n", dev, mode,
                 mode == 5 ? "Volta FP16-WMMA 2blk/SM prefetched" : mode == 4 ? "Volta FP16-WMMA 2blk/SM"
                 : mode == 3 ? "Volta FP16-WMMA split-K" : mode == 2 ? "256t zero-spill FP32" : "128t FP32",
                 v2_blocks(), Form == 4 ? ", paired ring" : Form == 3 ? ", paired buffer" : Form == 2 ? ", the window's rows from the rings" : "");
    done[dev].fetch_or(bit, std::memory_order_relaxed);
}

static bool v2_pair(int mode, int S) {
    return (mode == 4 || mode == 5) && S == 16 && g_sparse_v2_pair.load(std::memory_order_relaxed) && v2_fixed_splits() == 16;
}

template <class W>
static void v2_pair_launch(int mode, const float* q, W win, const AttnCkv& c, const int* sel, int sel_stride,
                           const AttnRows& a, int heads, int T, float scale, float* part, cudaStream_t s) {
    v2_prep<kV2Ring<W> ? 4 : 3>(s, mode);
    const dim3 grid(8, (heads + kV2Heads - 1) / kV2Heads, T);
    const auto kernel = mode == 5 ? sparse_v2_pair_kernel<W, true> : sparse_v2_pair_kernel<W>;
    pdl_launch(kernel, grid, kV7Fp16Threads, kV7Fp16Smem, s, q, win, c, sel, sel_stride, a, heads, scale, part);
}
#endif

#if !defined(MAYA_USE_HIP)
// the splits sparse_attn's v2 path takes for these queries (0: it does not take them) and where their partials go
static int v2_plan(int T, int heads, const AttnScratch* scr, bool& own) {
    own = false;
    if (heads < 1 || heads % 8 != 0 || T < 1 || T > kWin || scr == nullptr || scr->rows == nullptr) return 0;
    const size_t floats = (size_t) scr->max_t * (size_t) scr->cap * 512 / 2;   // (its BF16 rows' bytes as floats)
    own = v2_fixed_splits() > 0 && scr->v2 != nullptr;   // (its own partials: room for the fixed count at kWin)
    return v2_splits(T, heads, own ? scr->v2_floats : floats, v2_blocks(), v2_fixed_splits());
}
static bool swa_launch(const float* q, const RingWin* rw, const AttnRows& a, const float* sink, int heads,
                       int T, int mode, int S, float scale, float* out, cudaStream_t s) {
    if (!rw || (mode != 4 && mode != 5) || S != 16 || rw->n > 128) return false;
    for (int t = 0; t < T; ++t)
        if (a.nsel[t] || a.nwin[t] < 1 || a.nwin[t] > 128) return false;
    graphs::Dyn dyn;
    pdl_launch(sparse_swa_kernel, dim3(cdiv(heads, 16), T), 256, kSwaSmem, s, q, *rw, a, sink, heads, scale, out);
    return true;   // fin_done remains false: the caller runs finish on the final vectors.
}
// the partials of T queries out of the rings, by the mode's kernel
static void v2_ring_launch(const float* q, const RingWin& rw, const AttnCkv& c, const int* sel, int sel_stride,
                           const AttnRows& a, int heads, int T, int S, float scale, float* part, cudaStream_t s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: rw - the ring's row the window starts at)
    const int mode = g_sparse_v2_mode.load(std::memory_order_relaxed);
    v2_prep<2>(s, mode);
    const dim3 grid(S, (heads + kV2Heads - 1) / kV2Heads, T);
    if (v2_pair(mode, S))
        v2_pair_launch(mode, q, rw, c, sel, sel_stride, a, heads, T, scale, part, s);
    else if (mode == 5)
        pdl_launch(sparse_v8_fp16_ring_kernel, grid, kV7Fp16Threads, kV7Fp16Smem, s, q, rw, c, sel, sel_stride, a, heads, S,
                   scale, part);
    else if (mode == 4)
        pdl_launch(sparse_v7_fp16_ring_kernel, grid, kV7Fp16Threads, kV7Fp16Smem, s, q, rw, c, sel, sel_stride, a, heads, S,
                   scale, part);
    else if (mode == 3)
        pdl_launch(sparse_v7_splitk_ring_kernel, grid, kV7SkThreads, kV7SkSmem, s, q, rw, c, sel, sel_stride, a, heads, S,
                   scale, part);
    else if (mode == 2)
        pdl_launch(sparse_v2_256_ring_kernel, grid, kV2_256_Threads, 0, s, q, rw, c, sel, sel_stride, a, heads, S, scale, part);
    else
        pdl_launch(sparse_v2_ring_kernel, grid, kV2Threads, 0, s, q, rw, c, sel, sel_stride, a, heads, S, scale, part);
}
#endif
bool sparse_v2_takes(int T, int heads, const AttnScratch* scr) {
#if !defined(MAYA_USE_HIP)
    bool own = false;
    return v2_plan(T, heads, scr, own) >= 1;
#else
    return false;
#endif
}
bool sparse_v2_rows_takes(int T, int heads, const AttnScratch& scr) {
#if !defined(MAYA_USE_HIP)
    const int S = v2_fixed_splits();
    return heads >= 1 && heads % 8 == 0 && T >= 1 && T <= kWin && scr.v2 != nullptr && S > 0 &&
           v2_splits(T, heads, scr.v2_floats, v2_blocks(), S) == S;
#else
    return false;
#endif
}

#if !defined(MAYA_USE_HIP)
// (w7sparse, TLLX_LIVE_sparse_v2) sparse_attn for a decode step's few queries: one pass over the packed rows, 16 heads a
// block, the rows split over blocks, the splits' partials in the scratch (its BF16 rows unused here), then their merge -
// the same values as sparse_attn's other kernels up to FP32 re-association (not the same bits).  false: not taken,
// nothing launched
static bool v2_launch(const float* q, const uint16_t* win, const void* ckv, const int* sel, int sel_stride,
                      const AttnRows& a, const float* sink, int heads, int d, int T, float scale, float* out,
                      cudaStream_t s, const AttnScratch* scr, const Finish* fin, bool* fin_done, const RingWin* rw) {
    if (a.gen != 0 || heads < 1 || heads % 8 != 0 || T < 1 || T > kWin || scr == nullptr || scr->rows == nullptr)
        return false;
    const int fixed = v2_fixed_splits();
    bool own = false;
    const int S = v2_plan(T, heads, scr, own);
    if (fixed > 0 && S != fixed) {   // (the scratch too small for the fixed count at this T: say so once)
        static std::atomic<int> told{0};
        if (!told.exchange(1))
            std::fprintf(stderr, "ds4: DS4_SPARSE_V2_SPLITS=%d does not fit the scratch at %d queries (%d splits): "
                                 "such windows are not deterministic per token\n", fixed, T, S);
    }
    if (S < 1) return false;
    const int mode = g_sparse_v2_mode.load(std::memory_order_relaxed);
    if (swa_launch(q, rw, a, sink, heads, T, mode, S, scale, out, s)) return true;
    float* part = own ? scr->v2 : (float*) scr->rows;
    const dim3 grid(S, (heads + kV2Heads - 1) / kV2Heads, T);
    if (rw != nullptr || v2_pair(mode, S)) {
        AttnCkv c{};
        for (int t = 0; t < T; ++t) c.ckv[t] = ckv;
        if (rw) v2_ring_launch(q, *rw, c, sel, sel_stride, a, heads, T, S, scale, part, s);
        else v2_pair_launch(mode, q, win, c, sel, sel_stride, a, heads, T, scale, part, s);
    } else {
        v2_prep<0>(s, mode);
        const uint8_t* rows = (const uint8_t*) ckv;
        if (mode == 5)
            pdl_launch(sparse_v8_fp16_kernel, grid, kV7Fp16Threads, kV7Fp16Smem, s, q, win, rows, sel, sel_stride, a, heads, S,
                       scale, part);
        else if (mode == 4)
            pdl_launch(sparse_v7_fp16_kernel, grid, kV7Fp16Threads, kV7Fp16Smem, s, q, win, rows, sel, sel_stride, a, heads, S,
                       scale, part);
        else if (mode == 3)
            pdl_launch(sparse_v7_splitk_kernel, grid, kV7SkThreads, kV7SkSmem, s, q, win, rows, sel, sel_stride, a, heads, S,
                       scale, part);
        else if (mode == 2)
            pdl_launch(sparse_v2_256_kernel, grid, kV2_256_Threads, 0, s, q, win, rows, sel, sel_stride, a, heads, S, scale,
                       part);
        else
            pdl_launch(sparse_v2_kernel, grid, kV2Threads, 0, s, q, win, rows, sel, sel_stride, a, heads, S, scale, part);
    }
    if (fin != nullptr && fin->pdst == nullptr && fin->q8 == nullptr && fin->vpp >= 1 && d <= kFinMax * kThreads) {
        pdl_launch(sparse_v2_combine_kernel<true>, dim3(heads, T), kThreads, 0, s, (const float*) part, a, sink, heads, S, out,
                   *fin);   // (DS4_FIN_FOLD: the output's finish in the merge)
        if (fin_done != nullptr) *fin_done = true;
    } else
        pdl_launch(sparse_v2_combine_kernel<false>, dim3(heads, T), kThreads, 0, s, (const float*) part, a, sink, heads, S, out,
                   Finish());
    return true;
}
#endif
// cpu-test]

void sparse_attn(const float* q, const uint16_t* win, const void* ckv, const int* sel, int sel_stride,
                 const AttnRows& a, const float* sink, int heads, int d, int T, float scale, float* out, cudaStream_t s,
                 int ckv_fmt, int heads_per_block, const AttnScratch* scr, const Finish* fin, bool* fin_done, bool v2,
                 const RingWin* rw) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: a - the window's rows, its first window row and its selection's count)
    if (fin_done != nullptr) *fin_done = false;
    if (d != 512 || (ckv_fmt != kKvFp4 && ckv_fmt != kKvBf16)) {
        std::fprintf(stderr, "ds4 sparse_attn: head dim %d (rows %d) not covered\n", d, ckv_fmt);
        return;
    }
    if (ckv_fmt == kKvBf16) {
        pdl_launch(sparse_attn_kernel<false>, dim3(heads, T), kThreads, 0, s, q, win, (const uint16_t*) ckv, sel, sel_stride, a,
                   sink, heads, d, scale, out, Finish());
        return;
    }
#if !defined(MAYA_USE_HIP)
    if (v2 && heads_per_block <= 0 &&
        v2_launch(q, win, ckv, sel, sel_stride, a, sink, heads, d, T, scale, out, s, scr, fin, fin_done, rw))
        return;
#else
    (void) v2;
#endif
    if (rw != nullptr) {   // (kv_rows left the window buffer without its old rows: nothing below can run)
        std::fprintf(stderr, "ds4 sparse_attn: %d queries of %d heads were promised to the rings' kernels\n", T, heads);
        std::abort();
    }
    if (heads_per_block == kAttnWmma) {   // (a prompt chunk: the matrix cores where there are, else as 0)
        static_assert(kThreads == 256, "the WMMA kernel's softmax: a thread a (head, row) of 16 x 16");
        if (attn_wmma_now() && heads % 16 == 0) {
            const int mode = attn_wmma_mode(heads, T);
            auto go = [&](auto kern, int g) {
                pdl_launch(kern, dim3(heads / (16 * g), T), kThreads * g, 0, s, q, win, (const uint8_t*) ckv, sel, sel_stride, a,
                           sink, heads, scale, out);
            };
            if (mode == 4) go(sparse_attn_wmma_kernel<4, 8>, 4);
            else if (mode == 1) go(sparse_attn_wmma_kernel<1, 8>, 1);
            else go(sparse_attn_wmma_kernel<1, 0>, 1);
            return;
        }
#if !defined(MAYA_USE_HIP)
        if (a.gen && a.kcap + a.win <= kV7Max && heads % 8 == 0 && attn_v7_now()) {
            static const bool online = [] {
                const char* v = std::getenv("MAYA_DS4_PREFILL_ONLINE");
                if (!v) v = std::getenv("DS4_PREFILL_ONLINE");
                return v && std::atoi(v) == 1;
            }();
            if (online && g_pp_sparse_fp16.load(std::memory_order_relaxed) && T <= 65535 && a.win > 0) {
                pdl_launch(sparse_online_prefill_kernel, dim3(1, (heads + 15) / 16, T), kV7Fp16Threads,
                           kV7Fp16Smem, s, q, win, (const uint8_t*) ckv, sel, sel_stride, a, sink, heads, scale, out);
                return;
            }
            const dim3 v7grid((heads + 15) / 16, T);
            if (g_pp_sparse_fp16.load(std::memory_order_relaxed) && g_v7_h2.load(std::memory_order_relaxed))
                pdl_launch(sparse_attn_v7_kernel<true, true, true>, v7grid, kV7Threads, kV7Smem, s, q, win,
                           (const uint8_t*) ckv, sel, sel_stride, a, sink, heads, scale, out);
            else if (g_pp_sparse_fp16.load(std::memory_order_relaxed))
                pdl_launch(sparse_attn_v7_kernel<true, true>, v7grid, kV7Threads, kV7Smem, s, q, win,
                           (const uint8_t*) ckv, sel, sel_stride, a, sink, heads, scale, out);
            else if (g_v7_wsync.load(std::memory_order_relaxed))
                pdl_launch(sparse_attn_v7_kernel<true, false>, v7grid, kV7Threads, kV7Smem, s, q, win,
                           (const uint8_t*) ckv, sel, sel_stride, a, sink, heads, scale, out);
            else
                pdl_launch(sparse_attn_v7_kernel<false, false>, v7grid, kV7Threads, kV7Smem, s, q, win,
                           (const uint8_t*) ckv, sel, sel_stride, a, sink, heads, scale, out);
            return;
        }
        if (attn_mma_now() && heads % 16 == 0) {
            pdl_launch(sparse_attn_mma_kernel, dim3(heads / 16, T), kThreads, 0, s, q, win, (const uint8_t*) ckv, sel,
                       sel_stride, a, sink, heads, scale, out);
            return;
        }
#endif
        heads_per_block = 0;
    }
    // a few queries (a decode step, a short window): their selected rows decoded once a query into the scratch, then
    // the BF16 rows' kernel itself (heads_per_block -1: this way at any T)
    const bool few = heads_per_block == -1 || (heads_per_block == 0 && T <= kAttnScratchT);   // (0: attn_few)
    if (few && attn_scr_fits(T, sel_stride, scr)) {
        pdl_launch(unpack_sel_kernel, dim3(cdiv(sel_stride, kStage), T), kThreads, 0, s, (const uint8_t*) ckv, sel, sel_stride, a,
                   scr->cap, scr->rows);
#if !defined(MAYA_USE_HIP)
        if (T == 1)   // (V100: the loads ahead pay for the decode's kernel at one query, not at more)
            pdl_launch(sparse_attn_kernel<true, 8>, dim3(heads, T), kThreads, 0, s, q, win, scr->rows, nullptr, scr->cap, a, sink,
                       heads, d, scale, out, Finish());
        else
#endif
        if (fin != nullptr && fin->pdst == nullptr && fin->q8 == nullptr && fin->vpp >= 1 && d <= kFinMax * kThreads) {
            pdl_launch(sparse_attn_kernel<true, 0, true>, dim3(heads, T), kThreads, 0, s, q, win, scr->rows, nullptr,
                       scr->cap, a, sink, heads, d, scale, out, *fin);   // (DS4_FIN_FOLD: the output's finish in it)
            if (fin_done != nullptr) *fin_done = true;
        } else
            pdl_launch(sparse_attn_kernel<true, 0>, dim3(heads, T), kThreads, 0, s, q, win, scr->rows, nullptr, scr->cap, a, sink,
                       heads, d, scale, out, Finish());
        return;
    }
    // packed rows: as many heads a block as still leaves two blocks a multiprocessor (a decoded row serves them all)
    int G = heads_per_block;
    if (G != 1 && G != 2 && G != 4 && G != 8) {
        G = 8;
        while (G > 1 && (heads % G != 0 || (heads / G) * T < 2 * sm_count())) G /= 2;
    }
    if (heads % G != 0) G = 1;
    const dim3 grid(heads / G, T);
    const uint8_t* c = (const uint8_t*) ckv;
#if defined(MAYA_USE_HIP)
    const char* swizzle = std::getenv("DS4_HIP_ATTN_SWIZZLE");
    if (swizzle && std::atoi(swizzle) == 1) {
        if (G == 8) pdl_launch(sparse_attn_packed_kernel<8, true>, grid, kThreads, 0, s, q, win, c, sel, sel_stride, a, sink, heads, scale, out);
        else if (G == 4) pdl_launch(sparse_attn_packed_kernel<4, true>, grid, kThreads, 0, s, q, win, c, sel, sel_stride, a, sink, heads, scale, out);
        else if (G == 2) pdl_launch(sparse_attn_packed_kernel<2, true>, grid, kThreads, 0, s, q, win, c, sel, sel_stride, a, sink, heads, scale, out);
        else pdl_launch(sparse_attn_packed_kernel<1, true>, grid, kThreads, 0, s, q, win, c, sel, sel_stride, a, sink, heads, scale, out);
        return;
    }
#endif
    if (G == 8) pdl_launch(sparse_attn_packed_kernel<8>, grid, kThreads, 0, s, q, win, c, sel, sel_stride, a, sink, heads, scale, out);
    else if (G == 4) pdl_launch(sparse_attn_packed_kernel<4>, grid, kThreads, 0, s, q, win, c, sel, sel_stride, a, sink, heads, scale, out);
    else if (G == 2) pdl_launch(sparse_attn_packed_kernel<2>, grid, kThreads, 0, s, q, win, c, sel, sel_stride, a, sink, heads, scale, out);
    else pdl_launch(sparse_attn_packed_kernel<1>, grid, kThreads, 0, s, q, win, c, sel, sel_stride, a, sink, heads, scale, out);
}

// [cpu-test: v2-rows-host
// (DS4_MULTI_ATTN) sparse_attn's few-queries launches for rows of several conversations: the unpack with each row's own
// cache, then the kernel sparse_attn takes for a run of one query or of a few - each block (head, row) as there
bool sparse_attn_v2_rows(const float* q, const uint16_t* win, const AttnCkv& c, const int* sel, int sel_stride,
                         const AttnRows& a, const float* sink, int heads, int d, int T, float scale, float* out,
                         cudaStream_t s, const AttnScratch& scr, const RingWin* rw) {
#if !defined(MAYA_USE_HIP)
    if (d != 512 || a.gen || !sparse_v2_rows_takes(T, heads, scr)) return false;
    const int S = v2_fixed_splits();
    const int mode = g_sparse_v2_mode.load(std::memory_order_relaxed);
    if (swa_launch(q, rw, a, sink, heads, T, mode, S, scale, out, s)) return true;
    if (rw == nullptr) v2_prep<1>(s, mode);
    const int gN = (heads + kV2Heads - 1) / kV2Heads;
    if (rw != nullptr) v2_ring_launch(q, *rw, c, sel, sel_stride, a, heads, T, S, scale, scr.v2, s);
    else if (v2_pair(mode, S))
        v2_pair_launch(mode, q, win, c, sel, sel_stride, a, heads, T, scale, scr.v2, s);
    else if (mode == 5)
        pdl_launch(sparse_v8_fp16_rows_kernel, dim3(S, gN, T), kV7Fp16Threads, kV7Fp16Smem, s, q, win, c,
                   sel, sel_stride, a, heads, S, scale, scr.v2);
    else if (mode == 4)
        pdl_launch(sparse_v7_fp16_rows_kernel, dim3(S, gN, T), kV7Fp16Threads, kV7Fp16Smem, s, q, win, c,
                   sel, sel_stride, a, heads, S, scale, scr.v2);
    else if (mode == 3)
        pdl_launch(sparse_v7_splitk_rows_kernel, dim3(S, gN, T), kV7SkThreads, kV7SkSmem, s, q, win, c,
                   sel, sel_stride, a, heads, S, scale, scr.v2);
    else if (mode == 2)
        pdl_launch(sparse_v2_256_rows_kernel, dim3(S, gN, T), kV2_256_Threads, 0, s, q, win, c, sel,
                   sel_stride, a, heads, S, scale, scr.v2);
    else
        pdl_launch(sparse_v2_rows_kernel, dim3(S, gN, T), kV2Threads, 0, s, q, win, c, sel, sel_stride,
                   a, heads, S, scale, scr.v2);
    pdl_launch(sparse_v2_combine_kernel<false>, dim3(heads, T), kThreads, 0, s, (const float*) scr.v2, a, sink,
               heads, S, out, Finish());
    return true;
#else
    return false;
#endif
}
// cpu-test]

bool sparse_attn_rows(const float* q, const uint16_t* win, const AttnCkv& c, const int* sel, int sel_stride,
                      const AttnRows& a, const float* sink, int heads, int d, int T, float scale, float* out,
                      cudaStream_t s, bool one, const AttnScratch* scr) {
    if (d != 512 || a.gen != 0 || T < 1 || T > kWin || !attn_scr_fits(T, sel_stride, scr)) return false;
    pdl_launch(unpack_sel_rows_kernel, dim3(cdiv(sel_stride, kStage), T), kThreads, 0, s, c, sel, sel_stride, a, scr->cap,
               scr->rows);
#if !defined(MAYA_USE_HIP)
    if (one)
        pdl_launch(sparse_attn_kernel<true, 8>, dim3(heads, T), kThreads, 0, s, q, win, scr->rows, nullptr, scr->cap, a, sink,
                   heads, d, scale, out, Finish());
    else
#else
    (void) one;
#endif
        pdl_launch(sparse_attn_kernel<true, 0>, dim3(heads, T), kThreads, 0, s, q, win, scr->rows, nullptr, scr->cap, a, sink,
                   heads, d, scale, out, Finish());
    return true;
}

void ring_to_ext(const uint8_t* ring, uint16_t* ext, int64_t p0, int n, int d, cudaStream_t s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: p0 - the ring row the window starts at)
    pdl_launch(ring_to_ext_kernel, n, kThreads, 0, s, ring, ext, (long long) p0, n, d);
}
void ring_to_ext_runs(const RingRuns& r, uint16_t* ext, int n, int d, cudaStream_t s) {
    if (r.runs > 0) pdl_launch(ring_to_ext_runs_kernel, dim3(n, r.runs), kThreads, 0, s, r, ext, n, d);
}
// [cpu-test: kv-runs-host
bool kv_rows_runs(const RingRuns& r, int n, int d, float* x, const Finish& f, cudaStream_t s, bool direct) {
    if (r.runs < 2 || r.runs > kWin || n < 1 || d < 1 || d % 32 || d > kFinMax * kThreads ||
        !x || !f.dst || f.dst_stride != d || f.vpp != 1 || f.pdst || f.q8) return false;
    int rows = 0, most = 0;
    for (int k = 0; k < r.runs; ++k) {
        if (!r.ring[k] || r.p0[k] < 0 || r.T[k] < 1 || r.T[k] > n || r.e0[k] != k * n + rows) return false;
        if (direct && r.T[k] > 1 && !r.bak[k]) return false;   // (the rows it replaces are read from their backups)
        for (int j = 0; j < k; ++j) if (r.ring[j] == r.ring[k]) return false;
        rows += r.T[k];
        most = std::max(most, r.T[k]);
    }
    if (rows > kWin) return false;
    const dim3 grid(direct ? most : n, r.runs);
    const bool two = tier_of(d) == 2;
    if (direct && !two) return false;
    if (direct) pdl_launch(kv_rows_runs_kernel<2, true>, grid, kThreads, 0, s, r, n, d, x, f);
    else if (two) pdl_launch(kv_rows_runs_kernel<2, false>, grid, kThreads, 0, s, r, n, d, x, f);
    else pdl_launch(kv_rows_runs_kernel<kFinMax, false>, grid, kThreads, 0, s, r, n, d, x, f);
    return true;
}
// cpu-test]
void ext_to_ring_runs(const RingRuns& r, const uint16_t* ext, int n, int d, cudaStream_t s) {
    if (d % 32 != 0) {
        std::fprintf(stderr, "ds4 ext_to_ring_runs: row of %d not covered\n", d);
        return;
    }
    int tmax = 0;
    for (int k = 0; k < r.runs; ++k) tmax = std::max(tmax, r.T[k]);
    if (tmax > 0) pdl_launch(ext_to_ring_runs_kernel, dim3(tmax, r.runs), kThreads, 0, s, r, ext, n, d);
}
// [cpu-test: kv-host
static std::atomic<bool> g_kv_pack{false};
void kv_pack_set(bool on) { g_kv_pack.store(on, std::memory_order_relaxed); }
bool kv_rows(uint8_t* ring, uint16_t* ext, int64_t p0, int n, int d, float* x, int T, int len, long long stride,
             const Finish& f, uint8_t* backup, cudaStream_t s, float* qx, int nq, long long qstride, const Finish* fq,
             bool direct) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: p0 - the window's position - f.pos and the q rotation it folds)
    if (d % 32 != 0 || T < 1 || T > n || len > kFinMax * kThreads || f.pdst != nullptr || f.q8 != nullptr || f.vpp < 1)
        return false;
    if (qx != nullptr && (fq == nullptr || nq < 1 || fq->pdst != nullptr || fq->q8 != nullptr || fq->vpp < 1)) return false;
    const bool two = tier_of(len) == 2;
    if (direct && (!two || (T > 1 && backup == nullptr))) return false;   // (the rows it replaces: read from their backups)
    const bool pack = g_kv_pack.load(std::memory_order_relaxed) && qx != nullptr && (nq & 7) == 0 &&
                      fq->w == nullptr && fq->quant == 0 && fq->dst == nullptr && fq->q8 == nullptr &&
                      fq->rd == 64 && ((len - fq->rd) & 1) == 0;
    const auto go = [&](auto kern, int q_blks) {
        pdl_launch(kern, (direct ? T : n) + q_blks, kThreads, 0, s, ring, ext, (long long) p0, n, d, x, len,
                   stride, f, T, backup, qx, qstride, qx != nullptr ? *fq : Finish());
    };
    const int qb = qx != nullptr ? (pack ? nq / 8 : nq) : 0;
    if (direct) {
        if (pack) go(kv_rows_kernel<2, true, true>, qb);
        else go(kv_rows_kernel<2, true, false>, qb);
    } else if (two) {
        if (pack) go(kv_rows_kernel<2, false, true>, qb);
        else go(kv_rows_kernel<2, false, false>, qb);
    } else {
        if (pack) go(kv_rows_kernel<kFinMax, false, true>, qb);
        else go(kv_rows_kernel<kFinMax, false, false>, qb);
    }
    return true;
}
// cpu-test]
void ext_to_ring(const uint16_t* ext, uint8_t* ring, int64_t p0, int n, int T, int d, cudaStream_t s, uint8_t* backup) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: p0 - the ring rows the window writes)
    if (d % 32 != 0) {
        std::fprintf(stderr, "ds4 ext_to_ring: row of %d not covered\n", d);
        return;
    }
    pdl_launch(ext_to_ring_kernel, T, kThreads, 0, s, ext, ring, (long long) p0, n, T, d, backup);
}
void ring_restore(uint8_t* ring, const uint8_t* backup, int64_t p0, int n, int keep, int T, int d, cudaStream_t s) {
    if (T > keep)
        pdl_launch(ring_restore_kernel, T - keep, kThreads, 0, s, ring, backup, (long long) p0, n, keep, kv_row_bytes(kKvFp8, d));
}
void ring_restore_batch(const RingBatch& b, int64_t p0, int n, int keep, int T, int d, cudaStream_t s) {
    if (T > keep && b.n > 0)
        pdl_launch(ring_restore_batch_kernel, dim3(T - keep, b.n), kThreads, 0, s, b, (long long) p0, n, keep,
                   kv_row_bytes(kKvFp8, d));
}
void comp_restore_batch(const CompBatch& b, int64_t p0, int keep, int d, cudaStream_t s) {
    if (b.n > 0) pdl_launch(comp_restore_batch_kernel, b.n, kThreads, 0, s, b, (long long) p0, keep, d);
}
void hc_mean(const float* h, int T, int hc, int dim, float* out, long long out_stride, cudaStream_t s) {
    pdl_launch(hc_mean_kernel, dim3(cdiv(dim, kThreads), T), kThreads, 0, s, h, hc, dim, out, out_stride);
}
void iota_rows(int* out, int T, int n, int stride, cudaStream_t s) { pdl_launch(iota_rows_kernel, T, 64, 0, s, out, n, stride); }
void iota_rows_at(int* out, int T, const IotaRows& r, int stride, cudaStream_t s) {
    if (T > 0) pdl_launch(iota_rows_at_kernel, T, 64, 0, s, out, r, stride);
}
void markov_add(float* logits, const uint16_t* E, const uint16_t* H, const int* tok, int V, int R, cudaStream_t s) {
    pdl_launch(markov_kernel, cdiv(V, kThreads / 32), kThreads, (size_t) R * sizeof(float), s, logits, E, H, tok, V, R);
}
void markov_share(float* logits, const uint16_t* H, const uint16_t* erow, int vn, int R, cudaStream_t s) {
    pdl_launch(markov_share_kernel, cdiv(vn, kThreads / 32), kThreads, (size_t) R * sizeof(float), s, logits, H, erow, vn, R);
}
void markov_add_q8(float* logits, const uint16_t* E, const uint8_t* Hq, const int* tok, int V, int R, cudaStream_t s) {
    pdl_launch(markov_q8_kernel, cdiv(V, kThreads / 32), kThreads, (size_t) R * sizeof(float), s, logits, E, Hq, tok, V,
               R);
}
static std::atomic<bool> g_markov_dp4a{false};
void markov_dp4a_set(bool on) { g_markov_dp4a.store(on, std::memory_order_relaxed); }

void markov_share_q8(float* logits, const uint8_t* Hq, const uint16_t* erow, int vn, int R, cudaStream_t s) {
#if !defined(MAYA_USE_HIP)
    if (g_markov_dp4a.load(std::memory_order_relaxed) && R >= 32 && R % 32 == 0) {
        const size_t smem = (((size_t) R + 15) / 16 * 16) + (size_t) (R / 32) * sizeof(float);
        pdl_launch(markov_share_q8_dp4a_kernel, cdiv(vn, kThreads / 32), kThreads, smem, s, logits, Hq, erow, vn, R);
        return;
    }
#endif
    pdl_launch(markov_share_q8_kernel, cdiv(vn, kThreads / 32), kThreads, (size_t) R * sizeof(float), s, logits, Hq,
               erow, vn, R);
}
void markov_share_q8_multi(const MkMultiArgs& a, const uint8_t* Hq, int vn, int R, cudaStream_t s) {
    if (a.na <= 0 || a.na > 8) return;
#if !defined(MAYA_USE_HIP)
    if (g_markov_dp4a.load(std::memory_order_relaxed) && R >= 32 && R % 32 == 0) {
        const size_t smem = (((size_t) a.na * (size_t) R + 15) / 16 * 16) + (size_t) a.na * (size_t) (R / 32) * sizeof(float);
        pdl_launch(markov_share_q8_multi_dp4a_kernel, cdiv(vn, kThreads / 32), kThreads, smem, s, a, Hq, vn, R);
        return;
    }
#endif
    pdl_launch(markov_share_q8_multi_kernel, cdiv(vn, kThreads / 32), kThreads, (size_t) a.na * R * sizeof(float), s, a,
               Hq, vn, R);
}
void topk_share(const float* row, int vn, int v0, int k, MkTopkSlot* slot, unsigned seq, cudaStream_t s,
                uint64_t* scratch) {
    const int ke = std::min(std::min(k, kMkTopkMax), vn);
    if (scratch != nullptr && ke > 0 && vn >= kTopkFastBlocks * ke) {
        pdl_launch(topk_share_p1_kernel, kTopkFastBlocks, 256, 0, s, row, vn, ke, scratch);
        pdl_launch(topk_share_p2_kernel, 1, 256, 0, s, scratch, row, kTopkFastBlocks * ke, v0, ke, slot, seq);
        return;
    }
    pdl_launch(topk_share_kernel, 1, 1024, 0, s, row, vn, v0, k, slot, seq);
}
void markov_sample_pick(const MkTopkSlot* slots, int nm, unsigned seq, const MarkSampleParams& p,
                        void* ql_spec_list, int* tok, unsigned* bcast_slot, const uint16_t* E, uint16_t* erow,
                        int R, cudaStream_t s) {
    pdl_launch(markov_sample_pick_kernel, 1, 256, 0, s, slots, nm, seq, p,
               (maya::kernels::SpecList*) ql_spec_list, tok, bcast_slot, E, erow, R);
}
void markov_follow(const unsigned* bcast_slot, unsigned seq, int* tok, const uint16_t* E, uint16_t* erow,
                   int R, cudaStream_t s) {
    pdl_launch(markov_follow_kernel, 1, 256, 0, s, bcast_slot, seq, tok, E, erow, R);
}
void draft_topk_batch(const MkDrawBatch& a, int n, const float* logits, int stride, int vn, int v0,
                      MkTopkSlot* slots, int nm, unsigned seq, cudaStream_t s) {
    pdl_launch(draft_topk_kernel, n, 1024, 0, s, a, logits, stride, vn, v0, slots, nm, seq);
}
void draft_draw_batch(const MkDrawBatch& a, int n, const MkTopkSlot* slots, int nm, unsigned seq,
                      void* lists, int* tok, unsigned* bcast, const uint16_t* E, uint16_t* erow, int R, cudaStream_t s) {
    if (slots)
        pdl_launch(draft_pick_kernel, n, 256, 0, s, a, slots, nm, seq, (maya::kernels::SpecList*) lists, tok,
                   bcast, E, erow, R);
    else
        pdl_launch(draft_follow_kernel, n, 256, 0, s, a, nm, seq, tok, bcast, E, erow, R);
}
void argmax_share(const float* row, int vn, int v0, unsigned* slot, unsigned seq, cudaStream_t s) {
    pdl_launch(argmax_share_kernel, 1, 1024, 0, s, row, vn, v0, slot, seq);
}
void markov_pick(const unsigned* slots, int nm, unsigned seq, int* tok, const uint16_t* E, uint16_t* erow, int R,
                 cudaStream_t s) {
    pdl_launch(markov_pick_kernel, 1, 256, 0, s, slots, nm, seq, tok, E, erow, R);
}
void argmax_share_dyn(const float* row, int vn, int v0, unsigned* slot, const unsigned* p_seq, cudaStream_t s) {
    pdl_launch(argmax_share_dyn_kernel, 1, 1024, 0, s, row, vn, v0, slot, p_seq);
}
void markov_pick_dyn(const unsigned* slots, int nm, const unsigned* p_seq, int* tok, const uint16_t* E,
                     uint16_t* erow, int R, cudaStream_t s) {
    pdl_launch(markov_pick_dyn_kernel, 1, 256, 0, s, slots, nm, p_seq, tok, E, erow, R);
}
void topk_share_dyn(const float* row, int vn, int v0, int k, MkTopkSlot* slot, const unsigned* p_seq,
                    cudaStream_t s, uint64_t* scratch) {
    const int ke = std::min(std::min(k, kMkTopkMax), vn);
    if (scratch != nullptr && ke > 0 && vn >= kTopkFastBlocks * ke) {
        pdl_launch(topk_share_p1_kernel, kTopkFastBlocks, 256, 0, s, row, vn, ke, scratch);
        pdl_launch(topk_share_p2_dyn_kernel, 1, 256, 0, s, scratch, row, kTopkFastBlocks * ke, v0, ke, slot, p_seq);
        return;
    }
    pdl_launch(topk_share_dyn_kernel, 1, 1024, 0, s, row, vn, v0, k, slot, p_seq);
}
void markov_sample_pick_dyn(const MkTopkSlot* slots, int nm, const unsigned* p_seq, const MarkSampleParams* p_mp,
                            void* ql_spec_list, int* tok, unsigned* bcast_slot, const uint16_t* E, uint16_t* erow,
                            int R, cudaStream_t s) {
    pdl_launch(markov_sample_pick_dyn_kernel, 1, 256, 0, s, slots, nm, p_seq, p_mp,
               (maya::kernels::SpecList*) ql_spec_list, tok, bcast_slot, E, erow, R);
}
void markov_follow_dyn(const unsigned* bcast_slot, const unsigned* p_seq, int* tok, const uint16_t* E,
                       uint16_t* erow, int R, cudaStream_t s) {
    pdl_launch(markov_follow_dyn_kernel, 1, 256, 0, s, bcast_slot, p_seq, tok, E, erow, R);
}
void confidence(const float* x, const uint16_t* E, const int* tok, const float* w, int T, int dim, int R, float* out,
                cudaStream_t s) {
    pdl_launch(confidence_kernel, T, 1024, 0, s, x, E, tok, w, dim, R, out);
}
void logprob_rows(const float* logits, int V, int T, const int* hist, int h, float repeat, float freq, float present,
                  const int* ids, int k, LogprobRow* out, cudaStream_t s) {
    if (T < 1) return;
    const size_t bits = hist != nullptr && h > 0 ? (size_t) ((V + 31) / 32) * sizeof(unsigned) : 0;
    logprob_rows_kernel<<<T, kLpThreads, bits, s>>>(logits, V, hist, h, repeat, freq, present, ids,
                                                    std::max(0, std::min(k, kTopLogprobs)), out);
}

void engram_dequant(const uint8_t* rows, const uint8_t* scales, int n, int hd, float* out, cudaStream_t s, int fmt) {
    pdl_launch(engram_dequant_kernel, n, kThreads, 0, s, rows, scales, hd, out, fmt);
}

void engram_gate(float* h, const float* kv, const float* w, int hc, int dim, int T, float eps, cudaStream_t s) {
    pdl_launch(engram_gate_kernel, dim3(hc, T), 1024, 0, s, h, kv, w, hc, dim, eps);
}
void engram_gate_tp2(float* h, const float* my_k, const float* my_v, const float* w, int hc, int dim, int T, float eps,
                     const EngramTp2& eg, int mi, unsigned seq, unsigned* cnt, cudaStream_t s) {
    if (T <= 0) return;
    graphs::Dyn dyn;
    const int slot = (int) (seq % (unsigned) eg.slots);
    pdl_launch(engram_gate_tp2_pack_kernel, dim3(3, T), 1024, 0, s, h, my_k, my_v, w, hc, dim, eps, eg, mi, seq,
               cnt + slot);
    win_submit(s);
    pdl_launch(engram_gate_tp2_apply_kernel, dim3(T), 1024, 0, s, h, my_v, hc, dim, eg, mi, seq,
               cnt + eg.slots + slot, w15::get(w15::index_eg_tp2_vec4) != 0);
    win_submit(s);
}

void gather_rows(const float* x, const Gather& g, int n, int cols, float* out, cudaStream_t s) {
    if (n > 0) pdl_launch(gather_kernel, dim3(cdiv(cols, kThreads), n), kThreads, 0, s, x, g, cols, out);
}
void gather_cols(const uint8_t* src, size_t pitch, size_t col0, size_t width, int rows, uint8_t* out, cudaStream_t s) {
    if (rows <= 0 || width == 0) return;
    const unsigned bx = (unsigned) std::min(4, cdiv((int) width, kThreads));
    pdl_launch(gather_cols_kernel, dim3(bx, (unsigned) rows), kThreads, 0, s, src, pitch, col0, width, out);
}

void combine(const float* ed, const float* cpu, const float* sh, const Combine& c, int T, int dim, float* out,
             cudaStream_t s) {
    pdl_launch(combine_kernel, dim3(cdiv(dim, kThreads), T), kThreads, 0, s, ed, cpu, sh, c, dim, out);
}

static dim3 xfer_grid_1(size_t bytes, int rows) {
    const size_t blocks = (bytes + 16 * kThreads - 1) / (16 * kThreads);
    return dim3((unsigned) std::max<size_t>(1, std::min<size_t>(64 / rows, blocks)), rows);
}

void xfer_put_1(const void* src, size_t sp, void* dst, size_t dp, size_t bytes, int rows,
                unsigned* flag, unsigned seq, unsigned* cnt, cudaStream_t s) {
    graphs::Dyn dyn;
    pdl_launch(xfer_put_1_kernel, xfer_grid_1(bytes, rows), kThreads, 0, s, (const unsigned char*) src,
               sp, (unsigned char*) dst, dp, bytes, flag, seq, cnt);
    win_submit(s);
}
void xfer_get_1(const void* src, size_t sp, void* dst, size_t dp, size_t bytes, int rows,
                const unsigned* flag, unsigned seq, cudaStream_t s) {
    graphs::Dyn dyn;
    pdl_launch(xfer_get_1_kernel, xfer_grid_1(bytes, rows), kThreads, 0, s, (const unsigned char*) src,
               sp, (unsigned char*) dst, dp, bytes, flag, seq);
}

void xfer_put(const Xfer& x, unsigned* flag, unsigned seq, unsigned* cnt, cudaStream_t s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: the hand-off's sequence and its arrival count)
    const size_t total = xfer_units(x);
    const int blocks = (int) std::max<size_t>(1, std::min<size_t>(64, (total + kThreads - 1) / kThreads));
    pdl_launch(xfer_put_kernel, blocks, kThreads, 0, s, x, flag, seq, cnt);
    // (another GPU, or the host, waits for this flag: on Windows the put must not sit in the queue - #303: two RTX 3080s
    //  hung at the first hand-off, the receiver spinning on a flag whose writer had never been submitted)
    win_submit(s);
}
void win_submit(cudaStream_t s) {
#if defined(_WIN32)
    static const bool on = [] {
        const char* v = std::getenv("DS4_WIN_SUBMIT");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (on) {
        (void) cudaStreamQuery(s);
        (void) cudaGetLastError();
    }
#else
    (void) s;
#endif
}
void xfer_get(const Xfer& x, const unsigned* flag, unsigned seq, cudaStream_t s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: the hand-off's sequence)
    const size_t total = xfer_units(x);
    const int blocks = (int) std::max<size_t>(1, std::min<size_t>(64, (total + kThreads - 1) / kThreads));
    pdl_launch(xfer_get_kernel, blocks, kThreads, 0, s, x, flag, seq);
}
void dhand_put_f16(const float* src, uint16_t* dst_h16, int n_f32, const float* pre_src, float* pre_dst, int n_pre,
                   unsigned* flag, unsigned seq, unsigned* cnt, cudaStream_t s) {
    graphs::Dyn dyn;
    const int n4 = n_f32 >> 2;
    const int blocks = std::max(1, std::min(64, cdiv(n4, kThreads)));
    pdl_launch(dhand_put_f16_kernel, blocks, kThreads, 0, s, src, dst_h16, n4, pre_src, pre_dst, n_pre, flag, seq, cnt);
    win_submit(s);
}
void dhand_get_f16(const uint16_t* src_h16, float* dst, int n_f32, const float* pre_src, float* pre_dst, int n_pre,
                   const unsigned* flag, unsigned seq, cudaStream_t s) {
    graphs::Dyn dyn;
    const int n4 = n_f32 >> 2;
    const int blocks = std::max(1, std::min(64, cdiv(n4, kThreads)));
    pdl_launch(dhand_get_f16_kernel, blocks, kThreads, 0, s, src_h16, dst, n4, pre_src, pre_dst, n_pre, flag, seq);
}
void wait_flags(const unsigned* flags, int n, int stride, unsigned seq, cudaStream_t s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: the flags' sequences)
    if (n > 0) pdl_launch(wait_flags_kernel, 1, 32, 0, s, flags, n, stride, seq);
}
void set_flag(unsigned* flag, unsigned v, cudaStream_t s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: the flag's value)
    pdl_launch(set_flag_kernel, 1, 1, 0, s, flag, v);
    win_submit(s);   // (the writer on another GPU waits for this acknowledgement before its next put - #384)
}
void tab_set(const unsigned long long* pairs, int n, cudaStream_t s) {
    if (n > 0) pdl_launch(tab_set_kernel, cdiv(n, 128), 128, 0, s, pairs, n);
}
// [cpu-test: ar2-host
static std::atomic<int> g_ar2_one{0};
static std::atomic<bool> g_ar2_backoff{false};
void ar2_one_set(int blocks) { g_ar2_one.store(std::max(0, std::min(kAr2OneMaxBlocks, blocks)), std::memory_order_relaxed); }
void ar2_backoff_set(bool on) { g_ar2_backoff.store(on, std::memory_order_relaxed); }
// the blocks ar2_one_kernel exchanges n4 float4s with (0: ar2_kernel's) - the same answer on both members.
// Wave 10B: each block holds up to kAr2OneMax float4s (M=8 pairs/thread * 512 threads * 2), so T=7..16 rows
// (n4=8960..20480) use 2..3 blocks instead of falling back to 35..64 CTAs in ar2_kernel.
static int ar2_one_blocks(const ArGroup& a, int n4) {
    const int nx = g_ar2_one.load(std::memory_order_relaxed);
    if (nx <= 0 || a.ar2 != 2 || a.slots < 2 || n4 <= 0 || n4 % 2 != 0) return 0;
    const int need = (n4 + kAr2OneMax - 1) / kAr2OneMax;
    const int use = std::max(nx, need);
    return use <= kAr2OneMaxBlocks ? use : 0;
}
// the words of slot `slot` its fused hc_post's blocks wait for (cnt: kArCntWords)
static unsigned* ar2_one_sig(const ArGroup& a, unsigned* cnt, int slot) {
    const int w = kAr2OneWord + a.sig + slot * kAr2OneMaxBlocks;
    return cnt != nullptr && a.sig >= 0 && w + kAr2OneMaxBlocks <= kArCntWords ? cnt + w : nullptr;
}
// two members' all-reduce (a.ar2, DS4_AR2: the put and the sums in one pipelined launch), kPost: with hp's hc_post in it.
// max_blocks (DS4_AR_SLAB2_BLOCKS): fewer blocks - fewer SMs held while they wait for the other member; every member the
// same grid, so the same ranges and flags; each value's sum the same __fadd_rn
template <bool kPost>
static void ar2_launch(float* x, int n4, const ArGroup& a, int mi, unsigned seq, unsigned* cnt, cudaStream_t s,
                       int max_blocks, const HcPost& hp) {
    const int slot = (int) (seq % (unsigned) a.slots);
    const int nx = max_blocks > 0 ? 0 : ar2_one_blocks(a, n4);
    const bool bo = g_ar2_backoff.load(std::memory_order_relaxed);
    if (unsigned* const sig = nx > 0 ? ar2_one_sig(a, cnt, slot) : nullptr; nx > 0 && (sig != nullptr || !kPost)) {
        const int gr = nx + (kPost ? cdiv(n4, kAr2OneThreads) : 0);
        if (bo) raw_launch(ar2_one_kernel<kPost, true>, gr, kAr2OneThreads, 0, s, x, n4, a.data, a.stride, a.pflags, mi, slot, a.slots, seq, nx, sig, hp);
        else raw_launch(ar2_one_kernel<kPost, false>, gr, kAr2OneThreads, 0, s, x, n4, a.data, a.stride, a.pflags, mi, slot, a.slots, seq, nx, sig, hp);
        return;
    }
    const int cap = max_blocks > 0 ? std::min(kAr2Blocks, max_blocks) : kAr2Blocks;
    const int blocks = std::max(1, std::min(cap, cdiv(n4, kThreads)));
    // (the kernel's defaulted tail, spelled out: a function pointer carries no defaults, and the hook needs the count
    //  the kernel itself takes)
    if (a.ar2 == 2) {
        if (bo) raw_launch(ar2_kernel<true, kPost, true>, blocks, kThreads, 0, s, x, n4, a.data, a.stride, a.pflags, mi, slot, a.slots, seq, hp);
        else raw_launch(ar2_kernel<true, kPost, false>, blocks, kThreads, 0, s, x, n4, a.data, a.stride, a.pflags, mi, slot, a.slots, seq, hp);
    } else {
        if (bo) raw_launch(ar2_kernel<false, kPost, true>, blocks, kThreads, 0, s, x, n4, a.data, a.stride, a.pflags, mi, slot, a.slots, seq, hp);
        else raw_launch(ar2_kernel<false, kPost, false>, blocks, kThreads, 0, s, x, n4, a.data, a.stride, a.pflags, mi, slot, a.slots, seq, hp);
    }
}
// cpu-test]

#if !defined(MAYA_USE_HIP)
cudaError_t ar2dup_pack(const float* x, uint2* tx, int n4, cudaStream_t s) {
    ar_to16_kernel<<<std::min(1024, cdiv(n4, kThreads)), kThreads, 0, s>>>((const float4*) x, n4, tx);
    return cudaGetLastError();
}
cudaError_t ar2dup_sum(float* x, const uint2* tx, const uint2* rx, int q0, int q1, int mi, const HcPost& hp, cudaStream_t s) {
    const int blocks = std::min(1024, cdiv(q1 - q0, kThreads));
    if (hp.out) ar2dup_sum_kernel<true><<<blocks, kThreads, 0, s>>>((float4*) x, tx, rx, q0, q1, mi, hp);
    else ar2dup_sum_kernel<false><<<blocks, kThreads, 0, s>>>((float4*) x, tx, rx, q0, q1, mi, hp);
    return cudaGetLastError();
}
#endif

bool allreduce_post(float* x, int n, const ArGroup& a, int mi, unsigned seq, unsigned* cnt, cudaStream_t s,
                    const HcPost& hp) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: the collective's sequence and its slot)
    if (a.nm == 2 && a.ar2 > 0 && a.pflags != nullptr && hp.res != nullptr && hp.out != nullptr && hp.dim > 0 &&
        hp.dim % 4 == 0 && hp.hc >= 1 && hp.hc <= 8 && n % hp.dim == 0) {
        ar2_launch<true>(x, n / 4, a, mi, seq, cnt, s, 0, hp);
        return true;
    }
    allreduce(x, n, a, mi, seq, cnt, s);
    return false;
}
void allreduce(float* x, int n, const ArGroup& a, int mi, unsigned seq, unsigned* cnt, cudaStream_t s, int max_blocks) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: the collective's sequence and its slot)
    const int slot = (int) (seq % (unsigned) a.slots);
    if (a.nm == 2 && a.ar2 > 0 && a.pflags != nullptr) {   // (DS4_AR2)
        ar2_launch<false>(x, n / 4, a, mi, seq, cnt, s, max_blocks, HcPost());
        return;
    }
    if (a.nm > 2 && a.sums != nullptr && a.bflags != nullptr) {   // (the reduce-scatter: ar_rs_kernel)
        static const bool f16 = [] {
            const char* e = std::getenv("DS4_AR_F16");
            return e == nullptr || std::atoi(e) != 0;   // (on unless DS4_AR_F16=0)
        }();
        const int n4 = n / 4;
        const int blocks = std::max(1, std::min(kArBlocks, cdiv(n4, kThreads)));
        if (f16)
            pdl_launch(ar_rs16_kernel, blocks, kThreads, 0, s, x, n4, a.data, a.sums, a.stride, a.bflags, a.nm, mi, slot, a.slots, seq);
        else
            pdl_launch(ar_rs_kernel, blocks, kThreads, 0, s, x, n4, a.data, a.sums, a.stride, a.bflags, a.nm, mi, slot, a.slots, seq);
        return;
    }
    Xfer xp;
    xp.n = 1;
    xp.src[0] = x;
    xp.dst[0] = a.data + ((size_t) mi * a.slots + slot) * a.stride;
    xp.bytes[0] = (size_t) n * 4;
    xfer_put(xp, a.flags + ((size_t) mi * a.slots + slot) * 32, seq, cnt, s);
    const int n4 = n / 4;
    const int blocks = std::max(1, std::min(64, cdiv(n4, kThreads)));
    pdl_launch(ar_sum_kernel, blocks, kThreads, 0, s, x, n4, a.data, a.stride, a.flags, a.nm, mi, slot, a.slots, seq);
}

#if defined(MAYA_USE_HIP) || defined(DS4_CUDA_PEER_AR)
bool allreduce_peer(float* x, int n, const PeerAr& a, int mi, unsigned seq, cudaStream_t s) {
    if (!x || (reinterpret_cast<uintptr_t>(x) & 15u) || n <= 0 || n % 4 || mi < 0 || mi > 1 || !a.recv || !a.peer_recv ||
        (reinterpret_cast<uintptr_t>(a.recv) & 15u) || (reinterpret_cast<uintptr_t>(a.peer_recv) & 15u) || !a.flags ||
        !a.peer_flags || !a.error || !a.timeout_ticks || a.stride < size_t(n) || a.stride % 4) return false;
    const int blocks = std::max(1, std::min(kPeerArBlocks, cdiv(n / 4, kThreads)));
    ar_peer_kernel<<<blocks, kThreads, 0, s>>>(x, n / 4, a, mi, seq);
    return cudaPeekAtLastError() == cudaSuccess;
}
// CUDA loads a kernel on a device at its first launch there (lazy loading, the default since CUDA 12.2), and with
// peer access on that load can wait for the device's or its peer's running work. The transports' kernels spin for
// their partner, so a first launch beside a spinning partner never returns: calibrate_peer submits both ranks from
// one thread and hung for good on 8x RTX 3090 (NVLink pairs). Load them up front on the current device.
void peer_ar_preload() {
#if !defined(MAYA_USE_HIP)
    cudaFuncAttributes fa{};
    (void) cudaFuncGetAttributes(&fa, ar_peer_kernel);
    (void) cudaFuncGetAttributes(&fa, ar_sum_kernel);
    (void) cudaFuncGetAttributes(&fa, xfer_put_kernel);
    (void) cudaFuncGetAttributes(&fa, xfer_get_kernel);
    (void) cudaFuncGetAttributes(&fa, ar2_kernel<true>);
    (void) cudaFuncGetAttributes(&fa, ar2_kernel<false>);
    (void) cudaGetLastError();
#endif
}
#endif

// allreduce_dma with DS4_AR_F16=0: its pieces' schedule with the FP32 partials (x's own rows out, no FP16 copy) - the
// copies out on aux's s2 (the D2H engine), the sums (ar_sum_zc_kernel) and the gather (ar_from_zc_kernel) by the SMs
// from host memory; past DS4_AR_ZC's members or without aux, ar_rs_kernel.  The rows and the sums are F32-sized
// already (G.arb.data, G.arb.sums).  x's slice [q0, q1) of a piece takes its sums in place and goes out from there;
// the gather writes the rest of the piece only past this member's own flags, so past every copy out of x
// DS4_AR_ZC_BLOCKS (1024 unless set): the zero-copy all-reduce kernels' grid at most - they spend their time waiting
// on PCIe loads, so a full grid holds every SM through them; a few dozen blocks keep the link as busy and leave the
// rest of the device to work beside them (a paired prompt run, the slabs' sums).  Each sum is its element's alone:
// the same bits at any grid
static int ar_zc_blocks() {
    static const int n = [] {
        const char* e = std::getenv("DS4_AR_ZC_BLOCKS");
        return e != nullptr && std::atoi(e) > 0 ? std::atoi(e) : 1024;
    }();
    return n;
}
static void allreduce_dma_f32(float* x, int n, const ArGroup& a, int mi, unsigned seq, cudaStream_t s,
                              const ArAux* aux, int zc_max) {
    const int slot = (int) (seq % (unsigned) a.slots), nm = a.nm, n4 = n / 4;
    if (nm > std::min(8, zc_max) || aux == nullptr || aux->s2 == nullptr) {
        allreduce(x, n, a, mi, seq, nullptr, s);   // (three members or more, sums and bflags: ar_rs_kernel)
        return;
    }
    float4* x4 = (float4*) x;
    auto hrow = [&](int m) { return (float4*) (a.data + ((size_t) m * a.slots + slot) * a.stride); };
    float4* hsum = (float4*) (a.sums + (size_t) slot * a.stride);
    const int fs = a.slots * kArBlocks * 8;
    const int P4 = cdiv(n4, kArPieces);
    auto piece = [&](int p, int& p0, int& p1, int& q0, int& q1) {
        p0 = std::min(n4, p * P4), p1 = std::min(n4, p0 + P4);
        const int cqp = cdiv(std::max(1, p1 - p0), nm);
        q0 = std::min(p1, p0 + mi * cqp), q1 = std::min(p1, q0 + cqp);
    };
    auto rfp = [&](int p) { return a.bflags + ((size_t) slot * kArBlocks + p) * 8; };
    auto sfp = [&](int p) { return a.bflags + (((size_t) nm * a.slots + slot) * kArBlocks + p) * 8; };
    cudaEventRecord(aux->ev[0], s);
    cudaStreamWaitEvent(aux->s2, aux->ev[0], 0);
    for (int p = 0; p < kArPieces; ++p) {
        int p0, p1, q0, q1;
        piece(p, p0, p1, q0, q1);
        if (q0 > p0) cudaMemcpyAsync(hrow(mi) + p0, x4 + p0, (size_t) (q0 - p0) * 16, cudaMemcpyDefault, aux->s2);
        if (p1 > q1) cudaMemcpyAsync(hrow(mi) + q1, x4 + q1, (size_t) (p1 - q1) * 16, cudaMemcpyDefault, aux->s2);
        pdl_launch(set_flag_kernel, 1, 1, 0, aux->s2, rfp(p) + (size_t) mi * fs, seq);
    }
    for (int p = 0; p < kArPieces; ++p) {
        int p0, p1, q0, q1;
        piece(p, p0, p1, q0, q1);
        pdl_launch(wait_flags_kernel, 1, 32, 0, s, rfp(p), nm, fs, seq);
        if (q1 > q0)
            pdl_launch(ar_sum_zc_kernel, std::max(1, std::min(ar_zc_blocks(), cdiv(q1 - q0, kThreads))), kThreads, 0, s, x4, (const float4*) hrow(0), a.slots * a.stride / 4, nm, mi, q0, q1);
        cudaEventRecord(aux->ev[1 + p], s);
    }
    for (int p = 0; p < kArPieces; ++p) {
        int p0, p1, q0, q1;
        piece(p, p0, p1, q0, q1);
        cudaStreamWaitEvent(aux->s2, aux->ev[1 + p], 0);
        if (q1 > q0) cudaMemcpyAsync(hsum + q0, x4 + q0, (size_t) (q1 - q0) * 16, cudaMemcpyDefault, aux->s2);
        pdl_launch(set_flag_kernel, 1, 1, 0, aux->s2, sfp(p) + (size_t) mi * fs, seq);
    }
    for (int p = 0; p < kArPieces; ++p) {
        int p0, p1, q0, q1;
        piece(p, p0, p1, q0, q1);
        pdl_launch(wait_flags_kernel, 1, 32, 0, s, sfp(p), nm, fs, seq);
        if (p1 > p0)
            pdl_launch(ar_from_zc_kernel, std::max(1, std::min(ar_zc_blocks(), cdiv(p1 - p0, kThreads))), kThreads, 0, s, x4, (const float4*) hsum, p1, q0, q1, p0);
    }
}

void allreduce_dma(float* x, int n, const ArGroup& a, int mi, unsigned seq, void* scratch, cudaStream_t s,
                   const ArAux* aux) {
    const int slot = (int) (seq % (unsigned) a.slots), nm = a.nm;
    const int n4 = n / 4, cq = (n4 + nm - 1) / nm;
    const int c0 = std::min(n4, mi * cq), c1 = std::min(n4, (mi + 1) * cq);
    uint2* own = (uint2*) scratch;   // this member's FP16 partial (a uint2 a float4), then the sums
    uint2* peers = own + n4;         // [nm][cq]: the members' partials of slice mi
    auto hrow = [&](int m) { return (uint2*) (a.data + ((size_t) m * a.slots + slot) * a.stride); };
    uint2* hsum = (uint2*) (a.sums + (size_t) slot * a.stride);
    // (ar_rs16_kernel's first block's flags: member m's partial out at rf + m * fs, its sums at sf + m * fs)
    unsigned* rf = a.bflags + (size_t) slot * kArBlocks * 8;
    unsigned* sf = a.bflags + ((size_t) nm * a.slots + slot) * kArBlocks * 8;
    const int fs = a.slots * kArBlocks * 8;
    const int blocks = std::max(1, std::min(1024, cdiv(n4, kThreads)));
    // the H2D side by the SMs up to 4 members (16K-token prompt on 9 GPUs, --tp 4: 743 -> 785 tok/s), the copy
    // engine past that (--tp 8: 719 by the copy engine, 676 by the SMs); DS4_AR_ZC=0 / 1 / 2.. sets the most members
    static const int zc_max = [] {
        const char* e = std::getenv("DS4_AR_ZC");
        return e != nullptr ? std::atoi(e) : 4;
    }();
    // DS4_AR_F16=0: the FP32 partials (allreduce_dma_f32), as the decode's ar_rs_kernel then; else FP16 on the wire
    static const bool f32 = [] {
        const char* e = std::getenv("DS4_AR_F16");
        return e != nullptr && std::atoi(e) == 0;
    }();
    if (f32) {
        allreduce_dma_f32(x, n, a, mi, seq, s, aux, zc_max);
        return;
    }
    pdl_launch(ar_to16_kernel, blocks, kThreads, 0, s, (const float4*) x, n4, own);
    if (nm <= std::min(8, zc_max) && aux != nullptr && aux->s2 != nullptr) {
        // in kArPieces pieces, each cut in nm slices: the copies out on s2 (the D2H engine) beside the sums' and the
        // gather's reads on s (the SMs, H2D) - piece p + 1 goes out while piece p is summed; ar_rs16's flags, a
        // block's slot a piece.  (The first flags wait for every member's partial of the piece; s's last gather waits
        // for this member's own copies too, so c.y is free again past it.)
        const int P4 = cdiv(n4, kArPieces);
        auto piece = [&](int p, int& p0, int& p1, int& q0, int& q1) {
            p0 = std::min(n4, p * P4), p1 = std::min(n4, p0 + P4);
            const int cqp = cdiv(std::max(1, p1 - p0), nm);
            q0 = std::min(p1, p0 + mi * cqp), q1 = std::min(p1, q0 + cqp);
        };
        auto rfp = [&](int p) { return a.bflags + ((size_t) slot * kArBlocks + p) * 8; };
        auto sfp = [&](int p) { return a.bflags + (((size_t) nm * a.slots + slot) * kArBlocks + p) * 8; };
        cudaEventRecord(aux->ev[0], s);
        cudaStreamWaitEvent(aux->s2, aux->ev[0], 0);
        for (int p = 0; p < kArPieces; ++p) {
            int p0, p1, q0, q1;
            piece(p, p0, p1, q0, q1);
            if (q0 > p0) cudaMemcpyAsync(hrow(mi) + p0, own + p0, (size_t) (q0 - p0) * 8, cudaMemcpyDefault, aux->s2);
            if (p1 > q1) cudaMemcpyAsync(hrow(mi) + q1, own + q1, (size_t) (p1 - q1) * 8, cudaMemcpyDefault, aux->s2);
            pdl_launch(set_flag_kernel, 1, 1, 0, aux->s2, rfp(p) + (size_t) mi * fs, seq);
        }
        for (int p = 0; p < kArPieces; ++p) {
            int p0, p1, q0, q1;
            piece(p, p0, p1, q0, q1);
            pdl_launch(wait_flags_kernel, 1, 32, 0, s, rfp(p), nm, fs, seq);
            if (q1 > q0)
                pdl_launch(ar_sum16_zc_kernel, std::max(1, std::min(ar_zc_blocks(), cdiv(q1 - q0, kThreads))), kThreads, 0, s, (float4*) x, own, hrow(0), a.slots * a.stride / 2, nm, mi, q0, q1);
            cudaEventRecord(aux->ev[1 + p], s);
        }
        for (int p = 0; p < kArPieces; ++p) {
            int p0, p1, q0, q1;
            piece(p, p0, p1, q0, q1);
            cudaStreamWaitEvent(aux->s2, aux->ev[1 + p], 0);
            if (q1 > q0) cudaMemcpyAsync(hsum + q0, own + q0, (size_t) (q1 - q0) * 8, cudaMemcpyDefault, aux->s2);
            pdl_launch(set_flag_kernel, 1, 1, 0, aux->s2, sfp(p) + (size_t) mi * fs, seq);
        }
        for (int p = 0; p < kArPieces; ++p) {
            int p0, p1, q0, q1;
            piece(p, p0, p1, q0, q1);
            pdl_launch(wait_flags_kernel, 1, 32, 0, s, sfp(p), nm, fs, seq);
            if (p1 > p0)
                pdl_launch(ar_from16_zc_kernel, std::max(1, std::min(ar_zc_blocks(), cdiv(p1 - p0, kThreads))), kThreads, 0, s, (float4*) x, hsum, p1, q0, q1, p0);
        }
        return;
    }
    if (c0 > 0) cudaMemcpyAsync(hrow(mi), own, (size_t) c0 * 8, cudaMemcpyDefault, s);   // (the others' slices)
    if (c1 < n4) cudaMemcpyAsync(hrow(mi) + c1, own + c1, (size_t) (n4 - c1) * 8, cudaMemcpyDefault, s);
    pdl_launch(set_flag_kernel, 1, 1, 0, s, rf + (size_t) mi * fs, seq);
    pdl_launch(wait_flags_kernel, 1, 32, 0, s, rf, nm, fs, seq);
    if (nm <= std::min(8, zc_max)) {
        const int nb = std::max(1, std::min(ar_zc_blocks(), cdiv(c1 - c0, kThreads)));
        if (c1 > c0) {
            pdl_launch(ar_sum16_zc_kernel, nb, kThreads, 0, s, (float4*) x, own, hrow(0), a.slots * a.stride / 2, nm, mi, c0, c1);
            cudaMemcpyAsync(hsum + c0, own + c0, (size_t) (c1 - c0) * 8, cudaMemcpyDefault, s);
        }
        pdl_launch(set_flag_kernel, 1, 1, 0, s, sf + (size_t) mi * fs, seq);
        pdl_launch(wait_flags_kernel, 1, 32, 0, s, sf, nm, fs, seq);
        pdl_launch(ar_from16_zc_kernel, std::min(blocks, ar_zc_blocks()), kThreads, 0, s, (float4*) x, hsum, n4, c0, c1, 0);
        return;
    }
    if (c1 > c0) {
        for (int m = 0; m < nm; ++m)
            if (m != mi)
                cudaMemcpyAsync(peers + (size_t) m * cq, hrow(m) + c0, (size_t) (c1 - c0) * 8, cudaMemcpyDefault, s);
        pdl_launch(ar_sum16_kernel, std::max(1, std::min(1024, cdiv(c1 - c0, kThreads))), kThreads, 0, s, (float4*) x, own, peers, (size_t) cq, nm, mi, c0, c1);
        cudaMemcpyAsync(hsum + c0, own + c0, (size_t) (c1 - c0) * 8, cudaMemcpyDefault, s);
    }
    pdl_launch(set_flag_kernel, 1, 1, 0, s, sf + (size_t) mi * fs, seq);
    pdl_launch(wait_flags_kernel, 1, 32, 0, s, sf, nm, fs, seq);
    if (c0 > 0) cudaMemcpyAsync(own, hsum, (size_t) c0 * 8, cudaMemcpyDefault, s);
    if (c1 < n4) cudaMemcpyAsync(own + c1, hsum + c1, (size_t) (n4 - c1) * 8, cudaMemcpyDefault, s);
    pdl_launch(ar_from16_kernel, blocks, kThreads, 0, s, (float4*) x, own, n4, c0, c1);
}

// ---------------------------------------------------------------- the host-summed all-reduce
int ar_host_pieces() {
    static const int n = [] {
        const char* e = std::getenv("DS4_AR_HOST_PIECES");
        return std::max(1, std::min(kArBlocks, e != nullptr ? std::atoi(e) : 4));
    }();
    return n;
}
namespace {
int cuda_numa_node(int dev) {   // (-1: unknown)
    char bus[32] = {};
    if (cudaDeviceGetPCIBusId(bus, sizeof bus, dev) != cudaSuccess) return -1;
    std::string id(bus);
    for (char& c : id) c = (char) std::tolower((unsigned char) c);
    std::FILE* f = std::fopen(("/sys/bus/pci/devices/" + id + "/numa_node").c_str(), "r");
    if (f == nullptr) return -1;
    int node = -1;
    if (std::fscanf(f, "%d", &node) != 1) node = -1;
    std::fclose(f);
    return node;
}
// pinned host memory on NUMA node `node` (-1: anywhere; preferred, as os::anon_alloc: a full node lends the rest from
// the others, #507), mapped for every device (Windows: anywhere)
void* numa_pinned(size_t bytes, int node) {
#if defined(_WIN32)
    (void) node;
    void* p = nullptr;
    if (cudaHostAlloc(&p, bytes, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) return nullptr;
    std::memset(p, 0, bytes);
    return p;
#else
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return nullptr;
    if (node >= 0) {
        unsigned long mask[4] = {0, 0, 0, 0};
        mask[node / 64] = 1ul << (node % 64);
        syscall(SYS_mbind, p, bytes, 1 /* MPOL_PREFERRED */, mask, 256, 0);
    }
    std::memset(p, 0, bytes);
    if (cudaHostRegister(p, bytes, cudaHostRegisterPortable | cudaHostRegisterMapped) != cudaSuccess) {
        munmap(p, bytes);
        return nullptr;
    }
    return p;
#endif
}
void numa_free(void* p, size_t bytes) {
#if defined(_WIN32)
    (void) bytes;
    cudaFreeHost(p);
#else
    cudaHostUnregister(p);
    munmap(p, bytes);
#endif
}
}  // namespace

struct HostReducer::Impl {
    ArGroup a;
    size_t max_n = 0, bytes = 0;
    std::vector<uint16_t*> rows;   // [member]: slots x max_n
    uint16_t* sums = nullptr;      // slots x max_n
    std::unique_ptr<Pool> pool;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::pair<unsigned, int>> q;
    bool quit = false;
    std::thread th;
    double t_wait = 0, t_sum = 0;   // (DS4_AR_HOST_STATS: printed at the end)
    long n_sums = 0;
    void loop() {
        for (;;) {
            std::pair<unsigned, int> job;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return quit || !q.empty(); });
                if (q.empty()) return;
                job = q.front();
                q.pop_front();
            }
            const unsigned seq = job.first;
            const int slot = (int) (seq % (unsigned) a.slots), nm = a.nm, n4 = job.second / 4;
            const int NP = ar_host_pieces(), P4 = (n4 + NP - 1) / NP, fs = a.slots * kArBlocks * 8;
            const uint16_t* rp[16];
            for (int m = 0; m < nm && m < 16; ++m) rp[m] = rows[(size_t) m] + (size_t) slot * max_n;
            uint16_t* out = sums + (size_t) slot * max_n;
            for (int p = 0; p < NP; ++p) {
                const size_t h0 = (size_t) std::min(n4, p * P4) * 4, h1 = (size_t) std::min(n4, (p + 1) * P4) * 4;
                const unsigned* rf = a.bflags + ((size_t) slot * kArBlocks + p) * 8;
                const auto tw = std::chrono::steady_clock::now();
                for (int m = 0; m < nm; ++m) {   // (every member's piece out: its flag, after its copy)
                    int spins = 0;
                    while ((int) (*(volatile const unsigned*) (rf + (size_t) m * fs) - seq) < 0) {
                        if (++spins > 2000) std::this_thread::sleep_for(std::chrono::microseconds(20));
                        else cpu_relax();
                    }
                }
                std::atomic_thread_fence(std::memory_order_acquire);
                const auto ts = std::chrono::steady_clock::now();
                t_wait += std::chrono::duration<double, std::milli>(ts - tw).count();
                const int T = pool->size();
                pool->run(T, [&](int t) {
                    const size_t a0 = h0 + (h1 - h0) * (size_t) t / (size_t) T / 8 * 8,
                                 a1 = t + 1 == T ? h1 : h0 + (h1 - h0) * (size_t) (t + 1) / (size_t) T / 8 * 8;
                    if (a1 > a0) ar_host_sum(rp, nm, out, a0, a1);
                });
                std::atomic_thread_fence(std::memory_order_seq_cst);
                *(volatile unsigned*) (a.bflags + (((size_t) nm * a.slots + slot) * kArBlocks + p) * 8) = seq;
                t_sum += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count();
                ++n_sums;
            }
        }
    }
};
HostReducer::HostReducer(const ArGroup& a, const std::vector<int>& devs, size_t max_n, int threads) : p_(new Impl) {
    p_->a = a;
    p_->max_n = (max_n + 63) / 64 * 64;
    p_->bytes = (size_t) a.slots * p_->max_n * 2;
    std::vector<int> nodes;
    for (int dv : devs) nodes.push_back(cuda_numa_node(dv));
    int sum_node = -1, best = 0;
    for (int nd : nodes) {
        const int c = (int) std::count(nodes.begin(), nodes.end(), nd);
        if (nd >= 0 && c > best) best = c, sum_node = nd;
    }
    for (size_t m = 0; m < devs.size(); ++m) p_->rows.push_back((uint16_t*) numa_pinned(p_->bytes, nodes[m]));
    p_->sums = (uint16_t*) numa_pinned(p_->bytes, sum_node);
    std::vector<int> cpus;   // (DS4_AR_HOST_PIN=1: pinned to the physical cores, both nodes interleaved)
    if (const char* pe = std::getenv("DS4_AR_HOST_PIN"); pe != nullptr && std::atoi(pe) != 0)
        for (int c = 0; c < (int) std::thread::hardware_concurrency() / 2; ++c) cpus.push_back(c);
    p_->pool = std::make_unique<Pool>(std::max(0, threads - 1), cpus, 2000);
    p_->th = std::thread([this] { p_->loop(); });
}
bool HostReducer::ok() const {
    if (p_->sums == nullptr) return false;
    for (uint16_t* r : p_->rows)
        if (r == nullptr) return false;
    return true;
}
uint16_t* HostReducer::row(int m, int slot) const { return p_->rows[(size_t) m] + (size_t) slot * p_->max_n; }
uint16_t* HostReducer::sum(int slot) const { return p_->sums + (size_t) slot * p_->max_n; }
HostReducer::~HostReducer() {
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        p_->quit = true;
    }
    p_->cv.notify_all();
    if (p_->th.joinable()) p_->th.join();
    if (std::getenv("DS4_AR_HOST_STATS") != nullptr)
        std::fprintf(stderr, "host all-reduce: %ld pieces summed, waiting %.1f ms, summing %.1f ms\n", p_->n_sums,
                     p_->t_wait, p_->t_sum);
    for (uint16_t* r : p_->rows)
        if (r != nullptr) numa_free(r, p_->bytes);
    if (p_->sums != nullptr) numa_free(p_->sums, p_->bytes);
    delete p_;
}
void HostReducer::submit(unsigned seq, int n) {
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        p_->q.push_back({seq, n});
    }
    p_->cv.notify_one();
}

#if !defined(MAYA_USE_HIP)
namespace {
// cuStreamWaitValue32 from the driver (no link to libcuda): nullptr where the driver or the runtime has none
using WaitValue32 = CUresult (*)(CUstream, CUdeviceptr, cuuint32_t, unsigned int);
WaitValue32 ar_wait_fn() {
    static const WaitValue32 f = []() -> WaitValue32 {
        const char* e = std::getenv("DS4_AR_BACK_DMA");   // (opt-in, 1: a 5+ member group we have not run yet)
        if (e == nullptr || std::atoi(e) == 0) return nullptr;
#if CUDART_VERSION >= 12050
        void* fp = nullptr;
        cudaDriverEntryPointQueryResult q{};
        if (cudaGetDriverEntryPointByVersion("cuStreamWaitValue32", &fp, 12000, cudaEnableDefault, &q) != cudaSuccess ||
            q != cudaDriverEntryPointSuccess)
            fp = nullptr;
        return (WaitValue32) fp;
#else
        return nullptr;
#endif
    }();
    return f;
}
}  // namespace
#endif

// a chunk's sum read back (DS4_AR_BACK_DMA=1, where the driver has stream waits): the stream itself waits for each
// piece's flag and the piece is DMA'd into this member's own FP16 rows (out by then: the host sums a piece only once
// every member's is in), then converted - where the zero-copy kernel read it at half the link's speed beside the expert
// ring's copies (76 MB: 20.5 ms against 11.5, an RTX 5060 Ti on PCIe 3.0 x8) and spun on the flag on the GPU
void allreduce_host(float* x, int n, const ArGroup& a, const HostReducer& hr, int mi, unsigned seq, void* scratch,
                    cudaStream_t s, const ArAux& aux) {
    const int slot = (int) (seq % (unsigned) a.slots), nm = a.nm, n4 = n / 4, NP = ar_host_pieces(), P4 = cdiv(n4, NP);
    const int fs = a.slots * kArBlocks * 8;
    uint2* own = (uint2*) scratch;
    uint2* hrow = (uint2*) hr.row(mi, slot);
    const uint2* hsum = (const uint2*) hr.sum(slot);
    pdl_launch(ar_to16_kernel, std::max(1, std::min(1024, cdiv(n4, kThreads))), kThreads, 0, s, (const float4*) x, n4, own);
    cudaEventRecord(aux.ev[0], s);
    cudaStreamWaitEvent(aux.s2, aux.ev[0], 0);
    for (int p = 0; p < NP; ++p) {
        const int p0 = std::min(n4, p * P4), p1 = std::min(n4, p0 + P4);
        if (p1 > p0) cudaMemcpyAsync(hrow + p0, own + p0, (size_t) (p1 - p0) * 8, cudaMemcpyDefault, aux.s2);
        pdl_launch(set_flag_kernel, 1, 1, 0, aux.s2, a.bflags + ((size_t) slot * kArBlocks + p) * 8 + (size_t) mi * fs, seq);
    }
#if !defined(MAYA_USE_HIP)
    if (const WaitValue32 wait = ar_wait_fn()) {
        bool ok = true;
        for (int p = 0; p < NP && ok; ++p) {
            const int p0 = std::min(n4, p * P4), p1 = std::min(n4, p0 + P4);
            const unsigned* f = a.bflags + (((size_t) nm * a.slots + slot) * kArBlocks + p) * 8;
            ok = wait((CUstream) s, (CUdeviceptr) f, seq, CU_STREAM_WAIT_VALUE_GEQ) == CUDA_SUCCESS;
            if (ok && p1 > p0) {
                cudaMemcpyAsync(own + p0, hsum + p0, (size_t) (p1 - p0) * 8, cudaMemcpyHostToDevice, s);
                pdl_launch(ar_from16_kernel, std::max(1, std::min(1024, cdiv(p1 - p0, kThreads))), kThreads, 0, s,
                           (float4*) x + p0, (const uint2*) own + p0, p1 - p0, 0, 0);
            }
            if (!ok) {   // (the driver refused the wait: this piece on, as the kernels read them)
                for (int q = p; q < NP; ++q) {
                    const int q0 = std::min(n4, q * P4), q1 = std::min(n4, q0 + P4);
                    pdl_launch(wait_flags_kernel, 1, 32, 0, s, a.bflags + (((size_t) nm * a.slots + slot) * kArBlocks + q) * 8, 1, 0, seq);
                    if (q1 > q0)
                        pdl_launch(ar_from16_zc_kernel, std::max(1, std::min(ar_zc_blocks(), cdiv(q1 - q0, kThreads))), kThreads, 0, s, (float4*) x, hsum, q1, q1, q1, q0);
                }
            }
        }
        return;
    }
#endif
    for (int p = 0; p < NP; ++p) {
        const int p0 = std::min(n4, p * P4), p1 = std::min(n4, p0 + P4);
        pdl_launch(wait_flags_kernel, 1, 32, 0, s, a.bflags + (((size_t) nm * a.slots + slot) * kArBlocks + p) * 8, 1, 0, seq);
        if (p1 > p0)
            pdl_launch(ar_from16_zc_kernel, std::max(1, std::min(ar_zc_blocks(), cdiv(p1 - p0, kThreads))), kThreads, 0, s, (float4*) x, hsum, p1, p1, p1, p0);
    }
}

// ---------------------------------------------------------------- on-GPU checks of a kernel against the one it replaces
#if !defined(MAYA_USE_HIP)
// [cpu-test: checks
using check::OnDevice;
using check::Twins;
static float rope_freq(int i, int half) { return std::pow(10000.0f, -(float) i / (float) half); }

bool tiers_check(int dev, cudaStream_t s, std::string& err) {
    const OnDevice on(dev);
    std::string bad;
    bool ran = true;
    err.clear();
    // (side 0 by the general kernels, side 1 by the ones for the length: tier_of, compress_win)
    const auto both = [&](const char* what, Twins& t, auto launch) {
        for (int k = 0; k < 2; ++k) {
            g_tiers.store(k == 1);
            launch(k);
        }
        g_tiers.store(false);
        if (t.same() || !bad.empty()) return;
        ran = ran && t.ok();
        bad = std::string(what) + (t.ok() ? ": other bits" : ": no memory for the check, or a call failed");
    };
    struct Fin {
        const char* what;
        int len, quant, rd, inverse, vpp;
        bool norm, dst, pack, q8;
    };
    const Fin fins[] = {{"the KV rows' finish", 512, 1, 64, 0, 1, true, true, false, false},
                        {"q's rotation", 512, 1, 128, 0, 4, false, false, false, false},
                        {"the output's finish", 512, 1, 64, 1, 4, false, false, false, false},
                        {"q_a's norm in int8", 1280, 0, 0, 0, 1, true, false, false, true},
                        {"q_a's norm", 1280, 0, 0, 0, 1, true, false, false, false},
                        {"a packed compressed row", 512, 2, 64, 0, 1, false, false, true, false},
                        {"a packed key row", 128, 3, 32, 0, 1, true, false, true, false}};
    for (const Fin& c : fins) {
        if (!on.ok || !bad.empty()) break;
        constexpr int nv = 8;
        Twins t(s);
        const int x = t.floats((size_t) nv * c.len, 3.0f, true), w = t.floats((size_t) c.len, 1.0f);
        int e = 0;
        const int fr = t.add<float>((size_t) std::max(1, c.rd / 2), false, [&] { return rope_freq(e++, std::max(1, c.rd / 2)); });
        const int d = t.add<uint16_t>((size_t) nv * c.len, true, [] { return (uint16_t) 0; });
        const int p = t.add<uint8_t>((size_t) nv * 2 * c.len, true, [] { return (uint8_t) 0; });
        const int q8 = t.add<uint8_t>((size_t) nv * c.len, true, [] { return (uint8_t) 0; });
        const int qd = t.add<float>((size_t) nv * c.len / 32, true, [] { return 0.0f; });
        both(c.what, t, [&](int k) {
            if (!t.ok()) return;
            Finish f;
            f.w = c.norm ? t.at<float>(w, k) : nullptr;
            f.rd = c.rd, f.freqs = t.at<float>(fr, k), f.pos = 100003, f.inverse = c.inverse, f.vpp = c.vpp, f.quant = c.quant;
            if (c.dst) f.dst = t.at<uint16_t>(d, k), f.dst_stride = c.len;
            if (c.pack) f.pdst = t.at<uint8_t>(p, k), f.pdst_stride = (long long) fp4_row_bytes(c.len, c.quant);
            if (c.q8) f.q8 = t.at<int8_t>(q8, k), f.q8d = t.at<float>(qd, k), f.q8_planes = 1;
            finish(t.at<float>(x, k), nv, c.len, c.len, f, s);
            if (c.pack || c.q8) return;
            FinishRows r;   // (and rows with a position each)
            for (int v = 0; v < nv / c.vpp; ++v) r.pos[v] = 77 * v + 5, r.dst[v] = nv / c.vpp - 1 - v;
            (void) finish_rows(t.at<float>(x, k), nv, c.len, c.len, f, r, s);
        });
    }
    // the window's KV rows, q's rotation folded in, for one conversation and for two
    for (int T : {1, 3}) {
        if (!on.ok || !bad.empty()) break;
        constexpr int n = 128, d = 512, vpp = 4;
        const size_t rb = kv_row_bytes(kKvFp8, d);
        Twins t(s);
        const int x = t.floats((size_t) 2 * T * d, 3.0f, true), q = t.floats((size_t) T * vpp * d, 1.0f, true), w = t.floats(d, 1.0f);
        int e = 0, i = 0;
        const int fr = t.add<float>(32, false, [&] { return rope_freq(e++, 32); });
        const int ring = t.add<uint8_t>(2 * n * rb, true, [&] {   // (codes, then their groups' scales)
            const size_t at = (size_t) i++ % rb;
            const uint8_t c = (uint8_t) t.bits();
            return at >= (size_t) d ? (uint8_t) (100 + c % 24) : (c & 127) == 127 ? (uint8_t) 0 : c;
        });
        const int bak = t.add<uint8_t>(2 * (size_t) kWin * rb, true, [] { return (uint8_t) 0; });
        const int ext = t.add<uint16_t>((size_t) (2 * n + 2 * T) * d, true, [] { return (uint16_t) 0; });
        both("the window's KV rows", t, [&](int k) {
            if (!t.ok()) return;
            Finish f, fq;
            f.w = t.at<float>(w, k), f.rd = 64, f.freqs = t.at<float>(fr, k), f.pos = 1021, f.quant = 1;
            f.dst = t.at<uint16_t>(ext, k) + (size_t) n * d, f.dst_stride = d;
            fq.rd = 64, fq.freqs = f.freqs, fq.pos = 1021, fq.vpp = vpp, fq.quant = 1;
            (void) kv_rows(t.at<uint8_t>(ring, k), t.at<uint16_t>(ext, k), 1021, n, d, t.at<float>(x, k), T, d, d, f,
                           t.at<uint8_t>(bak, k), s, t.at<float>(q, k), T * vpp, d, &fq);
            RingRuns r;
            r.runs = 2;
            for (int c = 0; c < 2; ++c)
                r.ring[c] = t.at<uint8_t>(ring, k) + (size_t) c * n * rb, r.bak[c] = t.at<uint8_t>(bak, k) + (size_t) c * kWin * rb,
                r.p0[c] = c ? 60 : 2047, r.e0[c] = c * (n + T), r.T[c] = T;
            f.dst = t.at<uint16_t>(ext, k), f.pos = 0;
            (void) kv_rows_runs(r, n, d, t.at<float>(x, k), f, s);
        });
    }
    for (int R : {2, 4, 8, 16}) {
        if (!on.ok || !bad.empty()) break;
        constexpr int T = 6, d = 512;
        Twins t(s);
        const int kv = t.floats((size_t) T * d, 2.0f), sc = t.floats((size_t) T * d, 4.0f), w = t.floats(d, 1.0f),
                  k0 = t.floats((size_t) R * d, 2.0f, true), s0 = t.floats((size_t) R * d, 4.0f, true),
                  l = t.floats((size_t) T * d, 0.0f, true);
        both("the compressor", t, [&](int k) {
            if (!t.ok()) return;
            for (int p0 : {0, 5, 1022})
                compress_win(t.at<float>(kv, k), t.at<float>(sc, k), t.at<float>(k0, k), t.at<float>(s0, k), R, p0, T, d,
                             t.at<float>(w, k), 1e-20f, t.at<float>(l, k), s);
        });
    }
    if (!on.ok) bad = "no device", ran = false;
    const bool good = bad.empty() || !ran;   // (not checked is no reason for the general ones: ds4_kv_cpu_test proves the rest)
    g_tiers.store(good);
    if (!bad.empty()) err = "CUDA" + std::to_string(dev) + ", " + bad;
    return good;
}

// (the checks' packed compressed rows, and a full selection out of them: with the window's 128 rows, 640 over 16 splits
//  are 40 a split - three tiles of the FP16 kernels' 16, so a tile after the first raises a head's maximum)
constexpr int kCheckRows = 256, kCheckSel = 512;

bool direct_ring_check(int dev, cudaStream_t s, int heads, int sel_stride, const AttnScratch& scr, std::string& err) {
    const OnDevice on(dev);
    constexpr int n = 128, d = 512, kRows = kCheckRows;
    const size_t rb = kv_row_bytes(kKvFp8, d), cb = kv_row_bytes(kKvFp4, d);
    const float scale = 1.0f / std::sqrt((float) d);
    struct Case {
        int runs, T[2];
        long long p0[2];
        bool backup;
        int sel = 0;   // (the selected rows of every query; 0: some more a row)
    };
    // (a full ring, its end inside the window, a young one, one row without backups, two conversations; a full
    //  selection: 512 rows and the window's 128, several tiles a split)
    const Case cases[] = {{1, {1, 0}, {4096, 0}, false}, {1, {3, 0}, {1021, 0}, true}, {1, {6, 0}, {125, 0}, true},
                          {1, {2, 0}, {40, 0}, true},    {2, {3, 2}, {5000, 126}, true},
                          {1, {3, 0}, {4096, 0}, true, kCheckSel}, {2, {1, 1}, {4096, 1021}, true, kCheckSel}};
    int ran = 0;
    for (const Case& c : cases) {
        const int T = c.T[0] + c.T[1];
        if (!on.ok) break;
        if (c.runs == 1 ? !sparse_v2_takes(T, heads, &scr) : !sparse_v2_rows_takes(T, heads, scr)) continue;
        Twins t(s);
        const int x = t.floats((size_t) T * d, 3.0f, true), q = t.floats((size_t) T * heads * d, 0.6f), w = t.floats(d, 1.0f),
                  sink = t.floats((size_t) heads, 1.0f), out = t.floats((size_t) T * heads * d, 0.0f, true);
        int e = 0, i = 0, j = 0;
        const int fr = t.add<float>(32, false, [&] { return rope_freq(e++, 32); });
        // (values to about 4: scores close enough that every row of the window has its part in the output)
        const int ring = t.add<uint8_t>(2 * n * rb, true, [&] {
            const size_t at = (size_t) i++ % rb;
            const uint8_t v = (uint8_t) t.bits();
            return at >= (size_t) d ? (uint8_t) (112 + v % 9) : (v & 127) == 127 ? (uint8_t) 0 : v;
        });
        const int bak = t.add<uint8_t>(2 * (size_t) kWin * rb, true, [] { return (uint8_t) 0; });
        const int ext = t.add<uint16_t>((size_t) (2 * n + T) * d, false, [] { return (uint16_t) 0; });
        const int ckv = t.add<uint8_t>((size_t) kRows * cb, false, [&] {
            const size_t at = (size_t) j++ % cb;
            const uint8_t v = (uint8_t) t.bits();
            return at >= (size_t) d / 2 ? (uint8_t) (0x28 + v % 12) : v;   // (E4M3: 0.25 .. 0.7)
        });
        const int sel = t.add<int>((size_t) T * sel_stride, false, [&] { return (int) (t.bits() % (uint32_t) kRows); });
        for (int k = 0; k < 2 && t.ok(); ++k) {   // (0: the window buffer, 1: the rings)
            AttnRows a{};
            AttnCkv ck;
            RingRuns r;
            RingWin rw;
            r.runs = c.runs, rw.n = n;
            for (int u = 0, row = 0; u < c.runs; ++u) {
                r.ring[u] = t.at<uint8_t>(ring, k) + (size_t) u * n * rb;
                r.bak[u] = c.backup ? t.at<uint8_t>(bak, k) + (size_t) u * kWin * rb : nullptr;
                r.p0[u] = c.p0[u], r.T[u] = c.T[u], r.e0[u] = u * n + row;
                for (int v = 0; v < c.T[u]; ++v, ++row) {
                    const int first = (int) std::max<long long>(n - c.p0[u], v + 1);
                    a.win0[row] = (k ? 0 : r.e0[u]) + first;
                    a.nwin[row] = n + v - first + 1;
                    a.nsel[row] = std::min(sel_stride, c.sel > 0 ? c.sel : 32 * row + 7);
                    ck.ckv[row] = t.at<uint8_t>(ckv, k);
                    rw.ring[row] = r.ring[u], rw.bak[row] = r.bak[u], rw.at[row] = (int) (c.p0[u] % n), rw.rep[row] = c.T[u];
                }
            }
            Finish f;
            f.w = t.at<float>(w, k), f.rd = 64, f.freqs = t.at<float>(fr, k), f.quant = 1, f.dst_stride = d;
            float* const qk = t.at<float>(q, k);
            uint16_t* const ek = t.at<uint16_t>(ext, k);
            bool took;
            if (c.runs == 1) {
                f.pos = (int) c.p0[0], f.dst = ek + (size_t) n * d;
                took = kv_rows(r.ring[0], ek, c.p0[0], n, d, t.at<float>(x, k), T, d, d, f, r.bak[0], s, nullptr, 0, 0, nullptr,
                               k == 1);
                took = took && v2_launch(qk, ek, ck.ckv[0], t.at<int>(sel, k), sel_stride, a, t.at<float>(sink, k), heads, d, T,
                                         scale, t.at<float>(out, k), s, &scr, nullptr, nullptr, k ? &rw : nullptr);
            } else {
                f.dst = ek;
                took = kv_rows_runs(r, n, d, t.at<float>(x, k), f, s, k == 1);
                took = took && sparse_attn_v2_rows(qk, ek, ck, t.at<int>(sel, k), sel_stride, a, t.at<float>(sink, k), heads, d,
                                                   T, scale, t.at<float>(out, k), s, scr, k ? &rw : nullptr);
            }
            if (!took) {
                err = "CUDA" + std::to_string(dev) + ": the kernels for " + std::to_string(d) + " values are off, or a launch was refused";
                return false;
            }
        }
        if (!t.same()) {
            err = "CUDA" + std::to_string(dev) + ", " + std::to_string(T) + " rows from position " + std::to_string(c.p0[0]) +
                  (t.ok() ? ": other bits" : ": no memory, or a call failed");
            return false;
        }
        ++ran;
    }
    if (ran == 0) err = "CUDA" + std::to_string(dev) + (on.ok ? ": sparse v2 takes no window here" : ": no device");
    return ran > 0;
}

bool ar2_one_check(const int devs[2], const cudaStream_t s[2], int blocks, std::string& err) {
    constexpr int D = 5120, hc = 4, kSlots = 4, kMaxT = 6;
    // (rows and words of its own: the group's sequence numbers stay as they are)
    ArGroup a;
    a.nm = 2, a.slots = kSlots, a.stride = (size_t) kMaxT * D, a.ar2 = 2;
    const size_t words = (size_t) 2 * kSlots * kAr2Blocks * 16;
    void *rows = nullptr, *flags = nullptr;
    const unsigned how = cudaHostAllocMapped | cudaHostAllocPortable;
    bool ok = cudaHostAlloc(&rows, 2 * kSlots * a.stride * sizeof(float), how) == cudaSuccess &&
              cudaHostAlloc(&flags, words * sizeof(unsigned), how) == cudaSuccess;
    if (ok) std::memset(flags, 0, words * sizeof(unsigned));
    a.data = static_cast<float*>(rows), a.pflags = static_cast<unsigned*>(flags);
    const int was = g_ar2_one.load();
    std::atomic<int> met{0};
    std::atomic<bool> go{true};
    // one member, a thread each: the same windows by ar2_kernel (side 0), then by ar2_one_kernel (side 1), plain and fused
    const auto member = [&](int m) {
        const OnDevice on(devs[m]);
        int mine = 0;
        const auto meet = [&] {   // (both members here)
            met.fetch_add(1);
            for (++mine; met.load() < 2 * mine;) std::this_thread::yield();
        };
        Twins t(s[m]);
        for (int k = 0; k < m; ++k) (void) t.floats(977, 1.0f);   // (the members' rows differ)
        struct Win { int T, x, out; };
        std::vector<Win> wins;
        for (int T : {1, 3, kMaxT})
            for (int post = 0; post < 2; ++post)
                wins.push_back({T, t.floats((size_t) T * D, 30.0f, true), post ? t.floats((size_t) T * hc * D, 0.0f, true) : -1});
        const int res = t.floats((size_t) kMaxT * hc * D, 3.0f), post = t.floats((size_t) kMaxT * 8, 1.0f),
                  comb = t.floats((size_t) kMaxT * 64, 1.0f), cnt = t.add<unsigned>(kArCntWords, false, [] { return 0u; });
        cudaFuncAttributes fa;   // (the kernels' code on the device before one of them waits there)
        if (!on.ok || !t.ok() || cudaFuncGetAttributes(&fa, ar2_kernel<true, true>) != cudaSuccess ||
            cudaFuncGetAttributes(&fa, ar2_kernel<true, false>) != cudaSuccess ||
            cudaFuncGetAttributes(&fa, ar2_one_kernel<true>) != cudaSuccess ||
            cudaFuncGetAttributes(&fa, ar2_one_kernel<false>) != cudaSuccess || cudaStreamSynchronize(s[m]) != cudaSuccess)
            go.store(false);
        meet();
        if (!go.load()) return;   // (both or none: a member alone would wait for ever)
        unsigned seq = 0;
        for (int k = 0; k < 2; ++k) {
            meet();
            if (m == 0) g_ar2_one.store(k ? blocks : 0);
            meet();
            for (const Win& w : wins) {
                HcPost hp;
                if (w.out >= 0)
                    hp.res = t.at<float>(res, k), hp.post = t.at<float>(post, k), hp.comb = t.at<float>(comb, k), hp.dim = D,
                    hp.hc = hc, hp.out = t.at<float>(w.out, k);
                float* const x = t.at<float>(w.x, k);
                unsigned* const c = t.at<unsigned>(cnt, k);
                ++seq;
                if (w.out >= 0) ar2_launch<true>(x, w.T * D / 4, a, m, seq, c, s[m], 0, hp);
                else ar2_launch<false>(x, w.T * D / 4, a, m, seq, c, s[m], 0, hp);
            }
        }
        // (words that never come must not hold a GPU for ever: after three seconds the host writes them)
        const auto t0 = std::chrono::steady_clock::now();
        while (cudaStreamQuery(s[m]) == cudaErrorNotReady) {
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(3)) {
                go.store(false);
                for (unsigned q = 1; q <= seq; ++q) {
                    for (size_t i = 0; i < words; i += 16) *(volatile unsigned*) (a.pflags + i) = (q << 12) + 4095u;
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            }
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        if (!t.same()) go.store(false);
        meet();   // (the other member's stream is done with the rows and words too)
    };
    if (ok) {
        std::thread other(member, 1);
        member(0);
        other.join();
        ok = go.load();
    }
    g_ar2_one.store(was);
    if (rows != nullptr) cudaFreeHost(rows);
    if (flags != nullptr) cudaFreeHost(flags);
    (void) cudaGetLastError();
    if (!ok) err = "not ar2_kernel's sums (or no memory for the check)";
    return ok;
}

// (TLLX_LIVE_pub_fold=2) route_pair's launch that publishes and groups against the three launches it stands for: random
// windows of 2 .. kWin rows with shared, unheld and no picks - the picks, weights, plan, the request and every group
// array byte for byte, the arrival count zero again after.  Every fill and upload goes in on s itself (Twins): the
// engine's streams are non-blocking and wait for nothing on the null stream, where cudaMemset and an upload out of
// pageable memory return before they are done - with those the first launch's picks could end up under the fill
bool route_group_check(int dev, cudaStream_t s, int dim, float route_scale, unsigned* pub_cnt, GroupLaunch group, std::string& err,
                       bool noreq) {
    const OnDevice on(dev);
    constexpr int n = 256, k = 6;
    constexpr size_t kEnt = (size_t) kWin * kPicks;
    const int was = g_route_pub_fold.load(std::memory_order_relaxed);
    struct Back {
        int was;
        ~Back() { route_pub_fold_set(was); }
    } back{was};
    err.clear();
    if (!on.ok) return err = "CUDA" + std::to_string(dev) + ": no device", false;
    for (int run = 0; run < 12; ++run) {
        Twins t(s, 0x2545f491u + 77u * (unsigned) run);
        const int T = run % 6 == 5 ? kWin : 2 + (int) (t.bits() % (unsigned) (kWin - 1));
        const std::string at = "CUDA" + std::to_string(dev) + ", window " + std::to_string(run) + " (" + std::to_string(T) + " rows): ";
        // (scores on a coarse grid: ties; rows that share picks: another row's logits, some of them moved)
        const auto score = [&] { return (float) (int) (t.bits() % 2001u) / 250.0f - 4.0f; };
        std::vector<float> lg((size_t) kWin * 1024);
        for (float& v : lg) v = score();
        for (int q = 1; q < T; ++q)
            if (t.bits() % 3 != 0)
                for (int i = 0; i < n; ++i)
                    if (t.bits() % 64 != 0) lg[(size_t) q * 1024 + i] = lg[(size_t) (q - 1) * 1024 + i];
        size_t e = 0, v = 0;
        const int logits = t.add<float>(lg.size(), false, [&] { return lg[e++]; });
        const int bias = t.add<float>(1024, false, score), x = t.floats((size_t) kWin * dim, 1.0f);
        const int vram = t.add<unsigned long long>((size_t) n, false, [&] {
            const unsigned long long p = 0x100000ull + 4096ull * v++;
            return run % 6 == 4 || t.bits() % 5 == 0 ? 0ull : p;
        });
        const auto none = [] { return (int) 0xA5A5A5A5; };
        const auto none8 = [] { return 0xA5A5A5A5A5A5A5A5ull; };
        const char* const names[] = {"the picks", "the weights", "the plan", "the groups' experts", "the groups' starts",
                                     "the groups' entries", "the groups' count", "the request"};
        const int out[8] = {t.add<int>(kEnt, true, none), t.add<int>(kEnt, true, none), t.add<unsigned long long>(kEnt, true, none8),
                            t.add<unsigned long long>(kEnt, true, none8), t.add<int>(kEnt + 1, true, none), t.add<int>(kEnt, true, none),
                            t.add<int>(1, true, none), t.add<int>(sizeof(Req) / 4, !noreq, none)};
        if (!t.ok()) return err = at + "no memory, or a call failed", false;
        for (int b = 0; b < 2; ++b) {
            RoutePair a;
            a.logits = t.at<float>(logits, b), a.bias = t.at<float>(bias, b), a.n = n, a.k = k, a.route_scale = route_scale;
            a.vram = t.at<unsigned long long>(vram, b), a.x = t.at<float>(x, b), a.dim = dim;
            a.idx = t.at<int>(out[0], b), a.w = t.at<float>(out[1], b), a.plan_ptr = t.at<unsigned long long>(out[2], b);
            a.req = t.at<Req>(out[7], b), a.seq = 77u + (unsigned) run, a.T = T;
            RoutePair g = a;   // (the group arrays, for the grouping's own launch)
            g.grp_ptr = t.at<unsigned long long>(out[3], b), g.grp_start = t.at<int>(out[4], b);
            g.grp_ent = t.at<int>(out[5], b), g.n_groups = t.at<int>(out[6], b);
            if (b && noreq) g.req = nullptr;
            bool grouped = false;
            route_pub_fold_set(b ? 2 : -1);
            if (b) g.pub_cnt = pub_cnt;
            const bool ok = route_pair(b ? g : a, s, &grouped);
            route_pub_fold_set(was);
            if (!ok || grouped != (b == 1)) return err = at + "a launch was refused", false;
            if (b == 0) group(g, s);
        }
        int bad = -1;
        if (!t.same(&bad)) {
            err = at + (t.ok() ? "other bits" : "a call failed");
            for (int q = 0; q < 8 && t.ok(); ++q)
                if (out[q] == bad) err += std::string(" in ") + names[q];
            return false;
        }
        unsigned left = 1;
        if (cudaMemcpyAsync(&left, pub_cnt, 4, cudaMemcpyDeviceToHost, s) != cudaSuccess || cudaStreamSynchronize(s) != cudaSuccess)
            return err = at + "a call failed", false;
        if (left != 0) return err = at + "the arrival count is left at " + std::to_string(left), false;
    }
    return true;
}
// Compare the same queries as independent T=1 calls and as prefixes of
// three runs. The ext and ring views share the same writes and backups.
// Called between windows only, like the existing mode-vs-FP32 check.
static bool sparse_v2_batch_check(int dev, cudaStream_t s, int heads, int stride, const AttnScratch& scr,
                                  std::string& err, int mode) {
    struct Restore {
        int mode = g_sparse_v2_mode.load(), splits = g_v2_splits_live.load();
        bool pair = g_sparse_v2_pair.load();
        ~Restore() { sparse_v2_mode_set(mode); sparse_v2_splits_set(splits); sparse_v2_pair_set(pair); }
    } restore;
    sparse_v2_mode_set(mode);
    sparse_v2_splits_set(16);
    sparse_v2_pair_set(false);
    constexpr int kChk = 16;
    const std::string at = "CUDA" + std::to_string(dev) + " sparse v2 mode " + std::to_string(mode);
    if (!sparse_v2_rows_takes(kChk, heads, scr) || !scr.rows || stride < 1)
        return err = at + ": fixed 16 splits do not fit", false;

    constexpr int n = 128, d = 512, runs = 3;
    const size_t rb = kv_row_bytes(kKvFp8, d), cb = kv_row_bytes(kKvFp4, d), width = (size_t) heads * d;
    const float scale = 1.0f / std::sqrt((float) d);
    Twins t(s, 0xace15223u);
    const int x = t.floats(kChk * d, 0.6f), q = t.floats(kChk * width, 0.5f), sink = t.floats(heads, 1.0f);
    const int out = t.floats(kChk * width, 1.0f, true);
    size_t i = 0, j = 0;
    const int ring = t.add<uint8_t>(runs * n * rb, false, [&] {
        const size_t col = i++ % rb;
        const uint8_t v = (uint8_t) t.bits();
        return col >= d ? (uint8_t) (112 + v % 9) : (v & 127) == 127 ? (uint8_t) 0 : v;
    });
    const int bak = t.add<uint8_t>(kChk * rb, false, [] { return (uint8_t) 0; });
    const int ext = t.add<uint16_t>((runs * n + kChk) * d, false, [] { return (uint16_t) 0; });
    const int ckv = t.add<uint8_t>(runs * kCheckRows * cb, false, [&] {
        const size_t col = j++ % cb;
        const uint8_t v = (uint8_t) t.bits();
        return col >= d / 2 ? (uint8_t) (0x28 + v % 12) : v;
    });
    const int sel = t.add<int>((size_t) kChk * stride, false, [&] { return (int) (t.bits() % kCheckRows); });
    if (!t.ok()) return err = at + ": allocation failed", false;
    RingRuns rr{};
    RingWin rw{};
    AttnRows a{}, b{};
    AttnCkv ck{};
    rr.runs = runs;
    rw.n = n;
    constexpr int lengths[kChk] = {512, 0, 1, 63, 64, 65, 127, 128, 129, 255, 256, 257, 383, 384, 511, 512};
    for (int u = 0, r = 0; u < runs; ++u) {
        rr.p0[u] = u == 1 ? 17 : 1021 + u;
        rr.e0[u] = u * n + r;
        rr.T[u] = u == 2 ? 6 : 5;
        rr.ring[u] = t.at<uint8_t>(ring, 0) + u * n * rb;
        rr.bak[u] = t.at<uint8_t>(bak, 0) + r * rb;
        for (int v = 0; v < rr.T[u]; ++v, ++r) {
            b.win0[r] = std::max(n - (int) rr.p0[u], v + 1);
            a.win0[r] = rr.e0[u] + b.win0[r];
            a.nwin[r] = b.nwin[r] = n + v + 1 - b.win0[r];
            a.nsel[r] = b.nsel[r] = std::min(stride, lengths[r]);
            ck.ckv[r] = t.at<uint8_t>(ckv, 0) + u * kCheckRows * cb;
            rw.ring[r] = rr.ring[u], rw.bak[r] = rr.bak[u], rw.rep[r] = rr.T[u], rw.at[r] = (int) (rr.p0[u] % n);
        }
    }
    Finish f;
    f.quant = 1, f.dst_stride = d, f.dst = t.at<uint16_t>(ext, 0);
    if (!kv_rows_runs(rr, n, d, t.at<float>(x, 0), f, s)) return err = at + ": KV setup failed", false;
    const float *qp = t.at<float>(q, 0), *sp = t.at<float>(sink, 0);
    const int* sl = t.at<int>(sel, 0);
    for (int r = 0; r < kChk; ++r) {
        AttnRows one{};
        one.win0[0] = a.win0[r], one.nwin[0] = a.nwin[r], one.nsel[0] = a.nsel[r];
        if (!v2_launch(qp + r * width, f.dst, ck.ckv[r], sl + (size_t) r * stride, stride, one, sp, heads, d, 1,
                       scale, t.at<float>(out, 0) + r * width, s, &scr, nullptr, nullptr, nullptr))
            return err = at + ": reference refused", false;
    }
    // Descend so each already checked suffix remains equal. Poison both
    // partials and destination before every launch to expose skipped writes.
    for (int T = kChk; T >= 1; --T) {
        for (int kind = 0; kind < (mode >= 4 ? 4 : 2); ++kind) {
#if defined(DS4_CUDA_CPU)
            // Bound WMMA emulation time: both layouts at the extremes and
            // the first multi-user row, alternating layouts at other widths.
            if (T != kChk && T != 6 && T != 1 && kind != (mode >= 4 ? 2 : 0) + (T & 1)) continue;
#endif
            const bool paired = kind >= 2, direct = kind & 1;
            sparse_v2_pair_set(paired);
            float* dst = t.at<float>(out, 1);
            const size_t part = (size_t) T * ((heads + 15) / 16) * 16 * kV2Slot;
            if (cudaMemsetAsync(scr.v2, 0xff, part * sizeof(float), s) != cudaSuccess ||
                cudaMemsetAsync(dst, 0xff, T * width * sizeof(float), s) != cudaSuccess)
                return err = at + ": fill failed", false;
            const AttnRows& ar = direct ? b : a;
            const RingWin* ring_view = direct ? &rw : nullptr;
            const bool took = T == 1 ?
                v2_launch(qp, f.dst, ck.ckv[0], sl, stride, ar, sp, heads, d, T, scale, dst, s, &scr, nullptr, nullptr, ring_view) :
                sparse_attn_v2_rows(qp, f.dst, ck, sl, stride, ar, sp, heads, d, T, scale, dst, s, scr, ring_view);
            if (!took || !t.same())
                return err = at + " T=" + std::to_string(T) + (paired ? " paired" : " baseline") +
                    (direct ? " ring" : " buffer") + (!took || !t.ok() ? ": launch or copy failed" : ": other bits than solo"), false;
        }
    }
    return true;
}

// The mode sparse v2 is set to (2 and up) against mode 1's FP32, on large logits, positive attention sinks and a ring
// row of a scale that overflows FP16: out of the window buffer and out of the rings, a few selected rows and a full
// selection.  true: within the mode's tolerance, or mode 1, or no window here takes sparse v2
bool sparse_v2_check(int dev, cudaStream_t s, int heads, int sel_stride, const AttnScratch& scr, std::string& err, bool pair) {
    const OnDevice on(dev);
    err.clear();
    if (!on.ok) return err = "CUDA" + std::to_string(dev) + ": no device", false;
    if (pair) return sparse_v2_batch_check(dev, s, heads, sel_stride, scr, err, 4) &&
                     sparse_v2_batch_check(dev, s, heads, sel_stride, scr, err, 5);
    constexpr int n = 128, d = 512, kRows = kCheckRows, T = 3;
    constexpr long long p0 = 1021;
    const size_t rb = kv_row_bytes(kKvFp8, d), cb = kv_row_bytes(kKvFp4, d);
    const float scale = 1.0f / std::sqrt((float) d);
    const int orig_mode = g_sparse_v2_mode.load(std::memory_order_relaxed);
    if (orig_mode < 2 || !sparse_v2_takes(T, heads, &scr)) return true;
    struct ModeRestore {
        int m;
        ~ModeRestore() { g_sparse_v2_mode.store(m, std::memory_order_relaxed); }
    } restore{orig_mode};
    for (int form = 0; form < 4; ++form) {
        const bool ring = form & 1, full = form & 2;
        Twins t(s, 0x9e3779b9u);
        const int x = t.floats((size_t) T * d, 3.0f, false), q = t.floats((size_t) T * heads * d, 1.5f),
                  w = t.floats(d, 1.0f), out = t.floats((size_t) T * heads * d, 0.0f, true);
        const int sink = t.add<float>((size_t) heads, false, [&] { return 10.0f + 4.0f * t.noise(1.0f); });
        int e = 0, i = 0, j = 0;
        const int fr = t.add<float>(32, false, [&] { return rope_freq(e++, 32); });
        const int rows = t.add<uint8_t>((size_t) n * rb, false, [&] {
            const int idx = i++;
            const size_t row = (size_t) idx / rb, at = (size_t) idx % rb;
            const uint8_t v = (uint8_t) t.bits();
            // Row 17 exercises UE8M0 scale 139 with zero/tiny E4M3 codes (finite in FP32/FP16, NaN if kh overflows FP16).
            if (row == 17) return at >= (size_t) d ? (uint8_t) 139 : (at & 3) == 0 ? (uint8_t) 0x00 : (uint8_t) 0x08;
            return at >= (size_t) d ? (uint8_t) (112 + v % 9) : (v & 127) == 127 ? (uint8_t) 0 : v;
        });
        const int bak = t.add<uint8_t>((size_t) kWin * rb, false, [] { return (uint8_t) 0; });
        const int ext = t.add<uint16_t>((size_t) (n + T) * d, false, [] { return (uint16_t) 0; });
        const int ckv = t.add<uint8_t>((size_t) kRows * cb, false, [&] {
            const size_t at = (size_t) j++ % cb;
            const uint8_t v = (uint8_t) t.bits();
            return at >= (size_t) d / 2 ? (uint8_t) (0x28 + v % 12) : v;
        });
        const int sel = t.add<int>((size_t) T * sel_stride, false, [&] { return (int) (t.bits() % (uint32_t) kRows); });
        for (int k = 0; k < 2 && t.ok(); ++k) {
            AttnRows a{};
            RingWin rw;
            rw.n = n;
            for (int v = 0; v < T; ++v) {
                const int first = (int) std::max<long long>(n - p0, v + 1);
                a.win0[v] = first;
                a.nwin[v] = n + v - first + 1;
                a.nsel[v] = std::min(sel_stride, full ? kCheckSel : 32 * v + 16);
                rw.ring[v] = t.at<uint8_t>(rows, k);
                rw.bak[v] = t.at<uint8_t>(bak, k);
                rw.at[v] = (int) (p0 % n);
                rw.rep[v] = T;
            }
            Finish f;
            f.w = t.at<float>(w, k), f.rd = 64, f.freqs = t.at<float>(fr, k), f.quant = 1, f.dst_stride = d;
            f.pos = (int) p0, f.dst = t.at<uint16_t>(ext, k) + (size_t) n * d;
            g_sparse_v2_mode.store(k == 0 ? 1 : orig_mode, std::memory_order_relaxed);
            bool took = kv_rows(t.at<uint8_t>(rows, k), t.at<uint16_t>(ext, k), p0, n, d, t.at<float>(x, k), T, d, d, f,
                                t.at<uint8_t>(bak, k), s, nullptr, 0, 0, nullptr, k == 1 && ring);
            took = took && v2_launch(t.at<float>(q, k), t.at<uint16_t>(ext, k), t.at<uint8_t>(ckv, k), t.at<int>(sel, k),
                                     sel_stride, a, t.at<float>(sink, k), heads, d, T, scale, t.at<float>(out, k), s, &scr,
                                     nullptr, nullptr, k && ring ? &rw : nullptr);
            if (!took) {
                err = "CUDA" + std::to_string(dev) + ": sparse v2 mode " + std::to_string(orig_mode) + " FP32 parity launch failed";
                return false;
            }
        }
        const size_t n_out = (size_t) T * heads * d;
        std::vector<float> ref(n_out), got(n_out);
        if (!t.ok() ||
            cudaMemcpyAsync(ref.data(), t.at<float>(out, 0), n_out * sizeof(float), cudaMemcpyDeviceToHost, s) != cudaSuccess ||
            cudaMemcpyAsync(got.data(), t.at<float>(out, 1), n_out * sizeof(float), cudaMemcpyDeviceToHost, s) != cudaSuccess ||
            cudaStreamSynchronize(s) != cudaSuccess) {
            err = "CUDA" + std::to_string(dev) + ": sparse v2 mode " + std::to_string(orig_mode) + " FP32 parity copy failed";
            return false;
        }
        float max_abs = 0.0f, max_ref = 0.0f;
        bool finite = true;
        for (size_t idx = 0; idx < n_out; ++idx) {
            if (!std::isfinite(got[idx]) || !std::isfinite(ref[idx])) {
                finite = false;
                break;
            }
            max_abs = std::max(max_abs, std::fabs(got[idx] - ref[idx]));
            max_ref = std::max(max_ref, std::fabs(ref[idx]));
        }
        const float rel_tol = orig_mode == 2 ? 1e-4f : orig_mode == 3 ? 2e-3f : 2.5e-2f;
        const float tol = rel_tol * std::max(1.0f, max_ref);
        if (!finite || max_abs > tol) {
            err = "CUDA" + std::to_string(dev) + " sparse v2 mode " + std::to_string(orig_mode) +
                  (ring ? ", the rings" : ", the window buffer") + (full ? ", a full selection" : "") + " vs FP32 ref: " + (finite ? ("max_abs=" + std::to_string(max_abs) + " > tol=" + std::to_string(tol)) : "non-finite output");
            return false;
        }
    }
    return true;
}

// TLLX_LIVE_index_v7=3 before it is used: every FP4 codeword's four values against E2M1's definition, then its scores
// against mode 2's bit for bit and against the FP32 kernel's (never the mode that is switched on)
bool index_v7_check(int dev, cudaStream_t s, std::string& err) {
    const OnDevice on(dev);
    const std::string at = "CUDA" + std::to_string(dev);
    err.clear();
    if (!on.ok) return err = at + ": no device", false;
    constexpr int kCodes = 65536, T = 3, heads = 32, hd = 128, n = 300, blk = 8, kCand = 24, kKeys = 400;
    Twins t(s);
    const int codes = t.add<uint32_t>(kCodes, false, [] { return 0xdeadbeefu; });
    // (a query head's 32 values as its finish leaves them: E2M1 values, times a power of two; a zero group now and then)
    int i = 0;
    float ks = 1.0f;
    const auto e2m1 = [&](uint32_t c) {
        constexpr float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
        return c & 8u ? -mag[c & 7u] : mag[c & 7u];
    };
    const int q = t.add<float>((size_t) T * heads * hd, false, [&] {
        if (i++ % 32 == 0) ks = t.bits() % 23 == 0 ? 0.0f : std::ldexp(1.0f, (int) (t.bits() % 9u) - 6);
        return e2m1(t.bits() & 15u) * ks;
    });
    const int w = t.add<float>((size_t) T * 64, false, [&] { return 0.01f + std::fabs(t.noise(0.05f)); });
    constexpr size_t kb = kv_row_bytes(kKvFp4p, hd);
    size_t j = 0;
    const int keys = t.add<uint8_t>((size_t) kKeys * kb, false, [&] {   // (codes, then a scale a group; one never written)
        const size_t o = j++ % kb;
        const uint32_t r = t.bits();
        return (uint8_t) (o < (size_t) hd / 2 ? r : r % 31 == 0 ? 0u : 120u + r % 14u);
    });
    const int cand = t.add<int>((size_t) T * kCand, false, [&] { return (int) (t.bits() % (uint32_t) (kKeys / blk)); });
    const int out = t.floats((size_t) 2 * T * n, 0.0f, true), ref = t.floats((size_t) 2 * T * n, 0.0f);
    if (!t.ok()) return err = at + ": no memory for the check, or a call failed", false;
    pdl_launch(index_codes_kernel, kCodes / kThreads, kThreads, 0, s, t.at<uint32_t>(codes, 0));
    const float *qk = t.at<float>(q, 0), *wk = t.at<float>(w, 0);
    const uint8_t* const kk = t.at<uint8_t>(keys, 0);
    for (int c = 0; c < 2; ++c) {   // (all positions, then candidate blocks; the queries see different lengths)
        Rows lim;
        for (int r = 0; r < T; ++r) lim.n[r] = c ? kKeys - 30 * r : n - 77 * r, lim.k[r] = kCand - 7 * r;
        const int* const cd = c ? t.at<int>(cand, 0) : nullptr;
        const int m = c ? kCand * blk : n, st = c ? kCand : 0;
        const size_t to = (size_t) c * T * n;
        const dim3 grid(cdiv(m, 128), T);
        pdl_launch(index_score_dp4a_v7_kernel, grid, 128, 0, s, qk, wk, kk, m, cd, st, blk, lim, t.at<float>(out, 0) + to, n, (const IndexQ8*) nullptr);
        pdl_launch(index_score_dp4a_v7_3_kernel, grid, 128, 0, s, qk, wk, kk, m, cd, st, blk, lim, t.at<float>(out, 1) + to, n, (const IndexQ8*) nullptr);
        index_score_ref(qk, wk, kk, heads, T, m, cd, st, blk, lim, t.at<float>(ref, 0) + to, n, s);
    }
    std::vector<uint32_t> got(kCodes);
    std::vector<float> a((size_t) 2 * T * n), b(a.size());
    if (cudaMemcpyAsync(got.data(), t.at<uint32_t>(codes, 0), kCodes * sizeof(uint32_t), cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaMemcpyAsync(a.data(), t.at<float>(out, 1), a.size() * sizeof(float), cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaMemcpyAsync(b.data(), t.at<float>(ref, 0), b.size() * sizeof(float), cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaStreamSynchronize(s) != cudaSuccess)
        return err = at + ": a launch or a copy failed", false;
    int off = 0;
    for (uint32_t hw = 0; hw < (uint32_t) kCodes; ++hw) {
        uint32_t want = 0;
        for (int k = 0; k < 4; ++k) want |= (uint32_t) (uint8_t) (int8_t) (2.0f * e2m1(hw >> (4 * k) & 15u)) << (8 * k);
        off += got[hw] != want;
    }
    if (off > 0) return err = at + ": " + std::to_string(off) + " of 65536 codewords decoded wrong", false;
    if (!t.same()) return err = at + (t.ok() ? ": other bits than mode 2's" : ": a call failed"), false;
    for (size_t r = 0; r < (size_t) 2 * T; ++r) {
        float most = 0.0f, worst = 0.0f;
        for (size_t k = r * n; k < (r + 1) * n; ++k) {
            if (std::isfinite(a[k]) != std::isfinite(b[k])) return err = at + ": other positions than the FP32 kernel's", false;
            if (std::isfinite(b[k])) most = std::max(most, std::fabs(b[k])), worst = std::max(worst, std::fabs(a[k] - b[k]));
        }
        if (!(worst <= 1e-5f * most)) return err = at + ": " + std::to_string(worst) + " off the FP32 kernel's scores of " + std::to_string(most), false;
    }
    return true;
}
// Each row against a separate, untiled launch. This also checks the grouping
// of KeyRows, the output padding, generated lengths, and the last partial tile.
bool index_v7_wide_check(int dev, cudaStream_t s, std::string& err, int mode) {
    const OnDevice on(dev);
    const std::string at = "CUDA" + std::to_string(dev) + " wide " + std::to_string(mode);
    err.clear();
    if (!on.ok) return err = at + ": no device", false;
    constexpr int blk = 32, heads = 32, hd = 128;
    constexpr size_t kb = kv_row_bytes(kKvFp4p, hd);
    struct Case { int T, keys, blocks; };
    const Case cases[] = {{6, 259, 0}, {6, 259, 8}, {19, 389, 0}, {21, 389, 12}, {7, 257, 0}, {10, 99315, 11},
                          {10, 99315, 0}, {17, 99315, 0}, {10, 99315, 3104}};
    for (const Case& c : cases) {
        const int T = c.T, n = c.blocks ? c.blocks * blk : c.keys;
        const int st = c.blocks + 3, os = n + 37;
        const bool prefill = T > 16;
        Twins t(s, 0x51a7b3c9u);
        // Unrounded queries exercise real FP32 rounding boundaries, including
        // close scores that passed the previous relative tolerance check.
        const int q = t.floats((size_t) T * heads * hd, 1.5f), w = t.floats((size_t) T * 64, 0.05f);
        size_t j = 0;
        const int keys = t.add<uint8_t>((size_t) (prefill ? 1 : 2) * c.keys * kb, false, [&] {
            const size_t o = j++ % kb;
            const uint32_t r = t.bits();
            return (uint8_t) (o < hd / 2 ? r : r % 31 == 0 ? 0u : 120u + r % 14u);
        });
        int idx = 0;
        const int cand = t.add<int>((size_t) T * st, false, [&] {
            const int r = idx / st, col = idx++ % st, nb = cdiv(c.keys, blk);
            return col == 0 ? nb - 1 : (col * 7 + r / 2) % nb;
        });
        const int output = t.floats((size_t) T * os, 3.0f, true);
        const int packed = t.floats((size_t) T * sizeof(IndexQ8) / sizeof(float), 0.0f);
        if (!t.ok()) return err = at + ": no memory for check", false;
        const auto* kk = t.at<uint8_t>(keys, 0);
        const float *qk = t.at<float>(q, 0), *wk = t.at<float>(w, 0);
        const int* cd = c.blocks ? t.at<int>(cand, 0) : nullptr;
        KeyRows kr{};
        Rows lim{};
        if (prefill) {
            lim.gen = cd ? 2 : 1;
            lim.R = 4, lim.p0 = (long long) c.keys * lim.R - T;
            lim.blk = blk, lim.kcap = 64, lim.ccap = c.blocks;
        } else {
            for (int r = 0; r < T; ++r) {
                kr.p[r] = kk + (T != 6 && r >= 5 ? (size_t) c.keys * kb : 0);
                lim.n[r] = T == 6 ? c.keys - 5 + r : r == 1 ? 0 : c.keys - (r * 13) % 97;
                lim.k[r] = cd ? c.blocks - r % 4 : 64;
            }
        }
        for (int r = 0; r < T; ++r) {
            Rows one = lim;
            if (prefill) one.p0 += r;
            else one.n[0] = lim.n[r], one.k[0] = lim.k[r];
            const uint8_t* base = prefill ? kk : (const uint8_t*) kr.p[r];
            const float* qr = qk + (size_t) r * heads * hd;
            const float* wr = wk + (size_t) r * 64;
            const int* cr = cd ? cd + (size_t) r * st : nullptr;
            float* dst = t.at<float>(output, 0) + (size_t) r * os;
            if (mode == 2)
                pdl_launch(index_score_dp4a_v7_kernel, cdiv(n, 128), 128, 0, s, qr, wr, base, n, cr, st, blk, one, dst, os, (const IndexQ8*) nullptr);
            else index_score_ref(qr, wr, base, heads, 1, n, cr, st, blk, one, dst, os, s);
        }
        index_score_wide(mode, qk, wk, prefill || T == 6 ? kk : nullptr, kr, T, n, cd, st, blk, lim,
                         t.at<float>(output, 1), os, s, t.at<IndexQ8>(packed, 0));
        if (!t.same()) return err = at + " T=" + std::to_string(T) + " n=" + std::to_string(n) +
            (cd ? " candidates" : " plain") + (t.ok() ? ": other score bits" : ": launch or copy failed"), false;
    }
    return true;
}
// cpu-test]
#else
bool tiers_check(int, cudaStream_t, std::string&) { return true; }
bool sparse_v2_check(int, cudaStream_t, int, int, const AttnScratch&, std::string&, bool pair) { return !pair; }
bool index_v7_check(int, cudaStream_t, std::string& err) { return err = "CUDA only", false; }
bool index_v7_wide_check(int, cudaStream_t, std::string& err, int) { return err = "CUDA only", false; }
bool direct_ring_check(int, cudaStream_t, int, int, const AttnScratch&, std::string& err) { return err = "CUDA only", false; }
bool ar2_one_check(const int*, const cudaStream_t*, int, std::string& err) { return err = "CUDA only", false; }
bool route_group_check(int, cudaStream_t, int, float, unsigned*, GroupLaunch, std::string& err, bool) { return err = "CUDA only", false; }
#endif

// (Wave 6, TLLX_LIVE_fly_gpu=1) GPU-side FLy guard: 1 block of 1024 threads, exact max and rank count over V logits,
// double exp((lt - mx) / t) < min_p — 100% bit-identical to fly_guard_host, returning 1 int (4 B) instead of 517 KB D2H.
__global__ void __launch_bounds__(1024) fly_guard_kernel(const float* __restrict__ logits, int V, int tok,
                                                         float temperature, int topk, float min_p, int* __restrict__ out, bool fast) {
    pdl_wait();
    pdl_trigger();
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tok < 0 || tok >= V) {
        if (tid == 0) *out = 0;
        return;
    }
    float lt;
#if defined(__CUDACC__) && !defined(MAYA_USE_HIP) && !defined(DS4_CUDA_CPU)
    const auto* row = fast ? SparseHeadRow::view(logits, V) : nullptr;
    if (row) {
        __shared__ float guard;
        if (!tid) guard = __uint_as_float(0xffffffffu);
        __syncthreads();
        if (tid < 130 && row->id[tid] == tok) guard = row->score[tid];
        __syncthreads();
        lt = guard;
        logits = row->score;
        V = 130;
    } else
#endif
    lt = logits[tok];
    float mx = lt;
    int rank = 0;
    for (int i = tid; i < V; i += 1024) {
        const float v = logits[i];
        mx = fmaxf(mx, v);
        rank += (v > lt) ? 1 : 0;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        rank += __shfl_xor_sync(0xffffffffu, rank, o);
    }
    __shared__ float s_mx[32];
    __shared__ int s_rank[32];
    if (lane == 0) {
        s_mx[warp] = mx;
        s_rank[warp] = rank;
    }
    __syncthreads();
    if (warp == 0) {
        float wmx = s_mx[lane];
        int wrk = s_rank[lane];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            wmx = fmaxf(wmx, __shfl_xor_sync(0xffffffffu, wmx, o));
            wrk += __shfl_xor_sync(0xffffffffu, wrk, o);
        }
        if (lane == 0) {
            bool pass = !(topk > 0 && wrk >= topk);
            if (pass && min_p > 0.0f) {
                const float t = temperature > 0.0f ? temperature : 1.0f;
                if (exp((double) (lt - wmx) / (double) t) < (double) min_p) pass = false;
            }
            *out = pass ? 1 : 0;
        }
    }
}

void fly_guard_gpu(const float* logits, int V, int tok, float temperature, int topk, float min_p, int* out,
                   cudaStream_t s) {
    pdl_launch(fly_guard_kernel, 1, 1024, 0, s, logits, V, tok, temperature, topk, min_p, out,
               w15::get(w15::index_sampler_fast) != 0);
}

}  // namespace maya::ds4

