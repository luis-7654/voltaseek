// src/ds4/ds4_gguf.cu - a GGUF's BF16 matrices and MXFP4 experts on the device (see ds4_gguf.cuh).
#include "ds4_gguf.cuh"
#include "ds4_w15.hpp"
#include "ds4_twin_check.cuh"
#include "ds4_moe_skinny.hpp"
#include "ds4_pdl.cuh"
#include "ds4_step_trace.cuh"
#include "maya/kernels/lane_xor.hpp"   // warp sums in registers on RDNA

#include "ds4_iq.cuh"
#include "ds4_q6k_repack.hpp"   // (w3q6k: Q6_K_R views)
#include "ds4_numerics.cuh"
#include "ds4_par_exp.h"   // (DS4_LANE_PARITY: the CPU lane's MXFP4 rows reproduce this SwiGLU bit for bit)

#if !defined(MAYA_USE_HIP)
#include <cuda.h>   // (cuStreamWaitValue32's types: the function itself from the driver at run time, wait_entry)
#endif
#include <cuda_fp16.h>
#if !defined(MAYA_USE_HIP)
#include <mma.h>
#endif

#include <algorithm>
#include <cstdlib>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>
#include <thread>
#include <string>
#include <chrono>

namespace maya::ds4::gguf {
namespace {

std::atomic<int> g_errors{0};

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "ds4 gguf %s: %s\n", what, cudaGetErrorString(e));
        g_errors.fetch_add(1, std::memory_order_relaxed);
    }
}
void fail(const char* what) {
    std::fprintf(stderr, "ds4 gguf %s\n", what);
    g_errors.fetch_add(1, std::memory_order_relaxed);
}

constexpr int kWarps = 8, kThreads = kWarps * 32;
constexpr int kMaxEnt = 48;   // a group's entries in one pass (a window's tokens at most)
constexpr int kDs4MaxMvCols = 48;   // activations a GGUF mv job takes at most (Wave 20: 6-8 slots)

__device__ __forceinline__ float warp_sum(float v) {
#if defined(MAYA_USE_HIP) && defined(__gfx906__)
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x401f));
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x201f));
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x101f));
    v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x4e, 0xf, 0xf, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0xb1, 0xf, 0xf, false));
    return v;
#else   // (the shuffle's xor order 16, 8, 4, 2, 1; maya_lane_xor: in registers on RDNA, the same bits)
    v += maya_lane_xor<16>(v);
    v += maya_lane_xor<8>(v);
    v += maya_lane_xor<4>(v);
    v += maya_lane_xor<2>(v);
    v += maya_lane_xor<1>(v);
    return v;
#endif
}

// ---------------------------------------------------------------- BF16 matrices
struct BfJob {
    const void* w;
    size_t ld;          // values a row (BF16), bytes a row (MXFP4)
    const float* x;
    size_t xcs;
    float* y;
    size_t ycs;
    const float* bias;
    float alpha;
    int k, n, ncol;
    const int8_t* xq;   // (Q8_0: the activations rounded to int8, q8_quant's)
    const float* xd;
};
struct BfJobs {
    BfJob j[x3::kMaxMvJobs];
};

// grid (max rows / 8, jobs): a warp a row, each of its activations' dot in F32 - a lane 8 BF16 weights (16 bytes) and
// 8 activations a step (VEC), or one of each (rows or activations not 16-byte aligned)
template <int NC, bool VEC>
__global__ void __launch_bounds__(kThreads) bf16_mv_kernel(const BfJobs J) {
    pdl_wait();
    pdl_trigger();
    const BfJob& b = J.j[blockIdx.y];
    const int row = blockIdx.x * kWarps + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= b.n) return;
    const uint16_t* w = (const uint16_t*) b.w + (size_t) row * b.ld;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    if (VEC) {
        for (int i = lane * 8; i < b.k; i += 256) {
            const uint4 q = *(const uint4*) (w + i);
            const float wf[8] = {__uint_as_float(q.x << 16), __uint_as_float(q.x & 0xffff0000u),
                                 __uint_as_float(q.y << 16), __uint_as_float(q.y & 0xffff0000u),
                                 __uint_as_float(q.z << 16), __uint_as_float(q.z & 0xffff0000u),
                                 __uint_as_float(q.w << 16), __uint_as_float(q.w & 0xffff0000u)};
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (c < b.ncol) {
                    const float4* xp = (const float4*) (b.x + c * b.xcs + i);
                    const float4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
                    float a = acc[c];
                    a = fmaf(wf[0], x0.x, a);
                    a = fmaf(wf[1], x0.y, a);
                    a = fmaf(wf[2], x0.z, a);
                    a = fmaf(wf[3], x0.w, a);
                    a = fmaf(wf[4], x1.x, a);
                    a = fmaf(wf[5], x1.y, a);
                    a = fmaf(wf[6], x1.z, a);
                    a = fmaf(wf[7], x1.w, a);
                    acc[c] = a;
                }
        }
    } else {
        for (int i = lane; i < b.k; i += 32) {
            const float wf = __uint_as_float((uint32_t) w[i] << 16);
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (c < b.ncol) acc[c] = fmaf(wf, b.x[c * b.xcs + i], acc[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (c < b.ncol) {
            const float v = warp_sum(acc[c]);
            if (lane == 0) b.y[c * b.ycs + row] = b.alpha * v + (b.bias != nullptr ? b.bias[row] : 0.0f);
        }
}


// bf16_mv_kernel with R rows a warp (VEC only): grid (max rows / (8 R), jobs).  A step's activations - NC columns of 8
// floats a lane - are loaded once for the warp's R rows instead of once a row: with several columns the stock kernel
// moves ~32 NC bytes of activations for 16 of weights a lane a step.  Each (row, column) sum is bf16_mv_kernel's
// fmaf chain in the same order and its warp_sum, so the same bits (MAYA_DS4_BF16_ROWS, mv_launch)
// a weight row's 16 bytes streamed past the caches on NVIDIA (the activations stay in L1); a plain load on AMD
__device__ __forceinline__ uint4 bf_ldcs(const uint16_t* p) {
#if defined(MAYA_USE_HIP)
    return *(const uint4*) p;
#else
    return __ldcs((const uint4*) p);
#endif
}
template <int NC, int R>
__global__ void __launch_bounds__(kThreads) bf16_mv_rows_kernel(const BfJobs J) {
    pdl_wait();
    pdl_trigger();
    const BfJob& b = J.j[blockIdx.y];
    const int row0 = (blockIdx.x * kWarps + (threadIdx.x >> 5)) * R, lane = threadIdx.x & 31;
    if (row0 >= b.n) return;
    const int nr = min(R, b.n - row0);
    const uint16_t* w = (const uint16_t*) b.w + (size_t) row0 * b.ld;
    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;
    for (int i = lane * 8; i < b.k; i += 256) {
        uint4 q[R];
#pragma unroll
        for (int r = 0; r < R; ++r)
            if (r < nr) q[r] = bf_ldcs(w + (size_t) r * b.ld + i);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < b.ncol) {
                const float4* xp = (const float4*) (b.x + c * b.xcs + i);
                const float4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
#pragma unroll
                for (int r = 0; r < R; ++r)
                    if (r < nr) {
                        const float wf[8] = {__uint_as_float(q[r].x << 16), __uint_as_float(q[r].x & 0xffff0000u),
                                             __uint_as_float(q[r].y << 16), __uint_as_float(q[r].y & 0xffff0000u),
                                             __uint_as_float(q[r].z << 16), __uint_as_float(q[r].z & 0xffff0000u),
                                             __uint_as_float(q[r].w << 16), __uint_as_float(q[r].w & 0xffff0000u)};
                        float a = acc[r][c];
                        a = fmaf(wf[0], x0.x, a);
                        a = fmaf(wf[1], x0.y, a);
                        a = fmaf(wf[2], x0.z, a);
                        a = fmaf(wf[3], x0.w, a);
                        a = fmaf(wf[4], x1.x, a);
                        a = fmaf(wf[5], x1.y, a);
                        a = fmaf(wf[6], x1.z, a);
                        a = fmaf(wf[7], x1.w, a);
                        acc[r][c] = a;
                    }
            }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (r < nr && c < b.ncol) {
                const float v = warp_sum(acc[r][c]);
                if (lane == 0)
                    b.y[c * b.ycs + row0 + r] = b.alpha * v + (b.bias != nullptr ? b.bias[row0 + r] : 0.0f);
            }
}


// BF16 GEMVs of 3+ columns on the tensor cores (MAYA_DS4_BF16_TC=1, mv_launch): grid (max rows / 16, jobs), a CTA 16
// rows, its 8 warps on strided 64-wide chunks of k, their partial sums added in warp order.  Each FP32 activation is
// split into three BF16 parts (x = hi + mid + lo: FP32's 24 mantissa bits), so every BF16 x BF16 product is exact in
// FP32; mma.sync m16n8k16 sums a chunk's 64 products, and the chunk's sums join the running ones with FP32 rounding
// (the tensor cores' own adds are short).  The k order inside a chunk is the lanes' (any bijection works for a dot:
// the weights' and the activations' fragments take the same one) so a lane's weights are 32 contiguous bytes.
// Not bf16_mv_kernel's bits; its error against the exact sums is the same size (ds4_decode_bench).
// (mma.sync: sm_80+, CUDA; elsewhere the kernel is empty and never launched - bf16_tc_dev)
__device__ __forceinline__ void bf16x3_split(float u, float v, uint32_t& h, uint32_t& m, uint32_t& l) {
#if !defined(MAYA_USE_HIP) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
    const __nv_bfloat16 uh = __float2bfloat16_rn(u), vh = __float2bfloat16_rn(v);
    const float ur = u - __bfloat162float(uh), vr = v - __bfloat162float(vh);
    const __nv_bfloat16 um = __float2bfloat16_rn(ur), vm = __float2bfloat16_rn(vr);
    const __nv_bfloat16 ul = __float2bfloat16_rn(ur - __bfloat162float(um)),
                        vl = __float2bfloat16_rn(vr - __bfloat162float(vm));
    h = (uint32_t) __bfloat16_as_ushort(uh) | ((uint32_t) __bfloat16_as_ushort(vh) << 16);
    m = (uint32_t) __bfloat16_as_ushort(um) | ((uint32_t) __bfloat16_as_ushort(vm) << 16);
    l = (uint32_t) __bfloat16_as_ushort(ul) | ((uint32_t) __bfloat16_as_ushort(vl) << 16);
#endif
}
__device__ __forceinline__ void mma_bf16_16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                               uint32_t b0, uint32_t b1) {
#if !defined(MAYA_USE_HIP) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}
template <int NT>   // column tiles of 8: 1 (up to 8 columns) or 2 (up to 16)
__global__ void __launch_bounds__(256) bf16_tc_kernel(const BfJobs J) {
    pdl_wait();
    pdl_trigger();
#if !defined(MAYA_USE_HIP) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
    __shared__ float red[8][16][8 * NT];
    const BfJob& b = J.j[blockIdx.y];
    const int row0 = blockIdx.x * 16;
    if (row0 >= b.n) return;   // (the CTA's)
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
    const int ra = row0 + g, rb = row0 + g + 8;
    const bool oka = ra < b.n, okb = rb < b.n;
    const uint16_t* wa = (const uint16_t*) b.w + (size_t) min(ra, b.n - 1) * b.ld + 16 * c;
    const uint16_t* wb = (const uint16_t*) b.w + (size_t) min(rb, b.n - 1) * b.ld + 16 * c;
    float hi[NT][4], lo[NT][4];
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) hi[t][i] = lo[t][i] = 0.0f;
    for (int ch = wp; ch < b.k / 64; ch += 8) {
        const int k0 = ch * 64;
        uint4 A0 = make_uint4(0, 0, 0, 0), A1 = A0, B0 = A0, B1 = A0;
        if (oka) A0 = bf_ldcs(wa + k0), A1 = bf_ldcs(wa + k0 + 8);
        if (okb) B0 = bf_ldcs(wb + k0), B1 = bf_ldcs(wb + k0 + 8);
        const uint32_t ar[8] = {A0.x, A0.y, A0.z, A0.w, A1.x, A1.y, A1.z, A1.w};   // row g: k0 + 16c .. + 15
        const uint32_t br[8] = {B0.x, B0.y, B0.z, B0.w, B1.x, B1.y, B1.z, B1.w};   // row g + 8
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int col = t * 8 + g;
            float f[16];
            if (col < b.ncol) {
                const float4* xp = (const float4*) (b.x + (size_t) col * b.xcs + k0 + 16 * c);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float4 v = __ldg(xp + q);
                    f[4 * q] = v.x, f[4 * q + 1] = v.y, f[4 * q + 2] = v.z, f[4 * q + 3] = v.w;
                }
            } else {
#pragma unroll
                for (int q = 0; q < 16; ++q) f[q] = 0.0f;
            }
            float ch_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f}, ch_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int st = 0; st < 4; ++st) {   // slots (2c, 2c+1) <- elements 4st, +1; (2c+8, 2c+9) <- 4st+2, +3
                uint32_t h0, m0, l0, h1, m1, l1;
                bf16x3_split(f[4 * st], f[4 * st + 1], h0, m0, l0);
                bf16x3_split(f[4 * st + 2], f[4 * st + 3], h1, m1, l1);
                const uint32_t a0 = ar[2 * st], a1 = br[2 * st], a2 = ar[2 * st + 1], a3 = br[2 * st + 1];
                mma_bf16_16816(ch_hi, a0, a1, a2, a3, h0, h1);
                mma_bf16_16816(ch_lo, a0, a1, a2, a3, m0, m1);
                mma_bf16_16816(ch_lo, a0, a1, a2, a3, l0, l1);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) hi[t][i] += ch_hi[i], lo[t][i] += ch_lo[i];
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {   // (d0, d1: row g, columns 2c, 2c+1; d2, d3: row g + 8)
        red[wp][g][t * 8 + 2 * c] = hi[t][0] + lo[t][0];
        red[wp][g][t * 8 + 2 * c + 1] = hi[t][1] + lo[t][1];
        red[wp][g + 8][t * 8 + 2 * c] = hi[t][2] + lo[t][2];
        red[wp][g + 8][t * 8 + 2 * c + 1] = hi[t][3] + lo[t][3];
    }
    __syncthreads();
    for (int e = threadIdx.x; e < 16 * 8 * NT; e += 256) {
        const int r = e / (8 * NT), col = e % (8 * NT);
        if (row0 + r >= b.n || col >= b.ncol) continue;
        float v = 0.0f;
#pragma unroll
        for (int q = 0; q < 8; ++q) v += red[q][r][col];
        b.y[(size_t) col * b.ycs + row0 + r] = b.alpha * v + (b.bias != nullptr ? b.bias[row0 + r] : 0.0f);
    }
#endif
}

__global__ void __launch_bounds__(kThreads) q8_rows_kernel(const uint8_t* __restrict__ w, size_t ld, int k, int n,
                                                           uint16_t* __restrict__ dst, bool bf16) {
    pdl_wait();
    pdl_trigger();
    const int nb = k / 32;
    const int b = (int) blockIdx.x * kWarps + (int) (threadIdx.x >> 5), lane = (int) threadIdx.x & 31;
    if (b >= nb) return;
    for (int r = (int) blockIdx.y; r < n; r += (int) gridDim.y) {
        const uint8_t* p = w + (size_t) r * ld + (size_t) b * kQ8Bytes;
        const float d = __half2float(__ushort_as_half(*(const uint16_t*) p));
        const float v = d * (float) (int8_t) p[2 + lane];
        dst[(size_t) r * (size_t) k + (size_t) b * 32 + (size_t) lane] =
            bf16 ? maya::ds4::bf16_rn(v) : __half_as_ushort(__float2half_rn(v));
    }
}

__global__ void __launch_bounds__(kThreads) q8r_rows_kernel(const uint8_t* __restrict__ w, size_t ld, int k, int n,
                                                            uint16_t* __restrict__ dst, bool bf16) {
    pdl_wait();
    pdl_trigger();
    const int nb = k / 32;
    const int b = (int) blockIdx.x * kWarps + (int) (threadIdx.x >> 5), lane = (int) threadIdx.x & 31;
    if (b >= nb) return;
    for (int r = (int) blockIdx.y; r < n; r += (int) gridDim.y) {
        const uint8_t* row = w + (size_t) r * ld;
        const uint16_t* dp = reinterpret_cast<const uint16_t*>(row + (size_t) nb * 32);
        const float d = __half2float(__ushort_as_half(__ldg(dp + b)));
        const float v = d * (float) reinterpret_cast<const int8_t*>(row)[(size_t) b * 32 + (size_t) lane];
        dst[(size_t) r * (size_t) k + (size_t) b * 32 + (size_t) lane] =
            bf16 ? maya::ds4::bf16_rn(v) : __half_as_ushort(__float2half_rn(v));
    }
}

__global__ void __launch_bounds__(kThreads) bf16_rows_kernel(const uint16_t* __restrict__ w, size_t ld, int k, int n,
                                                             uint16_t* __restrict__ dst, bool bf16) {
    pdl_wait();
    pdl_trigger();
    const int c = (int) blockIdx.x * kThreads + (int) threadIdx.x;
    if (c >= k) return;
    for (int r = (int) blockIdx.y; r < n; r += (int) gridDim.y) {
        const uint16_t b = w[(size_t) r * ld + (size_t) c];
        dst[(size_t) r * (size_t) k + (size_t) c] =
            bf16 ? b : __half_as_ushort(__float2half_rn(__uint_as_float((uint32_t) b << 16)));
    }
}

// ---------------------------------------------------------------- MXFP4 experts
__device__ __forceinline__ float e8m0_half(uint32_t e) {   // 2^(e - 128), ggml's GGML_E8M0_TO_FP32_HALF
    return __uint_as_float(e < 2 ? 0x00200000u << e : (e - 1) << 23);
}
__device__ __forceinline__ void lut_init(float* lut) {
    if (threadIdx.x < 16) {
        const float v[8] = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f};
        lut[threadIdx.x] = threadIdx.x < 8 ? v[threadIdx.x] : -v[threadIdx.x - 8];
    }
}
// block p's 32 values, exactly (a code times a power of two)
__device__ __forceinline__ void mx_block(const uint8_t* __restrict__ p, const float* lut, float* w) {
    const float d = e8m0_half(p[0]);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint32_t q = p[1 + j];
        w[j] = lut[q & 15u] * d;
        w[j + 16] = lut[q >> 4] * d;
    }
}
__device__ __forceinline__ float swiglu(float gv, float uv, float limit) {
    if (limit > 0.0f) {
        gv = fminf(gv, limit);
        uv = fminf(fmaxf(uv, -limit), limit);
    }
    return __fmul_rn(__fdiv_rn(gv, __fadd_rn(1.0f, expf(-gv))), uv);
}
__device__ __forceinline__ float combine(const float* plan_w, const float* p, int k, const float* cpu_part, float sh) {
    float m = 0.0f;
    for (int i = 0; i < k; ++i) m = __fmaf_rn(plan_w[i], p[i], m);
    if (cpu_part != nullptr) m = __fadd_rn(m, *cpu_part);
    return __fadd_rn(m, sh);
}

// a Q8_0 block's 32 values, exactly (an FP16 scale times an int8; the block is only 2-byte aligned)
__device__ __forceinline__ void q8_block(const uint8_t* __restrict__ p, float* w) {
    const float d = __half2float(__ushort_as_half(*(const uint16_t*) p));
    const uint16_t* q = (const uint16_t*) (p + 2);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint16_t v = q[j];
        w[2 * j] = d * (float) (int8_t) (v & 0xff);
        w[2 * j + 1] = d * (float) (int8_t) (v >> 8);
    }
}

// ---- int8 activations (llama.cpp's MMVQ: its q8_1 blocks' rounding)
// rows of k F32 values (row r at x + r ldx; k % 32 == 0) -> q[r][k] int8 and d[r][k / 32] = max|x| / 127 per 32
// (a warp a 32-block: row r's block b)
template <bool PLANES = false>
__device__ __forceinline__ void q8_quant_block(const float* __restrict__ x, size_t ldx, int k, int8_t* __restrict__ q,
                                               float* __restrict__ d, int r, int b, int lane) {
    if (b * 32 >= k) return;
    const float v = x[(size_t) r * ldx + (size_t) b * 32 + lane];
    float am = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float sc = am / 127.0f;
    const int at = PLANES ? q6r::x_index(k, b, lane) : b * 32 + lane;
    q[(size_t) r * k + at] = (int8_t) (am > 0.0f ? __float2int_rn(v / sc) : 0);
    if (lane == 0) d[(size_t) r * (k / 32) + b] = sc;
}
__global__ void __launch_bounds__(kThreads) q8_quant_kernel(const float* __restrict__ x, size_t ldx, int k,
                                                            int8_t* __restrict__ q, float* __restrict__ d) {
    pdl_wait();
    pdl_trigger();
    q8_quant_block(x, ldx, k, q, d, blockIdx.y, blockIdx.x * kWarps + (threadIdx.x >> 5), threadIdx.x & 31);
}
void q8_quant(const float* x, size_t ldx, int rows, int k, int8_t* q, float* d, cudaStream_t s) {
    const dim3 grid((unsigned) ((k / 32 + kWarps - 1) / kWarps), (unsigned) rows);
    pdl_launch(q8_quant_kernel, grid, kThreads, 0, s, x, ldx, k, q, d);
}
// (DS4_Q8_BATCH) a mv call's int8 inputs in one launch: job z's rows as q8_quant_kernel rounds them, bit for bit -
// the same warp a 32-block; a job's blocks past its k and rows past its rows end at once
struct Q8Job {
    const float* x;
    size_t ldx;
    int8_t* q;
    float* d;
    int k, rows;
};
struct Q8Jobs {
    Q8Job j[x3::kMaxMvJobs];
};
template <bool PLANES>
__global__ void __launch_bounds__(kThreads) q8_quant_jobs_kernel(const Q8Jobs J) {
    pdl_wait();
    pdl_trigger();
    const Q8Job& a = J.j[blockIdx.z];
    if ((int) blockIdx.y >= a.rows) return;
    q8_quant_block<PLANES>(a.x, a.ldx, a.k, a.q, a.d, blockIdx.y, blockIdx.x * kWarps + (threadIdx.x >> 5), threadIdx.x & 31);
}
void q8_quant_jobs(const Q8Jobs& J, int n, cudaStream_t s, bool planes = false) {
    int bx = 1, by = 1;
    for (int i = 0; i < n; ++i) {
        bx = std::max(bx, (J.j[i].k / 32 + kWarps - 1) / kWarps);
        by = std::max(by, J.j[i].rows);
    }
    const dim3 grid((unsigned) bx, (unsigned) by, (unsigned) n);
    if (planes) pdl_launch(q8_quant_jobs_kernel<true>, grid, kThreads, 0, s, J);
    else pdl_launch(q8_quant_jobs_kernel<false>, grid, kThreads, 0, s, J);
}
// a mv call's int8 inputs: each job's rows rounded into its own scratch, in one launch before the GEMVs (batch) or a
// launch at each job; share: a job whose input an earlier one's is (the same x, stride, rows and k - wq_a, wkv and the
// compressor's two on one x, the shared expert's w1 and w3) reads that job's rows instead of rounding them again
struct Q8Round {
    Q8Jobs J;
    int n = 0;   // (<= kMaxMvJobs: a job adds one at most)
    bool batch = true, share = true;
    // (rq, rd): where the job reads its rows - (q, d), or the earlier job's
    void add(const float* x, size_t ldx, int rows, int k, int8_t* q, float* d, const int8_t*& rq, const float*& rd,
             cudaStream_t s) {
        for (int i = 0; share && i < n; ++i) {
            const Q8Job& a = J.j[i];
            if (a.x == x && a.ldx == ldx && a.rows == rows && a.k == k) {
                rq = a.q;
                rd = a.d;
                return;
            }
        }
        J.j[n++] = {x, ldx, q, d, k, rows};
        rq = q;
        rd = d;
        if (!batch) q8_quant(x, ldx, rows, k, q, d, s);
    }
    void flush(cudaStream_t s, bool planes = false) const {
        if (batch && n > 0) q8_quant_jobs(J, n, s, planes);
    }
};

// ---- the low-bit experts' activations as the CPU lane rounds them (ggml's Q8_K, quantize_row_q8_K_ref, ggml-cpu's
// on x86): per 256 values max = the signed value of the largest magnitude (the first one), iscale = -127 / max, q =
// min(127, nearest_int(iscale x)) - the product rounded to F32 before the magic-number rounding, as the source does
// (src/kernels/cuda/quantize_act.cu's note) - and d = 1 / iscale, written to each of the 256's eight 32-blocks of d:
// the kernels' sums then take the CPU lane's int8 values and scale, so an expert gives the same sums on either lane
// (up to their order, as MXFP4's do) wherever the placement, the expert cache or the PCIe lane puts it: Maya-S's
// tokens no longer depend on the placement (Strix Halo, --vram-experts 1.0 vs 0.85: 96 of 96 tokens the same, 50 with
// the per-32 rounding), the KL against the FP8 reference the same (0.162 against 0.171, two sequences), the kernels
// as fast (6 IQ2_XXS / IQ3_XXS experts 275 against 280 us).  DS4_IQ_Q8K=0: the per-32 rounding (q8_1's), as before
__device__ __forceinline__ int q8k_nearest(float fval) {   // ggml's nearest_int
    const float val = __fadd_rn(fval, 12582912.0f);
    int i;
    memcpy(&i, &val, 4);
    return (i & 0x007fffff) - 0x00400000;
}
template <bool Compact, int ActiveK = 8, bool Planar = false>
__global__ void __launch_bounds__(256) q8k_quant_kernel(const float* __restrict__ x, size_t ldx, int k,
                                                        int8_t* __restrict__ q, float* __restrict__ d,
                                                        const unsigned long long* __restrict__ plan_ptr = nullptr,
                                                        int2* __restrict__ sums = nullptr) {
    pdl_wait();
    pdl_trigger();
    if constexpr (!Compact && ActiveK < 8) {
        if (((int) blockIdx.y & 7) >= ActiveK) return;
    }
    __shared__ float s_am[8];
    __shared__ int s_at[8];
    const int r = Compact ? moe_skinny::slot(blockIdx.y) : (int) blockIdx.y;
    if (plan_ptr != nullptr && plan_ptr[r] == 0ull) return;   // (Wave 9C, #41: skip CPU-lane misses, bit-exact)
    const int j = (int) threadIdx.x, lane = j & 31, w = j >> 5;
    const size_t at = (size_t) blockIdx.x * 256 + (size_t) j;
    const float v = x[(size_t) r * ldx + at];
    float am = fabsf(v);
    int ix = j;   // (the first index of the largest magnitude: ties keep the lower one)
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float oa = __shfl_xor_sync(0xffffffffu, am, o);
        const int oi = __shfl_xor_sync(0xffffffffu, ix, o);
        if (oa > am || (oa == am && oi < ix)) am = oa, ix = oi;
    }
    if (lane == 0) s_am[w] = am, s_at[w] = ix;
    __shared__ float s_iscale, s_dv;
    __syncthreads();
    if (j == 0) {
        for (int i = 1; i < 8; ++i)
            if (s_am[i] > s_am[0] || (s_am[i] == s_am[0] && s_at[i] < s_at[0])) s_am[0] = s_am[i], s_at[0] = s_at[i];
        if (s_am[0] > 0.0f) {
            const float mx = x[(size_t) r * ldx + (size_t) blockIdx.x * 256 + (size_t) s_at[0]];
            const float iscale = __fdiv_rn(-127.0f, mx);
            s_iscale = iscale;
            s_dv = __fdiv_rn(1.0f, iscale);
        } else {
            s_iscale = 0.0f;
            s_dv = 0.0f;
        }
    }
    __syncthreads();
    const float amax = s_am[0];
    const int8_t qv = amax > 0.0f ? (int8_t) min(127, q8k_nearest(__fmul_rn(s_iscale, v))) : 0;
    if constexpr (Planar) {
        // (Wave 10B, TLLX_LIVE_iq_act_planar=1) per-row planar layout: [nsb * 16 lo bytes][nsb * 16 hi bytes]
        // gives 100% 32-byte sector utilization in gate_up_planes_kernel and down_planes_kernel (100% bit-exact).
        const size_t sb = at >> 5, off = at & 31;
        const size_t dst = off < 16 ? (sb * 16 + off) : ((size_t) (k >> 1) + sb * 16 + (off - 16));
        q[(size_t) r * k + dst] = qv;
    } else {
        q[(size_t) r * k + at] = qv;
    }
    if (lane == 0) d[(size_t) r * (k / 32) + at / 32] = s_dv;
    if (sums != nullptr) {
        // (Wave 11B) Precompute exact IQ1_S sub-block sums (-14*sum, -18*sum) once per warp instead of 32-128x/block.
        int sv = (int) qv;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sv += __shfl_xor_sync(0xffffffffu, sv, o);
        if (lane == 0) sums[(size_t) r * (k / 32) + at / 32] = make_int2(-14 * sv, -18 * sv);
    }
}
void q8k_quant(const float* x, size_t ldx, int rows, int k, int8_t* q, float* d, cudaStream_t s,
               int2* sums = nullptr) {
    pdl_launch(q8k_quant_kernel<false>, dim3((unsigned) (k / 256), (unsigned) rows), 256, 0, s, x, ldx, k, q, d,
               (const unsigned long long*) nullptr, sums);
}
// the low-bit experts' activations: Q8_K's rounding (the CPU lane's; DS4_IQ_Q8K=0: q8_1's, per 32)
bool iq_q8k() {
    static const bool on = [] {
        const char* v = std::getenv("DS4_IQ_Q8K");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}
// DS4_LANE_PARITY (MAYA_DS4_LANE_PARITY=1; off by default): see lane_parity in ds4_gguf.cuh
std::atomic<int> g_lane_par{-1};   // (tests: lane_parity_mode)
bool lane_parity_on() {
#if defined(MAYA_USE_HIP)
    return false;   // (an AMD build keeps its own sums: the parity rows are the CUDA kernels', not run on AMD yet)
#else
    static const bool env = [] {
        const char* v = std::getenv("MAYA_DS4_LANE_PARITY");
        if (v == nullptr) v = std::getenv("DS4_LANE_PARITY");
        return v != nullptr && std::atoi(v) != 0;
    }();
    const int m = g_lane_par.load(std::memory_order_relaxed);
    return (m >= 0 ? m != 0 : env) && iq_q8k();
#endif
}
void iq_act_quant(const float* x, size_t ldx, int rows, int k, int8_t* q, float* d, cudaStream_t s,
                  int2* sums = nullptr) {
    if (iq_q8k() && k % 256 == 0) q8k_quant(x, ldx, rows, k, q, d, s, sums);
    else q8_quant(x, ldx, rows, k, q, d, s);
}

// 8 E2M1 codes (a word of 4 code bytes) -> their values as int8: .x the low nibbles' (values 0..3 of the word's bytes),
// .y the high nibbles' - llama.cpp's get_int_from_table_16 (MIT), the table kvalues_mxfp4
__device__ __forceinline__ int2 e2m1_x8(uint32_t q4) {
    const uint32_t t0 = 0x03020100u, t1 = 0x0C080604u, t2 = 0xFDFEFF00u, t3 = 0xF4F8FAFCu;
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    uint32_t tmp[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t idx = (q4 >> (16 * i)) & 0x7777u;
        const uint32_t lo = __byte_perm(t0, t1, idx), hi = __byte_perm(t2, t3, idx);
        tmp[i] = __byte_perm(lo, hi, sel >> (16 * i));
    }
    return make_int2((int) __byte_perm(tmp[0], tmp[1], 0x6420), (int) __byte_perm(tmp[0], tmp[1], 0x7531));
}
// an MXFP4 block's codes (4 words) against 32 int8 activations (xa: values 0..15, xb: 16..31)
__device__ __forceinline__ int mx_dot(const uint4& q, const int4& xa, const int4& xb) {
    int sum = 0;
    int2 v = e2m1_x8(q.x);
    sum = __dp4a(v.x, xa.x, sum);
    sum = __dp4a(v.y, xb.x, sum);
    v = e2m1_x8(q.y);
    sum = __dp4a(v.x, xa.y, sum);
    sum = __dp4a(v.y, xb.y, sum);
    v = e2m1_x8(q.z);
    sum = __dp4a(v.x, xa.z, sum);
    sum = __dp4a(v.y, xb.z, sum);
    v = e2m1_x8(q.w);
    sum = __dp4a(v.x, xa.w, sum);
    sum = __dp4a(v.y, xb.w, sum);
    return sum;
}
// the warp copies the blocks [b0, b0 + nbk) of a row (BB bytes each; the row 4-byte aligned, nbk BB % 4 == 0) into its
// stage in 4-byte words; every lane calls it
template <int BB>
__device__ __forceinline__ void stage_chunk(const uint8_t* row, int b0, int nbk, uint32_t* st) {
    const uint32_t* src = (const uint32_t*) (row + (size_t) b0 * BB);
    __syncwarp();   // (the lanes are done with the chunk before)
    for (int i = threadIdx.x & 31; i < nbk * BB / 4; i += 32) st[i] = src[i];
    __syncwarp();
}
// a row's next chunk of 32 blocks (BB bytes each) in the lanes' registers, then into the warp's stage
template <int BB>
struct Fetch {
    static constexpr int W = (32 * BB / 4 + 31) / 32;   // words a lane
    uint32_t r[W];
    int n = 0;
    __device__ __forceinline__ void load(const uint8_t* row, int b0, int nbk) {
        const uint32_t* src = (const uint32_t*) (row + (size_t) b0 * BB);
        n = nbk * BB / 4;
#pragma unroll
        for (int j = 0; j < W; ++j) {
            const int i = (int) (threadIdx.x & 31) + 32 * j;
            r[j] = i < n ? src[i] : 0u;
        }
    }
    __device__ __forceinline__ void store(uint32_t* st) const {
        __syncwarp();   // (the lanes are done with the chunk before)
#pragma unroll
        for (int j = 0; j < W; ++j) {
            const int i = (int) (threadIdx.x & 31) + 32 * j;
            if (i < n) st[i] = r[j];
        }
        __syncwarp();
    }
};

// MXFP4 block i of a stage (17-byte blocks from a 4-byte aligned start): its scale byte, its 16 code bytes as 4 words
__device__ __forceinline__ uint32_t mx_words_s(const uint32_t* st, int i, uint4& q) {
    const int o = 17 * i, w = o >> 2, sh = (o & 3) * 8;
    const uint32_t a0 = st[w], a1 = st[w + 1], a2 = st[w + 2], a3 = st[w + 3], a4 = st[w + 4];
    const uint32_t s0 = __funnelshift_r(a0, a1, sh), s1 = __funnelshift_r(a1, a2, sh), s2 = __funnelshift_r(a2, a3, sh),
                   s3 = __funnelshift_r(a3, a4, sh), s4 = a4 >> sh;
    q.x = __funnelshift_r(s0, s1, 8);
    q.y = __funnelshift_r(s1, s2, 8);
    q.z = __funnelshift_r(s2, s3, 8);
    q.w = __funnelshift_r(s3, s4, 8);
    return s0 & 0xffu;
}
// ... the same from global memory, byte by byte (rows not 4-byte aligned)
__device__ __forceinline__ uint32_t mx_words_g(const uint8_t* __restrict__ p, uint4& q) {
    uint32_t w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        w[j] = (uint32_t) p[1 + 4 * j] | (uint32_t) p[2 + 4 * j] << 8 | (uint32_t) p[3 + 4 * j] << 16 |
               (uint32_t) p[4 + 4 * j] << 24;
    q = make_uint4(w[0], w[1], w[2], w[3]);
    return p[0];
}
// Q8_0 block i of a stage (34-byte blocks): its scale, its 32 int8 as 8 words
__device__ __forceinline__ float q8_words_s(const uint32_t* st, int i, int* v) {
    const int o = 34 * i, w = o >> 2, sh = (o & 3) * 8;
    uint32_t a[9];
#pragma unroll
    for (int j = 0; j < 9; ++j) a[j] = st[w + j];
    uint32_t sw[9];
#pragma unroll
    for (int j = 0; j < 8; ++j) sw[j] = __funnelshift_r(a[j], a[j + 1], sh);
    sw[8] = a[8] >> sh;
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = (int) __funnelshift_r(sw[j], sw[j + 1], 16);
    return __half2float(__ushort_as_half((uint16_t) (sw[0] & 0xffffu)));
}
__device__ __forceinline__ float q8_words_g(const uint8_t* __restrict__ p, int* v) {
#pragma unroll
    for (int j = 0; j < 8; ++j)
        v[j] = (int) ((uint32_t) p[2 + 4 * j] | (uint32_t) p[3 + 4 * j] << 8 | (uint32_t) p[4 + 4 * j] << 16 |
                      (uint32_t) p[5 + 4 * j] << 24);
    return __half2float(__ushort_as_half((uint16_t) (p[0] | p[1] << 8)));
}

// grid (max rows / 8, jobs): a Q8_0 matrix's rows against the jobs' int8 activations (q8_quant's: activation c of job
// j at xq + c k, its scales at xd + c k / 32) - a warp a row, a lane a block a step, the blocks staged (ST) or read
template <int NC, bool ST>
__global__ void __launch_bounds__(kThreads) q8_mv_kernel(const BfJobs J) {
    pdl_wait();
    pdl_trigger();
    __shared__ __align__(16) uint32_t stage[kWarps][32 * kQ8Bytes / 4];
    const BfJob& b = J.j[blockIdx.y];
    const int row = blockIdx.x * kWarps + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= b.n) return;
    const uint8_t* w = (const uint8_t*) b.w + (size_t) row * b.ld;
    const int nb = b.k / 32;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    Fetch<kQ8Bytes> F;
    if (ST) F.load(w, 0, min(32, nb));
    for (int b0 = 0; b0 < nb; b0 += 32) {
        const int nbk = min(32, nb - b0), kb = b0 + lane;
        if (ST) {
            F.store(stage[threadIdx.x >> 5]);
            if (b0 + 32 < nb) F.load(w, b0 + 32, min(32, nb - b0 - 32));
        }
        if (lane >= nbk) continue;
        int v[8];
        const float dw = ST ? q8_words_s(stage[threadIdx.x >> 5], lane, v) : q8_words_g(w + (size_t) kb * kQ8Bytes, v);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < b.ncol) {
                const int4* xp = (const int4*) (b.xq + (size_t) c * b.k + (size_t) kb * 32);
                const int4 xa = xp[0], xb = xp[1];
                int sum = __dp4a(v[0], xa.x, 0);
                sum = __dp4a(v[1], xa.y, sum);
                sum = __dp4a(v[2], xa.z, sum);
                sum = __dp4a(v[3], xa.w, sum);
                sum = __dp4a(v[4], xb.x, sum);
                sum = __dp4a(v[5], xb.y, sum);
                sum = __dp4a(v[6], xb.z, sum);
                sum = __dp4a(v[7], xb.w, sum);
                acc[c] = fmaf(dw * b.xd[(size_t) c * nb + kb], (float) sum, acc[c]);
            }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (c < b.ncol) {
            const float v = warp_sum(acc[c]);
            if (lane == 0) b.y[c * b.ycs + row] = b.alpha * v + (b.bias != nullptr ? b.bias[row] : 0.0f);
        }
}

// (Wave 6, MAYA_DS4_Q8_REPACK=1) Planar Q8_0 GEMV: per row [nb*32B int8 qs][nb*2B fp16 d] (16-byte aligned).
// Zero SMEM, zero __syncwarp(), zero funnelshifts; R rows/warp reuse activations xa/xb/xd across R rows with __ldcs
// streaming weight loads.  Exact same per-lane block order, __dp4a dot, fmaf(dw * xd, sum, acc) and warp_sum -> bit-exact.
__device__ __forceinline__ int4 q8r_ldcs4(const int4* p) {
#if defined(MAYA_USE_HIP)
    return *p;
#else
    return __ldcs(p);
#endif
}
static std::atomic<int> g_q8r_rows_mode{0};
// Exchange the half of the columns owned by the other lane. After log2(W)
// steps each subwarp owns one column. Finish warp_sum's tree within it.
template <int W>
__device__ __forceinline__ void q8r_scatter(const BfJob& b, int row, int first, int lane, float* v) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) {
        const int half = W * mask / 32;
        if (half) {
            const bool upper = (lane & mask) != 0;
#pragma unroll
            for (int i = 0; i < half; ++i) {
                const float send = upper ? v[i] : v[i + half], keep = upper ? v[i + half] : v[i];
                const float peer = __shfl_xor_sync(0xffffffffu, send, mask);
                v[i] = upper ? peer + keep : keep + peer;
            }
        } else v[0] += __shfl_xor_sync(0xffffffffu, v[0], mask);
    }
    const int c = first + lane / (32 / W);
    if (lane % (32 / W) == 0 && c < b.ncol)
        b.y[(size_t) c * b.ycs + row] = b.alpha * v[0] + (b.bias != nullptr ? b.bias[row] : 0.0f);
}
template <int NC, int R, bool Scatter>
__device__ __forceinline__ void q8r_mv_body(const BfJobs& J) {
    pdl_wait();
    pdl_trigger();
    const BfJob& b = J.j[blockIdx.y];
    const int row0 = ((int) blockIdx.x * kWarps + (int) (threadIdx.x >> 5)) * R, lane = (int) threadIdx.x & 31;
    if (row0 >= b.n) return;
    const int nr = min(R, b.n - row0), nb = b.k / 32;
    const int4* qp[R];
    const uint16_t* dp[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const uint8_t* rw = (const uint8_t*) b.w + (size_t) (row0 + min(r, nr - 1)) * b.ld;
        qp[r] = reinterpret_cast<const int4*>(rw);
        dp[r] = reinterpret_cast<const uint16_t*>(rw + (size_t) nb * 32);
    }
    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;
    for (int kb = lane; kb < nb; kb += 32) {
        int4 wa[R], wb[R];
        float dw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            wa[r] = q8r_ldcs4(qp[r] + (size_t) kb * 2);
            wb[r] = q8r_ldcs4(qp[r] + (size_t) kb * 2 + 1);
            dw[r] = __half2float(__ushort_as_half(__ldg(dp[r] + kb)));
        }
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < b.ncol) {
                const int4* xp = reinterpret_cast<const int4*>(b.xq + (size_t) c * b.k + (size_t) kb * 32);
                const int4 xa = __ldg(xp), xb = __ldg(xp + 1);
                const float xd = __ldg(b.xd + (size_t) c * nb + kb);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int sum = __dp4a(wa[r].x, xa.x, 0);
                    sum = __dp4a(wa[r].y, xa.y, sum);
                    sum = __dp4a(wa[r].z, xa.z, sum);
                    sum = __dp4a(wa[r].w, xa.w, sum);
                    sum = __dp4a(wb[r].x, xb.x, sum);
                    sum = __dp4a(wb[r].y, xb.y, sum);
                    sum = __dp4a(wb[r].z, xb.z, sum);
                    sum = __dp4a(wb[r].w, xb.w, sum);
                    acc[r][c] = fmaf(dw[r] * xd, (float) sum, acc[r][c]);
                }
            }
    }
    if constexpr (Scatter) {
        constexpr int W = NC < 8 ? NC : 8;
#pragma unroll
        for (int r = 0; r < R; ++r)
            if (r < nr)
#pragma unroll
                for (int first = 0; first < NC; first += W)
                    if (first < b.ncol) q8r_scatter<W>(b, row0 + r, first, lane, acc[r] + first);
        return;
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
        if (r < nr) {
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (c < b.ncol) {
                    const float v = warp_sum(acc[r][c]);
                    if (lane == 0)
                        b.y[(size_t) c * b.ycs + row0 + r] = b.alpha * v + (b.bias != nullptr ? b.bias[row0 + r] : 0.0f);
                }
        }
}

#if !defined(MAYA_USE_HIP) && !defined(DS4_CUDA_CPU)
// 16 rows x 16 tokens, eight warps split K. Warp w keeps the original
// dp4a lanes w, w+8, w+16, w+24 distinct through the last scale FMA.
__global__ void __launch_bounds__(256) q8r_wmma_kernel(BfJobs jobs) {
    pdl_wait();
    pdl_trigger();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    namespace wm = nvcuda::wmma;
    __shared__ __align__(32) __half ab[8][32][32];
    __shared__ __align__(32) float dot[8][256];
    const BfJob& b = jobs.j[blockIdx.y];
    const int row = blockIdx.x * 16, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (row >= b.n) return;
    const int nb = b.k / 32;
    const uint8_t* W = (const uint8_t*) b.w + (size_t) row * b.ld;
    float acc[4][8] = {};
    for (int base = 0; base < nb; base += 32) {
#pragma unroll 1
        for (int l = 0; l < 4; ++l) {
            const int kb = base + warp + l * 8;
            if (kb >= nb) break;
            const int r = min(lane, b.n - row - 1), c = min(lane & 15, b.ncol - 1);
            const uint8_t* src = lane < 16 ? W + r * b.ld : (const uint8_t*) b.xq + (size_t) c * b.k;
            const uint32_t* bytes = (const uint32_t*) (src + kb * 32);
            const float scale = lane < 16 ?
                __half2float(__ushort_as_half(((const uint16_t*) (src + b.k))[kb])) : b.xd[c * nb + kb];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t v = bytes[j] ^ 0x80808080u;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const unsigned u = v >> (16 * i);
                    const __half2 f = __halves2half2(__ushort_as_half(0x6400 | (u & 255)),
                                                     __ushort_as_half(0x6400 | ((u >> 8) & 255)));
                    *(__half2*) &ab[warp][lane][4 * j + 2 * i] = __hsub2(f, __float2half2_rn(1152.f));
                }
            }
            __syncwarp();
            wm::fragment<wm::accumulator, 16, 16, 16, float> sum;
            wm::fill_fragment(sum, 0.f);
#pragma unroll
            for (int k = 0; k < 32; k += 16) {
                wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> a;
                wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> x;
                wm::load_matrix_sync(a, &ab[warp][0][k], 32);
                wm::load_matrix_sync(x, &ab[warp][16][k], 32);
                wm::mma_sync(sum, a, x, sum);
            }
            wm::store_matrix_sync(dot[warp], sum, 16, wm::mem_col_major);
            __syncwarp();
            const float dw = __shfl_sync(0xffffffffu, scale, lane & 15);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float dx = __shfl_sync(0xffffffffu, scale, 16 + 2 * i + lane / 16);
                acc[l][i] = fmaf(dw * dx, dot[warp][32 * i + lane], acc[l][i]);
            }
            __syncwarp();
        }
    }
    // Same XOR tree (16,8,4,2,1) and epilogue as q8r_mv_body<16,1>.
#pragma unroll
    for (int i = 0; i < 8; ++i)
        dot[warp][32 * i + lane] = (acc[0][i] + acc[2][i]) + (acc[1][i] + acc[3][i]);
    __syncthreads();
    const int r = row + tid % 16, c = tid / 16;
    if (r < b.n && c < b.ncol) {
        const float v0 = dot[0][tid] + dot[4][tid], v1 = dot[1][tid] + dot[5][tid];
        const float v2 = dot[2][tid] + dot[6][tid], v3 = dot[3][tid] + dot[7][tid];
        const float v = (v0 + v2) + (v1 + v3);
        b.y[(size_t) c * b.ycs + r] = b.alpha * v + (b.bias ? b.bias[r] : 0.f);
    }
#endif
}
// Wave 20: Fused Wide-M Q8_0_R WMMA (MT=2 -> 17..32 cols, MT=3 -> 33..48 cols).
// Unpacks 16 weight rows ONCE per K-block into ab_w, then runs MT x 16 token tiles (24 KiB SMEM, 0 B spills).
template <int MT>
__global__ void __launch_bounds__(256) q8r_wmma_wide_kernel(BfJobs jobs) {
    pdl_wait();
    pdl_trigger();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    namespace wm = nvcuda::wmma;
    __shared__ __align__(32) __half ab_w[8][16][32];
    __shared__ __align__(32) __half ab_x[8][16][32];
    __shared__ __align__(32) float dot[8][256];
    const BfJob& b = jobs.j[blockIdx.y];
    const int row = blockIdx.x * 16, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (row >= b.n) return;
    const int nb = b.k / 32;
    const uint8_t* W = (const uint8_t*) b.w + (size_t) row * b.ld;
    float acc[MT][8] = {};
    for (int kb = warp; kb < nb; kb += 8) {
        float dw_lane = 0.f;
        if (lane < 16) {
            const int r = min(lane, b.n - row - 1);
            const uint8_t* src = W + (size_t) r * b.ld;
            const uint32_t* bytes = (const uint32_t*) (src + (size_t) kb * 32);
            dw_lane = __half2float(__ushort_as_half(((const uint16_t*) (src + b.k))[kb]));
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t v = bytes[j] ^ 0x80808080u;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const unsigned u = v >> (16 * i);
                    const __half2 f = __halves2half2(__ushort_as_half(0x6400 | (u & 255)),
                                                     __ushort_as_half(0x6400 | ((u >> 8) & 255)));
                    *(__half2*) &ab_w[warp][lane][4 * j + 2 * i] = __hsub2(f, __float2half2_rn(1152.f));
                }
            }
        }
        const float dw = __shfl_sync(0xffffffffu, dw_lane, lane & 15);
        wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> a0, a1;
        __syncwarp();
        wm::load_matrix_sync(a0, &ab_w[warp][0][0], 32);
        wm::load_matrix_sync(a1, &ab_w[warp][0][16], 32);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            float dx_lane = 0.f;
            if (lane >= 16) {
                const int c = min(mt * 16 + (lane & 15), b.ncol - 1);
                const uint8_t* src = (const uint8_t*) b.xq + (size_t) c * b.k;
                const uint32_t* bytes = (const uint32_t*) (src + (size_t) kb * 32);
                dx_lane = b.xd[(size_t) c * nb + kb];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t v = bytes[j] ^ 0x80808080u;
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const unsigned u = v >> (16 * i);
                        const __half2 f = __halves2half2(__ushort_as_half(0x6400 | (u & 255)),
                                                         __ushort_as_half(0x6400 | ((u >> 8) & 255)));
                        *(__half2*) &ab_x[warp][lane & 15][4 * j + 2 * i] = __hsub2(f, __float2half2_rn(1152.f));
                    }
                }
            }
            __syncwarp();
            wm::fragment<wm::accumulator, 16, 16, 16, float> sum;
            wm::fill_fragment(sum, 0.f);
            wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> x0, x1;
            wm::load_matrix_sync(x0, &ab_x[warp][0][0], 32);
            wm::mma_sync(sum, a0, x0, sum);
            wm::load_matrix_sync(x1, &ab_x[warp][0][16], 32);
            wm::mma_sync(sum, a1, x1, sum);
            wm::store_matrix_sync(dot[warp], sum, 16, wm::mem_col_major);
            __syncwarp();
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float dx = __shfl_sync(0xffffffffu, dx_lane, 16 + 2 * i + lane / 16);
                acc[mt][i] = fmaf(dw * dx, dot[warp][32 * i + lane], acc[mt][i]);
            }
            __syncwarp();
        }
    }
    const int r = row + tid % 16;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) dot[warp][32 * i + lane] = acc[mt][i];
        __syncthreads();
        const int c = mt * 16 + tid / 16;
        if (r < b.n && c < b.ncol) {
            const float v0 = dot[0][tid] + dot[4][tid], v1 = dot[1][tid] + dot[5][tid];
            const float v2 = dot[2][tid] + dot[6][tid], v3 = dot[3][tid] + dot[7][tid];
            const float v = (v0 + v2) + (v1 + v3);
            b.y[(size_t) c * b.ycs + r] = b.alpha * v + (b.bias ? b.bias[r] : 0.f);
        }
        __syncthreads();
    }
#endif
}
#endif

template <int NC, int R>
__global__ void __launch_bounds__(kThreads) q8r_mv_kernel(const BfJobs J) {
    q8r_mv_body<NC, R, false>(J);
}
template <int NC, int R>
__global__ void __launch_bounds__(kThreads) q8r_xor_kernel(const BfJobs J) {
    q8r_mv_body<NC, R, true>(J);
}

// DS4_Q8MV_TC=1 (default off): q8_mv on the tensor cores (sm_80+ mma m16n8k32 s8): a CTA 16 MT rows of a job, 8 warps.  A block's int32 sums are
// the mma's (exact, the dp4a chain's); the float part is q8_mv_kernel's: class L = kb mod 32 (q8_mv's lane) its blocks in
// order, fmaf(dw * xd, (float) sum, acc), then warp_sum's tree (pairs L, L^16 first, then ^8, ^4, ^2, ^1).  A warp
// takes 4 classes: bitrev5(4 w + i), the tree's leaves 4w..4w+3, so a warp's partial is the subtree (L, L^16, L^8,
// L^24) and the 8 warps' partials meet as ^4, ^2, ^1 - the same bits as q8_mv_kernel.  Rows nb % 8 == 0 (16-byte
// chunks), the row base 16-byte aligned.
// staged bytes a row: CH blocks + 16 (no bank conflicts on the A loads); CH 16: a chunk holds half the classes, a warp
// two of its four
template <int CH>
__host__ __device__ constexpr int tc_str() { return CH == 32 ? 1104 : 560; }
// (cp.async and mma.sync's int8 m16n8k32: sm_80+, CUDA; elsewhere the kernel is empty and never launched - q8_tc_dev)
__device__ __forceinline__ void tc_cp16(void* s, const void* g) {
#if !defined(MAYA_USE_HIP) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
    const unsigned sa = (unsigned) __cvta_generic_to_shared(s);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa), "l"(g));
#endif
}
__device__ __forceinline__ void tc_commit() {
#if !defined(MAYA_USE_HIP) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
template <int N>
__device__ __forceinline__ void tc_wait() {
#if !defined(MAYA_USE_HIP) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}
// 4 bytes at a 2-byte aligned shared offset (ODD: the offset 4-byte aligned)
template <bool AL>
__device__ __forceinline__ uint32_t tc_ld32(const uint8_t* p) {
    if (AL) return *(const uint32_t*) p;
    const uint32_t lo = *(const uint32_t*) (p - 2), hi = *(const uint32_t*) (p + 2);
    return __byte_perm(lo, hi, 0x5432);
}
template <int NC, int MT, int STG, int CH>
__global__ void __launch_bounds__(256) q8_mv_tc_kernel(const BfJobs J) {
    pdl_wait();
    pdl_trigger();
#if !defined(MAYA_USE_HIP) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
    extern __shared__ __align__(16) uint8_t tc_sm[];
    constexpr int R = 16 * MT, NT = NC > 8 ? 2 : 1;   // (NT: 8-column tiles, 9..16 columns two)
    const BfJob& b = J.j[blockIdx.y];
    const int row0 = blockIdx.x * R;
    if (row0 >= b.n) return;
    constexpr int kTcStr = tc_str<CH>();
    const int nb = b.k / 32, nch = (nb + CH - 1) / CH, nr = min(R, b.n - row0), ncol = b.ncol;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const uint8_t* W0 = (const uint8_t*) b.w + (size_t) row0 * b.ld;
    auto issue = [&](int ch) {
        if (ch < nch) {
            const int nbk = min(CH, nb - ch * CH), pieces = nbk * 34 / 16;
            uint8_t* dst = tc_sm + (ch % STG) * R * kTcStr;
            const uint8_t* src = W0 + (size_t) ch * (CH * 34);
            for (int i = tid; i < nr * pieces; i += 256) {
                const int r = i / pieces, p = i - r * pieces;
                tc_cp16(dst + r * kTcStr + p * 16, src + (size_t) r * b.ld + p * 16);
            }
        }
        tc_commit();
    };
#pragma unroll
    for (int s = 0; s < STG - 1; ++s) issue(s);
    int cls[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) cls[i] = (int) (__brev((unsigned) (4 * warp + i)) >> 27);
    const bool al = (cls[0] & 1) != 0;   // (the classes of a warp share their parity)
    float acc[4][MT][NT][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int n = 0; n < NT; ++n)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[i][m][n][e] = 0.0f;
    const uint32_t* xq = (const uint32_t*) (b.xq + (size_t) g * b.k) + t;   // (tile n: + 8 n k bytes)
    // a class's place in chunk ch (-1: none) - CH 32 every class, CH 16 the half (c >> 4) == (ch & 1)
    auto where = [&](int ch, int c) {
        const int nbk = min(CH, nb - ch * CH);
        if (CH == 16 && (c >> 4) != (ch & 1)) return -1;
        const int j = c & (CH - 1);
        return j < nbk ? j : -1;
    };
    // the activations of a chunk's classes, a chunk ahead (registers)
    uint32_t B0[4][NT], B1[4][NT];
    float X0[4][NT], X1[4][NT];
    auto ldB = [&](int ch) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j = ch < nch ? where(ch, cls[i]) : -1;
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                B0[i][n] = B1[i][n] = 0u;
                X0[i][n] = X1[i][n] = 0.0f;
                if (j < 0) continue;
                const int kb = ch * CH + j, c0 = 8 * n;
                if (c0 + g < ncol) {
                    B0[i][n] = xq[(size_t) c0 * (b.k / 4) + kb * 8];
                    B1[i][n] = xq[(size_t) c0 * (b.k / 4) + kb * 8 + 4];
                }
                if (c0 + 2 * t < ncol) X0[i][n] = b.xd[(size_t) (c0 + 2 * t) * nb + kb];
                if (c0 + 2 * t + 1 < ncol) X1[i][n] = b.xd[(size_t) (c0 + 2 * t + 1) * nb + kb];
            }
        }
    };
    ldB(0);
    for (int ch = 0; ch < nch; ++ch) {
        issue(ch + STG - 1);
        uint32_t b0r[4][NT], b1r[4][NT];
        float x0r[4][NT], x1r[4][NT];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int n = 0; n < NT; ++n) b0r[i][n] = B0[i][n], b1r[i][n] = B1[i][n], x0r[i][n] = X0[i][n], x1r[i][n] = X1[i][n];
        ldB(ch + 1);
        tc_wait<STG - 1>();
        __syncthreads();
        const uint8_t* st = tc_sm + (ch % STG) * R * kTcStr;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = where(ch, cls[i]);
            if (c < 0) continue;   // (warp-uniform)
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const uint8_t* ra = st + (m * 16 + g) * kTcStr + c * 34;
                const uint8_t* rb = ra + 8 * kTcStr;
                uint32_t a0, a1, a2, a3;
                if (al) {
                    a0 = tc_ld32<true>(ra + 2 + 4 * t); a1 = tc_ld32<true>(rb + 2 + 4 * t);
                    a2 = tc_ld32<true>(ra + 18 + 4 * t); a3 = tc_ld32<true>(rb + 18 + 4 * t);
                } else {
                    a0 = tc_ld32<false>(ra + 2 + 4 * t); a1 = tc_ld32<false>(rb + 2 + 4 * t);
                    a2 = tc_ld32<false>(ra + 18 + 4 * t); a3 = tc_ld32<false>(rb + 18 + 4 * t);
                }
                const float dw0 = __half2float(*(const __half*) ra), dw1 = __half2float(*(const __half*) rb);
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    int d0, d1, d2, d3;
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                        "{%10,%10,%10,%10};\n"
                        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0r[i][n]), "r"(b1r[i][n]), "r"(0));
                    const float xs0 = x0r[i][n], xs1 = x1r[i][n];
                    acc[i][m][n][0] = fmaf(dw0 * xs0, (float) d0, acc[i][m][n][0]);
                    acc[i][m][n][1] = fmaf(dw0 * xs1, (float) d1, acc[i][m][n][1]);
                    acc[i][m][n][2] = fmaf(dw1 * xs0, (float) d2, acc[i][m][n][2]);
                    acc[i][m][n][3] = fmaf(dw1 * xs1, (float) d3, acc[i][m][n][3]);
                }
            }
        }
        __syncthreads();
    }
    tc_wait<0>();
    __syncthreads();
    constexpr int CW = 8 * NT;
    float* red = (float*) tc_sm;   // [warp][row][CW columns]
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int row = m * 16 + g + (e >= 2 ? 8 : 0), col = 8 * n + 2 * t + (e & 1);
                red[(warp * R + row) * CW + col] =
                    (acc[0][m][n][e] + acc[1][m][n][e]) + (acc[2][m][n][e] + acc[3][m][n][e]);
            }
    __syncthreads();
    for (int i = tid; i < R * CW; i += 256) {
        const int row = i / CW, col = i % CW;
        if (row >= nr || col >= ncol) continue;
        float p[8];
#pragma unroll
        for (int w = 0; w < 8; ++w) p[w] = red[(w * R + row) * CW + col];
        const float v = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
        b.y[col * b.ycs + row0 + row] = b.alpha * v + (b.bias != nullptr ? b.bias[row0 + row] : 0.0f);
    }
#endif
}
template <int MT, int STG, int CH>
constexpr int q8_tc_smem() { return STG * 16 * MT * tc_str<CH>() > 8 * 16 * MT * 16 * 4 ? STG * 16 * MT * tc_str<CH>() : 8 * 16 * MT * 16 * 4; }

// grid (max rows / 8, jobs): bf16_mv_kernel for MXFP4 (Q8 false) or Q8_0 (Q8 true) matrices - a lane a 32-value block
// a step, dequantised once for the job's activations
template <int NC, bool VEC, bool Q8>
__global__ void __launch_bounds__(kThreads) mx_mv_kernel(const BfJobs J) {
    pdl_wait();
    pdl_trigger();
    __shared__ float lut[16];
    lut_init(lut);
    __syncthreads();
    const BfJob& b = J.j[blockIdx.y];
    const int row = blockIdx.x * kWarps + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= b.n) return;
    const uint8_t* w = (const uint8_t*) b.w + (size_t) row * b.ld;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    for (int kb = lane; kb < b.k / kMxBlock; kb += 32) {
        float wv[32];
        if (Q8) q8_block(w + (size_t) kb * kQ8Bytes, wv);
        else mx_block(w + (size_t) kb * kMxBytes, lut, wv);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < b.ncol) {
                const float* x = b.x + c * b.xcs + kb * kMxBlock;
                float a = acc[c];
                if (VEC) {
#pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        const float4 xv = __ldg((const float4*) x + q);
                        a = fmaf(wv[4 * q], xv.x, a);
                        a = fmaf(wv[4 * q + 1], xv.y, a);
                        a = fmaf(wv[4 * q + 2], xv.z, a);
                        a = fmaf(wv[4 * q + 3], xv.w, a);
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 32; ++j) a = fmaf(wv[j], x[j], a);
                }
                acc[c] = a;
            }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (c < b.ncol) {
            const float v = warp_sum(acc[c]);
            if (lane == 0) b.y[c * b.ycs + row] = b.alpha * v + (b.bias != nullptr ? b.bias[row] : 0.0f);
        }
}

// a token's experts (grp_ptr null: group i = expert i of the plan, plan_ptr[i] its blob or 0 off the device, its one
// entry i, every entry's input x) or a window's groups (group g: one expert, blob grp_ptr[g], entries e = t * 8 + i at
// grp_ent[grp_start[g] ..), entry e's input x + (e >> 3) x_stride)
struct MxArgs {
    const unsigned long long* plan_ptr;
    const unsigned long long* grp_ptr;
    const int *grp_start, *grp_ent, *n_groups;
    const float* x;
    size_t x_stride;
    float* h;      // [entries][n_ff]
    float* part;   // [entries][n_embd]
    size_t tr[3];
    int n_embd, n_ff;
    float limit;
    const int8_t* xq;   // x rounded to int8 (a token's: row 0; a window's: row t), q8_quant's rows of n_embd
    const float* xd;
    const int8_t* hq;   // h rounded to int8, row e = the entry, rows of n_ff
    const float* hd;
    int pexp;           // (DS4_LANE_PARITY) the SwiGLU's exp in plain IEEE operations, as the CPU lane's rows
};

__device__ __forceinline__ bool mx_group(const MxArgs& a, int grp, const uint8_t*& blob, int& m0, int& m1) {
    if (a.grp_ptr == nullptr) {
        const unsigned long long p = a.plan_ptr[grp];
        if (p == 0ull) return false;
        blob = (const uint8_t*) p;
        m0 = grp;
        m1 = grp + 1;
        return true;
    }
    if (grp >= *a.n_groups) return false;
    blob = (const uint8_t*) a.grp_ptr[grp];
    m0 = a.grp_start[grp];
    m1 = a.grp_start[grp + 1];
    return true;
}

// grid (n_ff / 8, groups): a warp a row of the gate and of the up, for NE of the group's entries a pass (each weight
// block decoded once for them) against the entries' int8 x -> h = the clamped swiglu
template <int NE, bool ST>
__global__ void __launch_bounds__(kThreads) mx_gate_up_kernel(const MxArgs a) {
    pdl_wait();
    pdl_trigger();
    __shared__ __align__(16) uint32_t stage[kWarps][2][32 * kMxBytes / 4];
    __shared__ int es[NE], xr[NE];
    const uint8_t* blob;
    int m0, m1;
    if (!mx_group(a, blockIdx.y, blob, m0, m1)) return;   // (uniform)
    const int row = blockIdx.x * kWarps + (threadIdx.x >> 5), lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const size_t rb = mx_row_bytes(a.n_embd);
    const uint8_t* g = blob + a.tr[0] + (size_t) row * rb;
    const uint8_t* u = blob + a.tr[1] + (size_t) row * rb;
    const int nb = a.n_embd / kMxBlock;
    for (int mm = m0; mm < m1; mm += NE) {
        const int ne = min(NE, m1 - mm);
        __syncthreads();
        if ((int) threadIdx.x < ne) {
            const int e = a.grp_ptr != nullptr ? a.grp_ent[mm + threadIdx.x] : mm + threadIdx.x;
            es[threadIdx.x] = e;
            xr[threadIdx.x] = a.grp_ptr != nullptr ? e >> 3 : 0;
        }
        __syncthreads();
        if (row >= a.n_ff) continue;
        float ag[NE], au[NE];
#pragma unroll
        for (int i = 0; i < NE; ++i) ag[i] = au[i] = 0.0f;
        Fetch<kMxBytes> FG, FU;
        if (ST) {
            FG.load(g, 0, min(32, nb));
            FU.load(u, 0, min(32, nb));
        }
        for (int b0 = 0; b0 < nb; b0 += 32) {
            const int nbk = min(32, nb - b0), b = b0 + lane;
            if (ST) {
                FG.store(stage[wp][0]);
                FU.store(stage[wp][1]);
                if (b0 + 32 < nb) {
                    FG.load(g, b0 + 32, min(32, nb - b0 - 32));
                    FU.load(u, b0 + 32, min(32, nb - b0 - 32));
                }
            }
            if (lane >= nbk) continue;
            uint4 qg, qu;
            const uint32_t eg = ST ? mx_words_s(stage[wp][0], lane, qg) : mx_words_g(g + (size_t) b * kMxBytes, qg);
            const uint32_t eu = ST ? mx_words_s(stage[wp][1], lane, qu) : mx_words_g(u + (size_t) b * kMxBytes, qu);
            const float dg = e8m0_half(eg), du = e8m0_half(eu);
#pragma unroll
            for (int i = 0; i < NE; ++i)
                if (i < ne) {
                    const int4* xp = (const int4*) (a.xq + (size_t) xr[i] * a.n_embd + (size_t) b * kMxBlock);
                    const int4 xa = xp[0], xb = xp[1];
                    const float dx = a.xd[(size_t) xr[i] * nb + b];
                    ag[i] = fmaf(dg * dx, (float) mx_dot(qg, xa, xb), ag[i]);
                    au[i] = fmaf(du * dx, (float) mx_dot(qu, xa, xb), au[i]);
                }
        }
#pragma unroll
        for (int i = 0; i < NE; ++i)
            if (i < ne) {
                const float gv = warp_sum(ag[i]), uv = warp_sum(au[i]);
                if (lane == 0)
                    a.h[(size_t) es[i] * a.n_ff + row] =
                        a.pexp ? maya::ds4::par::swiglu_portable(gv, uv, a.limit) : swiglu(gv, uv, a.limit);
            }
    }
}

// grid (n_embd / 8, groups): a warp a row of the down for NE entries a pass, against their int8 h -> part
template <int NE, bool ST>
__global__ void __launch_bounds__(kThreads) mx_down_kernel(const MxArgs a) {
    pdl_wait();
    pdl_trigger();
    __shared__ __align__(16) uint32_t stage[kWarps][32 * kMxBytes / 4];
    __shared__ int es[NE];
    const uint8_t* blob;
    int m0, m1;
    if (!mx_group(a, blockIdx.y, blob, m0, m1)) return;
    const int row = blockIdx.x * kWarps + (threadIdx.x >> 5), lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const uint8_t* d = blob + a.tr[2] + (size_t) row * mx_row_bytes(a.n_ff);
    const int nb = a.n_ff / kMxBlock;
    for (int mm = m0; mm < m1; mm += NE) {
        const int ne = min(NE, m1 - mm);
        __syncthreads();
        if ((int) threadIdx.x < ne) es[threadIdx.x] = a.grp_ptr != nullptr ? a.grp_ent[mm + threadIdx.x] : mm + threadIdx.x;
        __syncthreads();
        if (row >= a.n_embd) continue;
        float ad[NE];
#pragma unroll
        for (int i = 0; i < NE; ++i) ad[i] = 0.0f;
        Fetch<kMxBytes> FD;
        if (ST) FD.load(d, 0, min(32, nb));
        for (int b0 = 0; b0 < nb; b0 += 32) {
            const int nbk = min(32, nb - b0), b = b0 + lane;
            if (ST) {
                FD.store(stage[wp]);
                if (b0 + 32 < nb) FD.load(d, b0 + 32, min(32, nb - b0 - 32));
            }
            if (lane >= nbk) continue;
            uint4 q;
            const float dd = e8m0_half(ST ? mx_words_s(stage[wp], lane, q) : mx_words_g(d + (size_t) b * kMxBytes, q));
#pragma unroll
            for (int i = 0; i < NE; ++i)
                if (i < ne) {
                    const int4* hp = (const int4*) (a.hq + (size_t) es[i] * a.n_ff + (size_t) b * kMxBlock);
                    const int4 ha = hp[0], hb = hp[1];
                    ad[i] = fmaf(dd * a.hd[(size_t) es[i] * nb + b], (float) mx_dot(q, ha, hb), ad[i]);
                }
        }
#pragma unroll
        for (int i = 0; i < NE; ++i)
            if (i < ne) {
                const float v = warp_sum(ad[i]);
                if (lane == 0) a.part[(size_t) es[i] * a.n_embd + row] = v;
            }
    }
}

struct CombArgs {
    const unsigned long long* plan_ptr;   // [T][8]
    const float* plan_w;                  // [T][8]
    const float* part;                    // [T * 8][n_embd]
    const float* cpu_part;
    size_t cpu_stride;
    const int* cpu_flag;
    const float* cpu_picks;               // (DS4_LANE_PARITY) [T * 8][cpu_pick_stride]: the CPU lane's own picks
    size_t cpu_pick_stride;
    const int* cpu_pmask;                 // [T]: bit i - pick i's part is cpu_picks' row t * 8 + i
    const float* sh_out;                  // [T][n_embd]
    float* out;
    size_t out_stride;
    int k, n_embd;
};
// grid (n_embd / 128, T): each token's outputs - the experts in plan order (an expert off the device adds 0, or its
// CPU-lane part when cpu_pmask says the lane answered it: the same place in the sum either way), then the CPU lane's
// summed part and the shared expert's (x3's combine)
__global__ void __launch_bounds__(128) mx_combine_kernel(const CombArgs a) {
    pdl_wait();
    pdl_trigger();
    const int t = blockIdx.y, r = blockIdx.x * 128 + threadIdx.x;
    // (the pick mask from the host's answer, read once a block: host-mapped, every thread's own read of it cost the
    //  kernel ~10x its time on two RTX PRO 6000s)
    __shared__ int s_pm, s_cf;
    if (threadIdx.x == 0) {
        s_pm = a.cpu_pmask != nullptr ? a.cpu_pmask[t] : 0;
        s_cf = a.cpu_flag != nullptr ? a.cpu_flag[t] : 0;
    }
    __syncthreads();
    if (r >= a.n_embd) return;
    float p[8];
    const int pm = s_pm;
    for (int i = 0; i < a.k; ++i) {
        const int e = t * 8 + i;
        p[i] = a.plan_ptr[e] != 0ull ? a.part[(size_t) e * a.n_embd + r]
               : (pm >> i) & 1  ? a.cpu_picks[(size_t) e * a.cpu_pick_stride + r]
                                : 0.0f;
    }
    float cp_val = 0.0f;
    const float* cp_ptr = nullptr;
    if (s_cf == 2) {
        cp_val = __half2float(reinterpret_cast<const __half*>(a.cpu_part + (size_t) t * a.cpu_stride)[r]);
        cp_ptr = &cp_val;
    } else if (s_cf) {
        cp_ptr = a.cpu_part + (size_t) t * a.cpu_stride + r;
    }
    a.out[(size_t) t * a.out_stride + r] =
        combine(a.plan_w + t * 8, p, a.k, cp_ptr,
                a.sh_out != nullptr ? a.sh_out[(size_t) t * a.n_embd + r] : 0.0f);
}

// (TLLX_LIVE_combine_vec) grid (n_embd / 512, T): 4 floats per thread (16-byte coalesced PCIe reads of cpu_part,
// 4x fewer blocks = 4x fewer cpu_flag PCIe reads, plan_ptr/plan_w cached in shared memory). Exact same FMA/FADD order.
__global__ void __launch_bounds__(128) mx_combine_vec_kernel(const CombArgs a) {
    pdl_wait();
    pdl_trigger();
    const int t = blockIdx.y;
    const int q = blockIdx.x * 128 + threadIdx.x;
    const int r = q * 4;
    __shared__ int s_cf;
    __shared__ unsigned long long s_ptr[8];
    __shared__ float s_w[8];
    if (threadIdx.x == 0) s_cf = a.cpu_flag != nullptr ? a.cpu_flag[t] : 0;
    if ((int) threadIdx.x < a.k) {
        const int e = t * 8 + (int) threadIdx.x;
        s_ptr[threadIdx.x] = a.plan_ptr[e];
        s_w[threadIdx.x] = a.plan_w[e];
    }
    __syncthreads();
    if (r >= a.n_embd) return;
    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
    for (int i = 0; i < a.k; ++i) {
        float4 pv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (s_ptr[i] != 0ull) {
            const int e = t * 8 + i;
            pv = ((const float4*) (a.part + (size_t) e * a.n_embd))[q];
        }
        const float wi = s_w[i];
        m0 = __fmaf_rn(wi, pv.x, m0);
        m1 = __fmaf_rn(wi, pv.y, m1);
        m2 = __fmaf_rn(wi, pv.z, m2);
        m3 = __fmaf_rn(wi, pv.w, m3);
    }
    if (s_cf == 2) {
        // (Wave 10, TLLX_LIVE_combine_fp16=1) half-precision CPU->GPU1 wire: 8-byte uint2 instead of 16-byte float4
        const uint2 hv = ((const uint2*) (a.cpu_part + (size_t) t * a.cpu_stride))[q];
        const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&hv.x));
        const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&hv.y));
        m0 = __fadd_rn(m0, lo.x);
        m1 = __fadd_rn(m1, lo.y);
        m2 = __fadd_rn(m2, hi.x);
        m3 = __fadd_rn(m3, hi.y);
    } else if (s_cf) {
        const float4 cv = ((const float4*) (a.cpu_part + (size_t) t * a.cpu_stride))[q];
        m0 = __fadd_rn(m0, cv.x);
        m1 = __fadd_rn(m1, cv.y);
        m2 = __fadd_rn(m2, cv.z);
        m3 = __fadd_rn(m3, cv.w);
    }
    const float4 sv = a.sh_out != nullptr ? ((const float4*) (a.sh_out + (size_t) t * a.n_embd))[q]
                                          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    ((float4*) (a.out + (size_t) t * a.out_stride))[q] =
        make_float4(__fadd_rn(m0, sv.x), __fadd_rn(m1, sv.y), __fadd_rn(m2, sv.z), __fadd_rn(m3, sv.w));
}

// late (or null): takes v when the wait has to start, so the host learns that its answer came after it was needed.
// Wave 10B: also mirrors h_flag[0..n_flag-1] (<= 64 B) into VRAM d_flag in one PCIe read so mx_combine* blocks avoid
// reading cpu_flag[t] over PCIe dozens of times per token.
__global__ void mx_wait_kernel(const unsigned* p, unsigned v, unsigned* late,
                               const int* h_flag, int* d_flag, int n_flag) {
    pdl_wait();
    const int tid = (int) threadIdx.x;
    if (tid == 0) {
        if (late != nullptr && *(volatile const unsigned*) p != v) {
            *(volatile unsigned*) late = v;
            __threadfence_system();
        }
        while (*(volatile const unsigned*) p != v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            __nanosleep(200);
#endif
        }
        __threadfence_system();
    }
    __syncwarp();
    if (d_flag != nullptr && h_flag != nullptr) {
        for (int i = tid; i < n_flag; i += blockDim.x) d_flag[i] = *(volatile const int*) (h_flag + i);
    }
    __syncwarp();
    if (tid == 0) pdl_trigger();   // (only after the wait and flag mirror: ds4_pdl.cuh)
}

// ---------------------------------------------------------------- the prompt path's expert sets
// a set's expert i (blob wbase + i stride) owns the sorted rows [bounds[i], bounds[i + 1]); local row = sorted row -
// row0.  A block: BM of its rows x BN outputs, the weights dequantised a 32-value block at a time into shared memory,
// F32 FMAs (each thread TM x TN outputs)
constexpr int BM = 64, BN = 64, TM = 4, TN = 4;
static_assert((BM / TM) * (BN / TN) == kThreads, "one output tile a thread");

struct SetK {
    const uint8_t* wbase;
    size_t stride;
    size_t tr[3];
    const int* bounds;
    int row0;
    int n_embd, n_ff;
    float limit;
    const float* xf;      // gate / up: F32 input rows x[idx[local]] (ldx)
    const int* idx;
    const __half* xh;     // down: F16 rows (ldx)
    int ldx;
    __half* h;            // gate / up: F16 out
    float* y;             // down: F32 out
    int ldo;
    int skip_le;          // the experts of at most this many rows left out (the light kernels took them; ds4_iq.cuh)
    int xh_vec;           // (AMD's tiles) xh 16-byte aligned F16 rows - gate / up too when the caller gave them (x16, the
                          // rows_f16 of xf: the same bits) - read 8 values a load
};

// one 32-value block of BN weight rows (rows c0 .., row bytes rb, block kb) -> ws[32][BN + 1]
__device__ __forceinline__ void mx_tile(const uint8_t* w, size_t rb, int c0, int kb, const float* lut,
                                        float (*ws)[BN + 1]) {
    const int r = threadIdx.x >> 2, q = threadIdx.x & 3;   // row r of the tile, values [8 q, 8 q + 8)
    const uint8_t* p = w + (size_t) (c0 + r) * rb + (size_t) kb * kMxBytes;
    const float d = e8m0_half(p[0]);
    const int b0 = (q & 1) * 8, hi = q >> 1;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t c = p[1 + b0 + j];
        ws[q * 8 + j][r] = lut[hi ? (c >> 4) : (c & 15u)] * d;
    }
}

template <bool GATE_UP>
__global__ void __launch_bounds__(kThreads) mx_set_kernel(const SetK a) {
    pdl_wait();
    pdl_trigger();
    __shared__ float lut[16];
    __shared__ float wg[32][BN + 1];
    __shared__ float wu[GATE_UP ? 32 : 1][BN + 1];
    __shared__ float xs[BM][33];
    __shared__ int src[BM];
    lut_init(lut);
    const int e = blockIdx.z;
    const int lo = a.bounds[e] - a.row0, hi = a.bounds[e + 1] - a.row0;
    const int r0 = lo + blockIdx.x * BM;
    if (r0 >= hi || hi - lo <= a.skip_le) return;   // (uniform: before any barrier but lut_init's writes, which nobody
                                                    // reads then; skip_le: the light kernels' experts)
    const int nr = min(BM, hi - r0);
    const int c0 = blockIdx.y * BN;
    const uint8_t* blob = a.wbase + (size_t) e * a.stride;
    const int K = GATE_UP ? a.n_embd : a.n_ff;
    const size_t rb = mx_row_bytes(K);
    const int tid = (int) threadIdx.x;
    if (tid < BM) src[tid] = tid < nr ? (GATE_UP ? a.idx[r0 + tid] : r0 + tid) : -1;
    __syncthreads();
    const int ty = threadIdx.x / (BN / TN), tx = threadIdx.x % (BN / TN);
    float ag[TM][TN], au[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) ag[i][j] = au[i][j] = 0.0f;
    for (int kb = 0; kb < K / kMxBlock; ++kb) {
        mx_tile(blob + a.tr[GATE_UP ? 0 : 2], rb, c0, kb, lut, wg);
        if (GATE_UP) mx_tile(blob + a.tr[1], rb, c0, kb, lut, wu);
        for (int i = threadIdx.x; i < BM * kMxBlock; i += kThreads) {   // the rows' 32 inputs
            const int r = i / kMxBlock, c = i % kMxBlock, sr = src[r];
            float v = 0.0f;
            if (sr >= 0) {
                const size_t at = (size_t) sr * a.ldx + (size_t) kb * kMxBlock + c;
                v = GATE_UP ? a.xf[at] : __half2float(a.xh[at]);
            }
            xs[r][c] = v;
        }
        __syncthreads();
#pragma unroll 8
        for (int kk = 0; kk < kMxBlock; ++kk) {
            float xv[TM], gw[TN], uw[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) xv[i] = xs[ty * TM + i][kk];
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                gw[j] = wg[kk][tx * TN + j];
                if (GATE_UP) uw[j] = wu[kk][tx * TN + j];
            }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    ag[i][j] = fmaf(xv[i], gw[j], ag[i][j]);
                    if (GATE_UP) au[i][j] = fmaf(xv[i], uw[j], au[i][j]);
                }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int r = ty * TM + i;
        if (r >= nr) continue;
        const size_t lr = (size_t) (r0 + r);
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int c = c0 + tx * TN + j;
            if (GATE_UP) a.h[lr * a.ldo + c] = __float2half_rn(swiglu(ag[i][j], au[i][j], a.limit));
            else a.y[lr * a.ldo + c] = ag[i][j];
        }
    }
}

// the same on the tensor cores: a block BM rows x BN outputs, 8 warps each 16 rows x 32 outputs (2 fragments, gate and
// up: 4), a 32-value MXFP4 block of K a step (2 WMMA k-steps), the tiles in shared memory as F16
#if !defined(MAYA_USE_HIP)
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
namespace wm = nvcuda::wmma;
#endif
constexpr int kLdT = 40;   // halves a tile row (32 + 8: WMMA wants a multiple of 8; the pad spreads the banks)
template <bool GATE_UP>
__global__ void __launch_bounds__(kThreads) mx_set_tc_kernel(const SetK a) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700   // (WMMA: sm_70+; Pascal builds keep an empty body - wmma_set() never launches it there)
    pdl_wait();
    pdl_trigger();
    struct Tiles {
        __half x[BM][kLdT], wg[BN][kLdT], wu[GATE_UP ? BN : 1][kLdT];
    };
    struct Out {
        float g[BM][BN + 4], u[GATE_UP ? BM : 1][BN + 4];
    };
    __shared__ __align__(32) unsigned char smem[sizeof(Tiles) > sizeof(Out) ? sizeof(Tiles) : sizeof(Out)];
    __shared__ float lut[16];
    __shared__ int src[BM];
    Tiles& T = *reinterpret_cast<Tiles*>(smem);
    Out& O = *reinterpret_cast<Out*>(smem);
    lut_init(lut);
    const int e = blockIdx.z;
    const int lo = a.bounds[e] - a.row0, hi = a.bounds[e + 1] - a.row0;
    const int r0 = lo + blockIdx.x * BM;
    if (r0 >= hi || hi - lo <= a.skip_le) return;   // (uniform; skip_le: the light kernels' experts)
    const int nr = min(BM, hi - r0);
    const int c0 = blockIdx.y * BN;
    const uint8_t* blob = a.wbase + (size_t) e * a.stride;
    const int K = GATE_UP ? a.n_embd : a.n_ff;
    const size_t rb = mx_row_bytes(K);
    const int tid = (int) threadIdx.x, warp = tid >> 5;
    if (tid < BM) src[tid] = tid < nr ? (GATE_UP ? a.idx[r0 + tid] : r0 + tid) : -1;
    __syncthreads();
    const int wm_ = warp >> 1, wn = (warp & 1) * 2;   // the warp's 16 rows, its 2 x 16 outputs
    wm::fragment<wm::accumulator, 16, 16, 16, float> fg[2], fu[2];
    for (int j = 0; j < 2; ++j) {
        wm::fill_fragment(fg[j], 0.0f);
        wm::fill_fragment(fu[j], 0.0f);
    }
    const int tr = tid >> 2, tq = tid & 3;   // the thread's tile row, its 8 values [8 tq, 8 tq + 8)
    for (int kb = 0; kb < K / kMxBlock; ++kb) {
        {   // the weights: row tr of the outputs, values 8 tq ..
            for (int m = 0; m < (GATE_UP ? 2 : 1); ++m) {
                const uint8_t* q = blob + a.tr[GATE_UP ? m : 2] + (size_t) (c0 + tr) * rb + (size_t) kb * kMxBytes;
                const float d = e8m0_half(q[0]);
                const int b0 = (tq & 1) * 8, hn = tq >> 1;
                __half* dst = m == 0 ? &T.wg[tr][tq * 8] : &T.wu[tr][tq * 8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t c = q[1 + b0 + j];
                    dst[j] = __float2half_rn(lut[hn ? (c >> 4) : (c & 15u)] * d);
                }
            }
            // the inputs: row tr, values 8 tq ..
            const int sr = src[tr];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                __half v = __float2half_rn(0.0f);
                if (sr >= 0) {
                    const size_t at = (size_t) sr * a.ldx + (size_t) kb * kMxBlock + tq * 8 + j;
                    v = GATE_UP ? __float2half_rn(a.xf[at]) : a.xh[at];
                }
                T.x[tr][tq * 8 + j] = v;
            }
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> fa;
            wm::load_matrix_sync(fa, &T.x[wm_ * 16][kk], kLdT);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> fb;
                wm::load_matrix_sync(fb, &T.wg[(wn + j) * 16][kk], kLdT);
                wm::mma_sync(fg[j], fa, fb, fg[j]);
                if (GATE_UP) {
                    wm::load_matrix_sync(fb, &T.wu[(wn + j) * 16][kk], kLdT);
                    wm::mma_sync(fu[j], fa, fb, fu[j]);
                }
            }
        }
        __syncthreads();
    }
    for (int j = 0; j < 2; ++j) {
        wm::store_matrix_sync(&O.g[wm_ * 16][(wn + j) * 16], fg[j], BN + 4, wm::mem_row_major);
        if (GATE_UP) wm::store_matrix_sync(&O.u[wm_ * 16][(wn + j) * 16], fu[j], BN + 4, wm::mem_row_major);
    }
    __syncthreads();
    for (int i = tid; i < BM * BN; i += kThreads) {
        const int r = i / BN, c = i % BN;
        if (r >= nr) continue;
        const size_t lr = (size_t) (r0 + r);
        if (GATE_UP) a.h[lr * a.ldo + c0 + c] = __float2half_rn(swiglu(O.g[r][c], O.u[r][c], a.limit));
        else a.y[lr * a.ldo + c0 + c] = O.g[r][c];
    }
#endif
}
#endif
#if defined(MAYA_USE_HIP)
// the same on an AMD wave32 GPU's WMMA (RDNA3 / RDNA3.5 gfx11, RDNA4 gfx12): 8 waves each 16 rows x 32 outputs, the
// tiles in shared memory as F16, F32 accumulation - each lane gives its row / column's 16 values of a k-step (gfx12:
// its half of them), and holds 8 of the 16 x 16 results (rows 2 i + hi on gfx11, 8 hi + i on gfx12; column lane % 16)
using h16v = _Float16 __attribute__((ext_vector_type(16)));
using f8v = float __attribute__((ext_vector_type(8)));
__device__ __forceinline__ f8v set_wmma(h16v a, h16v b, f8v c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#elif defined(__gfx1200__) || defined(__gfx1201__)
    using h8 = _Float16 __attribute__((ext_vector_type(8)));
    const int k0 = (threadIdx.x & 31) / 16 * 8;
    h8 aa, bb;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        aa[i] = a[k0 + i];
        bb[i] = b[k0 + i];
    }
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(aa, bb, c);
#else
    __builtin_trap();
    return c;
#endif
}
__device__ __forceinline__ int set_wmma_row(int i, int hi) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return 8 * hi + i;
#else
    return 2 * i + hi;
#endif
}
constexpr int kLdH = 40;   // halves a tile row (32 + 8: the pad spreads the banks)
template <bool GATE_UP>
__global__ void __launch_bounds__(kThreads) mx_set_wmma_kernel(const SetK a) {
    pdl_wait();
    pdl_trigger();
    struct Tiles {
        _Float16 x[BM][kLdH], wg[BN][kLdH], wu[GATE_UP ? BN : 1][kLdH];
    };
    // (the results go out from the accumulators, whose rows set_wmma_row knows: no 64 x 64 staging of them - 15 KB of
    // shared memory a block, not 35, so more blocks a CU)
    __shared__ __align__(16) unsigned char smem[sizeof(Tiles)];
    __shared__ float lut[16];
    __shared__ int src[BM];
    Tiles& T = *reinterpret_cast<Tiles*>(smem);
    lut_init(lut);
    const int e = blockIdx.z;
    const int lo = a.bounds[e] - a.row0, hi_r = a.bounds[e + 1] - a.row0;
    const int r0 = lo + blockIdx.x * BM;
    if (r0 >= hi_r || hi_r - lo <= a.skip_le) return;   // (uniform; skip_le: the light kernels' experts)
    const int nr = min(BM, hi_r - r0);
    const int c0 = blockIdx.y * BN;
    const uint8_t* blob = a.wbase + (size_t) e * a.stride;
    const int K = GATE_UP ? a.n_embd : a.n_ff;
    const size_t rb = mx_row_bytes(K);
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    if (tid < BM) src[tid] = tid < nr ? (GATE_UP ? a.idx[r0 + tid] : r0 + tid) : -1;
    __syncthreads();
    const int wm_ = warp >> 1, wn = (warp & 1) * 2;   // the wave's 16 rows, its 2 x 16 outputs
    f8v fg[2], fu[2];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) fg[j][i] = fu[j][i] = 0.0f;
    const int tr = tid >> 2, tq = tid & 3;   // the thread's tile row, its 8 values [8 tq, 8 tq + 8)
    for (int kb = 0; kb < K / kMxBlock; ++kb) {
        for (int m = 0; m < (GATE_UP ? 2 : 1); ++m) {
            const uint8_t* q = blob + a.tr[GATE_UP ? m : 2] + (size_t) (c0 + tr) * rb + (size_t) kb * kMxBytes;
            const float d = e8m0_half(q[0]);
            const int b0 = (tq & 1) * 8, hn = tq >> 1;
            _Float16* dst = m == 0 ? &T.wg[tr][tq * 8] : &T.wu[tr][tq * 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t cc = q[1 + b0 + j];
                dst[j] = (_Float16) (lut[hn ? (cc >> 4) : (cc & 15u)] * d);
            }
        }
        const int sr = src[tr];
        if (a.xh_vec) {   // (F16 rows: 8 values in one 16-byte load)
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (sr >= 0) v = *reinterpret_cast<const uint4*>(a.xh + (size_t) sr * a.ldx + (size_t) kb * kMxBlock + tq * 8);
            *reinterpret_cast<uint4*>(&T.x[tr][tq * 8]) = v;
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float v = 0.0f;
                if (sr >= 0) {
                    const size_t at = (size_t) sr * a.ldx + (size_t) kb * kMxBlock + tq * 8 + j;
                    v = GATE_UP ? a.xf[at] : __half2float(a.xh[at]);
                }
                T.x[tr][tq * 8 + j] = (_Float16) v;
            }
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            h16v av;
#pragma unroll
            for (int i = 0; i < 16; ++i) av[i] = T.x[wm_ * 16 + l16][kk + i];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                h16v bv;
#pragma unroll
                for (int i = 0; i < 16; ++i) bv[i] = T.wg[(wn + j) * 16 + l16][kk + i];
                fg[j] = set_wmma(av, bv, fg[j]);
                if (GATE_UP) {
#pragma unroll
                    for (int i = 0; i < 16; ++i) bv[i] = T.wu[(wn + j) * 16 + l16][kk + i];
                    fu[j] = set_wmma(av, bv, fu[j]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = wm_ * 16 + set_wmma_row(i, hi), cc = (wn + j) * 16 + l16;
            if (r >= nr) continue;
            const size_t lr = (size_t) (r0 + r);
            if (GATE_UP) a.h[lr * a.ldo + c0 + cc] = __float2half_rn(swiglu(fg[j][i], fu[j][i], a.limit));
            else a.y[lr * a.ldo + c0 + cc] = fg[j][i];
        }
}
#endif
inline bool current_device(int& dev) {
    dev = t_bound_dev;
    return dev >= 0 || cudaGetDevice(&dev) == cudaSuccess;
}
// sm_70 and later (WMMA F16) / AMD gfx11, gfx12 (wave32 WMMA); MAYA_DS4_NO_TC=1 keeps the F32 kernel - per device
// (the GPUs of a run need not be of one generation: a card before sm_70 beside newer ones keeps its F32 kernel)
bool tc_ok() {
    static const bool off = [] {
        const char* v = std::getenv("MAYA_DS4_NO_TC");
        return v != nullptr && v[0] == '1';
    }();
    static std::atomic<int> known[64];   // 0: not asked yet, 1: no, 2: yes
    int dev = 0;
    if (off || !current_device(dev) || dev < 0 || dev >= 64) return false;
    int k = known[dev].load(std::memory_order_relaxed);
    if (k == 0) {
        bool ok = false;
#if defined(MAYA_USE_HIP)
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess)
            for (const char* p : {"gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1200", "gfx1201"})
                ok = ok || std::strncmp(prop.gcnArchName, p, 7) == 0;
#else
        int major = 0;
        ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 7;
#endif
        k = ok ? 2 : 1;
        known[dev].store(k, std::memory_order_relaxed);
    }
    return k == 2;
}

// ---------------------------------------------------------------- scratch
constexpr int kMaxEmbd = 8192;
constexpr int kMaxQK = 32768;   // a Q8_0 GEMV's inputs at most
struct Scratch {
    float* part = nullptr;   // [8][kMaxEmbd]: a token's experts' down outputs
    int8_t *xq = nullptr, *hq = nullptr, *mq = nullptr;   // int8 rows: x [kMaxEnt], h [kMaxEnt * 8], the GEMVs'
    float *xd = nullptr, *hd = nullptr, *md = nullptr;     // [kMaxMvJobs * kMaxMvCols] inputs; their scales
    int2 *xs = nullptr, *hs = nullptr;                     // (Wave 11B) precomputed IQ1_S sub-block sums (-14*s, -18*s)
    bool gpuexp_zeroed = false;
    float* cpu_part_d = nullptr;   // stream-local packed response rows
    int* cpu_flag_d = nullptr;   // [kMaxEnt]: VRAM mirror of host cpu_flag written by mx_wait_kernel
};
// Published contexts live for the process, as do the captured pointers.
// Only an unpublished (failed or competing) allocation needs CUDA teardown.
struct StreamContext {
    int device;
    cudaStream_t stream;
    Scratch scratch;
    StreamContext* next = nullptr;
    StreamContext(int d, cudaStream_t s) : device(d), stream(s) {}
    ~StreamContext() {
        auto release = [](void* p) { if (p) cudaFree(p); };
        release(scratch.part);
        release(scratch.xq); release(scratch.xd);
        release(scratch.hq); release(scratch.hd);
        release(scratch.mq); release(scratch.md);
        release(scratch.xs); release(scratch.hs);
        release(scratch.cpu_part_d);
        release(scratch.cpu_flag_d);
    }
};
std::atomic<StreamContext*> contexts{nullptr};

Scratch* scratch(cudaStream_t s) {
    int dev;
    if (!current_device(dev)) return nullptr;
    static thread_local StreamContext* cached = nullptr;
    auto matches = [&](StreamContext* c) { return c->device == dev && c->stream == s; };
    if (cached && matches(cached)) return &cached->scratch;
    StreamContext* head = contexts.load(std::memory_order_acquire);
    for (auto* c = head; c; c = c->next)
        if (matches(c)) return &(cached = c)->scratch;
    auto pending = std::make_unique<StreamContext>(dev, s);
    Scratch& sc = pending->scratch;
    const size_t nx = (size_t) kMaxEnt * kMaxEmbd, nh = (size_t) kMaxEnt * 8 * kMaxEmbd,
                 nm = (size_t) x3::kMaxMvJobs * kDs4MaxMvCols * kMaxQK;
    if (cudaMalloc(&sc.part, (size_t) 8 * kMaxEmbd * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&sc.xq, nx) != cudaSuccess || cudaMalloc(&sc.xd, nx / 32 * 4) != cudaSuccess ||
        cudaMalloc(&sc.hq, nh) != cudaSuccess || cudaMalloc(&sc.hd, nh / 32 * 4) != cudaSuccess ||
        cudaMalloc(&sc.mq, nm) != cudaSuccess || cudaMalloc(&sc.md, nm / 32 * 4) != cudaSuccess ||
        cudaMalloc(&sc.xs, nx / 32 * sizeof(int2)) != cudaSuccess ||
        cudaMalloc(&sc.hs, nh / 32 * sizeof(int2)) != cudaSuccess ||
        cudaMalloc(&sc.cpu_part_d, nx * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&sc.cpu_flag_d, (size_t) kMaxEnt * sizeof(int)) != cudaSuccess) {
        fail("scratch: cudaMalloc failed");
        return nullptr;
    }
    for (;;) {
        pending->next = head;
        if (contexts.compare_exchange_strong(head, pending.get(), std::memory_order_acq_rel)) {
            cached = pending.release();
            return &cached->scratch;
        }
        // Only inspect contexts added since the last lookup.
        for (auto* c = head; c != pending->next; c = c->next)
            if (matches(c)) return &(cached = c)->scratch;
    }
}

bool mx_geometry(const char* who, int k, int n_embd, int n_ff) {
    if (k < 1 || k > 8 || n_embd % BN != 0 || n_ff % BN != 0 || n_embd > kMaxEmbd || n_ff % kMxBlock != 0) {
        std::fprintf(stderr, "ds4 gguf %s: geometry not covered (k %d n_embd %d n_ff %d)\n", who, k, n_embd, n_ff);
        g_errors.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    return true;
}

}  // namespace

// ---------------------------------------------------------------- entry points
bool prepare(cudaStream_t s) { return scratch(s) != nullptr; }

namespace {
std::atomic<int> g_q8_mode{-1};   // (tests: q8_mode)
bool q8_env(const char* name) {   // (unset: on)
    const char* v = std::getenv((std::string("MAYA_") + name).c_str());
    if (v == nullptr) v = std::getenv(name);
    return v == nullptr || std::atoi(v) != 0;
}
}  // namespace
bool q8_batch() {   // a mv call's int8 inputs in one launch (DS4_Q8_BATCH=0: a launch a job, as before)
    const int m = g_q8_mode.load(std::memory_order_relaxed);
    if (m >= 0) return (m & 1) != 0;
    static const bool on = [] {
        const bool b = q8_env("DS4_Q8_BATCH");
        if (!b) std::fprintf(stderr, "ds4: a GEMV call's int8 inputs rounded a launch a job (DS4_Q8_BATCH=0)\n");
        return b;
    }();
    return on;
}
bool q8_share() {   // jobs on one input share its rounding (DS4_Q8_SHARE=0: each job its own, as before)
    const int m = g_q8_mode.load(std::memory_order_relaxed);
    if (m >= 0) return (m & 2) != 0;
    static const bool on = [] {
        const bool b = q8_env("DS4_Q8_SHARE");
        if (!b) std::fprintf(stderr, "ds4: each GEMV job rounds its own int8 input (DS4_Q8_SHARE=0)\n");
        return b;
    }();
    return on;
}
#ifdef DS4_Q6_BENCH
void q6_bench_quant(const iq::MvJob* jobs, const x3::MvJob* input, int n, cudaStream_t s) {
    Q8Jobs batch{};
    for (int i = 0; i < n; ++i) {
        const auto& b = jobs[i];
        batch.j[i] = {input[i].xf, size_t(b.k), const_cast<int8_t*>(b.xq), const_cast<float*>(b.xd), b.k, b.ncol};
    }
    q8_quant_jobs(batch, n, s);
}
#endif

void q8_mode(int m) { g_q8_mode.store(m, std::memory_order_relaxed); }

// DS4_Q8_CHECK=1 (at load, before any request): eight jobs - k 5120 / 2304 / 256 / 32, rows 1 / 4 / 16, strided rows,
// two jobs reading one input with other k, two of the same input, stride, rows and k, values with zero blocks,
// negative zeros, halves at the rounding, tiny and large magnitudes - rounded by the per-job launches, each job its own
// (no sharing), into a set of outputs filled 0xA5, then by mv's batched launch with sharing (Q8Round) into a second
// set filled 0xA5 and a third filled 0x5A, each job's int8 rows and scales between 256 guard bytes.  Only the last job
// may share (the second's twin): every other one reads its own rows.  What each job reads must be the same as the
// first set's rows of that job byte for byte (every int8, every scale's bits); the guards stay 0xA5 / 0x5A (none
// touched past a job's rows or k), and the sharing job's own rows and scales are never written.  The uploads, the
// fills and the launches on one stream of its own, their end waited for, bounded; a CUDA error, a mismatch or no clean
// end in time fails the load (without a clean end everything is kept).  No tolerance: the batched kernel runs the
// per-job one's code
bool q8_batch_check(int dev, std::string& err) {
    struct Spec {
        int k, rows, ldx, input;
    };
    static const Spec spec[x3::kMaxMvJobs] = {{5120, 1, 5120, 0}, {2304, 4, 2368, 1}, {256, 16, 288, 2},
                                              {32, 1, 32, 3},     {5120, 4, 5248, 4}, {2304, 1, 5120, 0},
                                              {32, 16, 64, 5},    {2304, 4, 2368, 1}};
    constexpr int kInputs = 6;
    constexpr int kTwin = 7, kTwinOf = 1;   // (the job that shares, the one it shares)
    constexpr size_t kGuard = 256;
    const char* where = "";
    auto fail_at = [&](const std::string& why) {
        err = "Q8 batch check on CUDA" + std::to_string(dev) + ": " + why;
        std::fprintf(stderr, "ds4: CUDA%d Q8 batch check FAILED: %s\n", dev, why.c_str());
        return false;
    };
    // the inputs (host): a fixed generator; block kinds by the block's index
    std::vector<std::vector<float>> in((size_t) kInputs);
    for (int i = 0; i < x3::kMaxMvJobs; ++i) {
        const Spec& p = spec[i];
        std::vector<float>& v = in[(size_t) p.input];
        v.resize(std::max(v.size(), (size_t) p.rows * (size_t) p.ldx), 0.0f);
    }
    uint32_t st = 0x9e3779b9u;
    auto rnd = [&]() { st = st * 1664525u + 1013904223u; return st; };
    for (auto& v : in)
        for (size_t c = 0; c < v.size(); ++c) {
            const size_t blk = c / 32;
            const int lane = (int) (c % 32);
            const float u = (float) (int) (rnd() % 2001u - 1000u) / 250.0f;   // -4 .. 4
            switch (blk % 8) {
                case 0: v[c] = 0.0f; break;                                     // a block of zeros (scale 0)
                case 1: v[c] = lane == 0 ? -127.0f : (float) (lane - 16) + 0.5f; break;   // halves at scale 1
                case 2: v[c] = lane % 3 == 0 ? -0.0f : u * 1e-30f; break;       // tiny, negative zeros
                case 3: v[c] = u * 1e30f; break;                                // large
                case 4: v[c] = lane == 5 ? 127.0f * 3.0f : u; break;            // a lone maximum
                default: v[c] = u * (float) (1 + blk % 5); break;
            }
        }
    int cur = 0;
    cudaGetDevice(&cur);
    if (cudaSetDevice(dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return fail_at("cudaSetDevice");
    }
    // the outputs: each job's int8 rows then its scales, each between guards; three sets in one allocation
    size_t qat[x3::kMaxMvJobs], dat[x3::kMaxMvJobs], set_bytes = 0, payload_q = 0, payload_d = 0;
    for (int i = 0; i < x3::kMaxMvJobs; ++i) {
        const size_t qn = (size_t) spec[i].rows * (size_t) spec[i].k, dn = qn / 32 * sizeof(float);
        qat[i] = set_bytes + kGuard;
        set_bytes = qat[i] + qn + kGuard;
        dat[i] = set_bytes + kGuard;
        set_bytes = dat[i] + dn + kGuard;
        payload_q += qn;
        payload_d += dn / sizeof(float);
    }
    // the inputs held until their uploads are known to have ended: uploaded on the check's own stream, before its
    // kernels on that stream (no default-stream ordering relied on)
    auto* held = new std::vector<std::vector<float>>(std::move(in));
    std::vector<float*> dx((size_t) kInputs, nullptr);
    uint8_t *out = nullptr, *back = nullptr;   // (back: the three sets read back, pinned, on the same stream)
    cudaStream_t s = nullptr;
    cudaEvent_t ev = nullptr;
    bool ok = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess &&
              cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess &&
              cudaMalloc((void**) &out, 3 * set_bytes) == cudaSuccess &&
              cudaMallocHost((void**) &back, 3 * set_bytes) == cudaSuccess;
    bool submitted = false;   // (anything enqueued on s: waited for before any free)
    for (int j = 0; ok && j < kInputs; ++j) {
        const std::vector<float>& v = (*held)[(size_t) j];
        ok = cudaMalloc((void**) &dx[(size_t) j], v.size() * sizeof(float)) == cudaSuccess;
        if (ok) {
            submitted = true;
            ok = cudaMemcpyAsync(dx[(size_t) j], v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice, s) ==
                 cudaSuccess;
        }
    }
    where = "setup";
    int reads[3][x3::kMaxMvJobs];   // (sets 1 and 2: the job whose rows job i reads)
    for (int b = 0; b < 3; ++b)
        for (int i = 0; i < x3::kMaxMvJobs; ++i) reads[b][i] = i;
    if (ok) {
        uint8_t* set[3] = {out, out + set_bytes, out + 2 * set_bytes};
        ok = cudaMemsetAsync(set[0], 0xA5, set_bytes, s) == cudaSuccess &&
             cudaMemsetAsync(set[1], 0xA5, set_bytes, s) == cudaSuccess &&
             cudaMemsetAsync(set[2], 0x5A, set_bytes, s) == cudaSuccess;
        for (int i = 0; ok && i < x3::kMaxMvJobs; ++i)
            q8_quant(dx[(size_t) spec[i].input], (size_t) spec[i].ldx, spec[i].rows, spec[i].k,
                     (int8_t*) (set[0] + qat[i]), (float*) (set[0] + dat[i]), s);
        for (int b = 1; ok && b < 3; ++b) {
            Q8Round R;
            R.batch = true;
            R.share = true;
            for (int i = 0; i < x3::kMaxMvJobs; ++i) {
                const int8_t* rq = nullptr;
                const float* rd = nullptr;
                R.add(dx[(size_t) spec[i].input], (size_t) spec[i].ldx, spec[i].rows, spec[i].k,
                      (int8_t*) (set[b] + qat[i]), (float*) (set[b] + dat[i]), rq, rd, s);
                int j = 0;   // (the job whose rows these are; kMaxMvJobs: none of them)
                while (j < x3::kMaxMvJobs &&
                       !((const uint8_t*) rq == set[b] + qat[j] && (const uint8_t*) rd == set[b] + dat[j]))
                    ++j;
                reads[b][i] = j;
            }
            R.flush(s);
        }
        const bool launched = cudaGetLastError() == cudaSuccess;
        ok = ok && launched &&
             cudaMemcpyAsync(back, out, 3 * set_bytes, cudaMemcpyDeviceToHost, s) == cudaSuccess;   // (before the event)
        where = launched ? "completion" : "launch";
    }
    // the end of whatever went in (the uploads, the fills, the launches, the readback): its event, else the stream
    // itself, bounded; only a clean end frees anything (an error or no end in time: everything kept - the inputs, the
    // device outputs, the pinned readback, the stream - and the load fails)
    bool done = !submitted;
    if (submitted) {
        const bool recorded = cudaEventRecord(ev, s) == cudaSuccess;
        ok = ok && recorded;
        const auto t0 = std::chrono::steady_clock::now();
        cudaError_t q;
        while ((q = recorded ? cudaEventQuery(ev) : cudaStreamQuery(s)) == cudaErrorNotReady &&
               std::chrono::steady_clock::now() - t0 < std::chrono::seconds(10))
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        done = q == cudaSuccess;
        if (q == cudaErrorNotReady) where = "no end in 10 s";
        else if (!done) where = "an error at the end";
        ok = ok && done;
    }
    std::vector<uint8_t> h;
    if (ok) h.assign(back, back + 3 * set_bytes);
    else (void) cudaGetLastError();
    if (done) {
        for (float* p : dx)
            if (p != nullptr) cudaFree(p);
        if (out != nullptr) cudaFree(out);
        if (back != nullptr) cudaFreeHost(back);
        if (ev != nullptr) cudaEventDestroy(ev);
        if (s != nullptr) cudaStreamDestroy(s);
        delete held;
    }
    cudaSetDevice(cur);
    if (!ok) return fail_at(std::string("a CUDA error or no end (") + where + ")");
    for (int b = 1; b < 3; ++b)   // (the twin reads its original's rows, every other job its own)
        for (int i = 0; i < x3::kMaxMvJobs; ++i)
            if (reads[b][i] != (i == kTwin ? kTwinOf : i)) {
                char m[160];
                std::snprintf(m, sizeof m, "job %d reads job %d's rows (expected %d's)", i, reads[b][i],
                              i == kTwin ? kTwinOf : i);
                return fail_at(m);
            }
    const uint8_t *a = h.data(), *b = a + set_bytes, *c = b + set_bytes;
    for (int i = 0; i < x3::kMaxMvJobs; ++i) {
        const size_t qn = (size_t) spec[i].rows * (size_t) spec[i].k, dn = qn / 32 * sizeof(float);
        const size_t lo[4] = {qat[i] - kGuard, qat[i] + qn, dat[i] - kGuard, dat[i] + dn};   // the guards
        for (size_t g : lo)
            for (size_t o = g; o < g + kGuard; ++o)
                if (a[o] != 0xA5 || b[o] != 0xA5 || c[o] != 0x5A) {
                    char m[160];
                    std::snprintf(m, sizeof m, "job %d: a guard byte at %zu written (per-job 0x%02x, batched 0x%02x / 0x%02x)",
                                  i, o, a[o], b[o], c[o]);
                    return fail_at(m);
                }
        const int j = reads[1][i];   // (what job i reads in the batched sets: job j's rows, at its offsets)
        const size_t body[2][2] = {{qat[i], qat[i] + qn}, {dat[i], dat[i] + dn}};
        const size_t at[2] = {qat[j], dat[j]};
        for (int r = 0; r < 2; ++r)
            for (size_t o = body[r][0]; o < body[r][1]; ++o) {
                const size_t ob = at[r] + (o - body[r][0]);
                if (a[o] != b[ob] || a[o] != c[ob]) {
                    char m[160];
                    std::snprintf(m, sizeof m, "job %d: %s byte %zu (per-job 0x%02x, batched 0x%02x / 0x%02x)", i,
                                  r == 0 ? "an int8" : "a scale", o - body[r][0], a[o], b[ob], c[ob]);
                    return fail_at(m);
                }
                if (j != i && (b[o] != 0xA5 || c[o] != 0x5A)) {   // (a sharing job's own rows: never written)
                    char m[160];
                    std::snprintf(m, sizeof m, "job %d (sharing job %d's rows): its own %s byte %zu written", i, j,
                                  r == 0 ? "int8" : "scale", o - body[r][0]);
                    return fail_at(m);
                }
            }
    }
    std::fprintf(stderr,
                 "ds4: CUDA%d Q8 batch check: 8 jobs (k 32 .. 5120, rows 1 .. 16, strided, one input read with two k, "
                 "two jobs sharing a rounding): %zu int8 and %zu scales the per-job launches' bit for bit, every guard "
                 "intact (DS4_Q8_CHECK)\n",
                 dev, payload_q, payload_d);
    return true;
}

int launch_errors() { return g_errors.load(std::memory_order_relaxed); }
bool lane_parity() { return lane_parity_on(); }
void lane_parity_mode(int m) { g_lane_par.store(m, std::memory_order_relaxed); }

void q8_round(const float* x, int k, int8_t* q, float* d, cudaStream_t s) {
    if (q8_batch()) {
        Q8Jobs J;
        J.j[0] = {x, (size_t) k, q, d, k, 1};
        q8_quant_jobs(J, 1, s);
    } else
        q8_quant(x, (size_t) k, 1, k, q, d, s);
}

// (the low-bit types ds4_iq's GEMVs take: the routed experts' and the dense matrices' beside them - Q6_K, as
//  orcarouter's mixes and maya-mm3's GGUFs hold some; a routed expert's own: expert_type_ok)
size_t type_row_bytes(int type, int64_t k) {
    if (type == kTypeMXFP4) return k % kMxBlock == 0 ? mx_row_bytes(k) : 0;
    return iq::mv_supported(type) && k % iq::block_values(type) == 0 ? iq::row_bytes(type, k) : 0;
}
int type_block(int type) { return type == kTypeMXFP4 ? kMxBlock : iq::mv_supported(type) ? iq::block_values(type) : 0; }
bool expert_type_ok(int type) { return type == kTypeMXFP4 || iq::supported(type); }
const char* type_name(int type) { return type == kTypeMXFP4 ? "MXFP4" : iq::name(type); }

namespace {
size_t row_stride(const x3::Mat& m) {   // values (BF16) or bytes (MXFP4, Q8_0, a low-bit type) a row
    if (m.ld > 0) return (size_t) m.ld;
    return m.fmt == kFmtMXFP4 ? mx_row_bytes(m.k)
           : (m.fmt == kFmtQ8_0 || m.fmt == kFmtQ8_0R) ? q8_row_bytes(m.k)
           : m.fmt == kFmtGG   ? type_row_bytes(m.gg_type, m.k)
                               : (size_t) m.k;
}
// whether a layer's gate / up (gu) or its down is MXFP4 - these kernels - or a low-bit type (ds4_iq's)
bool mx_role(const x3::ExpertLayout& lay, bool gu) { return expert_type(lay, gu ? 0 : 2) == kTypeMXFP4; }
// a layer's low-bit gate / up (gu) or down as ds4_iq's arguments - the other role may be MXFP4, which takes these
// kernels (false: the role's types not covered - printed)
bool iq_args(const x3::ExpertLayout& lay, int n_embd, int n_ff, float limit, iq::Args& ia, const char* who, bool gu) {
    ia = iq::Args{};
    for (int r = 0; r < 3; ++r) ia.tr[r] = lay.trellis[r];
    ia.n_embd = n_embd;
    ia.n_ff = n_ff;
    ia.limit = limit;
    ia.tg = expert_type(lay, 0);
    ia.td = expert_type(lay, 2);
    ia.pexp = lane_parity_on() ? 1 : 0;
    // (a row of the role's inputs in whole blocks: 256 values, IQ4_NL's 32)
    if (gu ? ia.tg != expert_type(lay, 1) || !iq::supported(ia.tg) || n_embd % iq::block_values(ia.tg) != 0
           : !iq::supported(ia.td) || n_ff % iq::block_values(ia.td) != 0) {
        std::fprintf(stderr, "ds4 gguf %s: expert types %s / %s / %s (n_embd %d, n_ff %d) not covered\n", who,
                     type_name(expert_type(lay, 0)), type_name(expert_type(lay, 1)), type_name(expert_type(lay, 2)),
                     n_embd, n_ff);
        g_errors.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    return true;
}
// the tensor-core q8_mv's terms: whole 8-block pieces a row (16-byte chunks), the rows 16-byte aligned, 4-byte int8
// activations and scales, at most 16 columns
bool q8_tc_ok(const BfJobs& J, int nj) {
    for (int i = 0; i < nj; ++i) {
        const BfJob& b = J.j[i];
        if (b.k % 256 != 0 || b.ld % 16 != 0 || ((uintptr_t) b.w & 15) != 0 || ((uintptr_t) b.xq & 3) != 0 ||
            ((uintptr_t) b.xd & 3) != 0 || b.ncol > 16)
            return false;
    }
    return true;
}
// the tensor-core q8_mv's device: compute capability 8.0+ (cp.async, mma.sync's int8 m16n8k32), CUDA; asked once a device
bool q8_tc_dev() {
#if !defined(MAYA_USE_HIP)
    static std::atomic<int> known[64];   // 0: not asked yet, 1: no, 2: yes
    int dev = 0;
    if (!current_device(dev) || dev < 0 || dev >= 64) return false;
    int v = known[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int major = 0;
        v = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 8 ? 2 : 1;
        known[dev].store(v, std::memory_order_relaxed);
    }
    return v == 2;
#else
    return false;
#endif
}
// the tensor-core BF16 GEMV's jobs: k a multiple of 64, rows and activations 16-byte aligned (the activations' column
// stride a multiple of 4 floats when there are 2+ columns; a lone column never reads it), at most 16 columns
bool bf16_tc_ok(const BfJobs& J, int nj) {
    for (int i = 0; i < nj; ++i) {
        const BfJob& b = J.j[i];
        if (b.k % 64 != 0 || b.ld % 8 != 0 || ((uintptr_t) b.w & 15) != 0 || ((uintptr_t) b.x & 15) != 0 ||
            (b.ncol > 1 && b.xcs % 4 != 0) || b.ncol > 16)
            return false;
    }
    return true;
}
// MAYA_DS4_BF16_ROWS: rows a warp in a BF16 GEMV of 2+ columns (bf16_mv_rows_kernel, the same bits) - 1: one, the stock
// kernel; 2 or 4; unset: 4 for 4+ columns (2 for 16) and 2 for two, halved while the launch would have fewer than two
// CTAs an SM
template <int NC>
int bf16_rows(int max_n, int nj) {
    static const int want = [] {
        const char* v = std::getenv("MAYA_DS4_BF16_ROWS");
        if (v == nullptr) v = std::getenv("DS4_BF16_ROWS");
        return v != nullptr ? std::atoi(v) : 0;
    }();
    static const int sms = [] {
        int dev = 0, n = 0;
        return cudaGetDevice(&dev) == cudaSuccess &&
                       cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && n > 0
                   ? n
                   : 80;
    }();
    if (NC < 2 || want == 1) return 1;
    if (want >= 2) return want >= 4 ? 4 : 2;
    int r = NC >= 16 ? 2 : NC >= 4 ? 4 : 2;
    while (r > 1 && (long long) ((max_n + kWarps * r - 1) / (kWarps * r)) * nj < 2LL * sms) r /= 2;
    return r;
}
template <int NC>
void mv_launch(int f, const BfJobs& J, int nj, int max_n, bool vec, cudaStream_t s) {
    const dim3 grid((unsigned) ((max_n + kWarps - 1) / kWarps), (unsigned) nj);
    if (f == 1) {
        if (vec) pdl_launch(mx_mv_kernel<NC, true, false>, grid, kThreads, 0, s, J);
        else pdl_launch(mx_mv_kernel<NC, false, false>, grid, kThreads, 0, s, J);
    } else if (f == 2) {   // (vec here: every row 4-byte aligned, so staged)
        // DS4_Q8MV_TC=1: the tensor-core kernel for 3..16 columns (2: also 2), the same bits; 32 rows a CTA in
        // 16-block chunks when that still gives 128+ CTAs, else 16 a CTA in 32-block chunks - the microbench's best
        // (MAYA_DS4_Q8MV_TC, else DS4_Q8MV_TC; compute capability 8.0+, CUDA - q8_tc_dev)
        static const int tc = [] {
            const char* v = std::getenv("MAYA_DS4_Q8MV_TC");
            if (v == nullptr) v = std::getenv("DS4_Q8MV_TC");
            return v != nullptr ? std::atoi(v) : 0;
        }();
        if (vec && tc > 0 && (NC >= 4 || (tc >= 2 && NC == 2)) && q8_tc_ok(J, nj) && q8_tc_dev()) {
            if ((max_n + 31) / 32 * nj >= 128)
                pdl_launch(q8_mv_tc_kernel<NC, 2, 2, 16>, dim3((unsigned) ((max_n + 31) / 32), (unsigned) nj), 256,
                           (size_t) q8_tc_smem<2, 2, 16>(), s, J);
            else
                pdl_launch(q8_mv_tc_kernel<NC, 1, 2, 32>, dim3((unsigned) ((max_n + 15) / 16), (unsigned) nj), 256,
                           (size_t) q8_tc_smem<1, 2, 32>(), s, J);
        } else if (vec) pdl_launch(q8_mv_kernel<NC, true>, grid, kThreads, 0, s, J);
        else pdl_launch(q8_mv_kernel<NC, false>, grid, kThreads, 0, s, J);
    } else if (f == 3) {   // planar Q8_0_R (MAYA_DS4_Q8_REPACK=1)
#if !defined(MAYA_USE_HIP) && !defined(DS4_CUDA_CPU)
        if constexpr (NC >= 10) {
            if (w15::get(w15::index_q8r_wmma)) {
                bool ok = true;
                for (int j = 0; j < nj; ++j)
                    ok &= J.j[j].ncol >= 10 && J.j[j].ncol <= 16 && J.j[j].k % 32 == 0;
                if (ok) {
                    pdl_launch(q8r_wmma_kernel, dim3((max_n + 15) / 16, nj), 256, 0, s, J);
                    return;
                }
            }
        }
#endif
        const int rm = g_q8r_rows_mode.load(std::memory_order_relaxed);
        const bool r2 = NC <= 8 && (rm == 2 || (rm == 0 && (long long) max_n * nj >= 256));
        if constexpr (NC > 1) {
            if (w15::get(w15::gpuexp_q8xor)) {
                if constexpr (NC <= 8)
                    if (r2) {
                        const dim3 g2((unsigned) ((max_n + kWarps * 2 - 1) / (kWarps * 2)), (unsigned) nj);
                        pdl_launch(q8r_xor_kernel<NC, 2>, g2, kThreads, 0, s, J);
                        return;
                    }
                pdl_launch(q8r_xor_kernel<NC, 1>, grid, kThreads, 0, s, J);
                return;
            }
        }
        if (r2) {
            const dim3 g2((unsigned) ((max_n + kWarps * 2 - 1) / (kWarps * 2)), (unsigned) nj);
            pdl_launch(q8r_mv_kernel<NC, 2>, g2, kThreads, 0, s, J);
        } else {
            pdl_launch(q8r_mv_kernel<NC, 1>, grid, kThreads, 0, s, J);
        }
    } else {
        // MAYA_DS4_BF16_TC (else DS4_BF16_TC; compute capability 8.0+, CUDA - q8_tc_dev's test): 1 - GEMVs of 3+
        // columns on the tensor cores (bf16_tc_kernel), where they are faster; 2 - every BF16 GEMV, so a column's sums
        // never depend on how many columns its launch has (one conversation's rows alone or batched, the same bits)
        static const int tc = [] {
            const char* v = std::getenv("MAYA_DS4_BF16_TC");
            if (v == nullptr) v = std::getenv("DS4_BF16_TC");
            return v != nullptr ? std::atoi(v) : 0;
        }();
        if (tc > 0 && (NC >= 4 || tc >= 2) && bf16_tc_ok(J, nj) && q8_tc_dev()) {   // (NC 4+: 3+ columns, mv_set)
            const dim3 grid((unsigned) ((max_n + 15) / 16), (unsigned) nj);
            if (NC <= 8) pdl_launch(bf16_tc_kernel<1>, grid, 256, 0, s, J);
            else pdl_launch(bf16_tc_kernel<2>, grid, 256, 0, s, J);
            return;
        }
        const int r = vec ? bf16_rows<NC>(max_n, nj) : 1;
        if (r == 4)
            pdl_launch(bf16_mv_rows_kernel<NC, 4>, dim3((unsigned) ((max_n + kWarps * 4 - 1) / (kWarps * 4)), (unsigned) nj),
                       kThreads, 0, s, J);
        else if (r == 2)
            pdl_launch(bf16_mv_rows_kernel<NC, 2>, dim3((unsigned) ((max_n + kWarps * 2 - 1) / (kWarps * 2)), (unsigned) nj),
                       kThreads, 0, s, J);
        else if (vec) pdl_launch(bf16_mv_kernel<NC, true>, grid, kThreads, 0, s, J);
        else pdl_launch(bf16_mv_kernel<NC, false>, grid, kThreads, 0, s, J);
    }
}
void mv_set(int f, const BfJobs& J, int nj, int max_n, int max_c, bool vec, cudaStream_t s) {
    if (nj == 0) return;
#if !defined(MAYA_USE_HIP) && !defined(DS4_CUDA_CPU)
    if (f == 3 && max_c > 16 && w15::get(w15::index_q8r_wmma)) {
        bool ok = true;
        for (int j = 0; j < nj; ++j) ok &= J.j[j].ncol >= 10 && J.j[j].ncol <= 48 && J.j[j].k % 32 == 0;
        if (ok) {
            if (max_c <= 32) pdl_launch(q8r_wmma_wide_kernel<2>, dim3((max_n + 15) / 16, nj), 256, 0, s, J);
            else pdl_launch(q8r_wmma_wide_kernel<3>, dim3((max_n + 15) / 16, nj), 256, 0, s, J);
            return;
        }
    }
#endif
    if (max_c > 16) {
        for (int c0 = 0; c0 < max_c; c0 += 16) {
            BfJobs sub{};
            int sn = 0, smax_n = 0, smax_c = 1;
            for (int j = 0; j < nj; ++j) {
                if (c0 >= J.j[j].ncol) continue;
                BfJob b = J.j[j];
                const int nc = std::min(16, b.ncol - c0);
                b.ncol = nc;
                if (b.x) b.x += (size_t) c0 * b.xcs;
                if (b.xq) b.xq += (size_t) c0 * b.k;
                if (b.xd) b.xd += (size_t) c0 * (b.k / 32);
                b.y += (size_t) c0 * b.ycs;
                sub.j[sn++] = b;
                smax_n = std::max(smax_n, b.n);
                smax_c = std::max(smax_c, nc);
            }
            if (sn > 0) mv_set(f, sub, sn, smax_n, smax_c, vec, s);
        }
        return;
    }
    if (max_c <= 1) mv_launch<1>(f, J, nj, max_n, vec, s);
    else if (max_c <= 2) mv_launch<2>(f, J, nj, max_n, vec, s);
    else if (max_c <= 4) mv_launch<4>(f, J, nj, max_n, vec, s);
    else if (max_c <= 8) mv_launch<8>(f, J, nj, max_n, vec, s);
    else mv_launch<16>(f, J, nj, max_n, vec, s);
}
}  // namespace

x3::Mat view(const x3::Mat& m, int c0, int nc) {
    x3::Mat v = m;
    const size_t ld = row_stride(m);
    if (m.fmt == kFmtGG && m.gg_type == iq::kQ6_KR && c0 % maya::ds4::q6r::group_rows(m.k) != 0) {
        // (w3q6k: a repacked matrix's views start on a group of rows - the prompt's 128-row pieces always do)
        std::fprintf(stderr, "ds4 gguf view: row %d of a Q6_K_R matrix (k %d) is not a group's first\n", c0, m.k);
        g_errors.fetch_add(1, std::memory_order_relaxed);
        v.raw = nullptr;
        v.n = 0;
        return v;
    }
    v.ld = (int) ld;
    v.raw = m.fmt != kFmtBF16 ? (const void*) ((const uint8_t*) m.raw + (size_t) c0 * ld)
                              : (const void*) ((const uint16_t*) m.raw + (size_t) c0 * ld);
    v.n = nc;
    return v;
}

bool mv(const x3::MvJob* jobs, int n, cudaStream_t s) { return mv(jobs, n, s, nullptr); }

bool mv(const x3::MvJob* jobs, int n, cudaStream_t s, const PreQ8* pre) {
    if (n <= 0 || n > x3::kMaxMvJobs) return false;
    BfJobs J[4] = {};   // the BF16 jobs, the MXFP4 ones, the Q8_0 ones, the planar Q8_0_R ones: a launch each
    int nj[4] = {0, 0, 0, 0}, max_n[4] = {0, 0, 0, 0}, max_c[4] = {1, 1, 1, 1};
    bool vec[4] = {true, true, true, true};
    iq::MvJob IJ[x3::kMaxMvJobs];   // the low-bit ones (ds4_iq: a launch a type)
    int nij = 0;
    Q8Round QR;   // (the jobs' int8 inputs: one launch before the GEMVs, an input read by several jobs rounded once)
    QR.batch = q8_batch();
    QR.share = q8_share();
    for (int i = 0; i < n; ++i) {
        const x3::MvJob& q = jobs[i];
        const x3::Mat& m = *q.m;
        if (m.fmt == kFmtGG) {   // the activations rounded to int8 (job i's rows of the scratch), then ds4_iq's GEMV
            Scratch* sc = scratch(s);
            if (sc == nullptr || m.raw == nullptr || q.xf == nullptr || q.y == nullptr || q.ncol < 1 ||
                q.ncol > kDs4MaxMvCols || m.k > kMaxQK || type_row_bytes(m.gg_type, m.k) == 0) {
                std::fprintf(stderr, "ds4 gguf mv: job %d unsupported (type %s k %d n %d)\n", i, type_name(m.gg_type), m.k,
                             m.n);
                g_errors.fetch_add(1, std::memory_order_relaxed);
                return false;
            }
            const size_t at = (size_t) i * kDs4MaxMvCols * kMaxQK;
            // (per 32: a dense matrix - the CPU lane computes only experts, so Q8_K's rounding, a scale per 256, would only
            //  lose precision here)
            iq::MvJob& b = IJ[nij++];
            QR.add(q.xf, q.ncol > 1 ? q.xf_cs : (size_t) m.k, q.ncol, m.k, sc->mq + at, sc->md + at / 32, b.xq, b.xd,
                   s);
            b.w = (const uint8_t*) m.raw;
            b.ld = row_stride(m);
            b.type = m.gg_type;
            b.k = m.k;
            b.n = m.n;
            b.ncol = q.ncol;
            b.y = q.y;
            b.ycs = q.y_cs;
            b.bias = q.bias;
            b.alpha = q.alpha;
            b.xf = q.xf;
            b.xf_cs = q.ncol > 1 ? q.xf_cs : (size_t) m.k;
            continue;
        }
        const int f = m.fmt == kFmtMXFP4 ? 1 : m.fmt == kFmtQ8_0 ? 2 : m.fmt == kFmtQ8_0R ? 3 : 0;
        if ((m.fmt != kFmtBF16 && m.fmt != kFmtMXFP4 && m.fmt != kFmtQ8_0 && m.fmt != kFmtQ8_0R) || m.raw == nullptr ||
            q.xf == nullptr || q.y == nullptr || q.ncol < 1 || q.ncol > kDs4MaxMvCols || m.k <= 0 || m.n <= 0 ||
            (f != 0 && m.k % kMxBlock != 0) || (f == 3 && m.k % 256 != 0)) {
            std::fprintf(stderr, "ds4 gguf mv: job %d unsupported (fmt %d k %d n %d, %d activations)\n", i, m.fmt, m.k,
                         m.n, q.ncol);
            g_errors.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        BfJob& b = J[f].j[nj[f]++];
        b.w = m.raw;
        b.ld = row_stride(m);
        b.x = q.xf;
        b.xcs = q.xf_cs;
        b.y = q.y;
        b.ycs = q.y_cs;
        b.bias = q.bias;
        b.alpha = q.alpha;
        b.k = m.k;
        b.n = m.n;
        b.ncol = q.ncol;
        max_n[f] = std::max(max_n[f], m.n);
        max_c[f] = std::max(max_c[f], q.ncol);
        const bool xa = ((uintptr_t) b.x & 15u) == 0 && (q.ncol == 1 || b.xcs % 4 == 0);
        if ((f == 2 || f == 3) && pre != nullptr && !pre->qb_planes && q.xf == pre->x && m.k == pre->k &&
            q.ncol == pre->rows && (q.ncol == 1 || q.xf_cs == (size_t) m.k)) {
            b.xq = pre->q;   // (DS4_HC_FUSE / DS4_DECODE_TRIM 1: x rounded where it was made, q8_quant_block's bits)
            b.xd = pre->d;
            vec[f] = vec[f] && b.ld % 4 == 0 && ((uintptr_t) b.w & 3u) == 0 && (m.k / 32) % 2 == 0;
        } else if (f == 2 || f == 3) {   // the activations rounded to int8 first (each job its own rows of the scratch)
            Scratch* sc = scratch(s);
            if (sc == nullptr || m.k > kMaxQK) {
                fail("mv: Q8_0 inputs past the scratch");
                return false;
            }
            const size_t at = (size_t) i * kDs4MaxMvCols * kMaxQK;
            QR.add(q.xf, q.ncol > 1 ? q.xf_cs : (size_t) m.k, q.ncol, m.k, sc->mq + at, sc->md + at / 32, b.xq, b.xd,
                   s);
            vec[f] = vec[f] && b.ld % 4 == 0 && ((uintptr_t) b.w & 3u) == 0 && (m.k / 32) % 2 == 0;
        } else {
            vec[f] = vec[f] && xa && (f != 0 || (m.k % 8 == 0 && b.ld % 8 == 0 && ((uintptr_t) b.w & 15u) == 0));
        }
    }
    // (Wave 9C, #13, TLLX_LIVE_q6r_wmma) Volta FP16 Tensor Core WMMA directly from F32 activations: skips q8_quant completely!
    bool use_wmma = false;
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    use_wmma = (nj[2] + nj[3] == 0) &&
               q6r::can_wmma(q6r::wmma_mode.load(std::memory_order_relaxed), IJ, nij, iq::kQ6_KR);
#endif
    // Decide once for both the producer and every consumer. A Q8_0 / Q8_0R job may
    // share an input with Q6_K_R, so it disqualifies the whole batch.
    bool planes = false;
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    planes = !use_wmma && q6r::x_planes.on() && q6r::can_plane(QR.batch, nj[2] + nj[3], IJ, nij, iq::kQ6_KR);
#endif
    // At this point both the Q6_K_R layout and the solitary reader are
    // known. A disabled batch, different stride or other consumer keeps
    // its original rounding. (Wave 9C, #39: also reuse non-planar PreQ8 for Q5_K shared experts!)
    if (!use_wmma) {
        if (QR.n == 1 && nij > 0 && pre && (planes == pre->qb_planes) && pre->q && pre->d &&
            QR.J.j[0].x == pre->x && QR.J.j[0].k == pre->k && QR.J.j[0].rows == pre->rows &&
            (pre->rows == 1 || QR.J.j[0].ldx == (size_t) pre->k)) {
            for (int k = 0; k < nij; ++k) {
                if (IJ[k].xq == QR.J.j[0].q) {
                    IJ[k].xq = pre->q;
                    IJ[k].xd = pre->d;
                }
            }
        } else {
            QR.flush(s, planes);
        }
    }
    for (int f = 0; f < 4; ++f) mv_set(f, J[f], nj[f], max_n[f], max_c[f], vec[f], s);
    if (nij > 0 && !(use_wmma ? iq::mv_q6r_wmma(IJ, nij, s) : planes ? iq::mv_q6r_planes(IJ, nij, s) : iq::mv(IJ, nij, s))) {
        fail("mv: a low-bit job not covered");
        return false;
    }
    check("mv");
    return true;
}

void rows(const x3::Mat& m, uint16_t* dst, bool bf16, cudaStream_t s) {
    if (m.fmt == kFmtGG && m.raw != nullptr && !bf16) {   // (a low-bit dense matrix: ds4_iq's FP16 values of it)
        if (!iq::f16_rows(m.gg_type, (const uint8_t*) m.raw, m.k, m.n, dst, m.k, s)) fail("rows: a low-bit type not covered");
        check("rows");
        return;
    }
    if ((m.fmt != kFmtBF16 && m.fmt != kFmtQ8_0 && m.fmt != kFmtQ8_0R) || m.raw == nullptr) {
        fail("rows: not a BF16 or Q8_0 matrix");
        return;
    }
    const size_t ld = row_stride(m);
    const unsigned gy = (unsigned) std::min(m.n, 65535);
    if (m.fmt == kFmtQ8_0R) {
        const dim3 grid((unsigned) ((m.k / 32 + kWarps - 1) / kWarps), gy);
        pdl_launch(q8r_rows_kernel, grid, kThreads, 0, s, (const uint8_t*) m.raw, ld, m.k, m.n, dst, bf16);
    } else if (m.fmt == kFmtQ8_0) {
        const dim3 grid((unsigned) ((m.k / 32 + kWarps - 1) / kWarps), gy);
        pdl_launch(q8_rows_kernel, grid, kThreads, 0, s, (const uint8_t*) m.raw, ld, m.k, m.n, dst, bf16);
    } else {
        const dim3 grid((unsigned) ((m.k + kThreads - 1) / kThreads), gy);
        pdl_launch(bf16_rows_kernel, grid, kThreads, 0, s, (const uint16_t*) m.raw, ld, m.k, m.n, dst, bf16);
    }
    check("rows");
}

namespace {
// (staged when the matrix's rows are 4-byte aligned: 17 nb % 4 == 0; the blobs' offsets are)
template <int NE>
struct GateUpK {
    static void run(const MxArgs& m, dim3 grid, cudaStream_t s) {
        if (mx_row_bytes(m.n_embd) % 4 == 0) pdl_launch(mx_gate_up_kernel<NE, true>, grid, kThreads, 0, s, m);
        else pdl_launch(mx_gate_up_kernel<NE, false>, grid, kThreads, 0, s, m);
    }
};
template <int NE>
struct DownK {
    static void run(const MxArgs& m, dim3 grid, cudaStream_t s) {
        if (mx_row_bytes(m.n_ff) % 4 == 0) pdl_launch(mx_down_kernel<NE, true>, grid, kThreads, 0, s, m);
        else pdl_launch(mx_down_kernel<NE, false>, grid, kThreads, 0, s, m);
    }
};
template <template <int> class Kern>
void launch_groups(const MxArgs& m, int rows, int groups, int ne_max, cudaStream_t s) {
    const dim3 grid((unsigned) ((rows + kWarps - 1) / kWarps), (unsigned) groups);
    if (ne_max <= 1) Kern<1>::run(m, grid, s);
    else if (ne_max <= 4) Kern<4>::run(m, grid, s);
    else if (ne_max <= 8) Kern<8>::run(m, grid, s);
    else Kern<16>::run(m, grid, s);
}
MxArgs mx_args(const x3::ExpertLayout& lay, int n_embd, int n_ff, float limit) {
    MxArgs m{};
    for (int r = 0; r < 3; ++r) m.tr[r] = lay.trellis[r];
    m.n_embd = n_embd;
    m.n_ff = n_ff;
    m.limit = limit;
    m.pexp = lane_parity_on() ? 1 : 0;
    return m;
}
}  // namespace

void act_q8k(const float* x, int rows, int k, int8_t* q, float* d, cudaStream_t s) {
    q8k_quant(x, (size_t) k, rows, k, q, d, s);
    check("act_q8k");
}
void act_q8k(const float* x, int rows, int k, int8_t* q, float* d, int2* sums, cudaStream_t s) {
    q8k_quant(x, (size_t) k, rows, k, q, d, s, sums);
    check("act_q8k");
}
bool win_x_room(const x3::ExpertLayout& lay, int T, int n_embd, int8_t*& q, float*& d, int2*& sums, cudaStream_t s) {
    if (T < 1 || T > kMaxEnt || lay.fmt != kFmtMXFP4 || mx_role(lay, true) || !iq_q8k() || n_embd % 256 != 0 || n_embd > kMaxEmbd)
        return false;
    Scratch* sc = scratch(s);
    if (sc == nullptr) return false;
    q = sc->xq;
    d = sc->xd;
    sums = expert_type(lay, 0) == iq::kIQ1_SR ? sc->xs : nullptr;   // (the one type whose kernels read them)
    return true;
}

void moe_gate_up(const x3::MoeArgs& a, const float* x, float* h, cudaStream_t s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: a's cpu_part / cpu_flag - the answer's ring slot; the plan itself is device side)
    if (!mx_geometry("moe_gate_up", a.k, a.n_embd, a.n_ff) || h == nullptr) return;
    Scratch* sc = scratch(s);
    if (sc == nullptr) return;
    if (!mx_role(a.lay, true)) {   // a low-bit gate / up: ds4_iq's kernels
        iq::Args ia;
        if (!iq_args(a.lay, a.n_embd, a.n_ff, a.limit, ia, "moe_gate_up", true)) return;
        ia.plan_ptr = a.plan_ptr;
        ia.h = h;
        ia.xq = sc->xq;
        ia.xd = sc->xd;
        iq_act_quant(x, (size_t) a.n_embd, 1, a.n_embd, sc->xq, sc->xd, s);
        iq::gate_up(ia, a.k, 1, s);
        check("moe_gate_up");
        return;
    }
    MxArgs m = mx_args(a.lay, a.n_embd, a.n_ff, a.limit);
    m.plan_ptr = a.plan_ptr;
    m.x = x;
    m.h = h;
    m.xq = sc->xq;
    m.xd = sc->xd;
    q8_quant(x, (size_t) a.n_embd, 1, a.n_embd, sc->xq, sc->xd, s);
    launch_groups<GateUpK>(m, a.n_ff, a.k, 1, s);
    check("moe_gate_up");
}

void moe_down(const x3::MoeArgs& a, const float* h, const float* sh_out, float* out, cudaStream_t s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: the combine's cpu_part / cpu_flag / cpu_picks - the answer's ring slot)
    if (!mx_geometry("moe_down", a.k, a.n_embd, a.n_ff) || h == nullptr) return;
    Scratch* sc = scratch(s);
    if (sc == nullptr) return;
    MxArgs m = mx_args(a.lay, a.n_embd, a.n_ff, a.limit);
    m.plan_ptr = a.plan_ptr;
    m.h = const_cast<float*>(h);
    m.part = sc->part;
    m.hq = sc->hq;
    m.hd = sc->hd;
    const bool mx = mx_role(a.lay, false);
    if (mx) q8_quant(h, (size_t) a.n_ff, a.k, a.n_ff, sc->hq, sc->hd, s);
    else iq_act_quant(h, (size_t) a.n_ff, a.k, a.n_ff, sc->hq, sc->hd, s);
    if (!mx) {   // a low-bit down: ds4_iq's, then the same combine
        iq::Args ia;
        if (!iq_args(a.lay, a.n_embd, a.n_ff, a.limit, ia, "moe_down", false)) return;
        ia.plan_ptr = a.plan_ptr;
        ia.part = sc->part;
        ia.hq = sc->hq;
        ia.hd = sc->hd;
        iq::down(ia, a.k, 1, s);
    } else {
        launch_groups<DownK>(m, a.n_embd, a.k, 1, s);
    }
    CombArgs c{};
    c.plan_ptr = a.plan_ptr;
    c.plan_w = a.plan_w;
    c.part = sc->part;
    c.cpu_part = a.cpu_part;
    c.cpu_stride = (size_t) a.n_embd;
    c.cpu_flag = a.cpu_flag;
    c.cpu_picks = a.cpu_picks;
    c.cpu_pick_stride = a.cpu_pick_stride;
    c.cpu_pmask = a.cpu_pmask;
    c.sh_out = sh_out;
    c.out = out;
    c.out_stride = (size_t) a.n_embd;
    c.k = a.k;
    c.n_embd = a.n_embd;
    pdl_launch(mx_combine_kernel, dim3((unsigned) ((a.n_embd + 127) / 128), 1), 128, 0, s, c);
    check("moe_down");
}

bool win_experts(const x3::WinArgs& a, cudaStream_t s, int skinny, ResponsePlan plan) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: the wait / the answer's ring slot, both inside a)
    if (a.T < 1 || a.T > kMaxEnt || !mx_geometry("win_experts", a.k, a.n_embd, a.n_ff) || a.h == nullptr ||
        a.part == nullptr || a.out == nullptr) {
        std::fprintf(stderr, "ds4 gguf win_experts: not covered (T %d)\n", a.T);
        return false;
    }
    MxArgs m = mx_args(a.lay, a.n_embd, a.n_ff, a.limit);
    m.grp_ptr = a.grp_ptr;
    m.grp_start = a.grp_start;
    m.grp_ent = a.grp_ent;
    m.n_groups = a.n_groups;
    Scratch* sc = scratch(s);
    if (sc == nullptr) return false;
    m.x = a.x;
    m.x_stride = a.x_stride;
    m.h = a.h;
    m.part = a.part;
    m.xq = sc->xq;
    m.xd = sc->xd;
    m.hq = sc->hq;
    m.hd = sc->hd;
    const int groups = a.T * a.k;   // at most (the blocks past the real count return at once)
    const bool mx_gu = mx_role(a.lay, true), mx_d = mx_role(a.lay, false);
    iq::Args ia;
    if (!mx_gu || !mx_d) {   // a low-bit role: ds4_iq's kernels on the same groups and scratch
        if ((!mx_gu && !iq_args(a.lay, a.n_embd, a.n_ff, a.limit, ia, "win_experts", true)) ||
            (!mx_d && !iq_args(a.lay, a.n_embd, a.n_ff, a.limit, ia, "win_experts", false)))
            return false;
        ia.n8_pair = a.n8_pair;
        ia.n8_sign = a.n8_sign;
        ia.grp_ptr = a.grp_ptr;
        ia.grp_start = a.grp_start;
        ia.grp_ent = a.grp_ent;
        ia.n_groups = a.n_groups;
        ia.h = a.h;
        ia.part = a.part;
        ia.xq = sc->xq;
        ia.xd = sc->xd;
        ia.hq = sc->hq;
        ia.hd = sc->hd;
    }
    const bool x_sums = !mx_gu && iq_q8k() && a.n_embd % 256 == 0;
    const bool h_sums = !mx_d && iq_q8k() && a.n_ff % 256 == 0;
    if (!mx_gu || !mx_d) {
        ia.xq_planar = 0;
        ia.hq_planar = 0;
        ia.xs = x_sums ? sc->xs : nullptr;
        ia.hs = h_sums ? sc->hs : nullptr;
    }
    if (mx_gu) q8_quant(a.x, a.x_stride, a.T, a.n_embd, sc->xq, sc->xd, s);
    else if (!a.x_q8k || !iq_q8k() || a.n_embd % 256 != 0)   // (x_q8k: win_x_room's rows, written by hc_msn)
        iq_act_quant(a.x, a.x_stride, a.T, a.n_embd, sc->xq, sc->xd, s, x_sums ? sc->xs : nullptr);
    // NE begrenzt nur die Einträge je Durchlauf. Beide IQ-Kernel iterieren
    // bis grp_start[g+1], auch wenn mehrere Zeilen denselben Experten wählen.
    const bool compact = moe_skinny::use(skinny >= 1, a.T, a.k, a.n_embd, a.n_ff,
                                          w15::get(w15::gpuexp_skinny_fix) != 0) && !mx_gu && !mx_d && iq_q8k();
    const int entries = skinny == 3 ? std::min(a.T, 2)
                      : skinny == 2 ? (compact ? 1 : std::min(a.T, 2))
                      : (compact ? 1 : a.T);
    // Window scratch is stream-local. The last 4 KiB of hs are unused for
    // FF <= 2048. A wider window can overwrite them, so re-arm afterwards.
    if (a.n_ff > 2048) sc->gpuexp_zeroed = false;
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL) && !defined(DS4_Q6_BENCH)
    if (w15::get(w15::gpuexp_hist) && a.grp_start && a.n_groups)
        iq::gpuexp_count(a.grp_start, a.n_groups, s);
    const bool ticket = w15::get(w15::gpuexp_ticket) != 0;
    if ((ticket || w15::get(w15::gpuexp_q8k)) && !mx_gu && h_sums && a.n_ff <= 2048 && graphs::t_mode == graphs::Mode::kEager) {
        auto* counters = reinterpret_cast<unsigned*>(sc->hs + (size_t) kMaxEnt * 8 * kMaxEmbd / 32) - 1024;
        if (!sc->gpuexp_zeroed) {
            if (cudaMemsetAsync(counters, 0, 4096, s) != cudaSuccess) return false;
            sc->gpuexp_zeroed = true;
        }
        if (const int done = iq::gpuexp_round(ia, groups, counters, s, ticket)) {
            if (done == 1 && !iq::down(ia, groups, entries, s, a.T)) return false;
            if (a.do_combine && !win_combine(a, s, nullptr, nullptr, plan)) return false;
            check("win_experts Q8_K");
            return true;
        }
    }
#endif
    if (mx_gu) launch_groups<GateUpK>(m, a.n_ff, groups, a.T, s);
    else iq::gate_up(ia, groups, entries, s, a.T);
    // (rows of picks not on the device: unused)
    if (compact) {
        pdl_launch(q8k_quant_kernel<true>, dim3((unsigned) (a.n_ff / 256), (unsigned) (a.T * 6)), 256, 0, s,
                   a.h, (size_t) a.n_ff, a.n_ff, sc->hq, sc->hd, a.plan_ptr, h_sums ? sc->hs : nullptr);
    } else if (!mx_d && iq_q8k() && a.k == 6) {
        pdl_launch(q8k_quant_kernel<false, 6>, dim3((unsigned) (a.n_ff / 256), (unsigned) (a.T * 8)), 256, 0, s,
                   a.h, (size_t) a.n_ff, a.n_ff, sc->hq, sc->hd, a.plan_ptr, h_sums ? sc->hs : nullptr);
    } else {
        if (mx_d) q8_quant(a.h, (size_t) a.n_ff, a.T * 8, a.n_ff, sc->hq, sc->hd, s);
        else iq_act_quant(a.h, (size_t) a.n_ff, a.T * 8, a.n_ff, sc->hq, sc->hd, s, h_sums ? sc->hs : nullptr);
    }
    if (mx_d) launch_groups<DownK>(m, a.n_embd, groups, a.T, s);
    else iq::down(ia, groups, entries, s, a.T);
    if (a.do_combine && !win_combine(a, s, nullptr, nullptr, plan)) return false;
    check("win_experts");
    return true;
}

namespace {
#if !defined(MAYA_USE_HIP) && CUDART_VERSION >= 12050
using Wait = CUresult (CUDAAPI *)(CUstream, CUdeviceptr, cuuint32_t, unsigned int);
std::atomic<Wait> device_wait[64]{};
Wait wait_entry() {
    int dev;
    if (!current_device(dev) || dev < 0 || dev >= 64) return nullptr;
    return device_wait[dev].load(std::memory_order_relaxed);
}
#endif
}  // namespace

// Called before the first request with an idle, zeroed mapped response.
// Probe v2 EQ itself: CAN_USE_STREAM_MEM_OPS_V1 describes the legacy API.
bool probe_response_wait(int dev, const unsigned* zero, cudaStream_t s) {
#if !defined(MAYA_USE_HIP) && CUDART_VERSION >= 12050
    if (dev < 0 || dev >= 64) return true;
    void* fp = nullptr;
    cudaDriverEntryPointQueryResult q{};
    const auto status = cudaGetDriverEntryPointByVersion("cuStreamWaitValue32", &fp, 12000, cudaEnableDefault, &q);
    if (status == cudaErrorNotSupported || status == cudaErrorSymbolNotFound) return true;
    if (status != cudaSuccess) return false;
    if (q != cudaDriverEntryPointSuccess || !fp) return true;
    const auto wait = (Wait) fp;
    const CUresult r = wait((CUstream) s, (CUdeviceptr) zero, 0, CU_STREAM_WAIT_VALUE_EQ);
    if (r == CUDA_ERROR_NOT_SUPPORTED) return true;
    if (r != CUDA_SUCCESS || cudaStreamSynchronize(s) != cudaSuccess) return false;
    device_wait[dev].store(wait, std::memory_order_relaxed);
#else
    (void) dev, (void) zero, (void) s;
#endif
    return true;
}

namespace {
WaitMode resolve_wait(WaitMode mode) {
#if !defined(MAYA_USE_HIP) && CUDART_VERSION >= 12050
    if (mode == WaitMode::Hardware && graphs::t_mode == graphs::Mode::kEager && wait_entry()) return mode;
#endif
    return WaitMode::Software;
}
// mx_wait_kernel's stamp alone, for a wait that the hardware takes over.
__global__ void mx_late_kernel(const unsigned* p, unsigned v, unsigned* late) {
    pdl_wait();
    if (threadIdx.x == 0 && *(volatile const unsigned*) p != v) *(volatile unsigned*) late = v;
    __threadfence_system();
    pdl_trigger();
}
}  // namespace

namespace {
std::atomic<bool> g_combine_vec{false};
}  // namespace

void combine_vec_set(bool on) { g_combine_vec.store(on, std::memory_order_relaxed); }
bool combine_vec_on() { return g_combine_vec.load(std::memory_order_relaxed); }

bool combine_vec_check(int dev, std::string& err) {
    if (cudaSetDevice(dev) != cudaSuccess) { err = "combine_vec_check: cudaSetDevice failed"; return false; }
    constexpr int T = 4, K = 8, D = 5120;
    unsigned long long* d_ptr = nullptr;
    float *d_w = nullptr, *d_part = nullptr, *d_sh = nullptr, *d_o0 = nullptr, *d_o1 = nullptr;
    float* h_cpu = nullptr;
    int* h_cf = nullptr;
    auto free_all = [&] {
        if (d_ptr) cudaFree(d_ptr);
        if (d_w) cudaFree(d_w);
        if (d_part) cudaFree(d_part);
        if (d_sh) cudaFree(d_sh);
        if (d_o0) cudaFree(d_o0);
        if (d_o1) cudaFree(d_o1);
        if (h_cpu) cudaFreeHost(h_cpu);
        if (h_cf) cudaFreeHost(h_cf);
    };
    if (cudaMalloc(&d_ptr, (size_t) T * K * sizeof(unsigned long long)) != cudaSuccess ||
        cudaMalloc(&d_w, (size_t) T * K * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_part, (size_t) T * K * D * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_sh, (size_t) T * D * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_o0, (size_t) T * D * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_o1, (size_t) T * D * sizeof(float)) != cudaSuccess ||
        cudaHostAlloc(&h_cpu, (size_t) T * D * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc(&h_cf, (size_t) T * sizeof(int), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        free_all();
        err = "combine_vec_check: allocation failed";
        return false;
    }
    std::vector<unsigned long long> h_ptr((size_t) T * K);
    std::vector<float> h_w((size_t) T * K), h_part((size_t) T * K * D), h_sh((size_t) T * D);
    uint32_t st = 0x12345678u;
    auto next_f = [&] {
        st ^= st << 13; st ^= st >> 17; st ^= st << 5;
        return ((float) (int) (st & 0xffffu) - 32768.0f) * 1e-4f;
    };
    for (int t = 0; t < T; ++t) {
        h_cf[t] = (t & 1) ? 1 : 0;
        for (int i = 0; i < K; ++i) {
            h_ptr[(size_t) t * K + i] = ((t + i) % 3 == 0) ? 0ull : 1ull;
            h_w[(size_t) t * K + i] = 0.05f + 0.03f * (float) i;
        }
    }
    for (float& v : h_part) v = next_f();
    for (float& v : h_sh) v = next_f();
    for (size_t i = 0; i < (size_t) T * D; ++i) h_cpu[i] = next_f();
    if (cudaMemcpy(d_ptr, h_ptr.data(), h_ptr.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_part, h_part.data(), h_part.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_sh, h_sh.data(), h_sh.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        free_all();
        err = "combine_vec_check: H2D copy failed";
        return false;
    }
    CombArgs c{};
    c.plan_ptr = d_ptr; c.plan_w = d_w; c.part = d_part;
    c.cpu_part = h_cpu; c.cpu_stride = D; c.cpu_flag = h_cf;
    c.sh_out = d_sh; c.out = d_o0; c.out_stride = D; c.k = K; c.n_embd = D;
    mx_combine_kernel<<<dim3((D + 127) / 128, T), 128>>>(c);
    c.out = d_o1;
    mx_combine_vec_kernel<<<dim3((D / 4 + 127) / 128, T), 128>>>(c);
    std::vector<uint32_t> r0((size_t) T * D), r1((size_t) T * D);
    const bool ok = cudaDeviceSynchronize() == cudaSuccess &&
                    cudaMemcpy(r0.data(), d_o0, r0.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                    cudaMemcpy(r1.data(), d_o1, r1.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
    free_all();
    if (!ok) { err = "combine_vec_check: kernel or D2H failed"; return false; }
    if (r0 != r1) { err = "combine_vec_check: bit mismatch against mx_combine_kernel"; return false; }
    return true;
}

static bool enqueue_wait(const unsigned* p, unsigned v, unsigned* late, cudaStream_t s, WaitMode mode,
                         const int* flags, int* mirror, int count) {
#if !defined(MAYA_USE_HIP) && CUDART_VERSION >= 12050
    if (mode == WaitMode::Hardware) {
        if (late) pdl_launch(mx_late_kernel, 1, 32, 0, s, p, v, late);
        const auto wait = wait_entry();
        if (!wait) return false;
        const CUresult r = wait((CUstream) s, (CUdeviceptr) p, v, CU_STREAM_WAIT_VALUE_EQ);
        if (r != CUDA_SUCCESS) {
            std::fprintf(stderr, "ds4: cuStreamWaitValue32 failed (%d)\n", (int) r);
            return false;   // never retry an enqueued operation with a polling kernel
        }
        return true;
    }
#endif
    pdl_launch(mx_wait_kernel, 1, 32, 0, s, p, v, late, mirror ? flags : nullptr, mirror, mirror ? count : 0);
    return true;
}

bool wait_late(const unsigned* p, unsigned v, unsigned* late, cudaStream_t s, bool hw_wait) {
    WaitMode mode = hw_wait ? WaitMode::Hardware : WaitMode::Software;
    return !p || enqueue_wait(p, v, late, s, resolve_wait(mode), nullptr, nullptr, 0);
}

bool prepare_response(x3::WinArgs& a, cudaStream_t s, ResponsePlan plan) {
    if (!a.wait_ptr) return true;
    if (graphs::t_mode != graphs::Mode::kEager) plan = {};
    plan.wait = resolve_wait(plan.wait);
    const bool ordinary = a.cpu_flag && !a.cpu_picks && a.T > 0 && a.T <= kMaxEnt;
    if (plan.import == ImportMode::Dma && (!ordinary || a.n_embd > kMaxEmbd)) return false;
    if (ordinary && !plan.flags && (plan.wait == WaitMode::Software || plan.import == ImportMode::Dma)) {
        Scratch* sc = scratch(s);
        if (!sc) return false;
        plan.flags = sc->cpu_flag_d;
        plan.part = sc->cpu_part_d;
    }
    return prepare_response(a, plan, [&](WaitMode mode, int* mirror) {
        return enqueue_wait(a.wait_ptr, a.wait_val, a.wait_late, s, mode, a.cpu_flag, mirror, a.T);
    }, [&](float* dst, size_t dp, const float* src, size_t sp, size_t width, int height) {
        return cudaMemcpy2DAsync(dst, dp, src, sp, width, height, cudaMemcpyHostToDevice, s) == cudaSuccess;
    }, [&](int* dst, const int* src, size_t bytes) {
        return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, s) == cudaSuccess;
    });
}

bool win_combine(const x3::WinArgs& input, cudaStream_t s, cudaEvent_t ready, bool* valid, ResponsePlan plan) {
    graphs::Dyn dyn;
    x3::WinArgs a = input;
    if (!prepare_response(a, s, plan)) return false;
    if (ready) {
        const bool ok = graphs::t_mode == graphs::Mode::kCapture ? ds4_trace::Rank::capture_event(ready, s)
                                                               : cudaEventRecord(ready, s) == cudaSuccess;
        if (!ok && valid) *valid = false;
    }
    CombArgs c{};
    c.plan_ptr = a.plan_ptr;
    c.plan_w = a.plan_w;
    c.part = a.part;
    c.cpu_part = a.cpu_part;
    c.cpu_stride = a.cpu_stride != 0 ? a.cpu_stride : (size_t) a.n_embd;
    c.cpu_flag = a.cpu_flag;
    c.cpu_picks = a.cpu_picks;
    c.cpu_pick_stride = a.cpu_pick_stride;
    c.cpu_pmask = a.cpu_pmask;
    c.sh_out = a.sh_out;
    c.out = a.out;
    c.out_stride = a.out_stride;
    c.k = a.k;
    c.n_embd = a.n_embd;
    const bool use_vec = combine_vec_on() && c.cpu_picks == nullptr && c.k <= 8 && (c.n_embd & 3) == 0 &&
                         (c.cpu_stride & 3) == 0 && (c.out_stride & 3) == 0 &&
                         ((uintptr_t) c.part & 15u) == 0 && ((uintptr_t) c.out & 15u) == 0 &&
                         (c.cpu_part == nullptr || ((uintptr_t) c.cpu_part & 15u) == 0) &&
                         (c.sh_out == nullptr || ((uintptr_t) c.sh_out & 15u) == 0);
    if (use_vec)
        pdl_launch(mx_combine_vec_kernel, dim3((unsigned) ((c.n_embd / 4 + 127) / 128), (unsigned) a.T), 128, 0, s, c);
    else
        pdl_launch(mx_combine_kernel, dim3((unsigned) ((a.n_embd + 127) / 128), (unsigned) a.T), 128, 0, s, c);
    return true;
}

namespace {
iq::SetArgs iq_set(const x3::SetArgs& sa) {   // a set as ds4_iq's arguments (the inputs / outputs and types to fill in)
    iq::SetArgs q;
    q.wbase = sa.wbase;
    q.stride = sa.stride;
    for (int r = 0; r < 3; ++r) q.tr[r] = sa.lay.trellis[r];
    q.bounds = sa.bounds;
    q.row0 = sa.row0;
    q.max_rows = sa.max_rows;
    q.n_exp = sa.n_exp;
    q.n_embd = sa.n_embd;
    q.n_ff = sa.n_ff;
    q.limit = sa.limit;
    q.skip_ge = sa.skip_ge;
    return q;
}
}  // namespace

void set_gate_up(const x3::SetArgs& sa, const float* x, int ldx, const int* row_idx, uint16_t* h16, int ldh,
                 cudaStream_t s, const uint16_t* x16) {
    if (sa.n_exp <= 0 || sa.max_rows <= 0) return;
    if (!mx_geometry("set_gate_up", 1, sa.n_embd, sa.n_ff)) return;
    if (!mx_role(sa.lay, true)) {   // a low-bit gate / up: ds4_iq's sets
        iq::Args ia;
        if (!iq_args(sa.lay, sa.n_embd, sa.n_ff, sa.limit, ia, "set_gate_up", true)) return;
        iq::SetArgs q = iq_set(sa);
        q.xf = x;
        q.xh = x16;   // (the tensor-core tiles' FP16 rows; the light kernels keep xf)
        q.idx = row_idx;
        q.ldx = ldx;
        q.h = h16;
        q.ldo = ldh;
        q.tg = ia.tg;
        q.td = ia.td;
        if (!iq::set_gate_up(q, s)) fail("set_gate_up: not covered");
        check("set_gate_up");
        return;
    }
    int skip = 0;
    {   // the experts of at most 16 rows: the light kernels (each weight read once; ds4_iq.cuh), the others the tiles
        iq::SetArgs q = iq_set(sa);
        q.xf = x;
        q.idx = row_idx;
        q.ldx = ldx;
        q.h = h16;
        q.ldo = ldh;
        q.tg = q.td = kTypeMXFP4;
        if (iq::light_gate_up(q, s)) {
            if (sa.max_rows <= 16) {
                check("set_gate_up");
                return;
            }
            skip = 16;
        }
    }
    SetK k{};
    k.skip_le = skip;
    k.wbase = sa.wbase;
    k.stride = sa.stride;
    for (int r = 0; r < 3; ++r) k.tr[r] = sa.lay.trellis[r];
    k.bounds = sa.bounds;
    k.row0 = sa.row0;
    k.n_embd = sa.n_embd;
    k.n_ff = sa.n_ff;
    k.limit = sa.limit;
    k.xf = x;
    k.idx = row_idx;
    k.xh = (const __half*) x16;
    k.ldx = ldx;
    k.h = (__half*) h16;
    k.ldo = ldh;
    k.xh_vec = x16 != nullptr && ((uintptr_t) x16 & 15) == 0 && (ldx & 7) == 0;
    const dim3 grid((unsigned) ((sa.max_rows + BM - 1) / BM), (unsigned) (sa.n_ff / BN), (unsigned) sa.n_exp);
#if !defined(MAYA_USE_HIP)
    if (tc_ok()) pdl_launch(mx_set_tc_kernel<true>, grid, kThreads, 0, s, k);
#else
    if (tc_ok()) pdl_launch(mx_set_wmma_kernel<true>, grid, kThreads, 0, s, k);
#endif
    else
        pdl_launch(mx_set_kernel<true>, grid, kThreads, 0, s, k);
    check("set_gate_up");
}

void set_down(const x3::SetArgs& sa, const uint16_t* h16, int ldh, float* y, int ldy, cudaStream_t s) {
    if (sa.n_exp <= 0 || sa.max_rows <= 0) return;
    if (!mx_geometry("set_down", 1, sa.n_embd, sa.n_ff)) return;
    if (!mx_role(sa.lay, false)) {   // a low-bit down: ds4_iq's sets
        iq::Args ia;
        if (!iq_args(sa.lay, sa.n_embd, sa.n_ff, sa.limit, ia, "set_down", false)) return;
        iq::SetArgs q = iq_set(sa);
        q.xh = h16;
        q.ldx = ldh;
        q.y = y;
        q.ldo = ldy;
        q.tg = ia.tg;
        q.td = ia.td;
        if (!iq::set_down(q, s)) fail("set_down: not covered");
        check("set_down");
        return;
    }
    int skip = 0;
    {   // (as set_gate_up's)
        iq::SetArgs q = iq_set(sa);
        q.xh = h16;
        q.ldx = ldh;
        q.y = y;
        q.ldo = ldy;
        q.tg = q.td = kTypeMXFP4;
        if (iq::light_down(q, s)) {
            if (sa.max_rows <= 16) {
                check("set_down");
                return;
            }
            skip = 16;
        }
    }
    SetK k{};
    k.skip_le = skip;
    k.wbase = sa.wbase;
    k.stride = sa.stride;
    for (int r = 0; r < 3; ++r) k.tr[r] = sa.lay.trellis[r];
    k.bounds = sa.bounds;
    k.row0 = sa.row0;
    k.n_embd = sa.n_embd;
    k.n_ff = sa.n_ff;
    k.xh = (const __half*) h16;
    k.ldx = ldh;
    k.y = y;
    k.ldo = ldy;
    k.xh_vec = ((uintptr_t) h16 & 15) == 0 && (ldh & 7) == 0;
    const dim3 grid((unsigned) ((sa.max_rows + BM - 1) / BM), (unsigned) (sa.n_embd / BN), (unsigned) sa.n_exp);
#if !defined(MAYA_USE_HIP)
    if (tc_ok()) pdl_launch(mx_set_tc_kernel<false>, grid, kThreads, 0, s, k);
#else
    if (tc_ok()) pdl_launch(mx_set_wmma_kernel<false>, grid, kThreads, 0, s, k);
#endif
    else
        pdl_launch(mx_set_kernel<false>, grid, kThreads, 0, s, k);
    check("set_down");
}

bool q8r_repack(uint8_t* w, int n, int k) {
    if (w == nullptr || n <= 0 || k <= 0 || k % 256 != 0) return false;
    const int nb = k / 32;
    const size_t rb = (size_t) nb * kQ8Bytes;
    const auto run = [=](int r0, int r1) {
        std::vector<uint8_t> tmp(rb);
        for (int r = r0; r < r1; ++r) {
            uint8_t* row = w + (size_t) r * rb;
            uint8_t* dst_q = tmp.data();
            uint8_t* dst_d = tmp.data() + (size_t) nb * 32;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* src = row + (size_t) b * kQ8Bytes;
                std::memcpy(dst_d + (size_t) b * 2, src, 2);
                std::memcpy(dst_q + (size_t) b * 32, src + 2, 32);
            }
            std::memcpy(row, tmp.data(), rb);
        }
    };
    const int nt = (int) std::min<size_t>(8, std::max<size_t>(1, (size_t) n * rb / ((size_t) 4 << 20) + 1));
    if (nt <= 1 || n < 64) {
        run(0, n);
        return true;
    }
    std::vector<std::thread> th;
    th.reserve((size_t) nt);
    for (int t = 0; t < nt; ++t) th.emplace_back(run, (int) ((long long) n * t / nt), (int) ((long long) n * (t + 1) / nt));
    for (auto& x : th) x.join();
    return true;
}

void q8r_rows_mode_set(int mode) {
    g_q8r_rows_mode.store(mode == 1 || mode == 2 ? mode : 0, std::memory_order_relaxed);
}

template <int NC, int R>
static bool q8r_xor_twins(cudaStream_t s) {
    constexpr int n = 17, k = 1280, stride = n + 3;
    maya::ds4::check::Twins t(s);
    const auto byte = [&] { return (uint8_t) t.bits(); };
    int w = t.add<uint8_t>(n * (k / 32) * 34, false, byte);
    int q = t.add<uint8_t>(NC * k, false, byte), d = t.floats(NC * k / 32, 0.01f);
    int bias = t.floats(n, 2.0f), y = t.floats(NC * NC * stride, 1.0f, true);
    if (!t.ok()) return false;
    const dim3 grid((n + kWarps * R - 1) / (kWarps * R));
    for (int side = 0; side < 2; ++side) {
        BfJobs jobs{};
        BfJob& b = jobs.j[0];
        b.k = k, b.n = n, b.ld = k / 32 * 34, b.w = t.at<uint8_t>(w, side);
        b.xq = t.at<int8_t>(q, side), b.xd = t.at<float>(d, side);
        b.alpha = 0.75f, b.ycs = stride;
        for (int c = 1; c <= NC; ++c) {
            b.ncol = c, b.bias = c & 1 ? nullptr : t.at<float>(bias, side);
            b.y = t.at<float>(y, side) + (c - 1) * NC * stride;
            if (side) pdl_launch(q8r_xor_kernel<NC, R>, grid, kThreads, 0, s, jobs);
            else pdl_launch(q8r_mv_kernel<NC, R>, grid, kThreads, 0, s, jobs);
        }
    }
    return cudaGetLastError() == cudaSuccess && t.same();
}

bool q8r_wmma_check(int dev, cudaStream_t s, std::string& err) {
#if !defined(MAYA_USE_HIP) && !defined(DS4_CUDA_CPU)
    const check::OnDevice on(dev);
    int major = 0;
    if (!on.ok || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || major < 7)
        return err = "Q8_0_R: FP16 WMMA unavailable", false;
    constexpr int n = 19, k = 1280, ld = 34 * (k / 32), pitch = 23;
    check::Twins t(s);
    int pos = 0;
    int w = t.add<uint8_t>(n * ld, false, [&] {
        const int i = pos++ % ld;
        return (uint8_t) (i >= k && (i & 1) ? 0x30u + (t.bits() & 3u) : t.bits());
    });
    int q = t.add<int8_t>(16 * k, false, [&] { return (int8_t) t.bits(); });
    int d = t.floats(16 * k / 32, .01f), bias = t.floats(n, .5f), y = t.floats(16 * pitch, 1.f, true);
    if (!t.ok()) return err = "Q8_0_R: no scratch", false;
    for (int T = 10; T <= 16; ++T) {
        BfJobs jobs{};
        auto& b = jobs.j[0];
        b.k = k, b.n = n, b.ld = ld, b.w = t.at<uint8_t>(w, 0);
        b.xq = t.at<int8_t>(q, 0), b.xd = t.at<float>(d, 0);
        b.alpha = .75f, b.ycs = pitch, b.ncol = T, b.bias = T & 1 ? nullptr : t.at<float>(bias, 0);
        b.y = t.at<float>(y, 0);
        pdl_launch(q8r_mv_kernel<16, 1>, (n + 7) / 8, kThreads, 0, s, jobs);
        b.y = t.at<float>(y, 1);
        pdl_launch(q8r_wmma_kernel, (n + 15) / 16, 256, 0, s, jobs);
        if (cudaGetLastError() != cudaSuccess || !t.same()) return err = "Q8_0_R: WMMA differs from dp4a", false;
    }
    return true;
#else
    return err = "Q8_0_R WMMA requires CUDA", false;
#endif
}

bool q8r_xor_check(int dev, cudaStream_t s, std::string& err) {
    const maya::ds4::check::OnDevice on(dev);
    if (!on.ok || !q8r_xor_twins<2, 1>(s) || !q8r_xor_twins<2, 2>(s) ||
        !q8r_xor_twins<4, 1>(s) || !q8r_xor_twins<4, 2>(s) ||
        !q8r_xor_twins<8, 1>(s) || !q8r_xor_twins<8, 2>(s) || !q8r_xor_twins<16, 1>(s))
        return err = "CUDA" + std::to_string(dev) + ": Q8_0_R scatter mismatch or launch failed", false;
    return true;
}

bool q8r_check(int dev, cudaStream_t s, std::string& err) {
    int prev = 0;
    (void) cudaGetDevice(&prev);
    if (cudaSetDevice(dev) != cudaSuccess) {
        err = "q8r_check: cudaSetDevice failed";
        return false;
    }
    const int was_mode = g_q8r_rows_mode.load(std::memory_order_relaxed);
    struct Shape { int k, n, nc; };
    const Shape shapes[] = {{1280, 33, 1}, {5120, 41, 3}, {5120, 32, 4}, {15360, 17, 6}};
    uint64_t rng = 0x51a7c9e312345678ull;
    const auto next_u32 = [&] {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (rng >> 32);
    };
    bool ok = true;
    for (const Shape& sh : shapes) {
        if (!ok) break;
        const size_t wb = (size_t) sh.n * q8_row_bytes(sh.k);
        const size_t xb = (size_t) sh.nc * sh.k, yb = (size_t) sh.nc * sh.n;
        std::vector<uint8_t> h_raw(wb), h_rep(wb);
        for (size_t i = 0; i < wb; ++i) h_raw[i] = (uint8_t) next_u32();
        for (size_t b = 0; b < wb; b += kQ8Bytes) {
            uint16_t d = (uint16_t) ((next_u32() & 0x83ffu) | 0x2c00u);   // finite fp16 scale
            std::memcpy(h_raw.data() + b, &d, 2);
        }
        h_rep = h_raw;
        if (!q8r_repack(h_rep.data(), sh.n, sh.k)) {
            err = "q8r_repack failed";
            ok = false;
            break;
        }
        std::vector<float> h_x(xb), h_bias((size_t) sh.n), y_ref(yb), y_r1(yb), y_r2(yb);
        for (float& v : h_x) v = ((float) (int) (next_u32() & 255u) - 128.0f) * 0.03f;
        for (float& v : h_bias) v = ((float) (int) (next_u32() & 255u) - 128.0f) * 0.01f;
        uint8_t *d_raw = nullptr, *d_rep = nullptr;
        float *d_x = nullptr, *d_bias = nullptr, *d_y0 = nullptr, *d_y1 = nullptr, *d_y2 = nullptr;
        uint16_t *d_f0 = nullptr, *d_f1 = nullptr;
        const size_t fb = (size_t) sh.n * sh.k;
        auto alloc_ok = cudaMalloc(&d_raw, wb) == cudaSuccess && cudaMalloc(&d_rep, wb) == cudaSuccess &&
                        cudaMalloc(&d_x, xb * 4) == cudaSuccess && cudaMalloc(&d_bias, (size_t) sh.n * 4) == cudaSuccess &&
                        cudaMalloc(&d_y0, yb * 4) == cudaSuccess && cudaMalloc(&d_y1, yb * 4) == cudaSuccess &&
                        cudaMalloc(&d_y2, yb * 4) == cudaSuccess && cudaMalloc(&d_f0, fb * 2) == cudaSuccess &&
                        cudaMalloc(&d_f1, fb * 2) == cudaSuccess;
        if (!alloc_ok || cudaMemcpyAsync(d_raw, h_raw.data(), wb, cudaMemcpyHostToDevice, s) != cudaSuccess ||
            cudaMemcpyAsync(d_rep, h_rep.data(), wb, cudaMemcpyHostToDevice, s) != cudaSuccess ||
            cudaMemcpyAsync(d_x, h_x.data(), xb * 4, cudaMemcpyHostToDevice, s) != cudaSuccess ||
            cudaMemcpyAsync(d_bias, h_bias.data(), (size_t) sh.n * 4, cudaMemcpyHostToDevice, s) != cudaSuccess) {
            err = "q8r_check: device memory / copy failed";
            ok = false;
        } else {
            x3::Mat m_raw{}, m_rep{};
            m_raw.fmt = kFmtQ8_0; m_raw.raw = d_raw; m_raw.k = sh.k; m_raw.n = sh.n; m_raw.ld = (int) q8_row_bytes(sh.k);
            m_rep.fmt = kFmtQ8_0R; m_rep.raw = d_rep; m_rep.k = sh.k; m_rep.n = sh.n; m_rep.ld = (int) q8_row_bytes(sh.k);
            x3::MvJob j0{}, j1{}, j2{};
            j0.m = &m_raw; j0.xf = d_x; j0.xf_cs = sh.k; j0.ncol = sh.nc; j0.y = d_y0; j0.y_cs = sh.n; j0.bias = d_bias; j0.alpha = 0.75f;
            j1 = j0; j1.m = &m_rep; j1.y = d_y1;
            j2 = j0; j2.m = &m_rep; j2.y = d_y2;
            ok = maya::ds4::gguf::mv(&j0, 1, s, nullptr);
            if (ok) { q8r_rows_mode_set(1); ok = maya::ds4::gguf::mv(&j1, 1, s, nullptr); }
            if (ok) { q8r_rows_mode_set(2); ok = maya::ds4::gguf::mv(&j2, 1, s, nullptr); }
            if (ok) {
                rows(m_raw, d_f0, false, s);
                rows(m_rep, d_f1, false, s);
            }
            std::vector<uint16_t> f_ref(fb), f_rep(fb);
            if (ok && (cudaMemcpyAsync(y_ref.data(), d_y0, yb * 4, cudaMemcpyDeviceToHost, s) != cudaSuccess ||
                       cudaMemcpyAsync(y_r1.data(), d_y1, yb * 4, cudaMemcpyDeviceToHost, s) != cudaSuccess ||
                       cudaMemcpyAsync(y_r2.data(), d_y2, yb * 4, cudaMemcpyDeviceToHost, s) != cudaSuccess ||
                       cudaMemcpyAsync(f_ref.data(), d_f0, fb * 2, cudaMemcpyDeviceToHost, s) != cudaSuccess ||
                       cudaMemcpyAsync(f_rep.data(), d_f1, fb * 2, cudaMemcpyDeviceToHost, s) != cudaSuccess ||
                       cudaStreamSynchronize(s) != cudaSuccess)) {
                err = "q8r_check: sync failed";
                ok = false;
            }
            if (ok && std::memcmp(y_ref.data(), y_r1.data(), yb * 4) != 0) {
                err = "q8r_check: R=1 differs at k=" + std::to_string(sh.k) + " nc=" + std::to_string(sh.nc);
                ok = false;
            }
            if (ok && std::memcmp(y_ref.data(), y_r2.data(), yb * 4) != 0) {
                err = "q8r_check: R=2 differs at k=" + std::to_string(sh.k) + " nc=" + std::to_string(sh.nc);
                ok = false;
            }
            if (ok && std::memcmp(f_ref.data(), f_rep.data(), fb * 2) != 0) {
                err = "q8r_check: rows() differs at k=" + std::to_string(sh.k);
                ok = false;
            }
        }
        if (d_raw) cudaFree(d_raw);
        if (d_rep) cudaFree(d_rep);
        if (d_x) cudaFree(d_x);
        if (d_bias) cudaFree(d_bias);
        if (d_y0) cudaFree(d_y0);
        if (d_y1) cudaFree(d_y1);
        if (d_y2) cudaFree(d_y2);
        if (d_f0) cudaFree(d_f0);
        if (d_f1) cudaFree(d_f1);
    }
    g_q8r_rows_mode.store(was_mode, std::memory_order_relaxed);
    (void) cudaSetDevice(prev);
    return ok;
}

}  // namespace maya::ds4::gguf
