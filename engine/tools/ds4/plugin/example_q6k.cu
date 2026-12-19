// tools/ds4/plugin/example_q6k.cu - a runtime kernel plugin for maya-ds4 (TLLX_LIVE_plugin, src/ds4/ds4_plugin.hpp):
// the built-in Q6_K GEMVs (ds4_iq.cu's mv_kernel<kQ6_K, NC> and mv_rows_kernel<kQ6_K, NC, 2, false, HOLD>) as extern "C"
// kernels, line for line, with the descriptor that has them take exactly the calls the built-in dispatch (mv_nc,
// rows_a_warp on a V100's 80 SMs, MAYA_IQ_MV_ROWS unset, MAYA_DS4_Q6K_FAST off) gives each of them.  The same decode,
// the same lanes, the same sums in the same order: the built-in's bits.  It is the template for a real plugin - copy it,
// change a kernel, rebuild (build_plugin.sh, seconds), write TLLX_LIVE_plugin=<the cubin> into the live-tune file.
//
// Build: tools/ds4/plugin/build_plugin.sh tools/ds4/plugin/example_q6k.cu out.cubin
#define DS4_PLUGIN_SDK 1
#include "ds4_iq.cu"   // (DS4_PLUGIN_SDK: the types, decoders and kernel templates - none of the host dispatch)
#include "ds4_plugin_abi.h"

using namespace maya::ds4;
using namespace maya::ds4::gguf::iq;

namespace {
// mv_kernel<kQ6_K, NC>'s body: a row a warp
template <int NC>
__device__ __forceinline__ void q6_rows1(const Jobs& J) {
    constexpr int T = kQ6_K;
    pdl_wait();
    pdl_trigger();
    __shared__ uint32_t tab[Ty<T>::TAB > 0 ? Ty<T>::TAB : 1];
    load_tab<T>(tab);
    __syncthreads();
    const MvJob& b = J.j[blockIdx.y];
    const int row = blockIdx.x * kWarps + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= b.n) return;
    const uint8_t* w = b.w + (size_t) row * b.ld;
    const int nsb = b.k / 32;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    for (int kb = lane; kb < nsb; kb += 32) {
        Sub s;
        decode<T>(w, kb, tab, s);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < b.ncol) {
                const int4* xp = (const int4*) (b.xq + (size_t) c * b.k + (size_t) kb * 32);
                acc[c] = fmaf(b.xd[(size_t) c * nsb + kb], sub_dot<T, kMinMV>(s, xp[0], xp[1]), acc[c]);
            }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (c < b.ncol) {
            const float v = warp_sum(acc[c]);
            if (lane == 0) b.y[c * b.ycs + row] = b.alpha * v + (b.bias != nullptr ? b.bias[row] : 0.0f);
        }
}

// mv_rows_kernel<kQ6_K, NC, R, false, HOLD>'s body: R rows a warp
template <int NC, int R, bool HOLD>
__device__ __forceinline__ void q6_rowsR(const Jobs& J) {
    constexpr int T = kQ6_K;
    pdl_wait();
    pdl_trigger();
    const MvJob& b = J.j[blockIdx.y];
    const int row0 = (blockIdx.x * kWarps + (threadIdx.x >> 5)) * R, lane = threadIdx.x & 31;
    if (row0 >= b.n) return;
    const int nr = min(R, b.n - row0);
    const int nsb = b.k / 32;
    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;
    if constexpr (HOLD) {
        for (int kb = lane; kb < nsb; kb += 32) {
            Sub sr[R];
#pragma unroll
            for (int r = 0; r < R; ++r)
                if (r < nr) {
                    const uint8_t* w = b.w + (size_t) (row0 + r) * b.ld;
                    decode<T>(w, kb, nullptr, sr[r]);
                }
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (c < b.ncol) {
                    const int4* xp = (const int4*) (b.xq + (size_t) c * b.k + (size_t) kb * 32);
                    const int4 xa = xp[0], xb = xp[1];
                    const float xd = b.xd[(size_t) c * nsb + kb];
#pragma unroll
                    for (int r = 0; r < R; ++r)
                        if (r < nr) acc[r][c] = fmaf(xd, sub_dot<T, kMinMV>(sr[r], xa, xb), acc[r][c]);
                }
        }
    } else {
        for (int kb = lane; kb < nsb; kb += 32) {
            int4 xa[NC], xb[NC];
            float xd[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (c < b.ncol) {
                    const int4* xp = (const int4*) (b.xq + (size_t) c * b.k + (size_t) kb * 32);
                    xa[c] = xp[0];
                    xb[c] = xp[1];
                    xd[c] = b.xd[(size_t) c * nsb + kb];
                }
#pragma unroll
            for (int r = 0; r < R; ++r)
                if (r < nr) {
                    Sub s;
                    const uint8_t* w = b.w + (size_t) (row0 + r) * b.ld;
                    decode<T>(w, kb, nullptr, s);
#pragma unroll
                    for (int c = 0; c < NC; ++c)
                        if (c < b.ncol) acc[r][c] = fmaf(xd[c], sub_dot<T, kMinMV>(s, xa[c], xb[c]), acc[r][c]);
                }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (r < nr && c < b.ncol) {
                const float v = warp_sum(acc[r][c]);
                if (lane == 0) b.y[c * b.ycs + row0 + r] = b.alpha * v + (b.bias != nullptr ? b.bias[row0 + r] : 0.0f);
            }
}
}  // namespace

// the exported kernels (their launch bounds the built-in instances')
#define R1(NC)                                                                                                      \
    extern "C" __global__ void __launch_bounds__(kThreads) ds4p_q6k_mv_r1_c##NC(const Jobs J) { q6_rows1<NC>(J); }
#define R2(NC, HOLD)                                                                                                \
    extern "C" __global__ void __launch_bounds__(kThreads, (NC <= 4 || HOLD) ? 3 : 1)                               \
        ds4p_q6k_mv_r2_c##NC(const Jobs J) { q6_rowsR<NC, 2, HOLD>(J); }
R1(1) R1(4) R1(5) R1(6) R1(8)
R2(1, false) R2(2, false) R2(3, false) R2(4, false) R2(6, true) R2(8, true)
#undef R1
#undef R2

// which calls each takes - the built-in mv_nc's choice on a V100 (80 SMs): 2 rows a warp from 8192 rows at one column,
// from 1280 rows (max_n / 2 >= 8 x 80) at 2 or more; the R = 1 kernel's columns rounded up as mv_nc rounds them
// (2..4 -> 4, 7 -> 8); 5 / 6 columns at R = 2 the HOLD form (hold56: every attention matrix's k is > 4096 or <= 1024)
namespace {
using ds4p::kernel;
constexpr ds4p::Slot kMv = ds4p::kSlotMvQ6K;
constexpr unsigned kR1 = kWarps, kR2 = kWarps * 2;   // rows a block (256 threads)
constexpr ds4p::Kernel kKernels[] = {
    kernel("ds4p_q6k_mv_r1_c1", kMv, kQ6_K, 1, kThreads, kR1, 0, 8191),
    kernel("ds4p_q6k_mv_r2_c1", kMv, kQ6_K, 1, kThreads, kR2, 8192, 0),
    kernel("ds4p_q6k_mv_r1_c4", kMv, kQ6_K, 2, kThreads, kR1, 0, 1279),
    kernel("ds4p_q6k_mv_r2_c2", kMv, kQ6_K, 2, kThreads, kR2, 1280, 0),
    kernel("ds4p_q6k_mv_r1_c4", kMv, kQ6_K, 3, kThreads, kR1, 0, 1279),
    kernel("ds4p_q6k_mv_r2_c3", kMv, kQ6_K, 3, kThreads, kR2, 1280, 0),
    kernel("ds4p_q6k_mv_r1_c4", kMv, kQ6_K, 4, kThreads, kR1, 0, 1279),
    kernel("ds4p_q6k_mv_r2_c4", kMv, kQ6_K, 4, kThreads, kR2, 1280, 0),
    kernel("ds4p_q6k_mv_r1_c5", kMv, kQ6_K, 5, kThreads, kR1, 0, 1279),
    kernel("ds4p_q6k_mv_r2_c6", kMv, kQ6_K, 5, kThreads, kR2, 1280, 0),
    kernel("ds4p_q6k_mv_r1_c6", kMv, kQ6_K, 6, kThreads, kR1, 0, 1279),
    kernel("ds4p_q6k_mv_r2_c6", kMv, kQ6_K, 6, kThreads, kR2, 1280, 0),
    kernel("ds4p_q6k_mv_r1_c8", kMv, kQ6_K, 7, kThreads, kR1, 0, 1279),
    kernel("ds4p_q6k_mv_r2_c8", kMv, kQ6_K, 7, kThreads, kR2, 1280, 0),
    kernel("ds4p_q6k_mv_r1_c8", kMv, kQ6_K, 8, kThreads, kR1, 0, 1279),
    kernel("ds4p_q6k_mv_r2_c8", kMv, kQ6_K, 8, kThreads, kR2, 1280, 0),
};
}  // namespace

extern "C" __constant__ ds4p::Info ds4p_info = ds4p::make_info("example-q6k-v1", kKernels);
