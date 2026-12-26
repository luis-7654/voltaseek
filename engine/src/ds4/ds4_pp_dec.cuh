// src/ds4/ds4_pp_dec.cuh - the busy prompt experts around the library's GEMM (ds4_model.cu's fat_gate_up / fat_down): an
// expert's weights as FP16, its rows gathered, the SwiGLU of the products.  Included inside ds4_iq.cu's anonymous
// namespace, after the kernels of the sets.  The *_kernel forms are the ones before Wave 13; f16_rows_lean_kernel and the
// *_rows_kernel ones are TLLX_LIVE_pp_dec=1's, the same values (pp_dec_check).
// 8 values a thread: row r's sub-block kb, piece p - deq8's values rounded as the tensor-core tiles round them
template <int T>
__global__ void __launch_bounds__(kThreads) f16_rows_kernel(const uint8_t* __restrict__ w, int k, int n,
                                                             uint16_t* __restrict__ dst, int ldd) {
    pdl_wait();
    pdl_trigger();
    __shared__ uint32_t tab[Ty<T>::TAB > 0 ? Ty<T>::TAB : 1];
    load_tab<T>(tab);
    __syncthreads();
    const int nq = k / 8;
    const size_t rb = row_bytes_t<T>(k);
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < (long long) n * nq;
         i += (long long) gridDim.x * blockDim.x) {
        const int r = (int) (i / nq), q = (int) (i % nq);
        float w8[8];
        deq8<T>(row_at<T>(w, r, rb, k), q >> 2, q & 3, tab, w8);
        union {
            uint4 v;
            uint16_t h[8];
        } u;
#pragma unroll
        for (int j = 0; j < 8; ++j) u.h[j] = __half_as_ushort(__float2half_rn(w8[j]));
        *reinterpret_cast<uint4*>(dst + (size_t) r * ldd + (size_t) q * 8) = u.v;
    }
}
__global__ void __launch_bounds__(kThreads) gather_f16_kernel(const uint16_t* __restrict__ x, int ldx,
                                                               const int* __restrict__ idx, int n, int k,
                                                               uint16_t* __restrict__ dst) {
    pdl_wait();
    pdl_trigger();
    const int nq = k / 8;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < (long long) n * nq;
         i += (long long) gridDim.x * blockDim.x) {
        const int r = (int) (i / nq), q = (int) (i % nq);
        *reinterpret_cast<uint4*>(dst + (size_t) r * k + (size_t) q * 8) =
            *reinterpret_cast<const uint4*>(x + (size_t) idx[r] * ldx + (size_t) q * 8);
    }
}
__global__ void __launch_bounds__(kThreads) swiglu_f16_kernel(const float* __restrict__ gu, int ld, int n, int ff,
                                                               float limit, uint16_t* __restrict__ h, int ldh) {
    pdl_wait();
    pdl_trigger();
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < (long long) n * ff;
         i += (long long) gridDim.x * blockDim.x) {
        const int r = (int) (i / ff), c = (int) (i % ff);
        const float* g = gu + (size_t) r * ld;
        h[(size_t) r * ldh + c] = __half_as_ushort(__float2half_rn(swiglu(g[c], g[ff + c], limit)));
    }
}
#if DS4_IQ_PLANES
// (Wave 13, TLLX_LIVE_pp_dec=1) f16_rows_kernel's values for one or two matrices of n rows (w1: the up behind the gate,
// its rows after the gate's in dst).  A warp takes whole rows, so nothing divides (there every 8 values took a 64-bit
// quotient and remainder), a block's table serves all its rows, not one step a thread, and the values come from deq8h
template <int T>
__global__ void __launch_bounds__(kThreads) f16_rows_lean_kernel(const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
                                                                  int k, int n, int rows, int passes,
                                                                  uint16_t* __restrict__ dst, int ldd) {
    pdl_wait();
    pdl_trigger();
    __shared__ uint32_t tab[Ty<T>::TAB];
    load_sel<T>(tab);
    __syncthreads();
    const int nq = k / 8, lane = (int) threadIdx.x & 31, warp = (int) threadIdx.x >> 5;
    const size_t rb = row_bytes_t<T>(k);
    for (int p = 0; p < passes; ++p) {
        const int row = ((int) blockIdx.x * passes + p) * kWarps + warp;
        if (row >= rows) break;   // (a whole warp)
        const PRow at = row < n ? row_at<T>(w0, row, rb, k) : row_at<T>(w1, row - n, rb, k);
        uint4* const o = reinterpret_cast<uint4*>(dst + (size_t) row * ldd);
        for (int q = lane; q < nq; q += 32) o[q] = deq8h<T>(at, q >> 2, q & 3, tab);
    }
}
#endif
// gather_f16_kernel and swiglu_f16_kernel on a grid (values of a row, rows): no quotients
__global__ void __launch_bounds__(kThreads) gather_f16_rows_kernel(const uint16_t* __restrict__ x, int ldx,
                                                                    const int* __restrict__ idx, int k,
                                                                    uint16_t* __restrict__ dst) {
    pdl_wait();
    pdl_trigger();
    const int q = (int) blockIdx.x * kThreads + (int) threadIdx.x, r = (int) blockIdx.y;
    if (q >= k / 8) return;
    reinterpret_cast<uint4*>(dst + (size_t) r * k)[q] = reinterpret_cast<const uint4*>(x + (size_t) idx[r] * ldx)[q];
}
__global__ void __launch_bounds__(kThreads) swiglu_f16_rows_kernel(const float* __restrict__ gu, int ld, int ff, float limit,
                                                                    uint16_t* __restrict__ h, int ldh) {   // (ff a multiple of 4)
    pdl_wait();
    pdl_trigger();
    const int q = (int) blockIdx.x * kThreads + (int) threadIdx.x, r = (int) blockIdx.y;
    if (q >= ff / 4) return;
    const float* row = gu + (size_t) r * ld;
    const float4 g = reinterpret_cast<const float4*>(row)[q], u = reinterpret_cast<const float4*>(row + ff)[q];
    const auto half = [&](float gv, float uv) { return (uint32_t) __half_as_ushort(__float2half_rn(swiglu(gv, uv, limit))); };
    uint2 v;
    v.x = half(g.x, u.x) | half(g.y, u.y) << 16;
    v.y = half(g.z, u.z) | half(g.w, u.w) << 16;
    reinterpret_cast<uint2*>(h + (size_t) r * ldh)[q] = v;
}
#if DS4_IQ_PLANES
template <int T>
void launch_rows_lean(const uint8_t* w0, const uint8_t* w1, int k, int n, uint16_t* dst, int ldd, cudaStream_t s) {
    // (at least ten steps a thread, the table's load beside them)
    const int rows = w1 != nullptr ? 2 * n : n, passes = k >= 2560 ? 1 : k >= 1280 ? 2 : 4;
    pdl_launch(f16_rows_lean_kernel<T>, (unsigned) ((rows + kWarps * passes - 1) / (kWarps * passes)), kThreads, 0, s, w0, w1, k, n,
               rows, passes, dst, ldd);
}
#endif
inline void launch_gather_rows(const uint16_t* x, int ldx, const int* idx, int n, int k, uint16_t* dst, cudaStream_t s) {
    pdl_launch(gather_f16_rows_kernel, dim3((unsigned) ((k / 8 + kThreads - 1) / kThreads), (unsigned) n), kThreads, 0, s, x, ldx,
               idx, k, dst);
}
inline void launch_swiglu_rows(const float* gu, int ld, int n, int ff, float limit, uint16_t* h, int ldh, cudaStream_t s) {
    pdl_launch(swiglu_f16_rows_kernel, dim3((unsigned) ((ff / 4 + kThreads - 1) / kThreads), (unsigned) n), kThreads, 0, s, gu, ld,
               ff, limit, h, ldh);
}
static unsigned grid_for(long long items) {
    return (unsigned) std::max<long long>(1, std::min<long long>(4096, (items + kThreads - 1) / kThreads));
}
