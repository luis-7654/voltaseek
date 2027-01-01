// src/ds4/ds4_sparse_v2.cuh - (w7sparse, TLLX_LIVE_sparse_v2=1) the few-queries decode sparse attention in one pass
// over the packed rows: no BF16 scratch of the selected rows, 16 heads of a query sharing each row staged once, the
// query's rows split over several blocks (flash-decoding) and the splits combined by a second, small kernel.
//
// Included by ds4_kernels.cu (inside namespace maya::ds4, after its helpers) and by the standalone microbenchmark
// (w7sparse/bench), which defines the same helpers: bf16f, e4m3_value, e2m1_val14, kv_row_bytes, kKvFp4, AttnRows,
// ue8m0_val, RingWin, pdl_wait / pdl_trigger, Finish, finish_vec<false, 2>, kThreads (256).
//
// What a block does: query t (blockIdx.z), heads g * 16 .. + 16 (blockIdx.y; 4 warps, 4 heads each), rows
// [s * chunk, (s + 1) * chunk) of the query's window + selected rows (blockIdx.x = s of S splits; chunk from the
// query's own row count, so any count splits evenly).  The rows go through shared memory 8 at a time as FP32 (the
// window's BF16 values and the compressed rows' E2M1 x E4M3 values exactly as unpack32 makes them), double
// buffered with the next tile's global loads in registers.  A warp keeps its 4 heads' query values (16 a lane) and
// its 4 heads' output accumulators (16 a lane) in registers; a lane owns values d = 4 lane + 128 k + i (k, i < 4),
// so every shared-memory read is one contiguous 512-byte row segment a warp (conflict-free with the padding below).
// Scores: 4 rows x 4 heads a lane, then one reduce-scatter over the warp (16 shuffles for 16 dots).  Softmax: online,
// per head, in FP32 with expf, the running max / denominator exactly as sparse_attn_kernel does it but over tiles of
// 8 rows; a rescale by exactly 1 is skipped (a no-op).  The partial (unnormalized output, running max, denominator)
// of each split goes to the scratch the old path decoded its rows into; sparse_v2_combine_kernel merges the splits
// a (head, query) a block and divides by the denominator plus the sink's exp - and, as DS4_FIN_FOLD asks, finishes
// the output vector with finish_vec (the same code finish_kernel runs).
//
// Numerics: FP32 throughout, the same input values, the same expf; only the order of the additions differs (the
// dot products' 512 terms, the softmax denominators and the weighted sums are re-associated: tiles of 8 rows instead
// of 64, splits merged by exp(m_s - M)).  Not bit-identical to sparse_attn_kernel; the difference is FP32 rounding
// of re-associated sums (see w7sparse/README.md for the measured bound).
#pragma once

#if defined(__CUDACC__) && !defined(MAYA_USE_HIP)
#include <mma.h>
#endif

constexpr int kV2Heads = 16;                               // heads a block
constexpr int kV2Threads = 128;                            // 4 warps, 4 heads each
constexpr int kV2Rows = 8;                                 // rows a staged tile
constexpr int kV2Ld = 576;                                 // a staged row's floats: 512 + 4 a 32 (no bank conflicts)
constexpr int kV2Slot = kV2Heads * 512 + 2 * kV2Heads;     // a split's partial: o[16][512], m[16], l[16] (floats)
constexpr int kV2MaxSplits = 64;

__device__ __forceinline__ int v2_pad(int d) { return d + ((d >> 5) << 2); }

// query t's window rows (from w0 of the window buffer) and selected rows, as the other sparse kernels take them
__device__ __forceinline__ void v2_rows(const AttnRows& ar, int t, int& n_win, int& n_sel, int& w0) {
    if (ar.gen) {
        const long long ta = ar.t0 + t, pa = ar.p0 + ta;
        const long long first = max((long long) ar.win - ar.p0 + ar.lo, ta + 1);
        w0 = (int) first;
        n_win = (int) (ar.win + ta - first + 1);
        n_sel = ar.R > 0 ? (int) min((long long) ar.kcap, (pa + 1) / ar.R) : 0;
    } else {
        n_win = ar.nwin[t], n_sel = ar.nsel[t], w0 = ar.win0[t];
    }
}
// a split's rows: the total over S splits, a multiple of 4 (both kernels compute it the same way)
__device__ __forceinline__ int v2_chunk(int total, int S) { return ((total + S - 1) / S + 3) & ~3; }

// ---- a query's window rows out of the window buffer (BF16: `win` + w0 rows), or (TLLX_LIVE_direct_ring) out of its
// conversation's ring as they are stored there (kKvFp8: 512 E4M3 codes, 16 scale bytes) - 528 bytes a row instead of
// 1024, and nobody unpacks 128 rows into the window buffer first.  Window row j is the buffer's row e = w0 + j: position
// p0 - n + e, which is the ring's row (p0 + e) % n for the old rows (e < n) and the new ones (n + i) alike.  The rows
// this window replaced - e < T: their slots hold the new rows by now - are read from the window's backups.
struct V2Ring {
    const uint8_t *ring, *bak;
    int at, rep, mask, w0;
    __device__ __forceinline__ const uint8_t* row(int j) const {
        const int e = w0 + j;
        return e < rep ? bak + (size_t) e * kv_row_bytes(kKvFp8, 512) : ring + (size_t) ((at + e) & mask) * kv_row_bytes(kKvFp8, 512);
    }
};
__device__ __forceinline__ const uint16_t* v2_window(const uint16_t* __restrict__ win, int, int w0) {
    return win + (size_t) w0 * 512;
}
__device__ __forceinline__ V2Ring v2_window(const RingWin& r, int t, int w0) {
    return V2Ring{r.ring[t], r.bak[t], r.at[t], r.rep[t], r.n - 1, w0};
}
// four E4M3 codes as F32 times 2^(their scale byte - 127), k: that power times 256.  A code's sign, exponent and mantissa
// are an FP16's at bits 15 and 13 .. 7, 2^-8 of its value - subnormals too - so the conversion and the power of two are
// exact: the BF16 value ring_row_to_ext writes, as bf16f reads it back, bit for bit (ds4_kv_cpu_test: every code at every
// scale a row can hold; 0x7f, a NaN, is never stored: finish_vec saturates at 448)
__device__ __forceinline__ float4 v2_fp8x4(uint32_t w, float k) {
    const uint32_t e = w & 0x00ff00ffu, o = (w >> 8) & 0x00ff00ffu;
    const uint32_t he = ((e & 0x00800080u) << 8) | ((e & 0x007f007fu) << 7);
    const uint32_t ho = ((o & 0x00800080u) << 8) | ((o & 0x007f007fu) << 7);
    return make_float4(__half2float(__ushort_as_half((unsigned short) (he & 0xffffu))) * k,
                       __half2float(__ushort_as_half((unsigned short) (ho & 0xffffu))) * k,
                       __half2float(__ushort_as_half((unsigned short) (he >> 16))) * k,
                       __half2float(__ushort_as_half((unsigned short) (ho >> 16))) * k);
}

struct V2Raw {
    uint4 a[4];
    uint32_t sc;
    int kind;   // 0 none, 1 a window row (BF16), 2 a compressed row (kKvFp4), 3 a ring's row (kKvFp8)
};

// row j of the query (window rows first, then the selected ones) as the staging thread p (0 .. 15) of that row needs
// it: a window row's 16-byte units p, p + 16, p + 32, p + 48 (values 8 u .. 8 u + 7); a compressed row's code unit p
// (values 32 p .. 32 p + 31) and its two scale bytes
__device__ __forceinline__ void v2_fetch(V2Raw& r, int j, int end, int n_win, const uint16_t* __restrict__ wbase,
                                         const uint8_t* __restrict__ ckv, const int* __restrict__ sl, int p) {
    if (j >= end) {
        r.kind = 0;
    } else if (j < n_win) {
        const uint4* src = (const uint4*) (wbase + (size_t) j * 512);
#pragma unroll
        for (int k = 0; k < 4; ++k) r.a[k] = src[p + 16 * k];
        r.kind = 1;
    } else {
        const uint8_t* rr = ckv + (size_t) sl[j - n_win] * kv_row_bytes(kKvFp4, 512);
        r.a[0] = *(const uint4*) (rr + 16 * p);
        r.sc = *(const uint16_t*) (rr + 256 + 2 * p);
        r.kind = 2;
    }
}
// ... a window row out of the ring: its values 32 p .. 32 p + 31 and their scale
__device__ __forceinline__ void v2_fetch(V2Raw& r, int j, int end, int n_win, const V2Ring& wr,
                                         const uint8_t* __restrict__ ckv, const int* __restrict__ sl, int p) {
    if (j >= end) {
        r.kind = 0;
    } else if (j < n_win) {
        const uint8_t* rr = wr.row(j);
        r.a[0] = *(const uint4*) (rr + 32 * p);
        r.a[1] = *(const uint4*) (rr + 32 * p + 16);
        r.sc = rr[512 + p];
        r.kind = 3;
    } else {
        const uint8_t* rr = ckv + (size_t) sl[j - n_win] * kv_row_bytes(kKvFp4, 512);
        r.a[0] = *(const uint4*) (rr + 16 * p);
        r.sc = *(const uint16_t*) (rr + 256 + 2 * p);
        r.kind = 2;
    }
}
// ... and into the staged row as FP32: the values unpack32 / bf16f give, bit for bit
template <bool RING = false>
__device__ __forceinline__ void v2_put(const V2Raw& r, float* __restrict__ row, int p) {
    if constexpr (RING) {
        if (r.kind == 3) {
            const float k = ue8m0_val(r.sc) * 256.0f;
            const uint32_t wv[8] = {r.a[0].x, r.a[0].y, r.a[0].z, r.a[0].w, r.a[1].x, r.a[1].y, r.a[1].z, r.a[1].w};
            float* dst = row + v2_pad(32 * p);
#pragma unroll
            for (int i = 0; i < 8; ++i) *(float4*) (dst + 4 * i) = v2_fp8x4(wv[i], k);
            return;
        }
    }
    if (!RING && r.kind == 1) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint4 u = r.a[k];
            const int d0 = 8 * (p + 16 * k);
            float* dst = row + v2_pad(d0);
            *(float4*) dst = make_float4(bf16f((uint16_t) (u.x & 0xffffu)), bf16f((uint16_t) (u.x >> 16)),
                                         bf16f((uint16_t) (u.y & 0xffffu)), bf16f((uint16_t) (u.y >> 16)));
            *(float4*) (dst + 4) = make_float4(bf16f((uint16_t) (u.z & 0xffffu)), bf16f((uint16_t) (u.z >> 16)),
                                               bf16f((uint16_t) (u.w & 0xffffu)), bf16f((uint16_t) (u.w >> 16)));
        }
    } else if (r.kind == 2) {
        const float k0 = e4m3_value((uint8_t) (r.sc & 0xffu)) * 16384.0f, k1 = e4m3_value((uint8_t) (r.sc >> 8)) * 16384.0f;
        const uint32_t wv[4] = {r.a[0].x, r.a[0].y, r.a[0].z, r.a[0].w};
        float* dst = row + v2_pad(32 * p);   // (32 p: one padded run of 32)
#pragma unroll
        for (int i2 = 0; i2 < 8; ++i2) {   // values 4 i2 .. 4 i2 + 3: bytes 2 i2, 2 i2 + 1
            float v[4];
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int i = 2 * i2 + e;
                const uint32_t b = wv[i >> 2] >> (8 * (i & 3));
                const float ks = i < 8 ? k0 : k1;
                const float lo = e2m1_val14(b) * ks, hi = e2m1_val14(b >> 4) * ks;   // (unpack32's values, its BF16 bits)
                v[2 * e] = __uint_as_float(__float_as_uint(lo) & 0xffff0000u);
                v[2 * e + 1] = __uint_as_float(__float_as_uint(hi) & 0xffff0000u);
            }
            *(float4*) (dst + 4 * i2) = make_float4(v[0], v[1], v[2], v[3]);
        }
    }
}

// x[i] (i = row * 4 + head) summed over the warp's 32 lanes, scattered: lane l ends with the sum of index
// ((l >> 3) & 3) * 4 + ((l >> 1) & 3) (lanes l and l ^ 1 the same)
__device__ __forceinline__ float v2_reduce16(float (&x)[16], int lane) {
    const bool b4 = (lane >> 4) & 1, b3 = (lane >> 3) & 1, b2 = (lane >> 2) & 1, b1 = (lane >> 1) & 1;
    float y[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {   // rows {0, 1} | {2, 3}
        const float send = b4 ? x[i] : x[i + 8], keep = b4 ? x[i + 8] : x[i];
        y[i] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
    }
    float z[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {   // row even | odd
        const float send = b3 ? y[i] : y[i + 4], keep = b3 ? y[i + 4] : y[i];
        z[i] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
    }
    float u[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {   // heads {0, 1} | {2, 3}
        const float send = b2 ? z[i] : z[i + 2], keep = b2 ? z[i + 2] : z[i];
        u[i] = keep + __shfl_xor_sync(0xffffffffu, send, 4);
    }
    const float send = b1 ? u[0] : u[1], keep = b1 ? u[1] : u[0];   // head even | odd
    float v = keep + __shfl_xor_sync(0xffffffffu, send, 2);
    return v + __shfl_xor_sync(0xffffffffu, v, 1);
}

// W: the window's rows - the window buffer (const uint16_t*) or the rings (RingWin)
template <class W>
constexpr bool kV2Ring = std::is_same_v<W, RingWin>;
template <class W>
__device__ __forceinline__ void v2_attention(const float* __restrict__ q, const W& win,
                                            const uint8_t* __restrict__ ckv, const int* __restrict__ sel,
                                            int sel_stride, const AttnRows& ar, int heads, int S, float scale,
                                            float* __restrict__ part) {
    pdl_wait();
    pdl_trigger();
    const int s = blockIdx.x, g = blockIdx.y, t = blockIdx.z, gN = gridDim.y;
    int n_win, n_sel, w0;
    v2_rows(ar, t, n_win, n_sel, w0);
    const int total = n_win + n_sel, chunk = v2_chunk(total, S);
    const int rb = s * chunk;
    if (rb >= total) return;   // (the combine reads only the splits with rows)
    const int re = min(total, rb + chunk);
    __shared__ __align__(16) float ks[2][kV2Rows * kV2Ld];
    __shared__ __align__(16) float pw[4][kV2Rows][4];   // a warp's probabilities: [row][head]
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int h0 = g * kV2Heads + w * 4;
    const int lo = 4 * lane + 4 * (lane >> 3);   // v2_pad(4 lane); + 144 k for k = 0 .. 3
    float4 qv[4][4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const bool ok = h0 + h < heads;
#pragma unroll
        for (int k = 0; k < 4; ++k)
            qv[h][k] = ok ? *(const float4*) (q + ((size_t) t * heads + h0 + h) * 512 + 4 * lane + 128 * k)
                          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    const auto wbase = v2_window(win, t, w0);
    const int* sl = sel + (size_t) t * sel_stride;
    const int sr = threadIdx.x >> 4, sp = threadIdx.x & 15;   // the staging: a thread's row of the tile, its part
    const int ntile = (re - rb + kV2Rows - 1) / kV2Rows;
    V2Raw raw;
    v2_fetch(raw, rb + sr, re, n_win, wbase, ckv, sl, sp);
    v2_put<kV2Ring<W>>(raw, ks[0] + sr * kV2Ld, sp);
    if (ntile > 1) v2_fetch(raw, rb + kV2Rows + sr, re, n_win, wbase, ckv, sl, sp);
    __syncthreads();
    float4 o[4][4];
    float M[4], L[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        M[h] = -1e30f, L[h] = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) o[h][k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    const int my_h = (lane >> 1) & 3, my_r = (lane >> 3) & 3;   // the (head, row) v2_reduce16 leaves this lane
    for (int it = 0; it < ntile; ++it) {
        const float* kt = ks[it & 1];
        const int nr = min(kV2Rows, re - rb - it * kV2Rows);
        // the scores of the tile's rows (two groups of 4) for the warp's 4 heads
        float sv[2];
#pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
            const int r0 = grp * 4;
            if (r0 < nr) {
                float x[16];
#pragma unroll
                for (int i = 0; i < 16; ++i) x[i] = 0.0f;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
#pragma unroll
                    for (int rr = 0; rr < 4; ++rr) {
                        const float4 v = *(const float4*) (kt + (r0 + rr) * kV2Ld + lo + 144 * k);
#pragma unroll
                        for (int h = 0; h < 4; ++h) {
                            float a = x[rr * 4 + h];
                            a = fmaf(qv[h][k].x, v.x, a);
                            a = fmaf(qv[h][k].y, v.y, a);
                            a = fmaf(qv[h][k].z, v.z, a);
                            a = fmaf(qv[h][k].w, v.w, a);
                            x[rr * 4 + h] = a;
                        }
                    }
                }
                const float d = v2_reduce16(x, lane);
                sv[grp] = r0 + my_r < nr ? d * scale : -INFINITY;
            } else {
                sv[grp] = -INFINITY;
            }
        }
        // the online softmax, head my_h: the tile's max over its 8 rows (lanes differing in bits 3 and 4)
        float tm = fmaxf(sv[0], sv[1]);
        tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 8));
        tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 16));
        const float m_old = my_h == 0 ? M[0] : my_h == 1 ? M[1] : my_h == 2 ? M[2] : M[3];
        const float m_new = fmaxf(m_old, tm);
        const float p0 = expf(sv[0] - m_new), p1 = expf(sv[1] - m_new);
        float psum = p0 + p1;
        psum += __shfl_xor_sync(0xffffffffu, psum, 8);
        psum += __shfl_xor_sync(0xffffffffu, psum, 16);
        if ((lane & 1) == 0) {
            pw[w][my_r][my_h] = p0;
            pw[w][4 + my_r][my_h] = p1;
        }
        const float c_own = expf(m_old - m_new);   // (the tile's rescale of head my_h)
        float c[4];
#pragma unroll
        for (int h = 0; h < 4; ++h) {   // (lane 2 h holds head h's)
            const float mn = __shfl_sync(0xffffffffu, m_new, 2 * h);
            const float sm = __shfl_sync(0xffffffffu, psum, 2 * h);
            c[h] = __shfl_sync(0xffffffffu, c_own, 2 * h);
            L[h] = L[h] * c[h] + sm;
            M[h] = mn;
        }
        __syncwarp();
#pragma unroll
        for (int h = 0; h < 4; ++h)
            if (c[h] != 1.0f)   // (warp-uniform; a rescale by 1 changes nothing)
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    o[h][k].x *= c[h];
                    o[h][k].y *= c[h];
                    o[h][k].z *= c[h];
                    o[h][k].w *= c[h];
                }
        // the weighted sums, row by row in order
        for (int r = 0; r < nr; ++r) {
            const float4 pp = *(const float4*) pw[w][r];
            const float pa[4] = {pp.x, pp.y, pp.z, pp.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float4 v = *(const float4*) (kt + r * kV2Ld + lo + 144 * k);
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    o[h][k].x = fmaf(pa[h], v.x, o[h][k].x);
                    o[h][k].y = fmaf(pa[h], v.y, o[h][k].y);
                    o[h][k].z = fmaf(pa[h], v.z, o[h][k].z);
                    o[h][k].w = fmaf(pa[h], v.w, o[h][k].w);
                }
            }
        }
        __syncwarp();   // (pw read before the next tile writes it)
        if (it + 1 < ntile) {   // the next tile into the other buffer, the one after that's loads in flight
            v2_put<kV2Ring<W>>(raw, ks[(it + 1) & 1] + sr * kV2Ld, sp);
            if (it + 2 < ntile) v2_fetch(raw, rb + (it + 2) * kV2Rows + sr, re, n_win, wbase, ckv, sl, sp);
        }
        __syncthreads();
    }
    float* po = part + ((size_t) (t * gN + g) * S + s) * kV2Slot;
#pragma unroll
    for (int h = 0; h < 4; ++h)
#pragma unroll
        for (int k = 0; k < 4; ++k) *(float4*) (po + (w * 4 + h) * 512 + 4 * lane + 128 * k) = o[h][k];
    if (lane == 0)
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            po[kV2Heads * 512 + w * 4 + h] = M[h];
            po[kV2Heads * 512 + kV2Heads + w * 4 + h] = L[h];
        }
}

__global__ void __launch_bounds__(kV2Threads, 2) sparse_v2_kernel(const float* __restrict__ q,
                                                                  const uint16_t* __restrict__ win,
                                                                  const uint8_t* __restrict__ ckv,
                                                                  const int* __restrict__ sel, int sel_stride,
                                                                  AttnRows ar, int heads, int S, float scale,
                                                                  float* __restrict__ part) {
    v2_attention(q, win, ckv, sel, sel_stride, ar, heads, S, scale, part);
}

// the splits of head blockIdx.x of query blockIdx.y merged: out = sum_s o_s e^(m_s - M) / (sum_s l_s e^(m_s - M) +
// e^(sink - M)), M the largest m_s (-1e30 with no rows: as sparse_attn_kernel's start).  kThreads threads, a thread
// output values 2 c, 2 c + 1 as sparse_attn_kernel; kFin: then finish_vec on the vector (DS4_FIN_FOLD)
template <bool kFin, class F = Finish>
__global__ void __launch_bounds__(kThreads, 4) sparse_v2_combine_kernel(const float* __restrict__ part, AttnRows ar,
                                                                        const float* __restrict__ sink, int heads, int S,
                                                                        float* __restrict__ out, F fin) {
    pdl_wait();
    pdl_trigger();
    const int h = blockIdx.x, t = blockIdx.y, g = h / kV2Heads, hh = h % kV2Heads, gN = (heads + kV2Heads - 1) / kV2Heads;
    int n_win, n_sel, w0;
    v2_rows(ar, t, n_win, n_sel, w0);
    const int total = n_win + n_sel, chunk = v2_chunk(total, S);
    const int nu = total > 0 ? (total + chunk - 1) / chunk : 0;
    const float* base = part + (size_t) (t * gN + g) * S * kV2Slot;
    // (Wave 11A) Compute m_all, expf(m_s - m_all) and den once per block in SMEM instead of 256x redundantly (bit-exact).
    __shared__ float s_m[kV2MaxSplits], s_l[kV2MaxSplits], s_e[kV2MaxSplits];
    __shared__ float s_m_all, s_den;
    const int tid = (int) threadIdx.x;
    if (tid < nu) {
        const float* ps = base + (size_t) tid * kV2Slot;
        s_m[tid] = ps[kV2Heads * 512 + hh];
        s_l[tid] = ps[kV2Heads * 512 + kV2Heads + hh];
    }
    __syncthreads();
    if (tid == 0) {
        float m_all = -1e30f;
        for (int s = 0; s < nu; ++s) m_all = fmaxf(m_all, s_m[s]);
        s_m_all = m_all;
    }
    __syncthreads();
    if (tid < nu) s_e[tid] = expf(s_m[tid] - s_m_all);
    __syncthreads();
    if (tid == 0) {
        float den = 0.0f;
        for (int s = 0; s < nu; ++s) den = fmaf(s_l[s], s_e[s], den);
        s_den = den + expf(sink[h] - s_m_all);
    }
    __syncthreads();
    const int c = tid * 2;
    float o0 = 0.0f, o1 = 0.0f;
    for (int s = 0; s < nu; ++s) {
        const float e = s_e[s];
        const float2 v = *(const float2*) (base + (size_t) s * kV2Slot + hh * 512 + c);
        o0 = fmaf(v.x, e, o0);
        o1 = fmaf(v.y, e, o1);
    }
    const float den = s_den;
    float* ov = out + ((size_t) t * heads + h) * 512;
    ov[c] = o0 / den;
    ov[c + 1] = o1 / den;
    if (kFin) {   // (DS4_FIN_FOLD) finish_kernel<false>'s vector v = t heads + h, its code
        __syncthreads();
        const long long v = (long long) t * heads + h;
        int pos = fin.rd > 0 ? fin.pos + (int) (v / fin.vpp) * fin.pos_step : 0;
        if constexpr (std::is_same_v<F, RunOutput>) pos = fin.positions[t];
        finish_vec<false, 2>(ov, 512, fin, pos,
                             fin.dst != nullptr ? fin.dst + v * fin.dst_stride : nullptr, v);
    }
}

// host: the splits a query takes (0: this path cannot run - the scratch too small), for T queries of `heads`
// heads with a scratch of `floats` floats; target ~`blocks` blocks (DS4_SPARSE_V2_BLOCKS, default 240)
// fixed > 0 (DS4_SPARSE_V2_SPLITS): every query takes that many splits whatever T is, so a token's attention does not
// depend on how many queries share its window (T follows the drafts, and the drafts follow timing: with the adaptive
// count the same prompt gave other logits from run to run, window 5 of 19 Dec 2026)
static inline int v2_splits(int T, int heads, size_t floats, int blocks, int fixed = 0) {
    const int gT = ((heads + kV2Heads - 1) / kV2Heads) * T;
    if (gT <= 0) return 0;
    int S = fixed > 0 ? fixed : (blocks + gT - 1) / gT;
    S = S < 1 ? 1 : S > kV2MaxSplits ? kV2MaxSplits : S;
    const size_t cap = floats / ((size_t) kV2Slot * (size_t) gT);
    if ((size_t) S > cap) S = (int) cap;
    return S;
}

// ---------------------------------------------------------------- Wave 4: 256-thread zero-spill FP32 sparse_v2 (mode 2)
// 8 warps x 2 heads/warp = 16 heads/block (halves per-thread Q/O register footprint from 128 to 64 regs -> zero local
// memory spill on sm_70 and 2x active warps/SM vs sparse_v2_kernel's 237 regs + 128 B spill).  Same kV2Slot partial
// layout, merged by sparse_v2_combine_kernel.
constexpr int kV2_256_Threads = 256;

struct V2Raw256 {
    uint4 a[2];
    uint32_t sc;
    int kind;   // 0 none, 1 window row (BF16), 2 compressed row (kKvFp4), 3 a ring's row (kKvFp8)
};

// 32 staging threads per row (p = 0..31): each fetches 16 values of a 512-dim row.
__device__ __forceinline__ void v2_fetch_256(V2Raw256& r, int j, int end, int n_win, const uint16_t* __restrict__ wbase,
                                             const uint8_t* __restrict__ ckv, const int* __restrict__ sl, int p) {
    if (j >= end) {
        r.kind = 0;
    } else if (j < n_win) {
        const uint4* src = (const uint4*) (wbase + (size_t) j * 512);
        r.a[0] = src[p];
        r.a[1] = src[p + 32];
        r.kind = 1;
    } else {
        const uint8_t* rr = ckv + (size_t) sl[j - n_win] * kv_row_bytes(kKvFp4, 512);
        const uint2 c = *(const uint2*) (rr + 8 * p);
        r.a[0] = make_uint4(c.x, c.y, 0u, 0u);
        r.sc = rr[256 + p];
        r.kind = 2;
    }
}

// ... a window row out of the ring: its values 16 p .. 16 p + 15 and their group's scale
__device__ __forceinline__ void v2_fetch_256(V2Raw256& r, int j, int end, int n_win, const V2Ring& wr,
                                             const uint8_t* __restrict__ ckv, const int* __restrict__ sl, int p) {
    if (j >= end) {
        r.kind = 0;
    } else if (j < n_win) {
        const uint8_t* rr = wr.row(j);
        r.a[0] = *(const uint4*) (rr + 16 * p);
        r.sc = rr[512 + (p >> 1)];
        r.kind = 3;
    } else {
        const uint8_t* rr = ckv + (size_t) sl[j - n_win] * kv_row_bytes(kKvFp4, 512);
        const uint2 c = *(const uint2*) (rr + 8 * p);
        r.a[0] = make_uint4(c.x, c.y, 0u, 0u);
        r.sc = rr[256 + p];
        r.kind = 2;
    }
}

template <bool RING = false>
__device__ __forceinline__ void v2_put_256(const V2Raw256& r, float* __restrict__ row, int p) {
    if constexpr (RING) {
        if (r.kind == 3) {
            const float k = ue8m0_val(r.sc) * 256.0f;
            float* dst = row + v2_pad(16 * p);
            *(float4*) dst = v2_fp8x4(r.a[0].x, k);
            *(float4*) (dst + 4) = v2_fp8x4(r.a[0].y, k);
            *(float4*) (dst + 8) = v2_fp8x4(r.a[0].z, k);
            *(float4*) (dst + 12) = v2_fp8x4(r.a[0].w, k);
            return;
        }
    }
    if (!RING && r.kind == 1) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint4 u = r.a[k];
            const int d0 = 8 * (p + 32 * k);
            float* dst = row + v2_pad(d0);
            *(float4*) dst = make_float4(bf16f((uint16_t) (u.x & 0xffffu)), bf16f((uint16_t) (u.x >> 16)),
                                         bf16f((uint16_t) (u.y & 0xffffu)), bf16f((uint16_t) (u.y >> 16)));
            *(float4*) (dst + 4) = make_float4(bf16f((uint16_t) (u.z & 0xffffu)), bf16f((uint16_t) (u.z >> 16)),
                                               bf16f((uint16_t) (u.w & 0xffffu)), bf16f((uint16_t) (u.w >> 16)));
        }
    } else if (r.kind == 2) {
        const float ks = e4m3_value((uint8_t) (r.sc & 0xffu)) * 16384.0f;
        const uint32_t wv[2] = {r.a[0].x, r.a[0].y};
        float* dst = row + v2_pad(16 * p);
#pragma unroll
        for (int i2 = 0; i2 < 4; ++i2) {
            float v[4];
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int i = 2 * i2 + e;
                const uint32_t b = wv[i >> 2] >> (8 * (i & 3));
                const float lo = e2m1_val14(b) * ks, hi = e2m1_val14(b >> 4) * ks;
                v[2 * e] = __uint_as_float(__float_as_uint(lo) & 0xffff0000u);
                v[2 * e + 1] = __uint_as_float(__float_as_uint(hi) & 0xffff0000u);
            }
            *(float4*) (dst + 4 * i2) = make_float4(v[0], v[1], v[2], v[3]);
        }
    }
}

// x[i] (i = row * 2 + head, 4 rows x 2 heads = 8 values) reduced across 32 lanes:
// lane l ends with index ((l >> 3) & 3) * 2 + ((l >> 2) & 1) (4 lanes share each value).
__device__ __forceinline__ float v2_reduce8(float (&x)[8], int lane) {
    const bool b4 = (lane >> 4) & 1, b3 = (lane >> 3) & 1, b2 = (lane >> 2) & 1;
    float y[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {   // rows {0, 1} | {2, 3}
        const float send = b4 ? x[i] : x[i + 4], keep = b4 ? x[i + 4] : x[i];
        y[i] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
    }
    float z[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {   // row even | odd
        const float send = b3 ? y[i] : y[i + 2], keep = b3 ? y[i + 2] : y[i];
        z[i] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
    }
    const float send = b2 ? z[0] : z[1], keep = b2 ? z[1] : z[0];   // head 0 | 1
    float v = keep + __shfl_xor_sync(0xffffffffu, send, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v + __shfl_xor_sync(0xffffffffu, v, 1);
}

template <class W>
__device__ __forceinline__ void v2_attention_256(const float* __restrict__ q, const W& win,
                                                 const uint8_t* __restrict__ ckv, const int* __restrict__ sel,
                                                 int sel_stride, const AttnRows& ar, int heads, int S, float scale,
                                                 float* __restrict__ part) {
    pdl_wait();
    pdl_trigger();
    const int s = blockIdx.x, g = blockIdx.y, t = blockIdx.z, gN = gridDim.y;
    int n_win, n_sel, w0;
    v2_rows(ar, t, n_win, n_sel, w0);
    const int total = n_win + n_sel, chunk = v2_chunk(total, S);
    const int rb = s * chunk;
    if (rb >= total) return;
    const int re = min(total, rb + chunk);
    __shared__ __align__(16) float ks[2][kV2Rows * kV2Ld];
    __shared__ __align__(16) float pw[8][kV2Rows][2];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int h0 = g * kV2Heads + w * 2;
    const int lo = 4 * lane + 4 * (lane >> 3);
    float4 qv[2][4];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const bool ok = h0 + h < heads;
#pragma unroll
        for (int k = 0; k < 4; ++k)
            qv[h][k] = ok ? *(const float4*) (q + ((size_t) t * heads + h0 + h) * 512 + 4 * lane + 128 * k)
                          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    const auto wbase = v2_window(win, t, w0);
    const int* sl = sel + (size_t) t * sel_stride;
    const int sr = threadIdx.x >> 5, sp = threadIdx.x & 31;
    const int ntile = (re - rb + kV2Rows - 1) / kV2Rows;
    V2Raw256 raw;
    v2_fetch_256(raw, rb + sr, re, n_win, wbase, ckv, sl, sp);
    v2_put_256<kV2Ring<W>>(raw, ks[0] + sr * kV2Ld, sp);
    if (ntile > 1) v2_fetch_256(raw, rb + kV2Rows + sr, re, n_win, wbase, ckv, sl, sp);
    __syncthreads();
    float4 o[2][4];
    float M[2], L[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        M[h] = -1e30f, L[h] = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) o[h][k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    const int my_h = (lane >> 2) & 1, my_r = (lane >> 3) & 3;
    for (int it = 0; it < ntile; ++it) {
        const float* kt = ks[it & 1];
        const int nr = min(kV2Rows, re - rb - it * kV2Rows);
        float sv[2];
#pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
            const int r0 = grp * 4;
            if (r0 < nr) {
                float x[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) x[i] = 0.0f;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
#pragma unroll
                    for (int rr = 0; rr < 4; ++rr) {
                        const float4 v = *(const float4*) (kt + (r0 + rr) * kV2Ld + lo + 144 * k);
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            float a = x[rr * 2 + h];
                            a = fmaf(qv[h][k].x, v.x, a);
                            a = fmaf(qv[h][k].y, v.y, a);
                            a = fmaf(qv[h][k].z, v.z, a);
                            a = fmaf(qv[h][k].w, v.w, a);
                            x[rr * 2 + h] = a;
                        }
                    }
                }
                const float d = v2_reduce8(x, lane);
                sv[grp] = r0 + my_r < nr ? d * scale : -INFINITY;
            } else {
                sv[grp] = -INFINITY;
            }
        }
        float tm = fmaxf(sv[0], sv[1]);
        tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 8));
        tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 16));
        const float m_old = my_h == 0 ? M[0] : M[1];
        const float m_new = fmaxf(m_old, tm);
        const float p0 = expf(sv[0] - m_new), p1 = expf(sv[1] - m_new);
        float psum = p0 + p1;
        psum += __shfl_xor_sync(0xffffffffu, psum, 8);
        psum += __shfl_xor_sync(0xffffffffu, psum, 16);
        if ((lane & 3) == 0) {
            pw[w][my_r][my_h] = p0;
            pw[w][4 + my_r][my_h] = p1;
        }
        const float c_own = expf(m_old - m_new);
        float c[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float mn = __shfl_sync(0xffffffffu, m_new, 4 * h);
            const float sm = __shfl_sync(0xffffffffu, psum, 4 * h);
            c[h] = __shfl_sync(0xffffffffu, c_own, 4 * h);
            L[h] = L[h] * c[h] + sm;
            M[h] = mn;
        }
        __syncwarp();
#pragma unroll
        for (int h = 0; h < 2; ++h)
            if (c[h] != 1.0f)
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    o[h][k].x *= c[h];
                    o[h][k].y *= c[h];
                    o[h][k].z *= c[h];
                    o[h][k].w *= c[h];
                }
        for (int r = 0; r < nr; ++r) {
            const float2 pp = *(const float2*) pw[w][r];
            const float pa[2] = {pp.x, pp.y};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float4 v = *(const float4*) (kt + r * kV2Ld + lo + 144 * k);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    o[h][k].x = fmaf(pa[h], v.x, o[h][k].x);
                    o[h][k].y = fmaf(pa[h], v.y, o[h][k].y);
                    o[h][k].z = fmaf(pa[h], v.z, o[h][k].z);
                    o[h][k].w = fmaf(pa[h], v.w, o[h][k].w);
                }
            }
        }
        __syncwarp();
        if (it + 1 < ntile) {
            v2_put_256<kV2Ring<W>>(raw, ks[(it + 1) & 1] + sr * kV2Ld, sp);
            if (it + 2 < ntile) v2_fetch_256(raw, rb + (it + 2) * kV2Rows + sr, re, n_win, wbase, ckv, sl, sp);
        }
        __syncthreads();
    }
    float* po = part + ((size_t) (t * gN + g) * S + s) * kV2Slot;
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int k = 0; k < 4; ++k) *(float4*) (po + (w * 2 + h) * 512 + 4 * lane + 128 * k) = o[h][k];
    if (lane == 0)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            po[kV2Heads * 512 + w * 2 + h] = M[h];
            po[kV2Heads * 512 + kV2Heads + w * 2 + h] = L[h];
        }
}

__global__ void __launch_bounds__(kV2_256_Threads, 2) sparse_v2_256_kernel(
    const float* __restrict__ q, const uint16_t* __restrict__ win, const uint8_t* __restrict__ ckv,
    const int* __restrict__ sel, int sel_stride, AttnRows ar, int heads, int S, float scale, float* __restrict__ part) {
    v2_attention_256(q, win, ckv, sel, sel_stride, ar, heads, S, scale, part);
}

// ---------------------------------------------------------------- Wave 4: Volta FP16-WMMA Split-K decode sparse attention (mode 3)
// Flash-decoding split-K over Volta sm_70 FP16 tensor cores (nvcuda::wmma 16x16x16) with FP16 hi+lo splitting of Q and P
// (22-bit mantissa -> FP32-grade accuracy).  Each 32-row KV tile is unpacked ONCE into shared memory (33 KB) and reused
// for both Q*K^T and P*V.  Outputs exact kV2Slot partials merged by sparse_v2_combine_kernel.
constexpr int kV7SkThreads = 256;
constexpr int kV7SkBr = 32;
constexpr int kV7SkLdQ = 520;
constexpr int kV7SkLdS = 32;
constexpr float kV7SkRowScale = 0.0625f;
constexpr float kV7SkPScale = 16384.0f;
constexpr size_t kV7SkOffQl = (size_t) 16 * kV7SkLdQ * 2;               // 16640
constexpr size_t kV7SkOffKV = kV7SkOffQl + (size_t) 16 * kV7SkLdQ * 2;  // 33280
constexpr size_t kV7SkOffSt = kV7SkOffKV + (size_t) kV7SkBr * kV7SkLdQ * 2; // 66560
constexpr size_t kV7SkOffS  = kV7SkOffSt + (size_t) 4 * 16 * kV7SkLdS * 4;  // 74752
constexpr size_t kV7SkOffPh = kV7SkOffS  + (size_t) 16 * kV7SkLdS * 4;      // 76800
constexpr size_t kV7SkOffPl = kV7SkOffPh + (size_t) 16 * kV7SkLdS * 2;      // 77824
constexpr size_t kV7SkSmem  = kV7SkOffPl + (size_t) 16 * kV7SkLdS * 2;      // 78848 (< 96 KB sm_70 opt-in)
static_assert(kV7SkSmem <= 92 * 1024, "fits V100 96 KB opt-in shared memory");

template <class W>
__device__ __forceinline__ void v7_splitk_attention(const float* __restrict__ q, const W& win,
                                                    const uint8_t* __restrict__ ckv, const int* __restrict__ sel,
                                                    int sel_stride, const AttnRows& ar, int heads, int S_splits,
                                                    float scale, float* __restrict__ part) {
    pdl_wait();
    pdl_trigger();
#if !defined(MAYA_USE_HIP) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
    namespace wm = nvcuda::wmma;
    const int s = blockIdx.x, g = blockIdx.y, t = blockIdx.z, gN = gridDim.y;
    int n_win, n_sel, w0;
    v2_rows(ar, t, n_win, n_sel, w0);
    const int total = n_win + n_sel, chunk = v2_chunk(total, S_splits);
    const int rb = s * chunk;
    if (rb >= total) return;
    const int re = min(total, rb + chunk);

#if defined(DS4_CUDA_CPU)   // (tests/cuda_cpu: a launch's dynamic shared memory)
    unsigned char* const sk_smem = cuda_cpu::smem();
#else
    extern __shared__ __align__(32) unsigned char sk_smem[];
#endif
    __half* Qh = (__half*) sk_smem;
    __half* Ql = (__half*) (sk_smem + kV7SkOffQl);
    __half* KV = (__half*) (sk_smem + kV7SkOffKV);
    float* S_tmp = (float*) (sk_smem + kV7SkOffSt);
    float* S_mat = (float*) (sk_smem + kV7SkOffS);
    __half* Ph = (__half*) (sk_smem + kV7SkOffPh);
    __half* Pl = (__half*) (sk_smem + kV7SkOffPl);

    __shared__ float qf[16], M_s[16], L_s[16], resc_s[16];

    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int hb = g * kV2Heads;

    // 0. Load & hi+lo split Q (8 warps x 2 heads = 16 heads)
    for (int hj = 0; hj < 2; ++hj) {
        const int hh = warp * 2 + hj;
        if (hb + hh < heads) {
            const float* qr = q + ((size_t) t * heads + hb + hh) * 512;
            float a = 0.0f;
            for (int c = lane; c < 512; c += 32) a = fmaxf(a, fabsf(qr[c]));
            for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
            const int e = a > 0.0f ? (int) ((__float_as_uint(a) >> 23) & 0xffu) - 127 : 0;
            const float up = ldexpf(1.0f, 12 - e);
            for (int c = lane; c < 512; c += 32) {
                const float v = qr[c] * up;
                const __half hi = __float2half_rn(v);
                Qh[hh * kV7SkLdQ + c] = hi;
                Ql[hh * kV7SkLdQ + c] = __float2half_rn(v - __half2float(hi));
            }
            if (lane == 0) {
                qf[hh] = scale / (up * kV7SkRowScale);
                M_s[hh] = -1e30f;
                L_s[hh] = 0.0f;
            }
        } else {
            for (int c = lane; c < 512; c += 32) {
                Qh[hh * kV7SkLdQ + c] = __float2half_rn(0.0f);
                Ql[hh * kV7SkLdQ + c] = __float2half_rn(0.0f);
            }
            if (lane == 0) {
                qf[hh] = 0.0f;
                M_s[hh] = -1e30f;
                L_s[hh] = 0.0f;
            }
        }
    }

    // Each of 8 warps holds 64 columns of O (4 WMMA 16x16 FP32 accumulators = 32 regs)
    wm::fragment<wm::accumulator, 16, 16, 16, float> o[4];
#pragma unroll
    for (int f = 0; f < 4; ++f) wm::fill_fragment(o[f], 0.0f);
    __syncthreads();

    const auto wbase = v2_window(win, t, w0);
    const int* sl = sel + (size_t) t * sel_stride;
    const size_t crow = kv_row_bytes(kKvFp4, 512);
    const int rr = tid >> 3, rp = tid & 7;   // 32 rows x 8 threads/row (64 values/thread)
    const int wg = warp >> 2, wk = warp & 3; // Phase 1: 2 row-tiles x 4 k-slices

    union H8 {
        uint4 v;
        __half2 h[4];
    };

    for (int r0 = rb; r0 < re; r0 += kV7SkBr) {
        const int nr = min(kV7SkBr, re - r0);
        // 1. Cooperative unpack of 32 KV rows into KV[32][520] (__half scaled by 2^-4)
        {
            const int j = r0 + rr;
            __half* dst = KV + rr * kV7SkLdQ + rp * 64;
            if (j >= re) {
#pragma unroll
                for (int u = 0; u < 8; ++u) *(uint4*) (dst + 8 * u) = make_uint4(0u, 0u, 0u, 0u);
            } else if (j < n_win) {
                if constexpr (kV2Ring<W>) {   // (the ring's row: 64 codes and their two scales a thread)
                    const uint8_t* rowp = wbase.row(j);
                    const uint32_t sc2 = *(const uint16_t*) (rowp + 512 + rp * 2);
#pragma unroll
                    for (int g4 = 0; g4 < 4; ++g4) {
                        const uint4 c = *(const uint4*) (rowp + rp * 64 + g4 * 16);
                        const float k = ue8m0_val(g4 < 2 ? sc2 & 0xffu : sc2 >> 8) * 256.0f;
                        const float4 f[4] = {v2_fp8x4(c.x, k), v2_fp8x4(c.y, k), v2_fp8x4(c.z, k), v2_fp8x4(c.w, k)};
#pragma unroll
                        for (int u = 0; u < 2; ++u) {
                            H8 out8;
#pragma unroll
                            for (int i = 0; i < 2; ++i) {
                                const float4 v = f[2 * u + i];
                                out8.h[2 * i] = __floats2half2_rn(v.x * kV7SkRowScale, v.y * kV7SkRowScale);
                                out8.h[2 * i + 1] = __floats2half2_rn(v.z * kV7SkRowScale, v.w * kV7SkRowScale);
                            }
                            *(uint4*) (dst + 8 * (2 * g4 + u)) = out8.v;
                        }
                    }
                } else {
                    const uint4* src = (const uint4*) (wbase + (size_t) j * 512 + rp * 64);
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const uint4 raw = src[u];
                        const uint16_t* bv = (const uint16_t*) &raw;
                        H8 out8;
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                            out8.h[i] = __floats2half2_rn(bf16f(bv[2 * i]) * kV7SkRowScale,
                                                          bf16f(bv[2 * i + 1]) * kV7SkRowScale);
                        *(uint4*) (dst + 8 * u) = out8.v;
                    }
                }
            } else {
                const uint8_t* rowp = ckv + (size_t) sl[j - n_win] * crow;
                const uint4 c0 = *(const uint4*) (rowp + rp * 32);
                const uint4 c1 = *(const uint4*) (rowp + rp * 32 + 16);
                const uint32_t sc4 = *(const uint32_t*) (rowp + 256 + rp * 4);
                const uint32_t wv[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
                for (int grp = 0; grp < 4; ++grp) {
                    const float ks = e4m3_value((uint8_t) ((sc4 >> (8 * grp)) & 0xffu)) * (16384.0f * kV7SkRowScale);
#pragma unroll
                    for (int w2 = 0; w2 < 2; ++w2) {
                        const uint32_t word = wv[2 * grp + w2];
                        H8 out8;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const uint32_t b = word >> (8 * i);
                            out8.h[i] = __floats2half2_rn(e2m1_val14(b) * ks, e2m1_val14(b >> 4) * ks);
                        }
                        *(uint4*) (dst + 8 * (2 * grp + w2)) = out8.v;
                    }
                }
            }
        }
        __syncthreads();

        // 2. Phase 1: S = Q * K^T on Volta FP16 Tensor Cores (4 k-slices x 2 row-tiles)
        {
            wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
            wm::fill_fragment(acc, 0.0f);
            if (wg * 16 < nr) {
#pragma unroll
                for (int kk = 0; kk < 128; kk += 16) {
                    const int kc = wk * 128 + kk;
                    wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> ah, al;
                    wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> b;
                    wm::load_matrix_sync(ah, Qh + kc, kV7SkLdQ);
                    wm::load_matrix_sync(al, Ql + kc, kV7SkLdQ);
                    wm::load_matrix_sync(b, KV + (wg * 16) * kV7SkLdQ + kc, kV7SkLdQ);
                    wm::mma_sync(acc, ah, b, acc);
                    wm::mma_sync(acc, al, b, acc);
                }
            }
            wm::store_matrix_sync(S_tmp + wk * (16 * kV7SkLdS) + wg * 16, acc, kV7SkLdS, wm::mem_row_major);
        }
        __syncthreads();

        for (int i = tid; i < 16 * kV7SkLdS; i += kV7SkThreads)
            S_mat[i] = S_tmp[i] + S_tmp[512 + i] + S_tmp[1024 + i] + S_tmp[1536 + i];
        __syncthreads();

        // 3. Phase 2: Online FP32 softmax + hi/lo split P (8 warps x 2 heads, 32 lanes = 32 rows)
        int resc = 0;   // (a head of this lane's raised its maximum past a tile already summed)
        for (int hj = 0; hj < 2; ++hj) {
            const int hh = warp * 2 + hj;
            const float sv = lane < nr ? S_mat[hh * kV7SkLdS + lane] * qf[hh] : -INFINITY;
            float tm = sv;
            for (int off = 16; off > 0; off >>= 1) tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, off));
            const float m_old = M_s[hh];
            const float m_new = fmaxf(m_old, tm);
            const float p = lane < nr ? expf(sv - m_new) : 0.0f;
            float psum = p;
            for (int off = 16; off > 0; off >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, off);
            const float pv = p * kV7SkPScale;
            const __half phi = __float2half_rn(pv);
            Ph[hh * kV7SkLdS + lane] = phi;
            Pl[hh * kV7SkLdS + lane] = __float2half_rn(pv - __half2float(phi));
            if (lane == 0) {
                const float c = m_new > m_old ? expf(m_old - m_new) : 1.0f;
                resc_s[hh] = c;
                L_s[hh] = L_s[hh] * c + psum;
                M_s[hh] = m_new;
                if (r0 > rb && c != 1.0f) resc = 1;
            }
        }
        const int any_resc = __syncthreads_or(resc);

        // 4. Phase 3: Rescale O (only on tiles that raise max) + O += P * V on Volta Tensor Cores
        if (any_resc != 0) {
            float* ts = S_tmp + warp * 256;
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                wm::store_matrix_sync(ts, o[f], 16, wm::mem_row_major);
                __syncwarp();
                for (int idx = lane; idx < 256; idx += 32) ts[idx] *= resc_s[idx >> 4];
                __syncwarp();
                wm::load_matrix_sync(o[f], ts, 16, wm::mem_row_major);
            }
        }
        for (int rt = 0; rt < nr; rt += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> ah, al;
            wm::load_matrix_sync(ah, Ph + rt, kV7SkLdS);
            wm::load_matrix_sync(al, Pl + rt, kV7SkLdS);
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::row_major> b;
                wm::load_matrix_sync(b, KV + rt * kV7SkLdQ + warp * 64 + f * 16, kV7SkLdQ);
                wm::mma_sync(o[f], ah, b, o[f]);
                wm::mma_sync(o[f], al, b, o[f]);
            }
        }
        __syncthreads();
    }

    // 5. Epilogue: unscale and store to kV2Slot partial buffer
    float* po = part + ((size_t) (t * gN + g) * S_splits + s) * kV2Slot;
    const float unscale = 1.0f / (kV7SkPScale * kV7SkRowScale);
    float* ts = S_tmp + warp * 256;
#pragma unroll
    for (int f = 0; f < 4; ++f) {
        wm::store_matrix_sync(ts, o[f], 16, wm::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < 64; idx += 32) {
            const int row = idx >> 2, c4 = idx & 3;
            float4 v = ((const float4*) ts)[idx];
            v.x *= unscale;
            v.y *= unscale;
            v.z *= unscale;
            v.w *= unscale;
            *(float4*) (po + row * 512 + warp * 64 + f * 16 + c4 * 4) = v;
        }
        __syncwarp();
    }
    if (tid < 16) {
        po[kV2Heads * 512 + tid] = M_s[tid];
        po[kV2Heads * 512 + kV2Heads + tid] = L_s[tid];
    }
#else
    (void) q, (void) win, (void) ckv, (void) sel, (void) sel_stride, (void) ar, (void) heads, (void) S_splits,
        (void) scale, (void) part;
#endif
}

__global__ void __launch_bounds__(kV7SkThreads, 1) sparse_v7_splitk_kernel(
    const float* __restrict__ q, const uint16_t* __restrict__ win, const uint8_t* __restrict__ ckv,
    const int* __restrict__ sel, int sel_stride, AttnRows ar, int heads, int S, float scale, float* __restrict__ part) {
    v7_splitk_attention(q, win, ckv, sel, sel_stride, ar, heads, S, scale, part);
}

// ---------------------------------------------------------------- TLLX_LIVE_direct_ring: the three kernels above with the
// window's rows out of the rings (V2Ring), each query's compressed rows from its own conversation's cache (one or several)
__global__ void __launch_bounds__(kV2Threads, 2) sparse_v2_ring_kernel(
    const float* __restrict__ q, const RingWin win, AttnCkv c, const int* __restrict__ sel, int sel_stride,
    AttnRows ar, int heads, int S, float scale, float* __restrict__ part) {
    v2_attention(q, win, static_cast<const uint8_t*>(c.ckv[blockIdx.z]), sel, sel_stride, ar, heads, S, scale, part);
}
__global__ void __launch_bounds__(kV2_256_Threads, 2) sparse_v2_256_ring_kernel(
    const float* __restrict__ q, const RingWin win, AttnCkv c, const int* __restrict__ sel, int sel_stride,
    AttnRows ar, int heads, int S, float scale, float* __restrict__ part) {
    v2_attention_256(q, win, static_cast<const uint8_t*>(c.ckv[blockIdx.z]), sel, sel_stride, ar, heads, S, scale, part);
}
__global__ void __launch_bounds__(kV7SkThreads, 1) sparse_v7_splitk_ring_kernel(
    const float* __restrict__ q, const RingWin win, AttnCkv c, const int* __restrict__ sel, int sel_stride,
    AttnRows ar, int heads, int S, float scale, float* __restrict__ part) {
    v7_splitk_attention(q, win, static_cast<const uint8_t*>(c.ckv[blockIdx.z]), sel, sel_stride, ar, heads, S, scale, part);
}

// ---------------------------------------------------------------- Wave 6: Single-Pass FP16-WMMA Split-K (mode 4, 2 blocks/SM)
// Drops Ql/Pl hi+lo splitting and uses Br=16 KV rows/tile -> 42 KB dynamic SMEM (2 blocks/SM = 512 threads/SM on Volta
// 96 KB shared carveout), single-pass FP16 Tensor Cores (10-bit mantissa vs 4-bit FP4 KV) with FP32 accumulators and
// FP32 online softmax.  Every phase (unpack 16x16, Q*K^T 8 k-slices, softmax 16x16, O+=P*V 8x64) runs with 100% thread
// utilization and zero wasted passes.
constexpr int kV7Fp16Threads = 256;
constexpr int kV7Fp16Br = 16;
constexpr int kV7Fp16LdQ = 520;
constexpr int kV7Fp16LdS = 16;
constexpr size_t kV7Fp16OffKV = (size_t) 16 * kV7Fp16LdQ * 2;                  // 16640
constexpr size_t kV7Fp16OffSt = kV7Fp16OffKV + (size_t) kV7Fp16Br * kV7Fp16LdQ * 2; // 33280
constexpr size_t kV7Fp16OffS  = kV7Fp16OffSt + (size_t) 8 * 16 * kV7Fp16LdS * 4;    // 41472
constexpr size_t kV7Fp16OffPh = kV7Fp16OffS  + (size_t) 16 * kV7Fp16LdS * 4;        // 42496
constexpr size_t kV7Fp16Smem  = kV7Fp16OffPh + (size_t) 16 * kV7Fp16LdS * 2;        // 43008 (2 blocks/SM on V100!)
static_assert(kV7Fp16Smem <= 45 * 1024, "must fit 2 blocks/SM in V100 96 KB shared memory");

__device__ __forceinline__ void v7_load_q(const float* q, int t, int heads, int hb, int warp, int lane,
                                           float scale, __half* Qh, float* qf) {
    // 0. Load & per-head power-of-2 scale Q into FP16 Qh (8 warps x 2 heads)
    for (int hj = 0; hj < 2; ++hj) {
        const int hh = warp * 2 + hj;
        if (hb + hh < heads) {
            const float* qr = q + ((size_t) t * heads + hb + hh) * 512;
            float a = 0.0f;
            for (int c = lane; c < 512; c += 32) a = fmaxf(a, fabsf(qr[c]));
            for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
            const int e = a > 0.0f ? (int) ((__float_as_uint(a) >> 23) & 0xffu) - 127 : 0;
            const int ex = max(-126, min(127, 12 - e));
            const float up = __uint_as_float((uint32_t) (ex + 127) << 23);
            for (int c = lane; c < 512; c += 32) Qh[hh * kV7Fp16LdQ + c] = __float2half_rn(qr[c] * up);
            if (lane == 0) qf[hh] = (scale / (up * kV7SkRowScale)) * 1.4426950408889634f;
        } else {
            for (int c = lane; c < 512; c += 32) Qh[hh * kV7Fp16LdQ + c] = __float2half_rn(0.0f);
            if (lane == 0) qf[hh] = 0.0f;
        }
    }
}

__device__ __forceinline__ void v7_unpack_ring(V2Ring wbase, int j, int rp, __half* dst) {
    union H8 { uint4 v; __half2 h[4]; };
    const uint8_t* rowp = wbase.row(j);
    const float k = ue8m0_val(rowp[512 + rp]) * 256.0f;
#pragma unroll
    for (int g2 = 0; g2 < 2; ++g2) {
        const uint4 c = *(const uint4*) (rowp + rp * 32 + g2 * 16);
        const float4 f[4] = {v2_fp8x4(c.x, k), v2_fp8x4(c.y, k), v2_fp8x4(c.z, k), v2_fp8x4(c.w, k)};
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            H8 out8;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float4 v = f[2 * u + i];
                out8.h[2 * i] = __floats2half2_rn(v.x * kV7SkRowScale, v.y * kV7SkRowScale);
                out8.h[2 * i + 1] = __floats2half2_rn(v.z * kV7SkRowScale, v.w * kV7SkRowScale);
            }
            *(uint4*) (dst + 8 * (2 * g2 + u)) = out8.v;
        }
    }
}

// One physical CTA per (query, 16 heads). A single online softmax would round
// different probabilities to half. Retain mode 4's logical groups and merge
// order, keeping only P and two scalars per group/head in shared memory.
constexpr size_t kSwaSmem = kV7Fp16OffS + 128 * 16 * sizeof(__half) + 2 * 256 * sizeof(float);
__global__ void __launch_bounds__(256, 2) sparse_swa_kernel(const float* q, RingWin win, AttnRows ar,
                                                            const float* sink, int heads, float scale, float* out) {
    pdl_wait();
    pdl_trigger();
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    namespace wm = nvcuda::wmma;
#if defined(DS4_CUDA_CPU)
    unsigned char* const sm = cuda_cpu::smem();
#else
    extern __shared__ __align__(32) unsigned char sm[];
#endif
    __half* Qh = (__half*) sm;
    __half* KV = (__half*) (sm + kV7Fp16OffKV);
    float* tmp = (float*) (sm + kV7Fp16OffSt);
    __half* prob = (__half*) (sm + kV7Fp16OffS);
    float* m = (float*) (prob + 128 * 16);
    float* l = m + 256;
    __shared__ float qf[16], den[16];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int hh = tid >> 4, col = tid & 15, t = blockIdx.y, hb = blockIdx.x * 16;
    const int n = ar.nwin[t], chunk = v2_chunk(n, 16), groups = (n + chunk - 1) / chunk;
    const V2Ring rows = v2_window(win, t, ar.win0[t]);
    v7_load_q(q, t, heads, hb, warp, lane, scale, Qh, qf);

    // Probe the WMMA accumulator layout, which is architecture dependent.
    tmp[tid] = (float) hh;
    __syncthreads();
    using Acc = wm::fragment<wm::accumulator, 16, 16, 16, float>;
    using A = wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major>;
    Acc row;
    wm::load_matrix_sync(row, tmp, 16, wm::mem_row_major);
    __syncthreads();
    for (int r = 0; r < n; r += 16) {
        __half* dst = KV + hh * kV7Fp16LdQ + col * 32;
        if (r + hh < n) v7_unpack_ring(rows, r + hh, col, dst);
        else for (int j = 0; j < 4; ++j) ((uint4*) dst)[j] = make_uint4(0, 0, 0, 0);
        __syncthreads();
        Acc dot;
        wm::fill_fragment(dot, 0.0f);
#pragma unroll
        for (int k = warp * 64; k < warp * 64 + 64; k += 16) {
            A a;
            wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> b;
            wm::load_matrix_sync(a, Qh + k, kV7Fp16LdQ);
            wm::load_matrix_sync(b, KV + k, kV7Fp16LdQ);
            wm::mma_sync(dot, a, b, dot);
        }
        wm::store_matrix_sync(tmp + warp * 256, dot, 16, wm::mem_row_major);
        __syncthreads();
        const float* v = tmp + tid;
        const float score = (v[0] + v[256]) + (v[512] + v[768]) +
                            (v[1024] + v[1280]) + (v[1536] + v[1792]);
        const float sv = r + col < n ? score * qf[hh] : -INFINITY;
        float mx = sv;
        for (int i = chunk / 2; i; i >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, i));
        mx = fmaxf(-1e30f, mx);
        const float p = r + col < n ? exp2f(sv - mx) : 0.0f;
        prob[hh * 128 + r + col] = __float2half_rn(p * kV7SkPScale);
        float sum = p;
        for (int i = chunk / 2; i; i >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, i);
        if (col % chunk == 0 && r + col < n) {
            const int i = (r + col) / chunk * 16 + hh;
            m[i] = mx * 0.6931471805599453f;
            l[i] = sum;
        }
        __syncthreads();
    }
    if (tid < 16) {
        float mx = -1e30f, sum = 0.0f;
        for (int i = tid; i < groups * 16; i += 16) mx = fmaxf(mx, m[i]);
        for (int i = tid; i < groups * 16; i += 16) {
            m[i] = expf(m[i] - mx);
            sum = fmaf(l[i], m[i], sum);
        }
        den[tid] = hb + tid < heads ? sum + expf(sink[hb + tid] - mx) : 1.0f;
    }
    // Q is dead. Reuse its first 16x16 for each group's padded P.
    Acc o[4];
#pragma unroll
    for (int f = 0; f < 4; ++f) wm::fill_fragment(o[f], 0.0f);
    for (int g = 0; g < groups; ++g) {
        const int r = g * chunk;
        Qh[tid] = col < chunk ? prob[hh * 128 + r + col] : __float2half_rn(0.0f);
        __half* dst = KV + hh * kV7Fp16LdQ + col * 32;
        if (hh < chunk && r + hh < n) v7_unpack_ring(rows, r + hh, col, dst);
        else for (int j = 0; j < 4; ++j) ((uint4*) dst)[j] = make_uint4(0, 0, 0, 0);
        __syncthreads();
        A a;
        wm::load_matrix_sync(a, Qh, 16);
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::row_major> b;
            wm::load_matrix_sync(b, KV + warp * 64 + f * 16, kV7Fp16LdQ);
            Acc v;
            wm::fill_fragment(v, 0.0f);
            wm::mma_sync(v, a, b, v);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float val = v.x[i] * (1.0f / (kV7SkPScale * kV7SkRowScale));
                o[f].x[i] = fmaf(val, m[g * 16 + (int) row.x[i]], o[f].x[i]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int f = 0; f < 4; ++f) {
        float* tile = tmp + warp * 256;
        wm::store_matrix_sync(tile, o[f], 16, wm::mem_row_major);
        __syncwarp();
        for (int i = lane; i < 256; i += 32) {
            const int h = hb + i / 16;
            if (h < heads) out[((size_t) t * heads + h) * 512 + warp * 64 + f * 16 + i % 16] = tile[i] / den[i / 16];
        }
        __syncwarp();
    }
#endif
}

// Each group of eight STS.128 lanes covers four padded rows and two
// adjacent packs per row. Bank starts are 0,16,4,20,8,24,12,28 (mod 32).
// Only ownership changes. WMMA sees the original row-major tile.
__host__ __device__ constexpr int kv_tile_row(int tid) { return (tid >> 6) * 4 + ((tid >> 1) & 3); }
__host__ __device__ constexpr int kv_tile_pack(int tid) { return ((tid >> 3) & 7) * 2 + (tid & 1); }

template <bool Pair = false, bool Online = false, class W>
__device__ __forceinline__ void v7_fp16_attention(const float* __restrict__ q, const W& win,
                                                  const uint8_t* __restrict__ ckv, const int* __restrict__ sel,
                                                  int sel_stride, const AttnRows& ar, int heads, int S_splits,
                                                  float scale, float* __restrict__ part, const float* sink = nullptr) {
    pdl_wait();
    pdl_trigger();
#if !defined(MAYA_USE_HIP) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
    namespace wm = nvcuda::wmma;
    const int first = blockIdx.x, g = blockIdx.y, t = blockIdx.z, gN = gridDim.y;
    int n_win, n_sel, w0;
    v2_rows(ar, t, n_win, n_sel, w0);
    const int total = n_win + n_sel, chunk = v2_chunk(total, S_splits);
    if (first * chunk >= total) return;

#if defined(DS4_CUDA_CPU)
    unsigned char* const sk_smem = cuda_cpu::smem();
#else
    extern __shared__ __align__(32) unsigned char sk_smem[];
#endif
    __half* Qh = (__half*) sk_smem;
    __half* KV = (__half*) (sk_smem + kV7Fp16OffKV);
    float* S_tmp = (float*) (sk_smem + kV7Fp16OffSt);
    float* S_mat = (float*) (sk_smem + kV7Fp16OffS);
    __half* Ph = (__half*) (sk_smem + kV7Fp16OffPh);

    __shared__ float qf[16], M_s[16], L_s[16], resc_s[16];
    __shared__ __half2 e2m1_pair[256];

    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int hb = g * kV2Heads;
    // Wave 9B (#58): 256-entry __half2 E2M1 pair LUT (1 KiB, 32 banks, 1 load/byte, 0 __halves2half2, bit-identical)
    // + probe exact WMMA accumulator row mapping once in registers so O-rescaling executes in 32 register FMULs.
    {
        static constexpr float e2m1_f[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                             -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
        e2m1_pair[tid] = __floats2half2_rn(e2m1_f[tid & 15], e2m1_f[tid >> 4]);
    }
    S_mat[tid] = (float) (tid >> 4);

    v7_load_q(q, t, heads, hb, warp, lane, scale, Qh, qf);
    if (tid < 16) M_s[tid] = -1e30f, L_s[tid] = 0.0f;
    __syncthreads();
    uint8_t my_row[8];
    {
        wm::fragment<wm::accumulator, 16, 16, 16, float> row_probe;
        wm::load_matrix_sync(row_probe, S_mat, 16, wm::mem_row_major);
#pragma unroll
        for (int k = 0; k < 8; ++k) my_row[k] = (uint8_t) (int) (row_probe.x[k] + 0.5f);
    }

    const auto wbase = v2_window(win, t, w0);
    const int* sl = sel + (size_t) t * sel_stride;
    const size_t crow = kv_row_bytes(kKvFp4, 512);
    const int rr = Pair || Online ? kv_tile_row(tid) : tid >> 4;
    const int rp = Pair || Online ? kv_tile_pack(tid) : tid & 15;   // 16 rows x 16 threads/row (32 values/thread)

    union H8 {
        uint4 v;
        __half2 h[4];
    };

    // Pair: keep Q, its scales, the LUT and the WMMA lane mapping resident.
    // CTA x owns logical splits x and x+8. No partials are combined here:
    // even the final short tile and its softmax start at the original boundary.
#pragma unroll 1
    for (int pass = 0; pass < (Pair ? 2 : 1); ++pass) {
        const int s = first + pass * 8;
        const int rb = s * chunk;
        if (rb >= total) break;
        const int re = min(total, rb + chunk);
        wm::fragment<wm::accumulator, 16, 16, 16, float> o[4];
#pragma unroll
        for (int f = 0; f < 4; ++f) wm::fill_fragment(o[f], 0.0f);

        for (int r0 = rb; r0 < re; r0 += kV7Fp16Br) {
            const int nr = min(kV7Fp16Br, re - r0);
            // 1. Cooperative unpack of 16 KV rows into KV[16][520] (__half scaled by 2^-4)
            {
                const int j = r0 + rr;
                __half* dst = KV + rr * kV7Fp16LdQ + rp * 32;
                if (j >= re) {
#pragma unroll
                    for (int u = 0; u < 4; ++u) *(uint4*) (dst + 8 * u) = make_uint4(0u, 0u, 0u, 0u);
                } else if (j < n_win) {
                    if constexpr (kV2Ring<W>) {   // ring row: 32 FP8 codes + 1 UE8M0 scale per thread
                        v7_unpack_ring(wbase, j, rp, dst);
                    } else {
                        const uint4* src = (const uint4*) (wbase + (size_t) j * 512 + rp * 32);
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            const uint4 raw = src[u];
                            const uint16_t* bv = (const uint16_t*) &raw;
                            H8 out8;
#pragma unroll
                            for (int i = 0; i < 4; ++i)
                                out8.h[i] = __floats2half2_rn(bf16f(bv[2 * i]) * kV7SkRowScale,
                                                              bf16f(bv[2 * i + 1]) * kV7SkRowScale);
                            *(uint4*) (dst + 8 * u) = out8.v;
                        }
                    }
                } else {
                    const uint8_t* rowp = ckv + (size_t) sl[j - n_win] * crow;
                    const uint4 c0 = *(const uint4*) (rowp + rp * 16);
                    const uint32_t sc2 = *(const uint16_t*) (rowp + 256 + rp * 2);
                    const uint32_t wv[4] = {c0.x, c0.y, c0.z, c0.w};
#pragma unroll
                    for (int grp = 0; grp < 2; ++grp) {
#if !defined(DS4_CUDA_CPU)
                        const __half2 ksh = __half2half2(__float2half_rn(
                            e4m3_value((uint8_t) ((sc2 >> (8 * grp)) & 0xffu)) * kV7SkRowScale));
#else
                        const float ks = e4m3_value((uint8_t) ((sc2 >> (8 * grp)) & 0xffu)) * (16384.0f * kV7SkRowScale);
#endif
#pragma unroll
                        for (int w2 = 0; w2 < 2; ++w2) {
                            const uint32_t word = wv[2 * grp + w2];
                            H8 out8;
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const uint32_t b = word >> (8 * i);
#if !defined(DS4_CUDA_CPU)
                                out8.h[i] = __hmul2(e2m1_pair[b & 0xffu], ksh);
#else
                                out8.h[i] = __floats2half2_rn(e2m1_val14(b) * ks, e2m1_val14(b >> 4) * ks);
#endif
                            }
                            *(uint4*) (dst + 8 * (2 * grp + w2)) = out8.v;
                        }
                    }
                }
            }
            __syncthreads();

            // 2. Phase 1: S = Q * K^T on Volta FP16 Tensor Cores (8 warps x 64 k-slice = 4 WMMAs/warp, single-pass)
            {
                wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
                wm::fill_fragment(acc, 0.0f);
#pragma unroll
                for (int kk = 0; kk < 64; kk += 16) {
                    const int kc = warp * 64 + kk;
                    wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> ah;
                    wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> b;
                    wm::load_matrix_sync(ah, Qh + kc, kV7Fp16LdQ);
                    wm::load_matrix_sync(b, KV + kc, kV7Fp16LdQ);
                    wm::mma_sync(acc, ah, b, acc);
                }
                wm::store_matrix_sync(S_tmp + warp * 256, acc, 16, wm::mem_row_major);
            }
            __syncthreads();

            // 3. Phase 2: Reduce 8 k-slices + Online FP32 softmax -> FP16 Ph in ONE barrier (saves 1 CTA barrier/16 KV rows!)
            int resc = 0;   // (this lane's head raised its maximum past a tile already summed)
            {
                const float s_val = (S_tmp[tid] + S_tmp[256 + tid]) + (S_tmp[512 + tid] + S_tmp[768 + tid]) +
                                    (S_tmp[1024 + tid] + S_tmp[1280 + tid]) + (S_tmp[1536 + tid] + S_tmp[1792 + tid]);
                const int hh = tid >> 4, rl = tid & 15;
                const float sv = rl < nr ? s_val * qf[hh] : -INFINITY;
                float tm = sv;
                for (int off = 8; off > 0; off >>= 1) tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, off));
                const float m_old = M_s[hh];
                const float m_new = fmaxf(m_old, tm);
                const float p = rl < nr ? exp2f(sv - m_new) : 0.0f;
                float psum = p;
                for (int off = 8; off > 0; off >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, off);
                Ph[tid] = __float2half_rn(p * kV7SkPScale);
                if (rl == 0) {
                    const float c = m_new > m_old ? exp2f(m_old - m_new) : 1.0f;
                    resc_s[hh] = c;
                    L_s[hh] = L_s[hh] * c + psum;
                    M_s[hh] = m_new;
                    if (r0 > rb && c != 1.0f) resc = 1;
                }
            }
            const int any_resc = __syncthreads_or(resc);

            // 4. Phase 3: Direct in-register O rescaling (ZERO SMEM round-trips!) + O += P * V (single-pass FP16 WMMA)
            if (any_resc != 0) {
                float rc[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) rc[k] = resc_s[my_row[k]];
#pragma unroll
                for (int f = 0; f < 4; ++f) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) o[f].x[k] *= rc[k];
                }
            }
            {
                wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> ah;
                wm::load_matrix_sync(ah, Ph, 16);
#pragma unroll
                for (int f = 0; f < 4; ++f) {
                    wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::row_major> b;
                    wm::load_matrix_sync(b, KV + warp * 64 + f * 16, kV7Fp16LdQ);
                    wm::mma_sync(o[f], ah, b, o[f]);
                }
            }
            __syncthreads();
        }

        // 5. Epilogue: unscale and store to kV2Slot partial buffer
        // A single online split writes normalized heads directly. Include the
        // sink in the denominator only, in the same log2 domain as M_s.
        float* po = part;
        if constexpr (Online) {
            if (tid < 16 && hb + tid < heads)
                resc_s[tid] = 1.f / (L_s[tid] + exp2f(sink[hb + tid] * 1.4426950408889634f - M_s[tid]));
            __syncthreads();
            po += ((size_t) t * heads + hb) * 512;
        } else po += ((size_t) (t * gN + g) * S_splits + s) * kV2Slot;
        const float unscale = 1.0f / (kV7SkPScale * kV7SkRowScale);
        float* ts = S_tmp + warp * 256;
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            wm::store_matrix_sync(ts, o[f], 16, wm::mem_row_major);
            __syncwarp();
            for (int idx = lane; idx < 64; idx += 32) {
                const int row = idx >> 2, c4 = idx & 3;
                float4 v = ((const float4*) ts)[idx];
                v.x *= unscale;
                v.y *= unscale;
                v.z *= unscale;
                v.w *= unscale;
                if constexpr (Online) {
                    if (hb + row >= heads) continue;
                    const float inv = resc_s[row];
                    v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
                }
                *(float4*) (po + row * 512 + warp * 64 + f * 16 + c4 * 4) = v;
            }
            __syncwarp();
        }
        if (!Online && tid < 16) {
            po[kV2Heads * 512 + tid] = M_s[tid] * 0.6931471805599453f;
            po[kV2Heads * 512 + kV2Heads + tid] = L_s[tid];
            // Same writers reset the two arrays. The next tile's unpack barrier
            // precedes every reader (S_tmp is warp-private through the epilogue).
            if constexpr (Pair) M_s[tid] = -1e30f, L_s[tid] = 0.0f;
        }
    }
#else
    (void) q, (void) win, (void) ckv, (void) sel, (void) sel_stride, (void) ar, (void) heads, (void) S_splits,
        (void) scale, (void) part;
#endif
}

__global__ void __launch_bounds__(kV7Fp16Threads, 2) sparse_v7_fp16_kernel(
    const float* __restrict__ q, const uint16_t* __restrict__ win, const uint8_t* __restrict__ ckv,
    const int* __restrict__ sel, int sel_stride, AttnRows ar, int heads, int S, float scale, float* __restrict__ part) {
    v7_fp16_attention(q, win, ckv, sel, sel_stride, ar, heads, S, scale, part);
}
__global__ void __launch_bounds__(kV7Fp16Threads, 2) sparse_v7_fp16_ring_kernel(
    const float* __restrict__ q, const RingWin win, AttnCkv c, const int* __restrict__ sel, int sel_stride,
    AttnRows ar, int heads, int S, float scale, float* __restrict__ part) {
    v7_fp16_attention(q, win, static_cast<const uint8_t*>(c.ckv[blockIdx.z]), sel, sel_stride, ar, heads, S, scale, part);
}

// (Wave 8, TLLX_LIVE_sparse_v2=5) Software-pipelined Volta FP16-WMMA sparse attention (2 blocks/SM, 43 KB SMEM):
// Overlaps global HBM2 loads of the next 16 KV rows in registers with the current tile's 8 FP16 WMMAs + FP32 softmax,
// and converts FP8 ring codes directly to __half2 via bit-shift + __hmul2 (eliminating 32x FP8->FP32->FP16 roundtrips).
template <bool kRing>
struct V8Raw {
    uint4 c0, c1, c2, c3;
    uint32_t sc;
    int kind;   // 0 pad, 1 BF16 window, 2 FP4 compressed, 3 FP8 ring
};
template <>
struct V8Raw<true> {
    uint4 c0, c1;
    uint32_t sc;
    int kind;   // 0 pad, 2 FP4 compressed, 3 FP8 ring (c2/c3 never used on ring -> frees 16 regs!)
};

template <class WBase>
__device__ __forceinline__ void v8_fetch(V8Raw<std::is_same_v<WBase, V2Ring>>& r, int j, int re, int n_win,
                                         const WBase& wbase, const uint8_t* __restrict__ ckv, const int* __restrict__ sl,
                                         size_t crow, int rp) {
    if (j >= re) {
        r.kind = 0;
    } else if (j < n_win) {
        if constexpr (std::is_same_v<WBase, V2Ring>) {
            const uint8_t* rowp = wbase.row(j);
            r.c0 = *(const uint4*) (rowp + rp * 32);
            r.c1 = *(const uint4*) (rowp + rp * 32 + 16);
            r.sc = rowp[512 + rp];
            r.kind = 3;
        } else {
            const uint4* src = (const uint4*) (wbase + (size_t) j * 512 + rp * 32);
            r.c0 = src[0];
            r.c1 = src[1];
            r.c2 = src[2];
            r.c3 = src[3];
            r.kind = 1;
        }
    } else {
        const uint8_t* rowp = ckv + (size_t) sl[j - n_win] * crow;
        r.c0 = *(const uint4*) (rowp + rp * 16);
        r.sc = *(const uint16_t*) (rowp + 256 + rp * 2);
        r.kind = 2;
    }
}

template <bool Pair = false, class W>
__device__ __forceinline__ void v8_fp16_attention(const float* __restrict__ q, const W& win,
                                                  const uint8_t* __restrict__ ckv, const int* __restrict__ sel,
                                                  int sel_stride, const AttnRows& ar, int heads, int S_splits,
                                                  float scale, float* __restrict__ part) {
    pdl_wait();
    pdl_trigger();
#if !defined(MAYA_USE_HIP) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
    namespace wm = nvcuda::wmma;
    const int first = blockIdx.x, g = blockIdx.y, t = blockIdx.z, gN = gridDim.y;
    int n_win, n_sel, w0;
    v2_rows(ar, t, n_win, n_sel, w0);
    const int total = n_win + n_sel, chunk = v2_chunk(total, S_splits);
    if (first * chunk >= total) return;

#if defined(DS4_CUDA_CPU)
    unsigned char* const sk_smem = cuda_cpu::smem();
#else
    extern __shared__ __align__(32) unsigned char sk_smem[];
#endif
    __half* Qh = (__half*) sk_smem;
    __half* KV = (__half*) (sk_smem + kV7Fp16OffKV);
    float* S_tmp = (float*) (sk_smem + kV7Fp16OffSt);
    float* S_mat = (float*) (sk_smem + kV7Fp16OffS);
    __half* Ph = (__half*) (sk_smem + kV7Fp16OffPh);

    __shared__ float qf[16], M_s[16], L_s[16], resc_s[16];
    __shared__ __half2 e2m1_pair[256];

    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int hb = g * kV2Heads;
    {
        static constexpr float e2m1_f[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                             -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
        e2m1_pair[tid] = __floats2half2_rn(e2m1_f[tid & 15], e2m1_f[(tid >> 4) & 15]);
    }
    S_mat[tid] = (float) (tid >> 4);

    // 0. Load & per-head power-of-2 scale Q into FP16 Qh
    for (int hj = 0; hj < 2; ++hj) {
        const int hh = warp * 2 + hj;
        if (hb + hh < heads) {
            const float* qr = q + ((size_t) t * heads + hb + hh) * 512;
            float a = 0.0f;
            for (int c = lane; c < 512; c += 32) a = fmaxf(a, fabsf(qr[c]));
            for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
            const int e = a > 0.0f ? (int) ((__float_as_uint(a) >> 23) & 0xffu) - 127 : 0;
            const float up = ldexpf(1.0f, 12 - e);
            for (int c = lane; c < 512; c += 32) Qh[hh * kV7Fp16LdQ + c] = __float2half_rn(qr[c] * up);
            if (lane == 0) {
                qf[hh] = (scale / (up * kV7SkRowScale)) * 1.4426950408889634f;
                M_s[hh] = -1e30f;
                L_s[hh] = 0.0f;
            }
        } else {
            for (int c = lane; c < 512; c += 32) Qh[hh * kV7Fp16LdQ + c] = __float2half_rn(0.0f);
            if (lane == 0) {
                qf[hh] = 0.0f;
                M_s[hh] = -1e30f;
                L_s[hh] = 0.0f;
            }
        }
    }

    __syncthreads();
    uint8_t my_row[8];
    {
        wm::fragment<wm::accumulator, 16, 16, 16, float> row_probe;
        wm::load_matrix_sync(row_probe, S_mat, 16, wm::mem_row_major);
#pragma unroll
        for (int k = 0; k < 8; ++k) my_row[k] = (uint8_t) (int) (row_probe.x[k] + 0.5f);
    }

    const auto wbase = v2_window(win, t, w0);
    const int* sl = sel + (size_t) t * sel_stride;
    const size_t crow = kv_row_bytes(kKvFp4, 512);
    const int rr = Pair ? kv_tile_row(tid) : tid >> 4;
    const int rp = Pair ? kv_tile_pack(tid) : tid & 15;

    union H8 {
        uint4 v;
        __half2 h[4];
    };
#if !defined(DS4_CUDA_CPU)
    union U32H2 {
        uint32_t u;
        __half2 h;
    };
#endif

    // Keep Q resident, but re-prime the pipeline and softmax for each split.
#pragma unroll 1
    for (int pass = 0; pass < (Pair ? 2 : 1); ++pass) {
        const int s = first + pass * 8, rb = s * chunk;
        if (rb >= total) break;
        const int re = min(total, rb + chunk);
        wm::fragment<wm::accumulator, 16, 16, 16, float> o[4];
#pragma unroll
        for (int f = 0; f < 4; ++f) wm::fill_fragment(o[f], 0.0f);
        // Prime software pipeline: fetch tile 0 raw KV bytes into registers
        constexpr bool kRing = std::is_same_v<std::decay_t<decltype(wbase)>, V2Ring>;
        V8Raw<kRing> cur;
        v8_fetch(cur, rb + rr, re, n_win, wbase, ckv, sl, crow, rp);

        for (int r0 = rb; r0 < re; r0 += kV7Fp16Br) {
            const int nr = min(kV7Fp16Br, re - r0);
            // 1. Cooperative unpack of prefetched `cur` into KV[16][520] (__half scaled by 2^-4)
            {
                __half* dst = KV + rr * kV7Fp16LdQ + rp * 32;
                if (cur.kind == 0) {
#pragma unroll
                    for (int u = 0; u < 4; ++u) *(uint4*) (dst + 8 * u) = make_uint4(0u, 0u, 0u, 0u);
                } else if (cur.kind == 3) {   // FP8 ring row: direct bit-shift E4M3 -> __half2 + __hmul2
                    const uint4 cs[2] = {cur.c0, cur.c1};
#if !defined(DS4_CUDA_CPU)
                    if (cur.sc >= 113u && cur.sc <= 138u) {
                        const __half2 kh = __half2half2(__float2half_rn(ue8m0_val((uint8_t) cur.sc) * (256.0f * kV7SkRowScale)));
#pragma unroll
                        for (int g2 = 0; g2 < 2; ++g2) {
                            const uint32_t wv[4] = {cs[g2].x, cs[g2].y, cs[g2].z, cs[g2].w};
#pragma unroll
                            for (int u = 0; u < 2; ++u) {
                                H8 out8;
#pragma unroll
                                for (int i = 0; i < 2; ++i) {
                                    const uint32_t w = wv[2 * u + i];
                                    const uint32_t c01 = ((w & 0x00000080u) << 8) | ((w & 0x0000007fu) << 7) |
                                                         ((w & 0x00008000u) << 16) | ((w & 0x00007f00u) << 15);
                                    const uint32_t c23 = ((w & 0x00800000u) >> 8) | ((w & 0x007f0000u) >> 9) |
                                                         (w & 0x80000000u) | ((w & 0x7f000000u) >> 1);
                                    U32H2 h01{c01}, h23{c23};
                                    out8.h[2 * i] = __hmul2(h01.h, kh);
                                    out8.h[2 * i + 1] = __hmul2(h23.h, kh);
                                }
                                *(uint4*) (dst + 8 * (2 * g2 + u)) = out8.v;
                            }
                        }
                    } else
#endif
                    {
                        const float k = ue8m0_val((uint8_t) cur.sc) * 256.0f;
#pragma unroll
                        for (int g2 = 0; g2 < 2; ++g2) {
                            const uint4 c = cs[g2];
                            const float4 f[4] = {v2_fp8x4(c.x, k), v2_fp8x4(c.y, k), v2_fp8x4(c.z, k), v2_fp8x4(c.w, k)};
#pragma unroll
                            for (int u = 0; u < 2; ++u) {
                                H8 out8;
#pragma unroll
                                for (int i = 0; i < 2; ++i) {
                                    const float4 v = f[2 * u + i];
                                    out8.h[2 * i] = __floats2half2_rn(v.x * kV7SkRowScale, v.y * kV7SkRowScale);
                                    out8.h[2 * i + 1] = __floats2half2_rn(v.z * kV7SkRowScale, v.w * kV7SkRowScale);
                                }
                                *(uint4*) (dst + 8 * (2 * g2 + u)) = out8.v;
                            }
                        }
                    }
                } else if (!kRing && cur.kind == 1) {
                    if constexpr (!kRing) {
                        const uint4 cs[4] = {cur.c0, cur.c1, cur.c2, cur.c3};
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            const uint16_t* bv = (const uint16_t*) &cs[u];
                            H8 out8;
#pragma unroll
                            for (int i = 0; i < 4; ++i)
                                out8.h[i] = __floats2half2_rn(bf16f(bv[2 * i]) * kV7SkRowScale,
                                                              bf16f(bv[2 * i + 1]) * kV7SkRowScale);
                            *(uint4*) (dst + 8 * u) = out8.v;
                        }
                    }
                } else {   // cur.kind == 2: FP4 compressed row
                    const uint32_t wv[4] = {cur.c0.x, cur.c0.y, cur.c0.z, cur.c0.w};
#pragma unroll
                    for (int grp = 0; grp < 2; ++grp) {
#if !defined(DS4_CUDA_CPU)
                        const __half2 ksh = __half2half2(__float2half_rn(
                            e4m3_value((uint8_t) ((cur.sc >> (8 * grp)) & 0xffu)) * kV7SkRowScale));
#else
                        const float ks = e4m3_value((uint8_t) ((cur.sc >> (8 * grp)) & 0xffu)) * (16384.0f * kV7SkRowScale);
#endif
#pragma unroll
                        for (int w2 = 0; w2 < 2; ++w2) {
                            const uint32_t word = wv[2 * grp + w2];
                            H8 out8;
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const uint32_t b = (word >> (8 * i)) & 255u;
#if !defined(DS4_CUDA_CPU)
                                out8.h[i] = __hmul2(e2m1_pair[b], ksh);
#else
                                out8.h[i] = __floats2half2_rn(e2m1_val14(b) * ks, e2m1_val14(b >> 4) * ks);
#endif
                            }
                            *(uint4*) (dst + 8 * (2 * grp + w2)) = out8.v;
                        }
                    }
                }
            }
            __syncthreads();

            // On paired rings, keep the next tile out of the QK register peak.
            // Fetch before the score barrier to overlap with softmax and PV.
            constexpr bool late = Pair && kRing;
            V8Raw<kRing> nxt;
            const bool more = r0 + kV7Fp16Br < re;   // (the last tile fetches none: nxt holds nothing then, and is not read)
            if (!late && more) v8_fetch(nxt, r0 + kV7Fp16Br + rr, re, n_win, wbase, ckv, sl, crow, rp);

            // 2. Phase 1: S = Q * K^T (4 WMMAs/warp)
            {
                wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
                wm::fill_fragment(acc, 0.0f);
#pragma unroll
                for (int kk = 0; kk < 64; kk += 16) {
                    const int kc = warp * 64 + kk;
                    wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> ah;
                    wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> b;
                    wm::load_matrix_sync(ah, Qh + kc, kV7Fp16LdQ);
                    wm::load_matrix_sync(b, KV + kc, kV7Fp16LdQ);
                    wm::mma_sync(acc, ah, b, acc);
                }
                wm::store_matrix_sync(S_tmp + warp * 256, acc, 16, wm::mem_row_major);
            }
            if (late && more) v8_fetch(nxt, r0 + kV7Fp16Br + rr, re, n_win, wbase, ckv, sl, crow, rp);
            __syncthreads();

            // 3. Phase 2: Reduce 8 k-slices + Online FP32 softmax -> FP16 Ph
            int resc = 0;   // (this lane's head raised its maximum past a tile already summed)
            {
                const float s_val = (S_tmp[tid] + S_tmp[256 + tid]) + (S_tmp[512 + tid] + S_tmp[768 + tid]) +
                                    (S_tmp[1024 + tid] + S_tmp[1280 + tid]) + (S_tmp[1536 + tid] + S_tmp[1792 + tid]);
                const int hh = tid >> 4, rl = tid & 15;
                const float sv = rl < nr ? s_val * qf[hh] : -INFINITY;
                float tm = sv;
                for (int off = 8; off > 0; off >>= 1) tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, off));
                const float m_old = M_s[hh];
                const float m_new = fmaxf(m_old, tm);
                const float p = rl < nr ? exp2f(sv - m_new) : 0.0f;
                float psum = p;
                for (int off = 8; off > 0; off >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, off);
                Ph[tid] = __float2half_rn(p * kV7SkPScale);
                if (rl == 0) {
                    const float c = m_new > m_old ? exp2f(m_old - m_new) : 1.0f;
                    resc_s[hh] = c;
                    L_s[hh] = L_s[hh] * c + psum;
                    M_s[hh] = m_new;
                    if (r0 > rb && c != 1.0f) resc = 1;
                }
            }
            const int any_resc = __syncthreads_or(resc);

            // 4. Phase 3: Direct in-register O rescaling + O += P * V
            if (any_resc != 0) {
                float rc[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) rc[k] = resc_s[my_row[k]];
#pragma unroll
                for (int f = 0; f < 4; ++f) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) o[f].x[k] *= rc[k];
                }
            }
            {
                wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> ah;
                wm::load_matrix_sync(ah, Ph, 16);
#pragma unroll
                for (int f = 0; f < 4; ++f) {
                    wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::row_major> b;
                    wm::load_matrix_sync(b, KV + warp * 64 + f * 16, kV7Fp16LdQ);
                    wm::mma_sync(o[f], ah, b, o[f]);
                }
            }
            __syncthreads();
            if (more) cur = nxt;
        }

        // 5. Epilogue
        float* po = part + ((size_t) (t * gN + g) * S_splits + s) * kV2Slot;
        const float unscale = 1.0f / (kV7SkPScale * kV7SkRowScale);
        float* ts = S_tmp + warp * 256;
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            wm::store_matrix_sync(ts, o[f], 16, wm::mem_row_major);
            __syncwarp();
            for (int idx = lane; idx < 64; idx += 32) {
                const int row = idx >> 2, c4 = idx & 3;
                float4 v = ((const float4*) ts)[idx];
                v.x *= unscale;
                v.y *= unscale;
                v.z *= unscale;
                v.w *= unscale;
                *(float4*) (po + row * 512 + warp * 64 + f * 16 + c4 * 4) = v;
            }
            __syncwarp();
        }
        if (tid < 16) {
            po[kV2Heads * 512 + tid] = M_s[tid] * 0.6931471805599453f;
            po[kV2Heads * 512 + kV2Heads + tid] = L_s[tid];
        }
        if constexpr (Pair) {
            if (tid < 16) M_s[tid] = -1e30f, L_s[tid] = 0.f;
        }
    }
#else
    (void) q, (void) win, (void) ckv, (void) sel, (void) sel_stride, (void) ar, (void) heads, (void) S_splits,
        (void) scale, (void) part;
#endif
}

__global__ void __launch_bounds__(kV7Fp16Threads, 2) sparse_v8_fp16_kernel(
    const float* __restrict__ q, const uint16_t* __restrict__ win, const uint8_t* __restrict__ ckv,
    const int* __restrict__ sel, int sel_stride, AttnRows ar, int heads, int S, float scale, float* __restrict__ part) {
    v8_fp16_attention(q, win, ckv, sel, sel_stride, ar, heads, S, scale, part);
}
__global__ void __launch_bounds__(kV7Fp16Threads, 2) sparse_v8_fp16_ring_kernel(
    const float* __restrict__ q, const RingWin win, AttnCkv c, const int* __restrict__ sel, int sel_stride,
    AttnRows ar, int heads, int S, float scale, float* __restrict__ part) {
    v8_fp16_attention(q, win, static_cast<const uint8_t*>(c.ckv[blockIdx.z]), sel, sel_stride, ar, heads, S, scale, part);
}
