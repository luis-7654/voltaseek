// src/ds4/ds4_q6k_repack.cuh - the GEMVs and FP16 rows of a Q6_K matrix in the repacked layout (iq::kQ6_KR,
// ds4_q6k_repack.hpp).  Included inside ds4_iq.cu's anonymous namespace, after Jobs.
//
// The sums are the Q6_K kernels' (mv_kernel / mv_rows_kernel / q6_warp_kernel) bit for bit: "virtual lane" L of a row
// takes the sub-blocks kb = L, L + 32, ... in that order, one fmaf(xd, d * float(s0 lo + s1 hi), acc) each (the dot an
// exact integer: here 4 times it, with d / 4), and a row's 32 lane sums are added as warp_sum's xor tree (16, 8, 4, 2, 1).
// What differs is only who computes what:
//   * a lane's 26.25 bytes a sub-block come in 4 coalesced loads (QA 16 B, QB 8 B, SC 2 B, D 2 B shared by 8 lanes; K =
//     1280's SC and D by block, q6r::RowOff::step);
//     the warp reads 512 + 256 + 64 + 8 contiguous bytes a step, where the GGUF blocks took 18 scalar loads a lane;
//   * the decode is 18 integer ops a sub-block (the Q6_K decode about 80), the activations of a sub-block are loaded
//     once for R rows, and the next step's weights are loaded before this step's dots (registers, double-buffered);
//   * TAIL (K = 1280: 40 sub-blocks a row - 32 + 8): R = 32 / 8 = 4 rows a warp; their first 32 sub-blocks as above,
//     the 4 rows' last 8 each in one more step on all 32 lanes, and each of those products handed (shfl) to the lane
//     that owns its chain - lane L < 8 adds it there with its own fmaf, so the chains are the same;
//   * the R x NC sums of a warp are reduced together, halving the values a lane holds at each xor step (16 first): each
//     partial is the one warp_sum's tree holds at that lane, so the result is the same, with R NC - 1 shuffles in place
//     of 5 R NC.
// TLLX_LIVE_q6k_repack=0 (q6k_repack_set(0); DS4_Q6K_REPACK_FAST=0 at start): q6r_simple_kernel - mv_kernel's shape on
// the repacked layout (a warp a row, warp_sum), the same bits, for the A/B of the kernel alone. More than 8 columns
// use it unless X_PLANES selects the one-row kernel. TLLX_LIVE_q6k_repack_tail=0 (DS4_Q6K_REPACK_TAIL=0): K = 1280 takes the general kernel instead of TAIL
// (q6k_repack_rows rows a warp, its second step on 8 of 32 lanes) - fewer registers, the same bits.
#if !defined(MAYA_USE_HIP)
static std::atomic<int> q6r_override{-1};
static bool q6r_fast() {
    static const bool env = [] {
        const char* p = std::getenv("MAYA_DS4_Q6K_REPACK_FAST");
        if (!p) p = std::getenv("DS4_Q6K_REPACK_FAST");
        return !(p && p[0] == '0');
    }();
    const int v = q6r_override.load(std::memory_order_relaxed);
    return v < 0 ? env : v == 1;
}
// rows a warp for the shapes without a tail: DS4_Q6K_REPACK_ROWS=1|2|4 (default 2); q6r_rows_override: the bench's
static std::atomic<int> q6r_rows_override{0};
static int q6r_rows() {
    static const int env = [] {
        const char* p = std::getenv("MAYA_DS4_Q6K_REPACK_ROWS");
        if (!p) p = std::getenv("DS4_Q6K_REPACK_ROWS");
        const int v = p ? std::atoi(p) : 2;
        return v == 1 || v == 4 ? v : 2;
    }();
    const int o = q6r_rows_override.load(std::memory_order_relaxed);
    return o == 1 || o == 2 || o == 4 ? o : env;
}
// the tail shapes (K = 1280: 8 sub-blocks past the last full step; 16 likewise): the TAIL kernel (1, default) or the
// general one with q6r_rows() rows a warp and a part step (0) - DS4_Q6K_REPACK_TAIL at start, TLLX_LIVE_q6k_repack_tail
static std::atomic<int> q6r_tail_override{-1};
static bool q6r_tail() {
    static const bool env = [] {
        const char* p = std::getenv("MAYA_DS4_Q6K_REPACK_TAIL");
        if (!p) p = std::getenv("DS4_Q6K_REPACK_TAIL");
        return !(p && p[0] == '0');
    }();
    const int v = q6r_tail_override.load(std::memory_order_relaxed);
    return v < 0 ? env : v == 1;
}

struct Q6rRaw {
    uint4 a;
    uint2 b;
    uint32_t sc, d;
};
struct Q6rSub {
    uint32_t q[8];
    float d4;
    int s0, s1;
};
struct Q6rRow {
    const uint8_t *qa, *qb, *sc, *d;   // (sc: with this lane's own part of the way, q6r::sc_lane)
};
// STEP (q6r::RowOff::step): 16 the matrices whose scales lie by block - groups of 8 rows, K = 1280 - and 2 every other.  A
// kernel's constant, as q6r_mv picks it: in a register it cost the wide ones a spill and a sixth of their instructions
template <int STEP, bool PLANES = false>
__device__ __forceinline__ Q6rRow q6r_row(const MvJob& b, int r) {
    if constexpr (PLANES) {
        const int group = q6r::group_rows(b.k), i = r & (group - 1);
        const auto o = q6r::row_off(b.k, group, i, STEP);
        const uint8_t* base = b.w + (size_t) (r - i) * b.ld;
        return Q6rRow{base + o.qa, base + o.qb, base + o.sc + q6r::sc_lane((int) threadIdx.x, STEP), base + o.d};
    } else {
        const q6r::RowOff o = q6r::row_at(b.k, r, b.ld, STEP);
        return Q6rRow{b.w + o.qa, b.w + o.qb, b.w + o.sc + q6r::sc_lane((int) threadIdx.x, STEP), b.w + o.d};
    }
}
// Stream large weight planes (qa, qb) past L1 on NVIDIA so activations stay L1-resident;
// keep __ldg for tiny/shared scales (sc, d) and on HIP / CPU tests.
__device__ __forceinline__ uint4 q6r_ldcs4(const uint4* p) {
#if defined(MAYA_USE_HIP) || defined(DS4_CUDA_CPU)
    return __ldg(p);
#else
    return __ldcs(p);
#endif
}
__device__ __forceinline__ uint2 q6r_ldcs2(const uint2* p) {
#if defined(MAYA_USE_HIP) || defined(DS4_CUDA_CPU)
    return __ldg(p);
#else
    return __ldcs(p);
#endif
}
// (kb & 7 is the lane's number's, in every kernel here.  Counted in 16-bit values: an address is one IMAD.WIDE so, where
//  an int product of bytes had to be widened first)
template <int STEP>
__device__ __forceinline__ void q6r_load(const Q6rRow& w, int kb, Q6rRaw& r) {
    r.a = q6r_ldcs4(reinterpret_cast<const uint4*>(w.qa) + kb);
    r.b = q6r_ldcs2(reinterpret_cast<const uint2*>(w.qb) + kb);
    r.sc = __ldg(reinterpret_cast<const unsigned short*>(w.sc) + kb * (STEP / 2));
    r.d = __ldg(reinterpret_cast<const unsigned short*>(w.d) + (kb >> 3) * (STEP / 2));
}
__device__ __forceinline__ void q6r_dec(const Q6rRaw& r, Q6rSub& s) {
    q6r::q6r_words(r.a.x, r.a.y, r.a.z, r.a.w, r.b.x, r.b.y, s.q);
    s.s0 = (int) (int8_t) (r.sc & 0xffu);
    s.s1 = (int) (int8_t) (r.sc >> 8);
    s.d4 = __fmul_rn(__half2float(__ushort_as_half((unsigned short) r.d)), 0.25f);   // (exact)
}
// sub_dot<kQ6_K>'s value: fmul(d, float(s0 lo + s1 hi)) = fmul(d / 4, float(4 (s0 lo + s1 hi))) - the same real product
__device__ __forceinline__ float q6r_dot(const Q6rSub& s, const int4& xa, const int4& xb) {
    int lo = __dp4a((int) s.q[0], xa.x, 0);
    lo = __dp4a((int) s.q[1], xa.y, lo);
    lo = __dp4a((int) s.q[2], xa.z, lo);
    lo = __dp4a((int) s.q[3], xa.w, lo);
    int hi = __dp4a((int) s.q[4], xb.x, 0);
    hi = __dp4a((int) s.q[5], xb.y, hi);
    hi = __dp4a((int) s.q[6], xb.z, hi);
    hi = __dp4a((int) s.q[7], xb.w, hi);
    return __fmul_rn(s.d4, (float) (s.s0 * lo + s.s1 * hi));
}
template <bool PLANES = false>
__device__ __forceinline__ void q6r_x(const MvJob& b, int c, int kb, int nsb, int4& xa, int4& xb, float& xd) {
    if constexpr (PLANES) {
        // At most 16 columns of two k/32-vector planes fit in a signed int.
        const int4* xp = reinterpret_cast<const int4*>(b.xq) + (2 * c * nsb + kb);
        xa = __ldg(xp);
        xb = __ldg(xp + nsb);
        xd = __ldg(b.xd + (c * nsb + kb));
    } else {
        const int4* xp = reinterpret_cast<const int4*>(b.xq + (size_t) c * b.k + (size_t) kb * 32);
        xa = __ldg(xp);
        xb = __ldg(xp + 1);
        xd = __ldg(b.xd + (size_t) c * nsb + kb);
    }
}
__host__ __device__ constexpr int q6r_pow2(int n) { return n <= 1 ? 1 : n <= 2 ? 2 : n <= 4 ? 4 : n <= 8 ? 8 : 16; }

template <int NC, int R, bool TAIL, bool PLANES = false, bool STAGE = false, int STEP = 2>
__global__ void __launch_bounds__(kThreads, (STAGE && NC >= 9) ? 1 : (PLANES && NC <= 4) ? 4 : 2) q6r_kernel(const Jobs J) {
    static_assert(!PLANES || (R == 1 && !TAIL));
    static_assert(!STAGE || (PLANES && NC >= 2 && NC <= 12));
    pdl_wait();
    pdl_trigger();
    const MvJob& b = J.j[blockIdx.y];
    const int lane = threadIdx.x & 31;
    // (a block past a shorter job's rows - the KV's 512 beside Q-A's 1280, 96 of 160 - leaves before it stages anything.
    //  Without STAGE its warps leave below)
    if (STAGE && (int) blockIdx.x * kWarps * R >= b.n) return;
    const int row0 = (blockIdx.x * kWarps + (threadIdx.x >> 5)) * R;
    // Share all NC columns between the eight warps, including the
    // partial CTA at the end of a shorter job. Keep only one weight
    // chain per warp. A second chain cost 99 registers on sm_70.
    // Static SMEM on sm_70 is capped at 48 KiB; NC=9..12 use dynamic SMEM (up to 67.5 KiB in 96 KiB MaxShared).
    constexpr int entries = STAGE ? q6r::stage_entries(NC) : 1;
    constexpr bool kDynSmem = STAGE && (entries * 36 > 48 * 1024);
    __shared__ int4 xq_static[kDynSmem ? 1 : 2 * entries];
    __shared__ float scale_static[kDynSmem ? 1 : entries];
#if defined(DS4_CUDA_CPU)
    unsigned char* const dyn_buf = kDynSmem ? cuda_cpu::smem() : nullptr;
#else
    extern __shared__ __align__(16) unsigned char dyn_buf[];
#endif
    int4* const xq = kDynSmem ? reinterpret_cast<int4*>(dyn_buf) : xq_static;
    float* const scale = kDynSmem ? reinterpret_cast<float*>(dyn_buf + (size_t) 2 * entries * sizeof(int4)) : scale_static;
    if constexpr (STAGE) {
        const int n = NC * (b.k / 32);
        for (int i = threadIdx.x; i < 2 * n; i += kThreads) xq[i] = __ldg(reinterpret_cast<const int4*>(b.xq) + i);
        for (int i = threadIdx.x; i < n; i += kThreads) scale[i] = __ldg(b.xd + i);
        __syncthreads();
    }
    if (row0 >= b.n) return;
    const int nr = min(R, b.n - row0), nsb = b.k / 32, ncol = PLANES ? NC : b.ncol;
    Q6rRow w[R];
#pragma unroll
    for (int r = 0; r < R; ++r) w[r] = q6r_row<STEP, PLANES>(b, row0 + min(r, nr - 1));   // (rows past n: row n - 1 again, unused)
    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;
    // the full steps: sub-block kb = 32 j + lane of each row (TAIL: nsb / 32 of them, all lanes busy)
    const int F = TAIL ? nsb / 32 : (nsb + 31) / 32;
    Q6rRaw cur[R], nxt[R];
    if (F > 0 && (TAIL || lane < nsb))
#pragma unroll
        for (int r = 0; r < R; ++r) q6r_load<STEP>(w[r], lane, cur[r]);
#pragma unroll 1
    for (int j = 0; j < F; ++j) {
        const int kb = 32 * j + lane;
        const bool on = TAIL || kb < nsb;
        if (j + 1 < F && (TAIL || kb + 32 < nsb))
#pragma unroll
            for (int r = 0; r < R; ++r) q6r_load<STEP>(w[r], kb + 32, nxt[r]);
        if (on) {
            Q6rSub s[R];
#pragma unroll
            for (int r = 0; r < R; ++r) q6r_dec(cur[r], s[r]);
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (c < ncol) {
                    int4 xa, xb;
                    float xd;
                    if constexpr (STAGE) {
                        xa = xq[2 * c * nsb + kb];
                        xb = xq[(2 * c + 1) * nsb + kb];
                        xd = scale[c * nsb + kb];
                    } else {
                        q6r_x<PLANES>(b, c, kb, nsb, xa, xb, xd);
                    }
#pragma unroll
                    for (int r = 0; r < R; ++r) acc[r][c] = fmaf(xd, q6r_dot(s[r], xa, xb), acc[r][c]);
                }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) cur[r] = nxt[r];
    }
    if constexpr (TAIL) {
        // the R rows' last RM sub-blocks: lane p takes row p / RM's sub-block 32 F + p % RM; its product goes to lane
        // p % RM, the owner of that chain, which adds it with its fmaf (its own xd: the same sub-block's)
        constexpr int RM = 32 / R;
        const int rt = lane / RM, kb = 32 * F + lane % RM;
        Q6rRaw raw;
        q6r_load<STEP>(q6r_row<STEP>(b, row0 + min(rt, nr - 1)), kb, raw);
        Q6rSub s;
        q6r_dec(raw, s);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < ncol) {
                int4 xa, xb;
                float xd;
                q6r_x(b, c, kb, nsb, xa, xb, xd);
                const float v = q6r_dot(s, xa, xb);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float t = __shfl_sync(0xffffffffu, v, r * RM + lane % RM);
                    if (lane < RM) acc[r][c] = fmaf(xd, t, acc[r][c]);
                }
            }
    }
    // the R x NC sums together: at each xor step a lane keeps half its values (its partner the other half)
    constexpr int NCP = q6r_pow2(NC), M = R * NCP;
    static_assert(M <= 32, "R x NC sums at most 32");
    float v[M];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NCP; ++c) v[r * NCP + c] = c < NC ? acc[r][c < NC ? c : 0] : 0.0f;
    int idx = 0;
#pragma unroll
    for (int st = 0; st < 5; ++st) {
        const int mask = 16 >> st, cnt = M >> st;
        if (cnt >= 2) {
            const int half = cnt / 2;
            const bool up = (lane & mask) != 0;
#pragma unroll
            for (int i = 0; i < half; ++i) {
                const float send = up ? v[i] : v[i + half], keep = up ? v[i + half] : v[i];
                v[i] = keep + __shfl_xor_sync(0xffffffffu, send, mask);
            }
            if (up) idx += half;
        } else {
            v[0] = v[0] + __shfl_xor_sync(0xffffffffu, v[0], mask);
        }
    }
    constexpr int OWN = 32 / M - 1;   // (the lanes that hold a value alike: the lowest writes it)
    const int r = idx / NCP, c = idx % NCP;
    if ((lane & OWN) == 0 && r < nr && c < NC && c < ncol)
        b.y[c * b.ycs + row0 + r] = b.alpha * v[0] + (b.bias != nullptr ? b.bias[row0 + r] : 0.0f);
}

// K=1280: four independent sets of eight lanes. For each column, reproduce
// the original 0/32 FMA chain, then the XOR-16 and XOR-8 sums locally.
// Only XOR 4/2/1 need shuffles. The four rows read the same activation lanes.
// (The next step's weights loaded ahead by hand, as q6r_kernel does, gave the same code: with the five steps unrolled
// ptxas already issues a step's loads some twenty instructions before their first use.)
template <int NC, bool STAGE = false>
__global__ void __launch_bounds__(128) q6r_qb8_kernel(const Jobs J) {
    pdl_wait();
    pdl_trigger();
    const MvJob& b = J.j[0];
    const int row = blockIdx.x * 16 + (threadIdx.x >> 3), lane = threadIdx.x & 7;
    constexpr int K = 1280, G = 8;
    // Stage all NC columns (NC * 40 entries, <= 22.5 KiB at NC=16) once per CTA into shared memory,
    // then broadcast each operand to the 16 rows.
    static_assert(!STAGE || (NC >= 2 && NC <= 16));
    constexpr int entries = STAGE ? NC * (K / 32) : 1;
    __shared__ int4 low[entries], high[entries];
    __shared__ float scale[entries];
    if constexpr (STAGE) {
        for (int i = (int) threadIdx.x; i < entries; i += 128)
            q6r_x<true>(b, i / 40, i % 40, 40, low[i], high[i], scale[i]);
        __syncthreads();
    }
    if (row >= b.n) return;   // whole warps only, n is a multiple of eight
    constexpr int STEP = q6r::d_apart(G);
    const auto o = q6r::row_off(K, G, row & 7, STEP);
    const uint8_t* base = b.w + (size_t) (row & ~7) * q6r::row_bytes(K);
    const Q6rRow w{base + o.qa, base + o.qb, base + o.sc + q6r::sc_lane(lane, STEP), base + o.d};
    // Keep the five steps in a loop for wide batches. On sm_70 a fully
    // unrolled B=10 uses 78 registers and exceeds the 64-register tier.
    float acc[NC], odd[NC];
#pragma unroll (NC <= 8 ? 5 : 1)
    for (int step = 0; step < 5; ++step) {
        const int kb = q6r::qb8_block(step, lane);
        Q6rRaw raw;
        Q6rSub sub;
        q6r_load<STEP>(w, kb, raw);
        q6r_dec(raw, sub);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            int4 xa, xb;
            float xd;
            if constexpr (STAGE) {
                const int i = c * (K / 32) + kb;
                xa = low[i];
                xb = high[i];
                xd = scale[i];
            } else {
                q6r_x<true>(b, c, kb, K / 32, xa, xb, xd);
            }
            const float dot = q6r_dot(sub, xa, xb);
            const float v = __fmaf_rn(xd, dot, step == 1 ? acc[c] : 0.0f);
            if (step <= 1) acc[c] = v;
            if (step == 2) acc[c] = __fadd_rn(acc[c], v);
            if (step == 3) odd[c] = v;
            if (step == 4) acc[c] = __fadd_rn(acc[c], __fadd_rn(odd[c], v));
        }
    }
    // At most eight columns per scatter. Each pair of lanes exchanges the
    // half its peer owns, preserving the original tree for ragged widths.
#pragma unroll
    for (int first = 0; first < NC; first += 8) {
        const int width = min(8, NC - first), count = q6r_pow2(width);
        float v[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) v[c] = c < width ? acc[first + c] : 0.0f;
#pragma unroll
        for (int st = 0; st < 3; ++st) {
            const int mask = 4 >> st, half = count >> (st + 1);
            if (half) {
                const bool up = (lane & mask) != 0;
#pragma unroll
                for (int i = 0; i < half; ++i) {
                    const float send = up ? v[i] : v[i + half], keep = up ? v[i + half] : v[i];
                    v[i] = __fadd_rn(keep, __shfl_xor_sync(0xffffffffu, send, mask, 8));
                }
            } else {
                v[0] = __fadd_rn(v[0], __shfl_xor_sync(0xffffffffu, v[0], mask, 8));
            }
        }
        const int col = lane * count / 8;
        if ((lane & (8 / count - 1)) == 0 && col < width)
            b.y[(first + col) * b.ycs + row] = b.alpha * v[0] + (b.bias ? b.bias[row] : 0.0f);
    }
}

// (TLLX_LIVE_q6r_v5=1|2) q6r_kernel's plane GEMV with two rows a warp, for rows in groups of one or two (K = 4096,
// 5120, 6144; 64 registers, no spill).  When STAGE=true, activations live in shared memory so each column is read on
// demand inside the inner loop (9 regs instead of 9*NC -> NC=2..6 fit in the 64-reg tier without spilling).
// The rows take turns - row 0's step j, row 1's step j, row 0's step j + 1, .. - so one decoded sub-block and the next
// turn's raw one are all a lane holds of the weights.  Each acc[r][c] still takes sub-blocks lane, lane + 32, .. in
// order, one fmaf each, and the 2 NC sums go down q6r_kernel's tree: the same bits.
template <int NC, bool STAGE, int MAX_SB = 192>
__global__ void __launch_bounds__(kThreads, (STAGE && MAX_SB > 32 && NC >= 3) ? 2 : 4) q6r_pair_kernel(const Jobs J) {
    static_assert(NC >= 1 && NC <= 6);
    // This TU already uses 256-thread CTAs. Stage only the current step
    // in mode 2 (6.75 KiB at NC=6), keeping all eight warps as readers.
    constexpr bool stripe = STAGE && MAX_SB == 32;
    static_assert(!stripe || kThreads == 256);
    pdl_wait();
    pdl_trigger();
    const MvJob& b = J.j[blockIdx.y];
    if ((int) blockIdx.x * kWarps * 2 >= b.n) return;
    const int lane = threadIdx.x & 31, row0 = (blockIdx.x * kWarps + (threadIdx.x >> 5)) * 2, nsb = b.k / 32;
    constexpr int entries = STAGE ? (NC * MAX_SB) : 1;
    __shared__ int4 xq[2 * entries];
    __shared__ float scale[entries];
    if constexpr (STAGE && !stripe) {
        const int n = NC * nsb;
        for (int i = threadIdx.x; i < 2 * n; i += kThreads) xq[i] = __ldg(reinterpret_cast<const int4*>(b.xq) + i);
        for (int i = threadIdx.x; i < n; i += kThreads) scale[i] = __ldg(b.xd + i);
        __syncthreads();
    }
    if (!stripe && row0 >= b.n) return;
    const int nr = stripe && row0 >= b.n ? 0 : min(2, b.n - row0);
    // row r's planes: base + the offsets of row 0's + r times each plane's own distance (two rows of one group, or two
    // groups of a row: ld)
    const int G = q6r::group_rows(b.k), ld = (int) q6r::row_bytes(b.k), one = G == 1;
    const uint8_t* base = b.w + (size_t) (stripe && !nr ? 0 : row0) * ld;
    const auto load = [&](int turn, Q6rRaw& r) {
        const int kb = 32 * (turn >> 1) + lane, i = turn & (nr - 1);   // (a lone last row: its own steps twice, once unused)
        r.a = q6r_ldcs4(reinterpret_cast<const uint4*>(base + (i ? (one ? ld : nsb * 16) : 0)) + kb);
        r.b = q6r_ldcs2(reinterpret_cast<const uint2*>(base + G * nsb * 16 + (i ? (one ? ld : nsb * 8) : 0)) + kb);
        r.sc = __ldg(reinterpret_cast<const unsigned short*>(base + G * nsb * 24 + (i ? (one ? ld : nsb * 2) : 0)) + kb);
        r.d = __ldg(reinterpret_cast<const unsigned short*>(base + G * nsb * 26 + (i ? (one ? ld : nsb / 4) : 0)) + (kb >> 3));
    };
    float acc[2][NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[0][c] = acc[1][c] = 0.0f;
    Q6rRaw nxt;
    if (!stripe || nr) load(0, nxt);
#pragma unroll 1
    for (int kb = lane; kb < nsb; kb += 32) {   // (nsb a multiple of 32, can_pair: every lane every step)
        if constexpr (stripe) {
            // Tail warps must help with the copy and reach both barriers.
            if (kb >= 32) __syncthreads();
            const int c = threadIdx.x >> 5;
            if (c < NC)
                q6r_x<true>(b, c, kb, nsb, xq[64 * c + lane], xq[64 * c + 32 + lane], scale[32 * c + lane]);
            __syncthreads();
            if (!nr) continue;
        }
        if constexpr (STAGE || NC >= 3) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const Q6rRaw raw = nxt;
                if (r == 0 || kb + 32 < nsb) load(2 * (kb >> 5) + r + 1, nxt);
                Q6rSub s;
                q6r_dec(raw, s);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    int4 xa, xb;
                    float xd;
                    if constexpr (STAGE) {
                        const int stride = stripe ? 32 : nsb, off = stripe ? lane : kb;
                        xa = xq[2 * c * stride + off];
                        xb = xq[(2 * c + 1) * stride + off];
                        xd = scale[c * stride + off];
                    } else q6r_x<true>(b, c, kb, nsb, xa, xb, xd);
                    acc[r][c] = fmaf(xd, q6r_dot(s, xa, xb), acc[r][c]);
                }
            }
        } else {
            int4 xa[NC], xb[NC];
            float xd[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) q6r_x<true>(b, c, kb, nsb, xa[c], xb[c], xd[c]);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const Q6rRaw raw = nxt;
                if (r == 0 || kb + 32 < nsb) load(2 * (kb >> 5) + r + 1, nxt);
                Q6rSub s;
                q6r_dec(raw, s);
#pragma unroll
                for (int c = 0; c < NC; ++c) acc[r][c] = fmaf(xd[c], q6r_dot(s, xa[c], xb[c]), acc[r][c]);
            }
        }
    }
    constexpr int NCP = q6r_pow2(NC), M = 2 * NCP;
    float v[M];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int c = 0; c < NCP; ++c) v[r * NCP + c] = c < NC ? acc[r][c < NC ? c : 0] : 0.0f;
    int idx = 0;
#pragma unroll
    for (int st = 0; st < 5; ++st) {
        const int mask = 16 >> st, cnt = M >> st;
        if (cnt >= 2) {
            const int half = cnt / 2;
            const bool up = (lane & mask) != 0;
#pragma unroll
            for (int i = 0; i < half; ++i) {
                const float send = up ? v[i] : v[i + half], keep = up ? v[i + half] : v[i];
                v[i] = keep + __shfl_xor_sync(0xffffffffu, send, mask);
            }
            if (up) idx += half;
        } else {
            v[0] = v[0] + __shfl_xor_sync(0xffffffffu, v[0], mask);
        }
    }
    const int r = idx / NCP, c = idx % NCP;
    if ((lane & (32 / M - 1)) == 0 && r < nr && c < NC)
        b.y[c * b.ycs + row0 + r] = b.alpha * v[0] + (b.bias != nullptr ? b.bias[row0 + r] : 0.0f);
}

// mv_kernel's shape on the repacked layout: a warp a row, warp_sum (TLLX_LIVE_q6k_repack=0; 9..16 columns)
template <int NC, int STEP = 2>
__global__ void __launch_bounds__(kThreads) q6r_simple_kernel(const Jobs J) {
    pdl_wait();
    pdl_trigger();
    const MvJob& b = J.j[blockIdx.y];
    const int row = blockIdx.x * kWarps + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= b.n) return;
    const Q6rRow w = q6r_row<STEP>(b, row);
    const int nsb = b.k / 32;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    for (int kb = lane; kb < nsb; kb += 32) {
        Q6rRaw raw;
        q6r_load<STEP>(w, kb, raw);
        Q6rSub s;
        q6r_dec(raw, s);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < b.ncol) {
                int4 xa, xb;
                float xd;
                q6r_x(b, c, kb, nsb, xa, xb, xd);
                acc[c] = fmaf(xd, q6r_dot(s, xa, xb), acc[c]);
            }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (c < b.ncol) {
            const float v = warp_sum(acc[c]);
            if (lane == 0) b.y[c * b.ycs + row] = b.alpha * v + (b.bias != nullptr ? b.bias[row] : 0.0f);
        }
}

// FP16 rows of the repacked matrix (f16_rows): deq8<kQ6_K>'s values, d * scale first, each product rounded
template <int STEP>
__global__ void __launch_bounds__(kThreads) q6r_f16_rows_kernel(const uint8_t* __restrict__ w, int k, int n,
                                                                 uint16_t* __restrict__ dst, int ldd) {
    pdl_wait();
    pdl_trigger();
    const int nq = k / 8;
    const size_t ld = q6r::row_bytes(k);
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < (long long) n * nq;
         i += (long long) gridDim.x * blockDim.x) {
        const int r = (int) (i / nq), q = (int) (i % nq), kb = q >> 2, p = q & 3;
        const q6r::RowOff o = q6r::row_at(k, r, ld, STEP);
        const uint4 a = *reinterpret_cast<const uint4*>(w + o.qa + (size_t) kb * 16);
        const uint2 bq = *reinterpret_cast<const uint2*>(w + o.qb + (size_t) kb * 8);
        uint32_t qw[8];
        q6r::q6r_words(a.x, a.y, a.z, a.w, bq.x, bq.y, qw);
        const int sc = (int) (int8_t) w[o.sc + q6r::sc_step(kb, STEP) + (p >> 1)];
        const float dl = __fmul_rn(h2f(w + o.d + q6r::d_step(kb, STEP)), (float) sc);
        union {
            uint4 v;
            uint16_t h[8];
        } u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int qv = ((int) (int8_t) (uint8_t) (qw[2 * p + (j >> 2)] >> (8 * (j & 3)))) >> 2;   // (4 q >> 2: q)
            u.h[j] = __half_as_ushort(__float2half_rn(__fmul_rn(dl, (float) qv)));
        }
        *reinterpret_cast<uint4*>(dst + (size_t) r * ldd + (size_t) q * 8) = u.v;
    }
}

// A warp expands one 256-value block. For each 32 values three lanes fetch
// the three code pairs. The fourth reuses the last pair and gathers the
// other two pairs' low bits. No runtime indexing into an eight-word array.
template <int STEP>
__global__ void __launch_bounds__(160) q6r_f16_warp_kernel(const uint8_t* __restrict__ w, int k, int group,
                                                           uint16_t* __restrict__ dst, int ldd) {
    pdl_wait();
    pdl_trigger();
    const int r = blockIdx.x, q = blockIdx.y * blockDim.x + threadIdx.x;
    if (q >= k / 8) return;   // whole warps only, k is a multiple of 256
    const int kb = q >> 2, p = q & 3, i = r & (group - 1);
    const auto o = q6r::row_off(k, group, i, STEP);
    const uint8_t* base = w + (size_t) (r - i) * q6r::row_bytes(k);
    const uint2* a = reinterpret_cast<const uint2*>(base + o.qa) + 2 * kb;
    const uint2* b = reinterpret_cast<const uint2*>(base + o.qb) + kb;
    const uint2 pair = __ldg(p < 2 ? a + p : b);
    const uint32_t w0 = __shfl_sync(0xffffffffu, pair.x, 0, 4);
    const uint32_t w1 = __shfl_sync(0xffffffffu, pair.y, 0, 4);
    const uint32_t w2 = __shfl_sync(0xffffffffu, pair.x, 1, 4);
    const uint32_t w3 = __shfl_sync(0xffffffffu, pair.y, 1, 4);
    uint32_t lo, hi;
    q6r::f16_words(p, pair.x, pair.y, w0, w1, w2, w3, lo, hi);
    const int sc = (int8_t) base[o.sc + q6r::sc_step(kb, STEP) + (p >> 1)];
    const float dl = __fmul_rn(h2f(base + o.d + q6r::d_step(kb, STEP)), (float) sc);
    union { uint4 v; uint16_t h[8]; } out;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int v = (int) (int8_t) ((j < 4 ? lo : hi) >> (8 * (j & 3))) >> 2;
        out.h[j] = __half_as_ushort(__float2half_rn(__fmul_rn(dl, (float) v)));
    }
    *reinterpret_cast<uint4*>(dst + (size_t) r * ldd + q * 8) = out.v;
}

// a launch of repacked jobs of one STEP
template <int STEP>
static bool q6r_mv_at(const Jobs& J, int nj, int max_n, int max_c, cudaStream_t s, bool planes) {
    const dim3 g1((unsigned) ((max_n + kWarps - 1) / kWarps), (unsigned) nj);
    if (planes) {
        const bool wide = q6r::wide_stage.load(std::memory_order_relaxed) != 0;
        const bool triplet = max_c == 3 && q6r::triplet.on() && q6r::can_triplet(J.j, nj);
        const bool staged = (q6r::stage_all.on() && q6r::can_stage(J.j, nj, max_c, wide)) || triplet;
        if (STEP == 16 && q6r::qb8.on() && q6r::can_qb8(nj, J.j[0].k, max_n, max_c)) {
            const dim3 grid((unsigned) ((max_n + 15) / 16));
            if ((staged || (wide && q6r::stage_all.on())) && max_c >= 2 && max_c <= (wide ? 16 : 8)) {
#define QB8S_(N) case N: pdl_launch(q6r_qb8_kernel<N, true>, grid, 128, 0, s, J); break
                switch (max_c) {
                    QB8S_(2); QB8S_(3); QB8S_(4); QB8S_(5); QB8S_(6); QB8S_(7); QB8S_(8);
                    QB8S_(9); QB8S_(10); QB8S_(11); QB8S_(12); QB8S_(13); QB8S_(14); QB8S_(15); QB8S_(16);
                    default: break;
                }
#undef QB8S_
                return true;
            }
#define QB8_(N) case N: pdl_launch(q6r_qb8_kernel<N>, grid, 128, 0, s, J); break
            switch (max_c) {
                QB8_(1); QB8_(2); QB8_(3); QB8_(4); QB8_(5); QB8_(6); QB8_(7); QB8_(8);
                QB8_(9); QB8_(10); QB8_(11); QB8_(12); QB8_(13); QB8_(14); QB8_(15); QB8_(16);
                default: return false;
            }
#undef QB8_
            return true;
        }
        const int v5m = q6r::v5.load(std::memory_order_relaxed);
        const int occ = max_c >= 3 && max_c <= 6 ? q6r::occ_mode.load(std::memory_order_relaxed) : 0;
        if (STEP == 2 && (v5m > 0 || occ)) {
            const dim3 g2((unsigned) ((max_n + kWarps * 2 - 1) / (kWarps * 2)), (unsigned) nj);
            if (occ && q6r::can_pair(J.j, nj, max_c, true)) {
#define Q6O_(N) case N:                                                                              \
    if (occ == 1) pdl_launch(q6r_pair_kernel<N, false>, g2, kThreads, 0, s, J);                       \
    else pdl_launch(q6r_pair_kernel<N, true, 32>, g2, kThreads, 0, s, J);                              \
    break
                switch (max_c) {
                    Q6O_(3); Q6O_(4); Q6O_(5); Q6O_(6);
                    default: return false;
                }
#undef Q6O_
                return true;
            }
            int max_k = 0;
            for (int i = 0; i < nj; ++i) max_k = std::max(max_k, J.j[i].k);
            const bool k4 = max_k <= 4096;
            if (v5m >= 2 && staged && q6r::can_pair(J.j, nj, max_c, true)) {
#define Q6PAIR_(N) case N:                                                                                        \
    if (k4) { iq_max_shared<q6r_pair_kernel<N, true, 128>>(s); pdl_launch(q6r_pair_kernel<N, true, 128>, g2, kThreads, 0, s, J); } \
    else    { iq_max_shared<q6r_pair_kernel<N, true, 192>>(s); pdl_launch(q6r_pair_kernel<N, true, 192>, g2, kThreads, 0, s, J); } \
    break
                switch (max_c) {
                    Q6PAIR_(2); Q6PAIR_(3); Q6PAIR_(4); Q6PAIR_(5); Q6PAIR_(6);
                    default: break;
                }
#undef Q6PAIR_
                return true;
            }
            if (q6r::can_pair(J.j, nj, max_c, false)) {
                if (staged) {
                    if (k4) { iq_max_shared<q6r_pair_kernel<2, true, 128>>(s); pdl_launch(q6r_pair_kernel<2, true, 128>, g2, kThreads, 0, s, J); }
                    else    { iq_max_shared<q6r_pair_kernel<2, true, 192>>(s); pdl_launch(q6r_pair_kernel<2, true, 192>, g2, kThreads, 0, s, J); }
                } else pdl_launch(q6r_pair_kernel<2, false>, g2, kThreads, 0, s, J);
                return true;
            }
        }
        const int ps_cap = (wide && q6r::cap_stage.load(std::memory_order_relaxed) == 0) ? 12 : 8;
        if (staged && max_c >= 2 && max_c <= ps_cap) {
#define Q6PS_(N)                                                                                                  \
    case N: {                                                                                                     \
        constexpr size_t kDyn = (size_t) q6r::stage_entries(N) * 36 > 48 * 1024 ? (size_t) q6r::stage_entries(N) * 36 : 0; \
        if constexpr (kDyn > 0) iq_dyn_shared<q6r_kernel<N, 1, false, true, true, STEP>>(kDyn, s);                \
        else iq_max_shared<q6r_kernel<N, 1, false, true, true, STEP>>(s);                                         \
        pdl_launch(q6r_kernel<N, 1, false, true, true, STEP>, g1, kThreads, kDyn, s, J);                          \
        break;                                                                                                    \
    }
            switch (max_c) {
                Q6PS_(2); Q6PS_(3); Q6PS_(4); Q6PS_(5); Q6PS_(6); Q6PS_(7); Q6PS_(8);
                Q6PS_(9); Q6PS_(10); Q6PS_(11); Q6PS_(12);
                default: break;
            }
#undef Q6PS_
            return true;
        }
        // All jobs have the same NC. Keep the production R=1 chain even
        // for K=1280 and for the wider half of a three-conversation split.
#define Q6P_(N) case N: pdl_launch(q6r_kernel<N, 1, false, true, false, STEP>, g1, kThreads, 0, s, J); break
        switch (max_c) {
            Q6P_(1); Q6P_(2); Q6P_(3); Q6P_(4); Q6P_(5); Q6P_(6); Q6P_(7); Q6P_(8);
            Q6P_(9); Q6P_(10); Q6P_(11); Q6P_(12); Q6P_(13); Q6P_(14); Q6P_(15); Q6P_(16);
            default: return false;
        }
#undef Q6P_
        return true;
    }
    // A mixed batch can still have ordinary (non-planar) Q8 inputs.
    // Keep its per-job ncol guards and use the exact-width R=1 chain.
    if ((max_c == 12 || max_c == 13) && q6r::allow_ncol12.load(std::memory_order_relaxed) && q6r_fast()) {
        if (max_c == 12) pdl_launch(q6r_kernel<12, 1, false, false, false, STEP>, g1, kThreads, 0, s, J);
        else pdl_launch(q6r_kernel<13, 1, false, false, false, STEP>, g1, kThreads, 0, s, J);
        return true;
    }
    if (max_c > 8 || !q6r_fast()) {
#define Q6S_(N) pdl_launch(q6r_simple_kernel<N, STEP>, g1, kThreads, 0, s, J)
        if (max_c <= 1) Q6S_(1);
        else if (max_c <= 2) Q6S_(2);
        else if (max_c <= 4) Q6S_(4);
        else if (max_c <= 8) Q6S_(8);
        else Q6S_(16);
#undef Q6S_
        return true;
    }
    // a tail of 8 (16) sub-blocks in every job: 4 (2) rows a warp, the tails in one step
    int tail = -1;
    for (int i = 0; i < nj; ++i) {
        const int t = (J.j[i].k / 32) % 32;
        tail = tail < 0 || tail == t ? t : 99;
    }
    const bool T = (tail == 8 || tail == 16) && q6r_tail();
    const int R = !T ? q6r_rows() : tail == 8 ? 4 : 2;
    const dim3 g((unsigned) ((max_n + kWarps * R - 1) / (kWarps * R)), (unsigned) nj);
#define Q6R_(N)                                                                           \
    case N:                                                                               \
        if (T && R == 4) pdl_launch(q6r_kernel<N, 4, true, false, false, STEP>, g, kThreads, 0, s, J);       \
        else if (T) pdl_launch(q6r_kernel<N, 2, true, false, false, STEP>, g, kThreads, 0, s, J);            \
        else if (R == 4) pdl_launch(q6r_kernel<N, 4, false, false, false, STEP>, g, kThreads, 0, s, J);      \
        else if (R == 1) pdl_launch(q6r_kernel<N, 1, false, false, false, STEP>, g, kThreads, 0, s, J);      \
        else pdl_launch(q6r_kernel<N, 2, false, false, false, STEP>, g, kThreads, 0, s, J);                  \
        break;
    switch (max_c) {
        Q6R_(1) Q6R_(2) Q6R_(3) Q6R_(4) Q6R_(5) Q6R_(6) Q6R_(7) Q6R_(8)
        default: return false;
    }
#undef Q6R_
    return true;
}
#if !defined(MAYA_USE_HIP) && !defined(DS4_CUDA_CPU)
__device__ __forceinline__ __half2 q6r_half_bits(uint32_t bits) {
    return __halves2half2(__ushort_as_half((unsigned short) bits), __ushort_as_half((unsigned short) (bits >> 16)));
}

__device__ __forceinline__ void q6r_store4(__half* dst, uint32_t w, __half2 scale) {
    const uint32_t u = q6r::biased_codes(w);
    const __half2 bias = __float2half2_rn(1056.0f);
    const __half2 a = __hsub2(q6r_half_bits(q6r::biased_halves<0>(u)), bias);
    const __half2 b = __hsub2(q6r_half_bits(q6r::biased_halves<1>(u)), bias);
    reinterpret_cast<__half2*>(dst)[0] = __hmul2(a, scale);
    reinterpret_cast<__half2*>(dst)[1] = __hmul2(b, scale);
}
#endif

// (Wave 9C/20, TLLX_LIVE_q6r_wmma) Volta sm_70 FP16 Tensor Core WMMA m16n16k16 for Q6_K_R directly from F32 xf.
// Keep static shared memory below Volta's 48 KiB limit even during first graph capture.
// MT=1: four warps (41.25 KiB). MT=2/3: two warps (33/41.25 KiB).
template <int MT> constexpr int q6r_wmma_warps = MT == 1 ? 4 : 2;
// Single HBM2 weight unpack into sW per 256-value superblock, reused across all MT x 16 token columns (0 B spills).
template <int STEP, bool FAST = false, int MT = 1>
__global__ void __launch_bounds__(32 * q6r_wmma_warps<MT>, 2) q6r_wmma_kernel(const Jobs J) {
#if !defined(MAYA_USE_HIP) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
    pdl_wait();
    pdl_trigger();
    const MvJob& b = J.j[blockIdx.y];
    constexpr int warps = q6r_wmma_warps<MT>;
    const int row0_blk = (int) blockIdx.x * warps * 16;
    if (row0_blk >= b.n) return;
    constexpr int kLd = 264;
    __shared__ __align__(32) __half sX[MT * 16 * kLd];
    __shared__ __align__(32) __half sW[warps * 16 * kLd];
    static_assert(sizeof(sX) + sizeof(sW) <= 48 * 1024);
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row0 = row0_blk + warp * 16;
    const int nc = b.ncol, nb = b.k / 256, G = q6r::group_rows(b.k);
    const size_t ld = b.ld;
    for (int c = nc; c < MT * 16; ++c)
        for (int j = tid; j < 256; j += warps * 32) sX[c * kLd + j] = __float2half_rn(0.0f);
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> acc[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) nvcuda::wmma::fill_fragment(acc[mt], 0.0f);
    const int r_in_4 = lane >> 3, kb_loc = lane & 7;
#pragma unroll 1
    for (int bi = 0; bi < nb; ++bi) {
        const int k0 = bi * 256;
        for (int idx = tid; idx < nc * 256; idx += warps * 32) {
            const int c = idx >> 8, j = idx & 255;
            const float xv = __ldg(b.xf + (size_t) c * b.xf_cs + (size_t) (k0 + j));
            sX[c * kLd + j] = __float2half_rn(fminf(fmaxf(xv, -65504.0f), 65504.0f));
        }
        __syncthreads();
        if (row0 < b.n) {
            __half* const myW = sW + warp * 16 * kLd;
            const int kb = bi * 8 + kb_loc;
#pragma unroll
            for (int rg = 0; rg < 4; ++rg) {
                const int r_loc = rg * 4 + r_in_4;
                const int r = min(row0 + r_loc, b.n - 1);
                const int gi = r & (G - 1);
                const auto o = q6r::row_off(b.k, G, gi, STEP);
                const uint8_t* const base = b.w + (size_t) (r - gi) * ld;
                const uint4 qa = q6r_ldcs4(reinterpret_cast<const uint4*>(base + o.qa) + kb);
                const uint2 qb = q6r_ldcs2(reinterpret_cast<const uint2*>(base + o.qb) + kb);
                const uint32_t sc = __ldg(reinterpret_cast<const unsigned short*>(base + o.sc + q6r::sc_lane(kb_loc, STEP)) +
                                          kb * (STEP / 2));
                const uint32_t db = __ldg(reinterpret_cast<const unsigned short*>(base + o.d) + bi * (STEP / 2));
                uint32_t qw[8];
                q6r::q6r_words(qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qw);
                __half* const dst = myW + r_loc * kLd + kb_loc * 32;
                if constexpr (FAST) {
#if !defined(DS4_CUDA_CPU)
                    const __half2 scales = __hsub2(q6r_half_bits(q6r::biased_halves<0>(sc ^ 0x8080u)),
                                                   __float2half2_rn(1152.0f));
                    const __half2 dl = __hmul2(__half2half2(__ushort_as_half((unsigned short) db)), scales);
#pragma unroll
                    for (int p = 0; p < 8; ++p)
                        q6r_store4(dst + p * 4, qw[p], p < 4 ? __low2half2(dl) : __high2half2(dl));
#endif
                } else {
                    const float d4 = __fmul_rn(__half2float(__ushort_as_half((unsigned short) db)), 0.25f);
                    const float dl0 = __fmul_rn(d4, (float) (int) (int8_t) (sc & 0xffu));
                    const float dl1 = __fmul_rn(d4, (float) (int) (int8_t) (sc >> 8));
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const float dl = p < 2 ? dl0 : dl1;
                        const uint32_t wlo = qw[2 * p], whi = qw[2 * p + 1];
                        union {
                            uint4 v;
                            __half2 h[4];
                        } out8;
                        out8.h[0] = __floats2half2_rn(dl * (float) (int) (int8_t) (wlo & 0xffu),
                                                      dl * (float) (int) (int8_t) ((wlo >> 8) & 0xffu));
                        out8.h[1] = __floats2half2_rn(dl * (float) (int) (int8_t) ((wlo >> 16) & 0xffu),
                                                      dl * (float) (int) (int8_t) (wlo >> 24));
                        out8.h[2] = __floats2half2_rn(dl * (float) (int) (int8_t) (whi & 0xffu),
                                                      dl * (float) (int) (int8_t) ((whi >> 8) & 0xffu));
                        out8.h[3] = __floats2half2_rn(dl * (float) (int) (int8_t) ((whi >> 16) & 0xffu),
                                                      dl * (float) (int) (int8_t) (whi >> 24));
                        *reinterpret_cast<uint4*>(dst + p * 8) = out8.v;
                    }
                }
            }
            __syncwarp();
#pragma unroll 4
            for (int kk = 0; kk < 256; kk += 16) {
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa;
                nvcuda::wmma::load_matrix_sync(fa, myW + kk, kLd);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> fb;
                    nvcuda::wmma::load_matrix_sync(fb, sX + mt * 16 * kLd + kk, kLd);
                    nvcuda::wmma::mma_sync(acc[mt], fa, fb, acc[mt]);
                }
            }
        }
        __syncthreads();
    }
    if (row0 < b.n) {
        float* const out_s = reinterpret_cast<float*>(sW) + warp * 256;
        const int nr = min(16, b.n - row0);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            nvcuda::wmma::store_matrix_sync(out_s, acc[mt], 16, nvcuda::wmma::mem_row_major);
            __syncwarp();
            for (int idx = lane; idx < nr * 16; idx += 32) {
                const int r = idx >> 4, c = mt * 16 + (idx & 15);
                if (c < nc)
                    b.y[(size_t) c * b.ycs + row0 + r] = b.alpha * out_s[idx] + (b.bias != nullptr ? b.bias[row0 + r] : 0.0f);
            }
            __syncwarp();
        }
    }
#else
    (void) J;
#endif
}

template <int STEP, int MT>
static bool q6r_mv_wmma_mt(const Jobs& J, int nj, int max_n, cudaStream_t s) {
    constexpr int rows = 16 * q6r_wmma_warps<MT>;
    const dim3 grid((unsigned) ((max_n + rows - 1) / rows), (unsigned) nj);
#if !defined(MAYA_USE_HIP) && !defined(DS4_CUDA_CPU)
    bool fast = q6r::wmma_fast.load(std::memory_order_relaxed) != 0;
    for (int j = 0; fast && j < nj; ++j) fast = J.j[j].ncol >= 8 && J.j[j].ncol <= 48;
    if (fast) {
        iq_max_shared<q6r_wmma_kernel<STEP, true, MT>>(s);
        pdl_launch(q6r_wmma_kernel<STEP, true, MT>, grid, rows * 2, 0, s, J);
        return true;
    }
#endif
    iq_max_shared<q6r_wmma_kernel<STEP, false, MT>>(s);
    pdl_launch(q6r_wmma_kernel<STEP, false, MT>, grid, rows * 2, 0, s, J);
    return true;
}

template <int STEP>
static bool q6r_mv_wmma_at(const Jobs& J, int nj, int max_n, cudaStream_t s) {
    int max_c = 1;
    for (int j = 0; j < nj; ++j) max_c = std::max(max_c, J.j[j].ncol);
    if (max_c <= 16) return q6r_mv_wmma_mt<STEP, 1>(J, nj, max_n, s);
    if (max_c <= 32) return q6r_mv_wmma_mt<STEP, 2>(J, nj, max_n, s);
    return q6r_mv_wmma_mt<STEP, 3>(J, nj, max_n, s);
}

static bool q6r_mv_wmma(const Jobs& J, int nj, int max_n, cudaStream_t s) {
    const auto by_block = [&](int i) { return q6r::d_apart(q6r::group_rows(J.j[i].k)) == 16; };
    int blocks = 0;
    for (int i = 0; i < nj; ++i) {
        const auto& b = J.j[i];
        if (((uintptr_t) b.w & 15) || b.k % 256 != 0 || b.ld != q6r::row_bytes(b.k) || b.ncol < 1 || b.ncol > 48 ||
            b.xf == nullptr)
            return false;
        blocks += by_block(i);
    }
    if (blocks == 0) return q6r_mv_wmma_at<2>(J, nj, max_n, s);
    if (blocks == nj) return q6r_mv_wmma_at<16>(J, nj, max_n, s);
    Jobs of[2];
    int n[2] = {0, 0}, mn[2] = {0, 0};
    for (int i = 0; i < nj; ++i) {
        const int g = by_block(i);
        of[g].j[n[g]++] = J.j[i];
        mn[g] = std::max(mn[g], J.j[i].n);
    }
    return q6r_mv_wmma_at<2>(of[0], n[0], mn[0], s) && q6r_mv_wmma_at<16>(of[1], n[1], mn[1], s);
}

// the repacked jobs (every job's w 16-byte aligned, rows whole groups from w: the loader's views)
static bool q6r_mv(const Jobs& J, int nj, int max_n, int max_c, cudaStream_t s, bool planes = false) {
    const auto by_block = [&](int i) { return q6r::d_apart(q6r::group_rows(J.j[i].k)) == 16; };
    int blocks = 0;
    for (int i = 0; i < nj; ++i) {
        const auto& b = J.j[i];
        if (((uintptr_t) b.w & 15) || b.k % 256 != 0 || b.ld != q6r::row_bytes(b.k) || b.ncol < 1 || b.ncol > 16 ||
            ((uintptr_t) b.xq & 15) || ((uintptr_t) b.xd & 3))
            return false;
        blocks += by_block(i);
    }
    if (blocks == 0) return q6r_mv_at<2>(J, nj, max_n, max_c, s, planes);
    if (blocks == nj) return q6r_mv_at<16>(J, nj, max_n, max_c, s, planes);
    Jobs of[2];   // (both kinds in one call: a launch each)
    int n[2] = {0, 0};
    for (int i = 0; i < nj; ++i) of[by_block(i)].j[n[by_block(i)]++] = J.j[i];
    return q6r_mv_at<2>(of[0], n[0], max_n, max_c, s, planes) && q6r_mv_at<16>(of[1], n[1], max_n, max_c, s, planes);
}

// (TLLX_LIVE_q6r_v5=1|2, TLLX_LIVE_dense_q6r_cap=1) q6r_pair_kernel and unstaged q6r_kernel against staged
// q6r_kernel on GPU `dev` (s: its idle stream): random matrices of the model's shapes, NC=2 (staged & not),
// NC=3..6 (staged, L1, striped), and NC=9..12 (STAGE=true vs STAGE=false cap), bit for bit.  No window may run meanwhile
[[maybe_unused]] static bool q6r_v5_twins(int dev, cudaStream_t s, std::string& err) {
    const check::OnDevice on(dev);
    struct Shape { int k, jobs, rows; };
    const Shape shapes[] = {{5120, 2, 40}, {4096, 4, 17}, {6144, 1, 16}};
    const int ncs[] = {2, 3, 4, 5, 6};
    const int was_occ = q6r::occ_mode.load();
    const int was_v5 = q6r::v5.load(), was_stage = q6r::stage_all.live.load();
    const int was_wide = q6r::wide_stage.load(), was_cap = q6r::cap_stage.load();
    if (!on.ok) err = "no device";
    q6r::wide_stage.store(0);
    q6r::cap_stage.store(0);
    for (int nc : ncs) {
        for (const Shape& c : shapes) {
            if (!err.empty()) break;
            if (nc > 3 && nc * (c.k / 32) > q6r::stage_entries(nc)) continue;   // (e.g. K=6144 at NC=4..6 exceeds stage cap)
            check::Twins t(s);
            const size_t one = (size_t) c.rows * q6r::row_bytes(c.k), ny = (size_t) c.jobs * nc * c.rows;
            std::vector<uint8_t> m(c.jobs * one);
            for (size_t i = 0; i < m.size(); ++i) m[i] = (uint8_t) t.bits();
            for (size_t i = 209; i < m.size(); i += q6r::kBlockBytes) m[i] = (uint8_t) ((m[i] & 0x83) | 0x1c);   // (d finite)
            if (!q6r::repack_matrix(m.data(), c.jobs * c.rows, c.k)) err = "the layout refused";
            size_t at = 0;
            const int w = t.add<uint8_t>(m.size(), false, [&] { return m[at++]; });
            const int xq = t.add<uint8_t>((size_t) c.jobs * nc * c.k, false, [&] { return (uint8_t) t.bits(); });
            const int xd = t.floats((size_t) c.jobs * nc * c.k / 32, 0.01f), bias = t.floats((size_t) c.rows, 1.0f);
            const int ns = nc == 2 ? 2 : 3;   // v5, L1, striped
            const int y = t.floats((size_t) ns * ny, 0.0f, true);
            for (int k = 0; k < 2 && t.ok(); ++k)
                for (int si = 0; si < ns; ++si) {
                    const int staged = nc == 2 ? si : 1;
                    q6r::occ_mode.store(k && nc >= 3 ? si : 0);
                    Jobs J{};
                    for (int j = 0; j < c.jobs; ++j) {
                        MvJob& b = J.j[j];
                        b.w = t.at<uint8_t>(w, k) + j * one, b.ld = q6r::row_bytes(c.k), b.type = kQ6_KR;
                        b.k = c.k, b.n = c.rows, b.ncol = nc;
                        b.xq = t.at<int8_t>(xq, k) + (size_t) j * nc * c.k, b.xd = t.at<float>(xd, k) + (size_t) j * nc * c.k / 32;
                        b.y = t.at<float>(y, k) + (size_t) si * ny + (size_t) j * nc * c.rows, b.ycs = (size_t) c.rows;
                        if (j & 1) b.bias = t.at<float>(bias, k), b.alpha = 0.70710677f;
                    }
                    q6r::v5.store(k ? (nc == 2 ? 1 : 2) : 0), q6r::stage_all.live.store(staged);
                    if (!q6r_mv(J, c.jobs, c.rows, nc, s, true)) err = "a launch was refused";
                }
            if (err.empty() && !t.same()) err = t.ok() ? "other bits" : "no memory, or a call failed";
            if (!err.empty()) err = "K " + std::to_string(c.k) + " NC " + std::to_string(nc) + ": " + err;
        }
    }
    // (TLLX_LIVE_dense_q6r_cap=1) Q6PS_ (STAGE=true, cap_stage=0) vs Q6P_ (STAGE=false, cap_stage=1)
    // for NC=9..12 at K=5120 and K=4096, bit for bit.
    int optin = 96 * 1024;
#if !defined(MAYA_USE_HIP) && !defined(DS4_CUDA_CPU)
    if (err.empty() && cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess)
        optin = 48 * 1024;
#endif
    const Shape cap_shapes[] = {{5120, 2, 40}, {4096, 4, 17}};
    const int cap_ncs[] = {9, 10, 11, 12};
    for (int nc : cap_ncs) {
        if (!err.empty()) break;
        if ((size_t) q6r::stage_entries(nc) * 36 > (size_t) optin) continue;
        for (const Shape& c : cap_shapes) {
            if (!err.empty()) break;
            check::Twins t(s);
            const size_t one = (size_t) c.rows * q6r::row_bytes(c.k), ny = (size_t) c.jobs * nc * c.rows;
            std::vector<uint8_t> m(c.jobs * one);
            for (size_t i = 0; i < m.size(); ++i) m[i] = (uint8_t) t.bits();
            for (size_t i = 209; i < m.size(); i += q6r::kBlockBytes) m[i] = (uint8_t) ((m[i] & 0x83) | 0x1c);
            if (!q6r::repack_matrix(m.data(), c.jobs * c.rows, c.k)) err = "the layout refused";
            size_t at = 0;
            const int w = t.add<uint8_t>(m.size(), false, [&] { return m[at++]; });
            const int xq = t.add<uint8_t>((size_t) c.jobs * nc * c.k, false, [&] { return (uint8_t) t.bits(); });
            const int xd = t.floats((size_t) c.jobs * nc * c.k / 32, 0.01f), bias = t.floats((size_t) c.rows, 1.0f);
            const int y = t.floats(ny, 0.0f, true);
            for (int k = 0; k < 2 && t.ok(); ++k) {
                Jobs J{};
                for (int j = 0; j < c.jobs; ++j) {
                    MvJob& b = J.j[j];
                    b.w = t.at<uint8_t>(w, k) + j * one, b.ld = q6r::row_bytes(c.k), b.type = kQ6_KR;
                    b.k = c.k, b.n = c.rows, b.ncol = nc;
                    b.xq = t.at<int8_t>(xq, k) + (size_t) j * nc * c.k, b.xd = t.at<float>(xd, k) + (size_t) j * nc * c.k / 32;
                    b.y = t.at<float>(y, k) + (size_t) j * nc * c.rows, b.ycs = (size_t) c.rows;
                    if (j & 1) b.bias = t.at<float>(bias, k), b.alpha = 0.70710677f;
                }
                q6r::v5.store(0);
                q6r::stage_all.live.store(1);
                q6r::wide_stage.store(1);
                q6r::cap_stage.store(k);
                if (!q6r_mv(J, c.jobs, c.rows, nc, s, true)) err = "a launch was refused";
            }
            if (err.empty() && !t.same()) err = t.ok() ? "other bits" : "no memory, or a call failed";
            if (!err.empty()) err = "cap K " + std::to_string(c.k) + " NC " + std::to_string(nc) + ": " + err;
        }
    }
    q6r::occ_mode.store(was_occ);
    q6r::v5.store(was_v5), q6r::stage_all.live.store(was_stage);
    q6r::wide_stage.store(was_wide), q6r::cap_stage.store(was_cap);
    if (!err.empty()) err = "CUDA" + std::to_string(dev) + ", " + err;
    return err.empty();
}
#endif
