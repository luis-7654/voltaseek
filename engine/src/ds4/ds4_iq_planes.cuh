// src/ds4/ds4_iq_planes.cuh - the token / window experts of the matrices VRAM holds in planes (MAYA_DS4_IQ_REPACK,
// ds4_iq_repack.hpp).  Included inside ds4_iq.cu's anonymous namespace, after gate_up_kernel and down_kernel.
//
// Their sums bit for bit: a row's sub-blocks kb = L, L + 32, .. (gate, up) or L, L + 16, .. (down) stay lane L's chain of
// FMAs, the chains are added in the same tree - here in the PAIR forms' split, two chains a lane, two or four rows a warp
// (a gate and up in passes of four entries: one, a row a warp).
// A sub-block's dot is one real number rounded once, however its exact parts are put together.  A warp of these kernels
// spends its time on integer instructions first, then on the one pipe to L1 and shared memory.  So:
//   * a sub-block's weights are 3 loads (IQ1_S_R) or 2 (IQ2_XXS_R) side by side in a warp, not 4 or 5 of 16 bits, and a
//     lane's lie a constant apart (Lane): an offset is one multiplication, the same for the gate and the up;
//   * an entry's activations are read once for the gate and the up, whose decoded sub-blocks are held together;
//   * IQ1_S's values are 8 n - 8 +- 1, n a nibble of a grid word.  The words go into the dot masked, 16 n where n lies in
//     the high nibbles; the rest is the sum of the sub-block's activations times -8 +- 1, which a block writes down for
//     its entries (sums) and the dot starts from.  The codes took 32 instructions a sub-block, the masks take 8;
//   * IQ2_XXS's grid lies in shared memory 16 times, copy c the one of lanes c and c + 16 and in two banks of its own: a
//     lookup takes 2 cycles, where one table's 32 random ones took 4.4 (4 copies would take 4.3).  Its sign masks lie
//     there 8 times.  40 KB, so its blocks have 512 threads: two of them fill a multiprocessor's shared memory at 64
//     registers a thread;
//   * the scale goes into d once, not into every entry's dot.
// Up to 4 entries an expert a pass, a group of more in several.  iqr::takes says which shapes.

constexpr int kGuSubs = 8192 / 32, kDnSubs = 2048 / 32;   // a row's sub-blocks at most

template <class V>
__device__ __forceinline__ V plane_load(const V* p) {
#if defined(__CUDACC__) && !defined(MAYA_USE_HIP)
    return __ldcs(p);
#else
    return __ldg(p);
#endif
}

// where a lane's sub-blocks lie in a group of 8 rows: kb & 7 is the lane's own, so an offset is a start and a constant times
// kb.  S: QS's bytes a sub-block, 4 in rows of 8 blocks or more, 32 in shorter ones (iqr::Place)
template <int T, int S>
struct Lane {
    int q, h, d;
    __device__ __forceinline__ Lane(int row, int lane, int nb) {
        const int o = (row & (iqr::kRows - 1)) * (S == 4 ? 32 * nb : 32), ib = lane & 7;
        q = o + (4 - S) * ib;
        h = T == kIQ2_XSR ? iqr::sc_at(nb) + o / 4 + (1 - S / 4) * ib
          : T == kIQ2_SR  ? iqr::sc_at(nb) + o / 2 + (2 - S / 2) * ib
                          : iqr::qh_at(nb) + o / 2 + (2 - S / 2) * ib;
        d = iqr::d_at(T, nb) + o / 16;
    }
    // sub-block kb of the matrix whose group of rows begins at m (the sums are never negative; unsigned, they need no sign
    // extended into an address)
    __device__ __forceinline__ void load(const uint8_t* m, int kb, Raw1& r) const {
        if constexpr (T == kIQ1_SR) {
            r.q4 = plane_load((const uint32_t*) (m + (uint32_t) (q + S * kb)));
            r.h = plane_load((const uint16_t*) (m + (uint32_t) (h + S / 2 * kb)));
        } else {
            const uint2 v = plane_load((const uint2*) (m + (uint32_t) (2 * (q + S * kb))));
            r.q4 = v.x;
            r.h = v.y;
            if constexpr (T == kIQ2_XSR) r.s23 = plane_load(m + (uint32_t) (h + (S / 4) * kb));
            else if constexpr (T == kIQ2_SR) r.s23 = plane_load((const uint16_t*) (m + (uint32_t) (h + (S / 2) * kb)));
        }
        r.s01 = plane_load((const uint16_t*) (m + (uint32_t) (d + S / 2 * (kb >> 3))));
    }
};
template <int T>
__device__ __forceinline__ const uint8_t* rows_at(const uint8_t* m, int row, int k) {
    return m + (size_t) (row / iqr::kRows) * (iqr::kRows * row_bytes_t<T>(k));
}

// w's bits from `from` on, at `to`
__device__ __forceinline__ uint32_t moved(uint32_t w, int from, int to) { return to >= from ? w << (to - from) : w >> (from - to); }

// a decoded sub-block: the words of its 32 values, its scale times d (IQ1_S: / 16, IQ2_XXS: / 8), and with IQ1_S the
// place of its delta's sum in a pair of them, in bytes
struct Code {
    int q[8];
    float ds;
    uint32_t neg;
    int s0, s1;
};
// a type's tables in a block's shared memory, a sub-block decoded through them, its dot with 32 activations.  A table is
// addressed in bytes: an index of the block is one mask away, or a shift and a mask.  The scale 2 k + 1 as a float: put
// under 2^19 (2^20) as its last bits, which are 1/16 (1/8) apart there
template <int T, int Copies = 1>
struct Book;
template <int Copies>
struct Book<kIQ1_SR, Copies> {
    static_assert(Copies == 1 || Copies == 4);
    static constexpr int kBlock = 256, kWords = Ty<kIQ1_SR>::TAB * Copies;   // threads a block; its shared words
    static constexpr bool kSums = true;
    __device__ __forceinline__ static void load(uint32_t* tab) {
        const uint32_t* src = (const uint32_t*) iq1s_grid_gpu;
#pragma unroll
        for (int i = threadIdx.x; i < kWords; i += kBlock) tab[i] = src[i / Copies];
    }
    __device__ __forceinline__ static void get(const Raw1& r, const uint32_t* tab, int lane, Code& c) {   // (iqr::Iq1's fields)
        const auto word = [&](int l, uint32_t at) {
            // Interleave copies by word so the low two lane bits select
            // disjoint banks. Four contiguous 8 KiB tables would alias.
            const uint32_t g = tab[(at >> 2) * Copies + (lane & (Copies - 1))];
            c.q[2 * l] = (int) (g & 0x0f0f0f0fu);
            c.q[2 * l + 1] = (int) (g & 0xf0f0f0f0u);
        };
        word(0, r.q4 & 0x1ffcu);
        word(1, (r.q4 >> 11) & 0x1ffcu);
        word(2, r.h & 0x1ffcu);
        word(3, (__funnelshift_l(r.q4, r.q4, 10) & 0xffcu) | ((r.h << 12) & 0x1000u));
        c.neg = (r.h << 1) & 4u;
        c.ds = fmul_no_fma(__half2float(__ushort_as_half((unsigned short) r.s01)),
                           fadd_no_fma(__uint_as_float((r.h >> 12) | 0x49000001u), -524288.0f));
    }
    // start: the sub-block's activations' sum times -14 or -18.  (16 n's, so twice the values' dot)
    __device__ __forceinline__ static float dot(const Code& c, const int4& xa, const int4& xb, int start) {
        int v = __dp4a(c.q[0], xa.x, 0);
        v = __dp4a(c.q[2], xa.z, v);
        v = __dp4a(c.q[4], xb.x, v);
        v = __dp4a(c.q[6], xb.z, v);
        v = 16 * v + start;
        v = __dp4a(c.q[1], xa.y, v);
        v = __dp4a(c.q[3], xa.w, v);
        v = __dp4a(c.q[5], xb.y, v);
        v = __dp4a(c.q[7], xb.w, v);
        return fmul_no_fma(c.ds, (float) v);
    }
};
template <>
struct Book<kIQ2_XXSR> {
    static constexpr int kGrids = 16, kSigns = 8, kBlock = 512, kWords = 2 * (256 * kGrids + 128 * kSigns);
    static constexpr bool kSums = false;
    __device__ __forceinline__ static void load(uint32_t* tab) {   // (Wave 10B: linear SMEM stores, 0 bank conflicts)
        uint2* const t = reinterpret_cast<uint2*>(tab);
        const uint2* const gsrc = reinterpret_cast<const uint2*>(iq2xxs_grid);
        const int tid = (int) threadIdx.x;
#pragma unroll
        for (int i = tid; i < 256 * kGrids; i += kBlock) t[i] = gsrc[i >> 4];
#pragma unroll
        for (int i = tid; i < 128 * kSigns; i += kBlock) {
            const unsigned b = ksigns8((uint32_t) (i >> 3));
            t[256 * kGrids + i] = make_uint2(n8::mask(b), n8::mask(b >> 4));
        }
    }
    __device__ __forceinline__ static void get(const Raw1& r, const uint32_t* tab, int lane, Code& c) {   // (decode<kIQ2_XXS>)
        const char* const grid = (const char*) tab;
        const char* const sign = (const char*) (tab + 2 * 256 * kGrids);
        const uint32_t lg = 8u * (uint32_t) (lane & (kGrids - 1)), ls = 8u * (uint32_t) (lane & (kSigns - 1));
#pragma unroll
        for (int l = 0; l < 4; ++l) {   // (an entry's copies: 128 bytes of the grid, 64 of the signs)
            const uint2 g = *(const uint2*) (grid + ((moved(r.q4, 8 * l, 7) & 0x7f80u) | lg));
            const uint2 m = *(const uint2*) (sign + ((moved(r.h, 7 * l, 6) & 0x1fc0u) | ls));
            c.q[2 * l] = n8::apply(g.x, m.x);
            c.q[2 * l + 1] = n8::apply(g.y, m.y);
        }
        c.neg = 0;
        c.ds = fmul_no_fma(__half2float(__ushort_as_half((unsigned short) r.s01)),
                           fadd_no_fma(__uint_as_float((r.h >> 27) | 0x49800001u), -1048576.0f));
    }
    __device__ __forceinline__ static float dot(const Code& c, const int4& xa, const int4& xb, int) {
        int v = __dp4a(c.q[0], xa.x, 0);
        v = __dp4a(c.q[1], xa.y, v);
        v = __dp4a(c.q[2], xa.z, v);
        v = __dp4a(c.q[3], xa.w, v);
        v = __dp4a(c.q[4], xb.x, v);
        v = __dp4a(c.q[5], xb.y, v);
        v = __dp4a(c.q[6], xb.z, v);
        v = __dp4a(c.q[7], xb.w, v);
        return fmul_no_fma(c.ds, (float) v);
    }
};
// Wave 7: IQ2_XS_R in planes — 8 copies of 512-entry grid (32 KiB) + 8 copies of 128-entry signs (8 KiB) = 40 KiB SMEM
// (identical to IQ2_XXS_R -> 2 blocks/SM = 50% occupancy on V100 with MaxShared 96 KiB carveout!)
template <>
struct Book<kIQ2_XSR> {
    static constexpr int kGrids = 8, kSigns = 8, kBlock = 512, kWords = 2 * (512 * kGrids + 128 * kSigns);
    static constexpr bool kSums = false;
    __device__ __forceinline__ static void load(uint32_t* tab) {   // (Wave 10B: linear SMEM stores, 0 bank conflicts)
        uint2* const t = reinterpret_cast<uint2*>(tab);
        const uint2* const gsrc = reinterpret_cast<const uint2*>(iq2xs_grid);
        const int tid = (int) threadIdx.x;
#pragma unroll
        for (int i = tid; i < 512 * kGrids; i += kBlock) t[i] = gsrc[i >> 3];
#pragma unroll
        for (int i = tid; i < 128 * kSigns; i += kBlock) {
            const unsigned b = ksigns8((uint32_t) (i >> 3));
            t[512 * kGrids + i] = make_uint2(n8::mask(b), n8::mask(b >> 4));
        }
    }
    __device__ __forceinline__ static void get(const Raw1& r, const uint32_t* tab, int lane, Code& c) {
        const char* const grid = (const char*) tab;
        const char* const sign = (const char*) (tab + 2 * 512 * kGrids);
        const uint32_t lg = 8u * (uint32_t) (lane & (kGrids - 1)), ls = 8u * (uint32_t) (lane & (kSigns - 1));
        const uint32_t vw[4] = {r.q4 & 0xffffu, r.q4 >> 16, r.h & 0xffffu, r.h >> 16};
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t v = vw[l];
            const uint2 g = *(const uint2*) (grid + (((v & 511u) << 6) | lg));
            const uint2 m = *(const uint2*) (sign + ((((v >> 9) & 127u) << 6) | ls));
            c.q[2 * l] = n8::apply(g.x, m.x);
            c.q[2 * l + 1] = n8::apply(g.y, m.y);
        }
        c.neg = 0;
        c.s0 = 2 * (int) (r.s23 & 15u) + 1;
        c.s1 = 2 * (int) ((r.s23 >> 4) & 15u) + 1;
        c.ds = fmul_no_fma(__half2float(__ushort_as_half((unsigned short) r.s01)), 0.125f);
    }
    __device__ __forceinline__ static float dot(const Code& c, const int4& xa, const int4& xb, int) {
        int lo = __dp4a(c.q[0], xa.x, 0);
        lo = __dp4a(c.q[1], xa.y, lo);
        lo = __dp4a(c.q[2], xa.z, lo);
        lo = __dp4a(c.q[3], xa.w, lo);
        int hi = __dp4a(c.q[4], xb.x, 0);
        hi = __dp4a(c.q[5], xb.y, hi);
        hi = __dp4a(c.q[6], xb.z, hi);
        hi = __dp4a(c.q[7], xb.w, hi);
        return fmul_no_fma(c.ds, (float) (c.s0 * lo + c.s1 * hi));
    }
};
// Wave 9A: IQ2_S_R in planes — 4 copies of 1024-entry grid (32 KiB) + 4 copies of 256-entry signs (8 KiB) = 40 KiB SMEM
// (2 blocks/SM = 50% occupancy on V100 with MaxShared 96 KiB carveout; covers L20-29 down -> 40/40 layers in planes!)
template <>
struct Book<kIQ2_SR> {
    static constexpr int kGrids = 4, kSigns = 4, kBlock = 512, kWords = 2 * (1024 * kGrids + 256 * kSigns);
    static constexpr bool kSums = false;
    __device__ __forceinline__ static void load(uint32_t* tab) {   // (Wave 10B: linear SMEM stores, 0 bank conflicts)
        uint2* const t = reinterpret_cast<uint2*>(tab);
        const uint2* const gsrc = reinterpret_cast<const uint2*>(iq2s_grid);
        const int tid = (int) threadIdx.x;
#pragma unroll
        for (int i = tid; i < 1024 * kGrids; i += kBlock) t[i] = gsrc[i >> 2];
#pragma unroll
        for (int i = tid; i < 256 * kSigns; i += kBlock) {
            const unsigned v = (unsigned) (i >> 2);
            t[1024 * kGrids + i] = make_uint2(n8::mask(v), n8::mask(v >> 4));
        }
    }
    __device__ __forceinline__ static void get(const Raw1& r, const uint32_t* tab, int lane, Code& c) {
        const char* const grid = (const char*) tab;
        const char* const sign = (const char*) (tab + 2 * 1024 * kGrids);
        const uint32_t lg = 8u * (uint32_t) (lane & (kGrids - 1)), ls = 8u * (uint32_t) (lane & (kSigns - 1));
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = ((r.q4 >> (8 * l)) & 255u) | ((r.s23 << (8 - 2 * l)) & 0x300u);
            const uint32_t sg = (r.h >> (8 * l)) & 255u;
            const uint2 g = *(const uint2*) (grid + ((idx << 5) | lg));
            const uint2 m = *(const uint2*) (sign + ((sg << 5) | ls));
            c.q[2 * l] = n8::apply(g.x, m.x);
            c.q[2 * l + 1] = n8::apply(g.y, m.y);
        }
        c.neg = 0;
        const uint32_t sc = r.s23 >> 8;
        c.s0 = 2 * (int) (sc & 15u) + 1;
        c.s1 = 2 * (int) ((sc >> 4) & 15u) + 1;
        c.ds = fmul_no_fma(__half2float(__ushort_as_half((unsigned short) r.s01)), 0.125f);
    }
    __device__ __forceinline__ static float dot(const Code& c, const int4& xa, const int4& xb, int) {
        int lo = __dp4a(c.q[0], xa.x, 0);
        lo = __dp4a(c.q[1], xa.y, lo);
        lo = __dp4a(c.q[2], xa.z, lo);
        lo = __dp4a(c.q[3], xa.w, lo);
        int hi = __dp4a(c.q[4], xb.x, 0);
        hi = __dp4a(c.q[5], xb.y, hi);
        hi = __dp4a(c.q[6], xb.z, hi);
        hi = __dp4a(c.q[7], xb.w, hi);
        return fmul_no_fma(c.ds, (float) (c.s0 * lo + c.s1 * hi));
    }
};
// (Wave 13, TLLX_LIVE_iq_lean=1) the IQ2 types' books without the sign table.  Its 8 (IQ2_S: 4) copies leave four (eight)
// lanes on two (four) banks picked by the index: a warp's lookup takes 3.6 (4.3) cycles of the one pipe to shared memory
// where the 16-copy grid's takes 2, and four of them a sub-block were a third of that pipe's work.  Here the signs come
// out of integer operations (ds4_n8.hpp) and are applied in two instead of three, a table address takes one mask instead
// of two: the lane's own offset is read back from shared memory after the block's barrier, so the compiler cannot derive it
// again inside each lookup.  About as many instructions a sub-block, none of them waiting on a bank; 32 KB a block
// instead of 40.  The same words into the same dots
template <int T, int N, int G>
struct LeanGrid : Book<T> {
    static constexpr int kGrids = G, kWords = 2 * N * G;
    __device__ __forceinline__ static void fill(uint32_t* tab, const uint2* gsrc) {
        uint2* const t = reinterpret_cast<uint2*>(tab);
#pragma unroll
        for (int i = (int) threadIdx.x; i < N * G; i += Book<T>::kBlock) t[i] = gsrc[i / G];
    }
    __device__ __forceinline__ static void put(const uint32_t* tab, uint32_t at, uint32_t m0, uint32_t m1, int l, Code& c) {
        const uint2 g = *(const uint2*) ((const char*) tab + at);
        c.q[2 * l] = n8::pick(g.x, m0);
        c.q[2 * l + 1] = n8::pick(g.y, m1);
    }
    // (f: 7 signs, the eighth their parity)
    __device__ __forceinline__ static void put7(const uint32_t* tab, uint32_t at, uint32_t f, int l, Code& c) {
        put(tab, at, n8::signs4(f), n8::signs3p(f, (uint32_t) __popc(f)), l, c);
    }
};
template <int T> struct Lean;
template <>
struct Lean<kIQ2_XXSR> : LeanGrid<kIQ2_XXSR, 256, 16> {
    __device__ __forceinline__ static void load(uint32_t* tab) { fill(tab, reinterpret_cast<const uint2*>(iq2xxs_grid)); }
    __device__ __forceinline__ static void get(const Raw1& r, const uint32_t* tab, uint32_t lg, Code& c) {
#pragma unroll
        for (int l = 0; l < 4; ++l)
            put7(tab, (moved(r.q4, 8 * l, 7) & 0x7f80u) | lg, (r.h >> (7 * l)) & 127u, l, c);
        c.neg = 0;
        c.ds = fmul_no_fma(__half2float(__ushort_as_half((unsigned short) r.s01)),
                           fadd_no_fma(__uint_as_float((r.h >> 27) | 0x49800001u), -1048576.0f));
    }
};
template <>
struct Lean<kIQ2_XSR> : LeanGrid<kIQ2_XSR, 512, 8> {
    __device__ __forceinline__ static void load(uint32_t* tab) { fill(tab, reinterpret_cast<const uint2*>(iq2xs_grid)); }
    __device__ __forceinline__ static void get(const Raw1& r, const uint32_t* tab, uint32_t lg, Code& c) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t w = l < 2 ? r.q4 : r.h;
            const int at = 16 * (l & 1);
            put7(tab, (moved(w, at, 6) & 0x7fc0u) | lg, (w >> (at + 9)) & 127u, l, c);
        }
        c.neg = 0;
        c.s0 = 2 * (int) (r.s23 & 15u) + 1;
        c.s1 = 2 * (int) ((r.s23 >> 4) & 15u) + 1;
        c.ds = fmul_no_fma(__half2float(__ushort_as_half((unsigned short) r.s01)), 0.125f);
    }
};
template <>
struct Lean<kIQ2_SR> : LeanGrid<kIQ2_SR, 1024, 4> {
    __device__ __forceinline__ static void load(uint32_t* tab) { fill(tab, reinterpret_cast<const uint2*>(iq2s_grid)); }
    __device__ __forceinline__ static void get(const Raw1& r, const uint32_t* tab, uint32_t lg, Code& c) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t f = r.h >> (8 * l);   // (eight signs, none derived)
            put(tab, (moved(r.q4, 8 * l, 5) & 0x1fe0u) | (moved(r.s23, 2 * l, 13) & 0x6000u) | lg, n8::signs4(f & 15u),
                n8::signs4h(f & 0xf0u), l, c);
        }
        c.neg = 0;
        const uint32_t sc = r.s23 >> 8;
        c.s0 = 2 * (int) (sc & 15u) + 1;
        c.s1 = 2 * (int) ((sc >> 4) & 15u) + 1;
        c.ds = fmul_no_fma(__half2float(__ushort_as_half((unsigned short) r.s01)), 0.125f);
    }
};
// what a book's get takes of the lane: its number, or its offset out of lane_at
template <bool LEAN>
__device__ __forceinline__ auto lookup_at(const uint32_t* lane_at, int lane32) {
    if constexpr (LEAN) return lane_at[lane32];
    else return lane32;
}
template <int T, bool LEAN> struct BookOf { using type = Book<T>; };
template <int T> struct BookOf<T, true> { using type = Lean<T>; };
template <int T, int NE> constexpr bool kLean = T != kIQ1_SR && NE <= 2;   // (what TLLX_LIVE_iq_lean takes)
// sums (IQ1_S): entry i's sub-block kb has -14 and -18 times the sum of its activations at i SUBS + kb
__device__ __forceinline__ int2 sums_of(const int4* x) {
    constexpr int one = 0x01010101;
    const int4 xa = __ldg(x), xb = __ldg(x + 1);
    int v = __dp4a(xa.x, one, 0);
    v = __dp4a(xa.y, one, v);
    v = __dp4a(xa.z, one, v);
    v = __dp4a(xa.w, one, v);
    v = __dp4a(xb.x, one, v);
    v = __dp4a(xb.y, one, v);
    v = __dp4a(xb.z, one, v);
    v = __dp4a(xb.w, one, v);
    return make_int2(-14 * v, -18 * v);
}
template <int T, int SUBS>
__device__ __forceinline__ int sum_at(const int2* sums, int i, int kb, const Code& c) {
    if constexpr (Book<T>::kSums) return *(const int*) ((const char*) (sums + i * SUBS) + ((8u * (uint32_t) kb) | c.neg));
    else return 0;
}
// a gate and up's rows a warp, and the chains a lane has of each: two - passes of four entries would hold 16 sums so, in no
// registers left (down's 8 fit).  Rows a block: these; a down's four a warp in kDnPass passes, short beside the tables
template <int NE> constexpr int kRowsWarp = NE <= 2 ? 2 : 1;
template <int T, int NE> constexpr int kGuRows = Book<T>::kBlock / 32 * kRowsWarp<NE>;
template <int T, int kDnP = 2> constexpr int kDnRows = Book<T>::kBlock / 32 * 4 * kDnP;
// passes of 1-2 entries load the next sub-block's weights before they decode this one's (Wave 7: also NE=2!)
template <int NE> constexpr bool kPreload = NE <= 2;

template <int T, int NE, int kPass, bool LEAN, bool Wide = false, class B = typename BookOf<T, LEAN>::type>
__device__ __forceinline__ void gate_up_planes_block(const Args& a, int grp, int bx, uint32_t* tab, bool init) {
    __shared__ uint32_t lane_at[LEAN ? 32 : 1];   // (LeanGrid: a lane's copy of the grid, in bytes)
    __shared__ int2 sums[Book<T>::kSums ? NE * kGuSubs : 1];
    const uint8_t* blob;
    int m0, m1;
    if (!group(a, grp, blob, m0, m1)) return;
    constexpr int RW = kRowsWarp<Wide ? 2 : NE>, LPR = 32 / RW;   // (LPR lanes a row, RW chains of its 32 each)
    const int tid = (int) threadIdx.x, lane32 = tid & 31, lane = lane32 & (LPR - 1), nsb = a.n_embd >> 5;
    const auto entry = [&](int m) { return a.grp_ptr != nullptr ? a.grp_ent[m] : m; };
    if (init) B::load(tab);
    if constexpr (LEAN)
        if (tid < 32) lane_at[tid] = 8u * (uint32_t) (tid & (B::kGrids - 1));
    for (int mm = m0; mm < m1; mm += NE) {
        const int ne = min(NE, m1 - mm);
        if (mm > m0) __syncthreads();   // (every warp is done with the sums before)
        int x0[NE];                     // (an entry's input row - 8 entries a window's row - in sub-blocks)
#pragma unroll
        for (int i = 0; i < NE; ++i) {
            x0[i] = a.grp_ptr != nullptr && (i == 0 || i < ne) ? (entry(mm + i) >> 3) * nsb : 0;
            if (Book<T>::kSums && tid < nsb && (i == 0 || i < ne))
                sums[i * kGuSubs + tid] = a.xs != nullptr
                                              ? __ldg(a.xs + (x0[i] + tid))
                                              : sums_of(reinterpret_cast<const int4*>(a.xq) + 2 * (x0[i] + tid));
        }
        __syncthreads();
        const auto lk = lookup_at<LEAN>(lane_at, lane32);
        for (int p = 0; p < kPass; ++p) {
            const int row = bx * (kGuRows<T, Wide ? 2 : NE> * kPass) + p * kGuRows<T, Wide ? 2 : NE> + (tid >> 5) * RW + lane32 / LPR;
            if (row >= a.n_ff) break;   // (a whole warp: n_ff even)
            const Lane<T, 4> at(row, lane, nsb >> 3);
            const uint8_t *const g = rows_at<T>(blob + a.tr[0], row, a.n_embd), *const u = rows_at<T>(blob + a.tr[1], row, a.n_embd);
            float ag[RW][NE], au[RW][NE];
#pragma unroll
            for (int i = 0; i < RW * NE; ++i) ag[i / NE][i % NE] = au[i / NE][i % NE] = 0.0f;
            Raw1 pg, pu;
            if constexpr (kPreload<Wide ? 2 : NE>) at.load(g, lane, pg), at.load(u, lane, pu);
            for (int k0 = lane; k0 < nsb; k0 += 32) {   // (nsb: whole steps)
#pragma unroll
                for (int h = 0; h < RW; ++h) {   // (chain h: a row a warp's lanes `lane` and `lane + 16`)
                    const int kb = k0 + LPR * h;
                    Raw1 ng, nu;
                    if constexpr (kPreload<Wide ? 2 : NE>) {
                        if (h + 1 < RW || kb + LPR < nsb) at.load(g, kb + LPR, ng), at.load(u, kb + LPR, nu);
                    } else {
                        at.load(g, kb, pg), at.load(u, kb, pu);
                    }
                    Code cg, cu;
                    B::get(pg, tab, lk, cg);
                    B::get(pu, tab, lk, cu);
                    if constexpr (kPreload<Wide ? 2 : NE>) pg = ng, pu = nu;
#pragma unroll
                    for (int i = 0; i < NE; ++i)
                        if (i == 0 || i < ne) {
                            const int4* xp = reinterpret_cast<const int4*>(a.xq) + 2 * (x0[i] + kb);
                            const int4 xa = __ldg(xp), xb = __ldg(xp + 1);
                            const float dx = __ldg(a.xd + (x0[i] + kb));
                            ag[h][i] = fma_no_contract(dx, Book<T>::dot(cg, xa, xb, sum_at<T, kGuSubs>(sums, i, kb, cg)), ag[h][i]);
                            au[h][i] = fma_no_contract(dx, Book<T>::dot(cu, xa, xb, sum_at<T, kGuSubs>(sums, i, kb, cu)), au[h][i]);
                        }
                }
            }
#pragma unroll
            for (int i = 0; i < NE; ++i)
                if (i == 0 || i < ne) {
                    const float gv = lanes_sum<RW>(RW == 1 ? ag[0][i] : fadd_no_fma(ag[0][i], ag[RW - 1][i]));
                    const float uv = lanes_sum<RW>(RW == 1 ? au[0][i] : fadd_no_fma(au[0][i], au[RW - 1][i]));
                    if (lane == 0) a.h[(size_t) entry(mm + i) * a.n_ff + row] = act_out<0>(gv, uv, a.limit, a.pexp);
                }
        }
    }
}

// grid (n_ff / (kGuRows * kPass), groups)
template <int T, int NE, int kPass = 1, bool LEAN = false>
__global__ void __launch_bounds__(Book<T>::kBlock, (NE == 2 ? 512 : 1024) / Book<T>::kBlock) gate_up_planes_kernel(const Args a) {
    using B = typename BookOf<T, LEAN>::type;
    pdl_wait();
    pdl_trigger();
    __shared__ __align__(16) uint32_t tab[B::kWords];
    gate_up_planes_block<T, NE, kPass, LEAN>(a, blockIdx.y, blockIdx.x, tab, true);
}

// A ticket's producer runs in the same grid: bypass the read-only cache.
template <bool Ticket, class V>
__device__ __forceinline__ V gpuexp_read(const V* p) {
#if !defined(DS4_CUDA_CPU)
    if constexpr (Ticket) return __ldcg(p);
#endif
    return __ldg(p);
}
template <int T, int NE, int kDnP, bool LEAN, int Threads, bool Ticket, class B = typename BookOf<T, LEAN>::type,
          bool Preload = kPreload<NE>>
__device__ __forceinline__ void down_planes_block(const Args& a, int grp, int bx, uint32_t* tab) {
    __shared__ uint32_t lane_at[LEAN ? 32 : 1];   // (LeanGrid: a lane's copy of the grid, in bytes)
    __shared__ int2 sums[Book<T>::kSums ? NE * kDnSubs : 1];
    const uint8_t* blob;
    int m0, m1;
    if (!group(a, grp, blob, m0, m1)) return;
    const int tid = (int) threadIdx.x, lane32 = tid & 31, lane = lane32 & 7, nsb = a.n_ff >> 5;
    const auto entry = [&](int m) { return a.grp_ptr != nullptr ? a.grp_ent[m] : m; };
    if constexpr (!Ticket) B::load(tab);
    if constexpr (LEAN)
        if (tid < 32) lane_at[tid] = 8u * (uint32_t) (tid & (B::kGrids - 1));
    for (int mm = m0; mm < m1; mm += NE) {
        const int ne = min(NE, m1 - mm);
        if (mm > m0) __syncthreads();
        int x0[NE];
#pragma unroll
        for (int i = 0; i < NE; ++i) {
            x0[i] = i == 0 || i < ne ? entry(mm + i) * nsb : 0;
            if (Book<T>::kSums && tid < nsb && (i == 0 || i < ne))
                sums[i * kDnSubs + tid] = a.hs != nullptr
                                              ? gpuexp_read<Ticket>(a.hs + (x0[i] + tid))
                                              : sums_of(reinterpret_cast<const int4*>(a.hq) + 2 * (x0[i] + tid));
        }
        __syncthreads();
        const auto lk = lookup_at<LEAN>(lane_at, lane32);
        for (int p = 0; p < kDnP; ++p) {
            const int row = bx * (Threads / 8 * kDnP) + p * (Threads / 8) + (tid >> 5) * 4 + (lane32 >> 3);
            if (row >= a.n_embd) break;   // (a whole warp: n_embd a multiple of 16)
            const Lane<T, 32> at(row, lane, nsb >> 3);
            const uint8_t* const d = rows_at<T>(blob + a.tr[2], row, a.n_ff);
            float ad[2][NE];
#pragma unroll
            for (int i = 0; i < NE; ++i) ad[0][i] = ad[1][i] = 0.0f;
            Raw1 pd, ahead;
            if constexpr (Preload) at.load(d, lane, pd);
            if constexpr (Ticket) at.load(d, lane + 8, ahead);
            for (int k0 = lane; k0 < nsb; k0 += 16) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {   // (chain h: RW 2's lanes `lane` and `lane + 8`)
                    const int kb = k0 + 8 * h;
                    if (h == 1 && kb >= nsb) break;
                    Raw1 nd;
                    if constexpr (Preload) {
                        if constexpr (Ticket) {
                            nd = ahead;
                            if (kb + 16 < nsb) at.load(d, kb + 16, ahead);
                        } else if (kb + 8 < nsb) at.load(d, kb + 8, nd);
                    } else {
                        at.load(d, kb, pd);
                    }
                    Code c;
                    B::get(pd, tab, lk, c);
                    if constexpr (Preload) pd = nd;
#pragma unroll
                    for (int i = 0; i < NE; ++i)
                        if (i == 0 || i < ne) {
                            const int4* hp = reinterpret_cast<const int4*>(a.hq) + 2 * (x0[i] + kb);
                            const int4 ha = gpuexp_read<Ticket>(hp), hb = gpuexp_read<Ticket>(hp + 1);
                            ad[h][i] = fma_no_contract(gpuexp_read<Ticket>(a.hd + (x0[i] + kb)),
                                                       Book<T>::dot(c, ha, hb, sum_at<T, kDnSubs>(sums, i, kb, c)), ad[h][i]);
                        }
                }
            }
#pragma unroll
            for (int i = 0; i < NE; ++i)
                if (i == 0 || i < ne) {
                    const float v = lanes_sum<4>(fadd_no_fma(ad[0][i], ad[1][i]));
                    if (lane == 0) a.part[(size_t) entry(mm + i) * a.n_embd + row] = v;
                }
        }
    }
}

// grid (n_embd / kDnRows, groups)
template <int T, int NE, int kDnP = 2, bool LEAN = false>
__global__ void __launch_bounds__(Book<T>::kBlock, 1024 / Book<T>::kBlock) down_planes_kernel(const Args a) {
    using B = typename BookOf<T, LEAN>::type;
    pdl_wait();
    pdl_trigger();
    __shared__ __align__(16) uint32_t tab[B::kWords];
    down_planes_block<T, NE, kDnP, LEAN, Book<T>::kBlock, false>(a, blockIdx.y, blockIdx.x, tab);
}

#if !defined(MAYA_USE_HIP) && !defined(DS4_CUDA_CPU)
// 32 KiB of grids plus the original two entries' sub-block sums.
// The 96 KiB carveout leaves room for two such CTAs on Volta.
template <bool GU>
__global__ void __launch_bounds__(256, 2) iq1_lut4_kernel(const Args a) {
    using B = Book<kIQ1_SR, 4>;
    pdl_wait();
    pdl_trigger();
    __shared__ __align__(16) uint32_t tab[B::kWords];
    if constexpr (GU) gate_up_planes_block<kIQ1_SR, 2, 2, false, false, B>(a, blockIdx.y, blockIdx.x, tab, true);
    else down_planes_block<kIQ1_SR, 2, 2, false, 256, false, B>(a, blockIdx.y, blockIdx.x, tab);
}
template <bool GU>
void launch_lut4(const Args& a, int groups, cudaStream_t s) {
    constexpr int rows = GU ? 2 * kGuRows<kIQ1_SR, 2> : kDnRows<kIQ1_SR, 2>;
    const dim3 grid(((GU ? a.n_ff : a.n_embd) + rows - 1) / rows, groups);
    iq_max_shared<iq1_lut4_kernel<GU>>(s);
    pdl_launch(iq1_lut4_kernel<GU>, grid, 256, 0, s, a);
}
#endif

static std::atomic<int> g_iq_gu_pass{0};   // (Wave 9A/10, TLLX_LIVE_iq_gu_pass=0|1|2 -> kPass 1|2|4)
static std::atomic<int> g_iq_dn_pass{0};   // (Wave 10, TLLX_LIVE_iq_dn_pass=0|1 -> kDnP 2|4)
static std::atomic<int> g_iq_ne2_cap{0};   // (Wave 9B, TLLX_LIVE_iq_ne2_cap=0|1: cap NE<=2 to keep kPreload & kRowsWarp=2)
static std::atomic<int> g_iq_lean{0};   // (Wave 13, TLLX_LIVE_iq_lean=0|1: Lean's books for the IQ2 types, passes of 1-2 entries)
static std::atomic<int> g_iq_act_planar{0};   // (Wave 10B, TLLX_LIVE_iq_act_planar=0|1: planar Q8_K activations)

// the launch for a gate / up (GU) or down of a.tg / a.td; ne_max: a group's most entries.  false: a shape not covered
template <bool GU, int T, int NE, int kPass = 1, bool LEAN = false>
void launch_planes_ne(const Args& a, int groups, cudaStream_t s) {
    if constexpr (!LEAN && kLean<T, NE>)
        if (g_iq_lean.load(std::memory_order_relaxed) != 0) return launch_planes_ne<GU, T, NE, kPass, true>(a, groups, s);
    constexpr int R = GU ? kGuRows<T, NE> * kPass : kDnRows<T, kPass>, TH = Book<T>::kBlock;
    const dim3 grid((unsigned) (((GU ? a.n_ff : a.n_embd) + R - 1) / R), (unsigned) groups);
    if constexpr (GU) {
        if constexpr (Book<T>::kWords * 4 > 24 * 1024) iq_max_shared<gate_up_planes_kernel<T, NE, kPass, LEAN>>(s);
        pdl_launch(gate_up_planes_kernel<T, NE, kPass, LEAN>, grid, TH, 0, s, a);
    } else {
        if constexpr (Book<T>::kWords * 4 > 24 * 1024) iq_max_shared<down_planes_kernel<T, NE, kPass, LEAN>>(s);
        pdl_launch(down_planes_kernel<T, NE, kPass, LEAN>, grid, TH, 0, s, a);
    }
}
template <bool GU, int T>
bool launch_planes_t(const Args& a, int groups, int ne_max, cudaStream_t s) {
    if (!(GU ? iqr::takes(true, a.n_ff, a.n_embd) : iqr::takes(false, a.n_embd, a.n_ff))) return false;
    const bool cap2 = g_iq_ne2_cap.load(std::memory_order_relaxed) != 0;
    if constexpr (GU) {
        const int gp = g_iq_gu_pass.load(std::memory_order_relaxed);
        if (ne_max <= 1) {
            if (gp >= 2) launch_planes_ne<true, T, 1, 4>(a, groups, s);
            else if (gp == 1) launch_planes_ne<true, T, 1, 2>(a, groups, s);
            else launch_planes_ne<true, T, 1, 1>(a, groups, s);
        } else if (ne_max <= 2 || cap2) {
            if (gp >= 2) launch_planes_ne<true, T, 2, 4>(a, groups, s);
            else if (gp == 1) launch_planes_ne<true, T, 2, 2>(a, groups, s);
            else launch_planes_ne<true, T, 2, 1>(a, groups, s);
        } else {
            if (gp >= 2) launch_planes_ne<true, T, 4, 4>(a, groups, s);
            else if (gp == 1) launch_planes_ne<true, T, 4, 2>(a, groups, s);
            else launch_planes_ne<true, T, 4, 1>(a, groups, s);
        }
    } else {
        const bool dn4 = g_iq_dn_pass.load(std::memory_order_relaxed) != 0;
        if (ne_max <= 1) {
            if (dn4) launch_planes_ne<false, T, 1, 4>(a, groups, s);
            else launch_planes_ne<false, T, 1, 2>(a, groups, s);
        } else if (ne_max <= 2 || cap2) {
            if (dn4) launch_planes_ne<false, T, 2, 4>(a, groups, s);
            else launch_planes_ne<false, T, 2, 2>(a, groups, s);
        } else {
            if (dn4) launch_planes_ne<false, T, 4, 4>(a, groups, s);
            else launch_planes_ne<false, T, 4, 2>(a, groups, s);
        }
    }
    return true;
}
template <bool GU>
bool launch_planes(const Args& a, int groups, int ne_max, cudaStream_t s) {
    const int t = GU ? a.tg : a.td;
    return t == kIQ1_SR ? launch_planes_t<GU, kIQ1_SR>(a, groups, ne_max, s)
         : t == kIQ2_XXSR ? launch_planes_t<GU, kIQ2_XXSR>(a, groups, ne_max, s)
         : t == kIQ2_XSR ? launch_planes_t<GU, kIQ2_XSR>(a, groups, ne_max, s)
         : t == kIQ2_SR ? launch_planes_t<GU, kIQ2_SR>(a, groups, ne_max, s) : false;
}
