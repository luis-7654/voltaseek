// src/ds4/ds4_iq_planes.cuh - the token / window experts of the matrices VRAM holds in planes (MAYA_DS4_IQ_REPACK,
// ds4_iq_repack.hpp).  Included inside ds4_iq.cu's anonymous namespace, after gate_up_kernel and down_kernel.
//
// Their sums bit for bit: a row's sub-blocks kb = L, L + 32, .. (gate, up) or L, L + 16, .. (down) stay lane L's chain of
// FMAs, the chains are added in the same tree - here in the PAIR forms' split, two chains a lane, two or four rows a warp.
// What differs is what a multiprocessor's one pipe to L1 and shared memory has to do for them:
//   * a sub-block's weights are 3 loads (IQ1_S_R) or 2 (IQ2_XXS_R) side by side in a warp, not 4 or 5 of 16 bits, each
//     asked for a step before it is decoded;
//   * an entry's activations are read once for the gate and the up, whose decoded sub-blocks are held together;
//   * IQ2_XXS's grid lies in shared memory 16 times, copy c the one of lanes c and c + 16 and in two banks of its own: a
//     lookup takes 2 cycles, where one table's 32 random ones took 4.4 (4 copies would take 4.3).  Its sign masks lie
//     there 8 times.  40 KB, so its blocks have 512 threads: two of them fill a multiprocessor's shared memory at 64
//     registers a thread.
// Up to 4 entries an expert a pass, a group of more in several.

// a decoded sub-block: 32 codes, one scale for both halves
struct Code {
    int q[8];
    float d;
    int s;
};
__device__ __forceinline__ float code_dot(const Code& c, const int4& xa, const int4& xb) {   // (sub_dot: s0 == s1)
    int v = __dp4a(c.q[0], xa.x, 0);
    v = __dp4a(c.q[1], xa.y, v);
    v = __dp4a(c.q[2], xa.z, v);
    v = __dp4a(c.q[3], xa.w, v);
    v = __dp4a(c.q[4], xb.x, v);
    v = __dp4a(c.q[5], xb.y, v);
    v = __dp4a(c.q[6], xb.z, v);
    v = __dp4a(c.q[7], xb.w, v);
    return fmul_no_fma(c.d, (float) (c.s * v));
}

// a type's tables in a block's shared memory, and a sub-block decoded through them
template <int T>
struct Book;
template <>
struct Book<kIQ1_SR> {
    static constexpr int kBlock = 256, kWords = Ty<kIQ1_SR>::TAB;   // threads a block; its shared words
    __device__ __forceinline__ static void load(uint32_t* tab) { load_tab<kIQ1_SR>(tab); }
    __device__ __forceinline__ static void get(const Raw1& r, const uint32_t* tab, int, Code& c) {   // (iq1_decode)
        const uint32_t bias = iq1_bias(r.h & 0x8000u);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t g = tab[((r.q4 >> (8 * l)) & 255u) | (((r.h >> (3 * l)) & 7u) << 8)];
            c.q[2 * l] = iq1c(g << 3, bias);
            c.q[2 * l + 1] = iq1c(g >> 1, bias);
        }
        c.s = 2 * (int) ((r.h >> 12) & 7u) + 1;
        c.d = __half2float(__ushort_as_half((unsigned short) r.s01)) * 0.125f;
    }
};
template <>
struct Book<kIQ2_XXSR> {
    static constexpr int kGrids = 16, kSigns = 8, kBlock = 512, kWords = 2 * (256 * kGrids + 128 * kSigns);
    __device__ __forceinline__ static void load(uint32_t* tab) {
        uint2* const t = reinterpret_cast<uint2*>(tab);
        for (int i = (int) threadIdx.x; i < 256 * kGrids; i += kBlock) t[i] = reinterpret_cast<const uint2*>(iq2xxs_grid)[i / kGrids];
        for (int i = (int) threadIdx.x; i < 128 * kSigns; i += kBlock) {
            const unsigned b = ksigns8((uint32_t) (i / kSigns));
            t[256 * kGrids + i] = make_uint2(n8::mask(b), n8::mask(b >> 4));
        }
    }
    __device__ __forceinline__ static void get(const Raw1& r, const uint32_t* tab, int lane, Code& c) {   // (decode<kIQ2_XXS>)
        const uint2* const t = reinterpret_cast<const uint2*>(tab);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 g = t[((r.q4 >> (8 * l)) & 255u) * kGrids + (lane & (kGrids - 1))];
            const uint2 m = t[256 * kGrids + ((r.h >> (7 * l)) & 127u) * kSigns + (lane & (kSigns - 1))];
            c.q[2 * l] = n8::apply(g.x, m.x);
            c.q[2 * l + 1] = n8::apply(g.y, m.y);
        }
        c.s = 2 * (int) (r.h >> 28) + 1;
        c.d = __half2float(__ushort_as_half((unsigned short) r.s01)) * 0.125f;
    }
};
// rows a block: two a warp (gate, up); four a warp in kDnPass passes (down, whose rows are short beside the tables)
template <int T> constexpr int kGuRows = Book<T>::kBlock / 32 * 2;
constexpr int kDnPass = 2;
template <int T> constexpr int kDnRows = Book<T>::kBlock / 32 * 4 * kDnPass;

// grid (n_ff / kGuRows, groups)
template <int T, int NE>
__global__ void __launch_bounds__(Book<T>::kBlock, 1024 / Book<T>::kBlock) gate_up_planes_kernel(const Args a) {
    pdl_wait();
    pdl_trigger();
    __shared__ __align__(16) uint32_t tab[Book<T>::kWords];
    __shared__ int es[NE], xr[NE];
    const uint8_t* blob;
    int m0, m1;
    if (!group(a, (int) blockIdx.y, blob, m0, m1)) return;
    const int lane32 = (int) (threadIdx.x & 31), lane = lane32 & 15;
    const int row = (int) blockIdx.x * kGuRows<T> + (int) (threadIdx.x >> 5) * 2 + (lane32 >> 4);
    const int nsb = a.n_embd >> 5;
    const PRow g = row_at<T>(blob + a.tr[0], row, row_bytes_t<T>(a.n_embd), a.n_embd);
    const PRow u = row_at<T>(blob + a.tr[1], row, row_bytes_t<T>(a.n_embd), a.n_embd);
    Book<T>::load(tab);
    for (int mm = m0; mm < m1; mm += NE) {
        const int ne = min(NE, m1 - mm);
        __syncthreads();
        if ((int) threadIdx.x < ne) {
            const int e = a.grp_ptr != nullptr ? a.grp_ent[mm + (int) threadIdx.x] : mm + (int) threadIdx.x;
            es[threadIdx.x] = e;
            xr[threadIdx.x] = a.grp_ptr != nullptr ? (e >> 3) * nsb : 0;   // (the entry's input row, in sub-blocks)
        }
        __syncthreads();
        if (row >= a.n_ff) continue;   // (a whole warp: n_ff even)
        float ag[2][NE], au[2][NE];
        int x0[NE];
#pragma unroll
        for (int i = 0; i < NE; ++i) {
            ag[0][i] = ag[1][i] = au[0][i] = au[1][i] = 0.0f;
            x0[i] = i < ne ? xr[i] : 0;
        }
        Raw1 pg{}, pu{};
        if (lane < nsb) {
            iq1_load<T>(g, lane, pg);
            iq1_load<T>(u, lane, pu);
        }
        for (int k0 = lane; k0 < nsb; k0 += 32) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {   // (chain h: RW 1's lanes `lane` and `lane + 16`)
                const int kb = k0 + 16 * h;
                if (kb >= nsb) break;
                Raw1 ng = pg, nu = pu;
                if (kb + 16 < nsb) {
                    iq1_load<T>(g, kb + 16, ng);
                    iq1_load<T>(u, kb + 16, nu);
                }
                Code cg, cu;
                Book<T>::get(pg, tab, lane32, cg);
                Book<T>::get(pu, tab, lane32, cu);
                pg = ng;
                pu = nu;
#pragma unroll
                for (int i = 0; i < NE; ++i)
                    if (i < ne) {
                        const int4* xp = reinterpret_cast<const int4*>(a.xq) + 2 * (long long) (x0[i] + kb);
                        const int4 xa = xp[0], xb = xp[1];
                        const float dx = a.xd[x0[i] + kb];
                        ag[h][i] = fma_no_contract(dx, code_dot(cg, xa, xb), ag[h][i]);
                        au[h][i] = fma_no_contract(dx, code_dot(cu, xa, xb), au[h][i]);
                    }
            }
        }
#pragma unroll
        for (int i = 0; i < NE; ++i)
            if (i < ne) {
                const float gv = lanes_sum<2>(fadd_no_fma(ag[0][i], ag[1][i]));
                const float uv = lanes_sum<2>(fadd_no_fma(au[0][i], au[1][i]));
                if (lane == 0) a.h[(size_t) es[i] * a.n_ff + row] = act_out<0>(gv, uv, a.limit, a.pexp);
            }
    }
}

// grid (n_embd / kDnRows, groups)
template <int T, int NE>
__global__ void __launch_bounds__(Book<T>::kBlock, 1024 / Book<T>::kBlock) down_planes_kernel(const Args a) {
    pdl_wait();
    pdl_trigger();
    __shared__ __align__(16) uint32_t tab[Book<T>::kWords];
    __shared__ int es[NE];
    const uint8_t* blob;
    int m0, m1;
    if (!group(a, (int) blockIdx.y, blob, m0, m1)) return;
    const int lane32 = (int) (threadIdx.x & 31), lane = lane32 & 7, nsb = a.n_ff >> 5;
    Book<T>::load(tab);
    for (int mm = m0; mm < m1; mm += NE) {
        const int ne = min(NE, m1 - mm);
        __syncthreads();
        if ((int) threadIdx.x < ne) es[threadIdx.x] = a.grp_ptr != nullptr ? a.grp_ent[mm + (int) threadIdx.x] : mm + (int) threadIdx.x;
        __syncthreads();
        int x0[NE];
#pragma unroll
        for (int i = 0; i < NE; ++i) x0[i] = i < ne ? es[i] : 0;
        for (int p = 0; p < kDnPass; ++p) {
            const int row = (int) blockIdx.x * kDnRows<T> + p * (Book<T>::kBlock / 8) + (int) (threadIdx.x >> 5) * 4 + (lane32 >> 3);
            if (row >= a.n_embd) break;   // (a whole warp: n_embd a multiple of 16)
            const PRow d = row_at<T>(blob + a.tr[2], row, row_bytes_t<T>(a.n_ff), a.n_ff);
            float ad[2][NE];
#pragma unroll
            for (int i = 0; i < NE; ++i) ad[0][i] = ad[1][i] = 0.0f;
            Raw1 pd{};
            if (lane < nsb) iq1_load<T>(d, lane, pd);
            for (int k0 = lane; k0 < nsb; k0 += 16) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {   // (chain h: RW 2's lanes `lane` and `lane + 8`)
                    const int kb = k0 + 8 * h;
                    if (kb >= nsb) break;
                    Raw1 nd = pd;
                    if (kb + 8 < nsb) iq1_load<T>(d, kb + 8, nd);
                    Code c;
                    Book<T>::get(pd, tab, lane32, c);
                    pd = nd;
#pragma unroll
                    for (int i = 0; i < NE; ++i)
                        if (i < ne) {
                            const long long at = (long long) x0[i] * nsb + kb;
                            const int4* hp = reinterpret_cast<const int4*>(a.hq) + 2 * at;
                            const int4 ha = hp[0], hb = hp[1];
                            ad[h][i] = fma_no_contract(a.hd[at], code_dot(c, ha, hb), ad[h][i]);
                        }
                }
            }
#pragma unroll
            for (int i = 0; i < NE; ++i)
                if (i < ne) {
                    const float v = lanes_sum<4>(fadd_no_fma(ad[0][i], ad[1][i]));
                    if (lane == 0) a.part[(size_t) x0[i] * a.n_embd + row] = v;
                }
        }
    }
}

// the launch for a gate / up (GU) or down of a.tg / a.td; ne_max: a group's most entries.  false: a shape not covered
template <bool GU, int T>
bool launch_planes_t(const Args& a, int groups, int ne_max, cudaStream_t s) {
    constexpr int R = GU ? kGuRows<T> : kDnRows<T>, TH = Book<T>::kBlock;
    const int n = GU ? a.n_ff : a.n_embd;
    if (n % 16 != 0) return false;
    const dim3 grid((unsigned) ((n + R - 1) / R), (unsigned) groups);
    if constexpr (GU) {
        if (ne_max <= 1) pdl_launch(gate_up_planes_kernel<T, 1>, grid, TH, 0, s, a);
        else if (ne_max <= 2) pdl_launch(gate_up_planes_kernel<T, 2>, grid, TH, 0, s, a);
        else pdl_launch(gate_up_planes_kernel<T, 4>, grid, TH, 0, s, a);
    } else {
        if (ne_max <= 1) pdl_launch(down_planes_kernel<T, 1>, grid, TH, 0, s, a);
        else if (ne_max <= 2) pdl_launch(down_planes_kernel<T, 2>, grid, TH, 0, s, a);
        else pdl_launch(down_planes_kernel<T, 4>, grid, TH, 0, s, a);
    }
    return true;
}
template <bool GU>
bool launch_planes(const Args& a, int groups, int ne_max, cudaStream_t s) {
    const int t = GU ? a.tg : a.td;
    return t == kIQ1_SR ? launch_planes_t<GU, kIQ1_SR>(a, groups, ne_max, s)
         : t == kIQ2_XXSR ? launch_planes_t<GU, kIQ2_XXSR>(a, groups, ne_max, s) : false;
}
