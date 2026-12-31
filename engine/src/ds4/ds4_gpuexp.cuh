// Included in ds4_iq.cu's anonymous namespace. The last writer of a
// 256-value stripe rounds it for all entries of the group. Counters wrap
// exactly once per invocation, even when the next window changes shape.
__device__ __forceinline__ void gpuexp_quant(const Args& a, int e, int stripe) {
    // Match q8k_quant_kernel, including the first signed maximum on ties,
    // NaN comparisons, zero blocks and the rounding before nearest_int.
    __shared__ float mag[8], scale, inv;
    __shared__ int pos[8];
    const int j = threadIdx.x, lane = j & 31, w = j >> 5;
    const int at = e * a.n_ff + stripe * 256;
    const volatile float* x = a.h + at;
    float v = 0;
    if (j < 256) {
        v = x[j];
        float m = fabsf(v);
        int ix = j;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, m, o);
            const int i = __shfl_xor_sync(0xffffffffu, ix, o);
            if (other > m || (other == m && i < ix)) m = other, ix = i;
        }
        if (!lane) mag[w] = m, pos[w] = ix;
    }
    __syncthreads();
    if (!j) {
        for (int i = 1; i < 8; ++i)
            if (mag[i] > mag[0] || (mag[i] == mag[0] && pos[i] < pos[0])) mag[0] = mag[i], pos[0] = pos[i];
        scale = mag[0] > 0 ? __fdiv_rn(-127.0f, x[pos[0]]) : 0.0f;
        inv = mag[0] > 0 ? __fdiv_rn(1.0f, scale) : 0.0f;
    }
    __syncthreads();
    if (j < 256) {
        const int bits = __float_as_int(__fadd_rn(__fmul_rn(scale, v), 12582912.0f));
        const int8_t q = mag[0] > 0 ? (int8_t) min(127, (bits & 0x7fffff) - 0x400000) : 0;
        const_cast<int8_t*>(a.hq)[at + j] = q;
        int sum = q;
#pragma unroll
        for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        if (!lane) {
            const_cast<float*>(a.hd)[at / 32 + w] = inv;
            const_cast<int2*>(a.hs)[at / 32 + w] = make_int2(-14 * sum, -18 * sum);
        }
    }
    __syncthreads();
}

template <int T>
__device__ __forceinline__ bool gpuexp_stripe(const Args& a, int grp, int bx, unsigned* counters) {
    constexpr unsigned count = 256 / (2 * kGuRows<T, 2>);
    const int stripe = bx / count;
    __shared__ int last;
    // Publish all h stores to the last CTA. The volatile reload bypasses L1.
    __syncthreads();
    if (!threadIdx.x) {
        __threadfence();
        last = atomicInc(counters + 5 * grp + stripe, count - 1) == count - 1;
        if (last) __threadfence();
    }
    __syncthreads();
    if (last)
        for (int m = a.grp_start[grp]; m < a.grp_start[grp + 1]; ++m)
            gpuexp_quant(a, a.grp_ent[m], stripe);
    return last;
}

template <int T>
__global__ void __launch_bounds__(Book<T>::kBlock, 512 / Book<T>::kBlock)
gpuexp_round_kernel(const Args a, unsigned* counters) {
    pdl_wait();
    pdl_trigger();
    if ((int) blockIdx.y >= *a.n_groups) return;
    constexpr bool lean = T != kIQ1_SR;
    using B = typename BookOf<T, lean>::type;
    __shared__ __align__(16) uint32_t tab[B::kWords];
    gate_up_planes_block<T, 2, 2, lean>(a, blockIdx.y, blockIdx.x, tab, true);
    gpuexp_stripe<T>(a, blockIdx.y, blockIdx.x, counters);
}

template <int T>
void gpuexp_round_t(const Args& a, int groups, unsigned* counters, cudaStream_t s) {
    const dim3 grid(a.n_ff / (2 * kGuRows<T, 2>), groups);
    iq_max_shared<gpuexp_round_kernel<T>>(s);
    pdl_launch(gpuexp_round_kernel<T>, grid, Book<T>::kBlock, 0, s, a, counters);
}

// A block never waits for a ticket yet to be issued. Gate tickets are
// issued first, so every producer has a resident CTA before Down can wait.
// 0..639: stripe arrivals, 640..767: ready stripes + readers, 768: ticket.
template <int TG, int TD>
__global__ void __launch_bounds__(Book<TG>::kBlock, 512 / Book<TG>::kBlock)
gpuexp_ticket_kernel(const Args a, unsigned* counters) {
    pdl_wait();
    pdl_trigger();
    constexpr int threads = Book<TG>::kBlock;
    using Gu = typename BookOf<TG, TG != kIQ1_SR>::type;
    using Dn = typename BookOf<TD, TD != kIQ1_SR>::type;
    __shared__ __align__(16) uint32_t tab[Gu::kWords > Dn::kWords ? Gu::kWords : Dn::kWords];
    __shared__ unsigned ticket;
    const unsigned ng = *a.n_groups, gu = a.n_ff / (2 * kGuRows<TG, 2>), dn = a.n_embd / (threads / 4);
    const unsigned total = ng * (gu + dn), stripes = a.n_ff / 256;
    bool gate_loaded = false, down_loaded = false;
    for (;;) {
        // One terminal ticket per CTA resets the counter on the last exit.
        __syncthreads();
        if (!threadIdx.x) ticket = atomicInc(counters + 768, total + gridDim.x - 1);
        __syncthreads();
        const unsigned job = ticket;
        if (job >= total) break;
        if (job < ng * gu) {
            const unsigned g = job / gu, bx = job % gu;
            gate_up_planes_block<TG, 2, 2, TG != kIQ1_SR>(a, g, bx, tab, !gate_loaded);
            gate_loaded = true;
            if (gpuexp_stripe<TG>(a, g, bx, counters) && !threadIdx.x) {
                __threadfence();
                atomicAdd(counters + 640 + g, 1u);
            }
            continue;
        }
        const unsigned g = (job - ng * gu) / dn, bx = (job - ng * gu) % dn;
        if (!down_loaded && (TG != TD || !gate_loaded)) {
            if constexpr (threads == Dn::kBlock) Dn::load(tab);
            else {
                // IQ1_S -> XXS changes book with only 256 threads.
                static_assert(TG == kIQ1_SR && TD == kIQ2_XXSR);
#pragma unroll
                for (int i = threadIdx.x; i < 4096; i += threads)
                    reinterpret_cast<uint2*>(tab)[i] = reinterpret_cast<const uint2*>(iq2xxs_grid)[i >> 4];
            }
        }
        down_loaded = true;
        if (!threadIdx.x) {
            unsigned* ready = counters + 640 + g;
            while (atomicAdd(ready, 0u) < stripes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                __nanosleep(64);
#endif
            }
            __threadfence();
            // The final reader wraps only after every peer has seen ready.
            atomicInc(ready, stripes + dn - 1);
        }
        __syncthreads();
        down_planes_block<TD, 2, 2, TD != kIQ1_SR, threads, true>(a, g, bx, tab);
    }
}

template <int TG, int TD>
void gpuexp_ticket_t(const Args& a, unsigned* counters, cudaStream_t s) {
    iq_max_shared<gpuexp_ticket_kernel<TG, TD>>(s);
    pdl_launch(gpuexp_ticket_kernel<TG, TD>, dim3(160), Book<TG>::kBlock, 0, s, a, counters);
}

// Compare and poison between repetitions. A stale read must not pass just
// because the previous grid wrote exactly the same activation.
__global__ void gpuexp_compare(Args ref, Args got, int n, unsigned* bad) {
    pdl_wait();
    pdl_trigger();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const auto test = [&](const void* src, const void* dst, int words) {
        if (i < words) {
            unsigned* p = (unsigned*) dst + i;
            if (((const unsigned*) src)[i] != *p) atomicExch(bad, 1u);
            *p = 0x7fffffffu;
        }
    };
    test(ref.h, got.h, n * ref.n_ff);
    test(ref.hq, got.hq, n * ref.n_ff / 4);
    test(ref.hd, got.hd, n * ref.n_ff / 32);
    test(ref.hs, got.hs, n * ref.n_ff / 16);
    test(ref.part, got.part, n * ref.n_embd);
}

int gpuexp_launch(const Args& a, int groups, unsigned* counters, cudaStream_t s, bool ticket) {
    if (ticket) {
        if (a.tg == kIQ1_SR && a.td == kIQ1_SR) gpuexp_ticket_t<kIQ1_SR, kIQ1_SR>(a, counters, s);
        else if (!g_iq_lean.load(std::memory_order_relaxed)) return 0;
        else if (a.tg == kIQ1_SR && a.td == kIQ2_XXSR) gpuexp_ticket_t<kIQ1_SR, kIQ2_XXSR>(a, counters, s);
        else if (a.tg == kIQ2_XXSR && a.td == kIQ2_XXSR) gpuexp_ticket_t<kIQ2_XXSR, kIQ2_XXSR>(a, counters, s);
        else if (a.tg == kIQ2_XXSR && a.td == kIQ2_XSR) gpuexp_ticket_t<kIQ2_XXSR, kIQ2_XSR>(a, counters, s);
        else if (a.tg == kIQ2_XXSR && a.td == kIQ2_SR) gpuexp_ticket_t<kIQ2_XXSR, kIQ2_SR>(a, counters, s);
        else if (a.tg == kIQ2_XSR && a.td == kIQ2_XSR) gpuexp_ticket_t<kIQ2_XSR, kIQ2_XSR>(a, counters, s);
        else return 0;
        return 2;
    }
    if (a.tg == kIQ1_SR) gpuexp_round_t<kIQ1_SR>(a, groups, counters, s);
    else if (!g_iq_lean.load(std::memory_order_relaxed)) return false;
    else if (a.tg == kIQ2_XXSR) gpuexp_round_t<kIQ2_XXSR>(a, groups, counters, s);
    else if (a.tg == kIQ2_XSR) gpuexp_round_t<kIQ2_XSR>(a, groups, counters, s);
    else return false;
    return true;
}

__global__ void __launch_bounds__(256, 3) gpuexp_iq1cta_kernel(const Args a) {
    pdl_wait();
    pdl_trigger();
    __shared__ __align__(16) uint32_t tab[Book<kIQ1_SR>::kWords];
    gate_up_planes_block<kIQ1_SR, 2, 2, false>(a, blockIdx.y, blockIdx.x, tab, true);
}

// Four entries from the same expert share a weight load. Keep the two
// independent FMA chains per row and the preload of the two-entry form.
template <int T>
__global__ void __launch_bounds__(Book<T>::kBlock, 512 / Book<T>::kBlock)
gpuexp_ne4_kernel(const Args a) {
    pdl_wait();
    pdl_trigger();
    constexpr bool lean = T != kIQ1_SR;
    using B = typename BookOf<T, lean>::type;
    __shared__ __align__(16) uint32_t tab[B::kWords];
    gate_up_planes_block<T, 4, 2, lean, true>(a, blockIdx.y, blockIdx.x, tab, true);
}

// Wave 20: fused 4-way replicated SMEM LUT + NE=4 + preload for IQ1_S gate/up (40 KiB SMEM, 2 blocks/SM on Volta).
__global__ void __launch_bounds__(256, 2) gpuexp_iq1_lut4_ne4_kernel(const Args a) {
    using B = Book<kIQ1_SR, 4>;
    pdl_wait();
    pdl_trigger();
    __shared__ __align__(16) uint32_t tab[B::kWords];
    gate_up_planes_block<kIQ1_SR, 4, 2, false, true, B>(a, blockIdx.y, blockIdx.x, tab, true);
}

// Wave 20: NE=4 + preload Down kernel (Book<kIQ1_SR, 4> for IQ1_S; Lean<T> for IQ2_*; 0-B spill on sm_70).
template <int T, bool Lut4 = false>
__global__ void __launch_bounds__(Book<T>::kBlock, 512 / Book<T>::kBlock)
gpuexp_dn_ne4_kernel(const Args a) {
    pdl_wait();
    pdl_trigger();
    constexpr bool lean = T != kIQ1_SR;
    using B = std::conditional_t<T == kIQ1_SR && Lut4, Book<kIQ1_SR, 4>, typename BookOf<T, lean>::type>;
    __shared__ __align__(16) uint32_t tab[B::kWords];
    down_planes_block<T, 4, 2, lean, Book<T>::kBlock, false, B, true>(a, blockIdx.y, blockIdx.x, tab);
}

template <int T>
void gpuexp_ne4_t(const Args& a, int groups, cudaStream_t s) {
    const dim3 grid(a.n_ff / (2 * kGuRows<T, 2>), groups);
    iq_max_shared<gpuexp_ne4_kernel<T>>(s);
    pdl_launch(gpuexp_ne4_kernel<T>, grid, Book<T>::kBlock, 0, s, a);
}

template <int T, bool Lut4 = false>
void gpuexp_dn_ne4_t(const Args& a, int groups, cudaStream_t s) {
    const dim3 grid((a.n_embd + kDnRows<T, 2> - 1) / kDnRows<T, 2>, groups);
    iq_max_shared<gpuexp_dn_ne4_kernel<T, Lut4>>(s);
    pdl_launch(gpuexp_dn_ne4_kernel<T, Lut4>, grid, Book<T>::kBlock, 0, s, a);
}

bool gpuexp_gate(const Args& a, int groups, int entries, cudaStream_t s, bool iq1, int wide, bool lut4 = false) {
    if (wide && entries >= 2) {
        if (a.tg == kIQ1_SR) {
            if (wide >= 2 || lut4) {
                const dim3 grid(a.n_ff / (2 * kGuRows<kIQ1_SR, 2>), groups);
                iq_max_shared<gpuexp_iq1_lut4_ne4_kernel>(s);
                pdl_launch(gpuexp_iq1_lut4_ne4_kernel, grid, 256, 0, s, a);
            } else {
                gpuexp_ne4_t<kIQ1_SR>(a, groups, s);
            }
        } else if (!g_iq_lean.load(std::memory_order_relaxed)) return false;
        else if (a.tg == kIQ2_XXSR) gpuexp_ne4_t<kIQ2_XXSR>(a, groups, s);
        else if (a.tg == kIQ2_XSR) gpuexp_ne4_t<kIQ2_XSR>(a, groups, s);
        else return false;
        return true;
    }
    if (a.tg == kIQ1_SR && entries == 2 && iq1) {
        const dim3 grid(a.n_ff / (2 * kGuRows<kIQ1_SR, 2>), groups);
        iq_max_shared<gpuexp_iq1cta_kernel>(s);
        pdl_launch(gpuexp_iq1cta_kernel, grid, 256, 0, s, a);
        return true;
    }
    return false;
}

bool gpuexp_down(const Args& a, int groups, int entries, cudaStream_t s, int wide) {
    if (wide < 2 || entries < 2) return false;
    if (a.td == kIQ1_SR) {
        gpuexp_dn_ne4_t<kIQ1_SR, true>(a, groups, s);
        return true;
    }
    if (!g_iq_lean.load(std::memory_order_relaxed)) return false;
    if (a.td == kIQ2_XXSR) gpuexp_dn_ne4_t<kIQ2_XXSR>(a, groups, s);
    else if (a.td == kIQ2_XSR) gpuexp_dn_ne4_t<kIQ2_XSR>(a, groups, s);
    else if (a.td == kIQ2_SR) gpuexp_dn_ne4_t<kIQ2_SR>(a, groups, s);
    else return false;
    return true;
}

// One expert shared by the test groups. Groups of sizes
// 1..8, permuted entries, extra empty grid rows and a zero input row.
template <int T, int TD = T>
std::string gpuexp_twins_t(cudaStream_t s, int ff, int id) {
    constexpr int E = 5120, N = 36, G = 8;
    check::Twins t(s);
    const size_t gb = row_bytes_t<T>(E) * ff;
    std::vector<uint8_t> raw, planes;
    if (!twin_experts<kValues<T>, T>(t, E, ff, 1, gb, 3 * gb, raw, planes)) return "repack";
    if constexpr (TD != T) {
        const size_t db = row_bytes_t<TD>(ff) * E;
        planes.resize(2 * gb + db);
        auto* down = planes.data() + 2 * gb;
        for (size_t j = 0; j < db; ++j) down[j] = (uint8_t) t.bits();
        for (size_t j = 1; j < db; j += Ty<TD>::B) down[j] = (down[j] & 0x8f) | 0x10;
        if (!iqr::repack(TD, down, E, ff)) return "down repack";
    }
    const bool ticket = id == w15::gpuexp_ticket;
    int part = t.floats(N * E, 0.1f, true);
    Args ref;
    size_t i = 0;
    int w = t.add<uint8_t>(planes.size(), false, [&] { return planes[i++]; });
    int xq = t.add<int8_t>(5 * E, false, [&, j = 0]() mutable { return j++ < E ? 0 : (int8_t) t.bits(); });
    int xd = t.floats(5 * E / 32, 0.01f);
    int h = t.floats(N * ff, 0.1f, true), hd = t.floats(N * ff / 32, 0.1f, true);
    int hq = t.add<int8_t>(N * ff, true, [] { return 7; });
    int hs = t.add<int2>(N * ff / 32, true, [] { return make_int2(7, 7); });
    int start = t.add<int>(G + 1, false, [n = 0]() mutable { ++n; return (n - 1) * n / 2; });
    int ent = t.add<int>(N, false, [n = 0]() mutable { return n++ * 7 % N; });
    int count = t.add<int>(1, false, [] { return 8; });
    int counters = t.add<unsigned>(1024, true, [] { return 0u; });
    for (int side = 0; side < 2; ++side) {
        int ptr = t.add<unsigned long long>(G, false, [&] { return (uintptr_t) t.at<uint8_t>(w, side); });
        if (!t.ok()) return "allocation or copy";
        Args a;
        a.tg = T, a.td = TD, a.part = t.at<float>(part, side), a.n_embd = E, a.n_ff = ff, a.limit = 10.0f;
        a.tr[1] = gb, a.tr[2] = 2 * gb;
        a.grp_ptr = t.at<unsigned long long>(ptr, side), a.n_groups = t.at<int>(count, side);
        a.grp_ent = t.at<int>(ent, side), a.grp_start = t.at<int>(start, side);
        a.xq = t.at<int8_t>(xq, side), a.xd = t.at<float>(xd, side);
        a.h = t.at<float>(h, side), a.hq = t.at<int8_t>(hq, side);
        a.hd = t.at<float>(hd, side), a.hs = t.at<int2>(hs, side);
        if (!side) {
            launch_planes_ne<true, T, 2, 2>(a, G + 3, s);
            gguf::act_q8k(a.h, N, ff, t.at<int8_t>(hq, side), t.at<float>(hd, side), t.at<int2>(hs, side), s);
            if (ticket || id == w15::gpuexp_ne4) launch_planes_ne<false, TD, 2, 2>(a, G + 3, s);
            ref = a;
        } else if (id == w15::gpuexp_iq1cta || id == w15::gpuexp_ne4) {
            const int ne4_mode = id == w15::gpuexp_ne4 ? 2 : 0;
            if (!gpuexp_gate(a, G + 3, 2, s, id == w15::gpuexp_iq1cta, ne4_mode, ne4_mode >= 2)) return "gate refused";
            gguf::act_q8k(a.h, N, ff, t.at<int8_t>(hq, side), t.at<float>(hd, side), t.at<int2>(hs, side), s);
            if (id == w15::gpuexp_ne4 && !gpuexp_down(a, G + 3, 2, s, ne4_mode)) return "down refused";
        } else if (ticket) {
            unsigned* state = t.at<unsigned>(counters, side);
            const int reps = T == kIQ1_SR && TD == kIQ2_XXSR && ff == 1280 ? 1000 : 2;
            for (int rep = 0; rep < reps; ++rep) {
                gpuexp_ticket_t<T, TD>(a, state, s);
                if (rep + 1 < reps)
                    pdl_launch(gpuexp_compare, dim3(N * E / 256), 256, 0, s, ref, a, N, state + 769);
            }
        } else {
            for (int rep = 0; rep < 4; ++rep)
                gpuexp_round_t<T>(a, G + 3, t.at<unsigned>(counters, side), s);
        }
    }
    int at = -1;
    if (cudaGetLastError() != cudaSuccess || !t.same(&at)) return "launch or mismatch in buffer " + std::to_string(at);
    return {};
}

__device__ unsigned gpuexp_bins[17];
__global__ void gpuexp_hist_kernel(const int* start, const int* count) {
    pdl_wait();
    pdl_trigger();
    const int g = threadIdx.x;
    if (g < *count) atomicAdd(gpuexp_bins + min(16, start[g + 1] - start[g]), 1u);
}

// Only between windows. Drain the histogram at switch-off.
bool gpuexp_drain(cudaStream_t s, unsigned (&bins)[17]) {
    const unsigned zero[17] = {};
    if (cudaMemcpyFromSymbolAsync(bins, gpuexp_bins, sizeof(bins), 0, cudaMemcpyDeviceToHost, s) != cudaSuccess)
        return false;
    const auto rc = cudaMemcpyToSymbolAsync(gpuexp_bins, zero, sizeof(zero), 0, cudaMemcpyHostToDevice, s);
    return cudaStreamSynchronize(s) == cudaSuccess && rc == cudaSuccess;
}
bool gpuexp_hist_twins(cudaStream_t s) {
    check::Twins t(s);
    unsigned bins[17] = {};
    int start = t.add<int>(5, false, [i = 0]() mutable { return std::array{0, 1, 4, 7, 23}[i++]; });
    int count = t.add<int>(1, false, [] { return 4; });
    if (!t.ok() || !gpuexp_drain(s, bins)) return false;
    pdl_launch(gpuexp_hist_kernel, 1, 128, 0, s, t.at<int>(start, 1), t.at<int>(count, 1));
    if (cudaGetLastError() != cudaSuccess || !gpuexp_drain(s, bins)) return false;
    for (int i = 0; i <= 16; ++i)
        if (bins[i] != (i == 3 ? 2u : i == 1 || i == 16 ? 1u : 0u)) return false;
    return true;
}

bool gpuexp_twins(cudaStream_t s, int id, std::string& err) {
    if (id == w15::gpuexp_hist) {
        if (!gpuexp_hist_twins(s)) return err = "group histogram or CUDA call failed", false;
        return true;
    }
    const SwitchFor lean(g_iq_lean, 1);
    const auto runs = std::array{gpuexp_twins_t<kIQ1_SR>, gpuexp_twins_t<kIQ2_XXSR>, gpuexp_twins_t<kIQ2_XSR>,
                                 gpuexp_twins_t<kIQ1_SR, kIQ2_XXSR>, gpuexp_twins_t<kIQ2_XXSR, kIQ2_XSR>,
                                 gpuexp_twins_t<kIQ2_XXSR, kIQ2_SR>};
    for (int ff : {768, 1024, 1280})
        for (int j = 0; j < (id == w15::gpuexp_ticket || id == w15::gpuexp_ne4 ? 6 : id == w15::gpuexp_iq1cta ? 1 : 3); ++j) {
            auto run = runs[j];
            err = run(s, ff, id);
            if (!err.empty()) return err = "FF " + std::to_string(ff) + ": " + err, false;
        }
    return true;
}
