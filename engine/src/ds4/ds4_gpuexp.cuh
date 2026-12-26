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

bool gpuexp_launch(const Args& a, int groups, unsigned* counters, cudaStream_t s) {
    if (a.tg == kIQ1_SR) gpuexp_round_t<kIQ1_SR>(a, groups, counters, s);
    else if (!g_iq_lean.load(std::memory_order_relaxed)) return false;
    else if (a.tg == kIQ2_XXSR) gpuexp_round_t<kIQ2_XXSR>(a, groups, counters, s);
    else if (a.tg == kIQ2_XSR) gpuexp_round_t<kIQ2_XSR>(a, groups, counters, s);
    else return false;
    return true;
}

// One expert shared by the test groups. Groups of sizes
// 1..8, permuted entries, extra empty grid rows and a zero input row.
template <int T>
std::string gpuexp_twins_t(cudaStream_t s, int ff, int id) {
    constexpr int E = 5120, N = 36, G = 8;
    check::Twins t(s);
    const size_t gb = row_bytes_t<T>(E) * ff;
    std::vector<uint8_t> raw, planes;
    if (!twin_experts<kValues<T>, T>(t, E, ff, 1, gb, 3 * gb, raw, planes)) return "repack";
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
        a.tg = a.td = T, a.n_embd = E, a.n_ff = ff, a.limit = 10.0f;
        a.tr[1] = gb, a.tr[2] = 2 * gb;
        a.grp_ptr = t.at<unsigned long long>(ptr, side), a.n_groups = t.at<int>(count, side);
        a.grp_ent = t.at<int>(ent, side), a.grp_start = t.at<int>(start, side);
        a.xq = t.at<int8_t>(xq, side), a.xd = t.at<float>(xd, side);
        a.h = t.at<float>(h, side), a.hq = t.at<int8_t>(hq, side);
        a.hd = t.at<float>(hd, side), a.hs = t.at<int2>(hs, side);
        if (!side) {
            launch_planes_ne<true, T, 2, 2>(a, G + 3, s);
            gguf::act_q8k(a.h, N, ff, t.at<int8_t>(hq, side), t.at<float>(hd, side), t.at<int2>(hs, side), s);
        } else {
            for (int rep = 0; rep < 4; ++rep)
                gpuexp_round_t<T>(a, G + 3, t.at<unsigned>(counters, side), s);
        }
    }
    int at = -1;
    if (cudaGetLastError() != cudaSuccess || !t.same(&at)) return "launch or mismatch in buffer " + std::to_string(at);
    return {};
}

bool gpuexp_twins(cudaStream_t s, int id, std::string& err) {
    const SwitchFor lean(g_iq_lean, 1);
    for (int ff : {768, 1024, 1280})
        for (auto run : {gpuexp_twins_t<kIQ1_SR>, gpuexp_twins_t<kIQ2_XXSR>, gpuexp_twins_t<kIQ2_XSR>}) {
            err = run(s, ff, id);
            if (!err.empty()) return err = "FF " + std::to_string(ff) + ": " + err, false;
        }
    return true;
}
