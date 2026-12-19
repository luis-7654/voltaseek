// Eingebunden im anonymen Namensraum von ds4_iq.cu.
#if !defined(MAYA_USE_HIP)
static std::atomic<int> q6_override{-1};

static bool q6_enabled() {
    static const bool env = [] {
        const char* p = std::getenv("MAYA_DS4_Q6K_FAST");
        if (!p) p = std::getenv("DS4_Q6K_FAST");
        return p && std::strcmp(p, "1") == 0;
    }();
    const int v = q6_override.load(std::memory_order_relaxed);
    return v < 0 ? env : v == 1;
}

// Ein Warp pro Zeile. Vier GGUF-Blöcke = 32 Subblöcke. Der Warp lädt die
// überlappenden ql/qh-Bereiche einmal gemeinsam. Auch am Matrixende weder
// Padding noch einen über die Allokation hinausgehenden Vektor voraussetzen.
template<int NC>
__global__ void __launch_bounds__(kThreads) q6_warp_kernel(const Jobs J) {
    pdl_wait();
    pdl_trigger();
    const MvJob& b = J.j[blockIdx.y];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int row = blockIdx.x * kWarps + warp;
    if (row >= b.n) return;
    __shared__ uint4 buf[kWarps][54]; // 840 Bytes + bis zu 14 Bytes Vorlauf
    uint4* tile = buf[warp];
    const int nsb = b.k / 32;
    float acc[NC] = {};
    for (int base = 0; base < nsb; base += 32) {
        const int count = min(32, nsb - base);
        const uint8_t* src = b.w + size_t(row) * b.ld + (base / 8) * 210;
        const int off = uintptr_t(src) & 15;
        const uint4* in = reinterpret_cast<const uint4*>(src - off);
        const int bytes = off + (count / 8) * 210;
        const int vec = bytes / 16;
        if (lane < vec) tile[lane] = __ldg(in + lane);
        if (lane + 32 < vec) tile[lane + 32] = __ldg(in + lane + 32);
        if (lane < (bytes % 16) / 2)
            reinterpret_cast<uint16_t*>(tile + vec)[lane] = reinterpret_cast<const uint16_t*>(in + vec)[lane];
        __syncwarp();
        if (lane < count) {
            Sub sub;
            decode<kQ6_K>(reinterpret_cast<const uint8_t*>(tile) + off, lane, nullptr, sub);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const int kb = c * nsb + base + lane;
                const int4* x = reinterpret_cast<const int4*>(b.xq) + 2 * kb;
                acc[c] = fmaf(b.xd[kb], sub_dot<kQ6_K, kMinMV>(sub, x[0], x[1]), acc[c]);
            }
        }
        __syncwarp();
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = warp_sum(acc[c]);
        if (!lane) b.y[c * b.ycs + row] = b.alpha * v + (b.bias ? b.bias[row] : 0.0f);
    }
}

static bool q6_warp(const Jobs& J, int nj, int rows, int nc, cudaStream_t s) {
    if (nc > 8 || !q6_enabled()) return false;
    for (int i = 0; i < nj; ++i) {
        const auto& b = J.j[i];
        if (b.ncol != nc || (uintptr_t(b.w) & 15) || (b.ld & 1) ||
            (b.k != 1280 && b.k != 4096 && b.k != 5120 && b.k != 6144)) return false;
    }
    const dim3 grid((rows + kWarps - 1) / kWarps, nj);
#define Q6_CASE(N) case N: pdl_launch(q6_warp_kernel<N>, grid, kThreads, 0, s, J); break
    switch (nc) {
        Q6_CASE(1); Q6_CASE(2); Q6_CASE(3); Q6_CASE(4);
        Q6_CASE(5); Q6_CASE(6); Q6_CASE(7); Q6_CASE(8);
        default: return false;
    }
#undef Q6_CASE
    return true;
}
#endif
