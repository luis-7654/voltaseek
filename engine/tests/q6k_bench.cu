// tests/q6k_bench.cu (w3q6k) - isolated microbenchmark of ds4_iq's Q6_K GEMVs on the five decode shapes of a V100 member
// (TP2): the existing kernels (mv_rows_kernel / mv_kernel: q6k_set(0)), PR #27's q6_warp_kernel (q6k_set(1)) and the
// repacked layout's q6r_kernel (fast, R = 1 / 2 / 4 rows a warp where the shape has no tail) and q6r_simple_kernel.
// Every output is compared bit for bit with the existing kernel's.  Weights: random Q6_K bytes (finite F16 d), several
// copies cycled where one copy would fit in the 6 MB L2 (each launch reads cold weights, as the model's do), the
// repacked copy made on the host (ds4_q6k_repack.hpp) and uploaded over the same buffers: < 300 MB of VRAM in all.
// Times: the median of 7 runs of 40 launches, as CUDA graph replays (the engine's decode) and as plain stream launches.
// Also the prompt path's f16_rows (FP16 weights for cuBLAS) of each shape's first <= 1024 rows: old vs repacked layout,
// bit for bit (rows B=0 in the CSV).  VRAM guard: a shape is skipped (SKIP on stderr) unless its buffers leave
// DS4_BENCH_MARGIN_MB (default 300) free; the largest shape (engram) needs ~130 MB + 64 MB.
//
//   CUDA_VISIBLE_DEVICES=0 ./q6k_bench [--quick] > q6k_bench.csv        (exit 0: every output bit-identical)
#include "ds4_iq.cuh"
#include "ds4_q6k_repack.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace iq = maya::ds4::gguf::iq;
namespace q6r = maya::ds4::q6r;

// (ds4_iq.cu's two links into the rest of maya-ds4: no PDL on a V100, no graph journal here)
namespace maya::ds4 {
bool pdl_on() { return false; }
namespace graphs {
bool note(void (*)(), dim3, dim3, size_t, int, const unsigned short*, void* const*) { return false; }
}  // namespace graphs
}  // namespace maya::ds4

#define CU(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            std::exit(10);                                                                       \
        }                                                                                        \
    } while (0)

struct Shape {
    const char* name;
    int k, jobs, rows[4], inputs;   // inputs: distinct activation vectors (qa_kv: one shared)
    int per_step;                   // launches a decode step per GPU (2 halves x 40 layers; Engram 2 halves x 2)
};

int main(int argc, char** argv) {
    const bool quick = argc > 1 && std::strcmp(argv[1], "--quick") == 0;
    int dev = 0;
    CU(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CU(cudaGetDeviceProperties(&prop, dev));
    size_t fr = 0, tot = 0;
    CU(cudaMemGetInfo(&fr, &tot));
    std::fprintf(stderr, "q6k_bench on %s (%d SMs, %.0f MHz), %.0f MB free\n", prop.name, prop.multiProcessorCount,
                 prop.clockRate / 1000.0, fr / 1e6);
    cudaStream_t s;
    CU(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    cudaEvent_t e0, e1;
    CU(cudaEventCreate(&e0));
    CU(cudaEventCreate(&e1));
    const Shape shapes[] = {{"qa_kv", 5120, 2, {1280, 512}, 1, 80},
                            {"qb", 1280, 1, {16384}, 1, 80},
                            {"oa", 4096, 4, {1024, 1024, 1024, 1024}, 4, 80},
                            {"ob", 4096, 1, {5120}, 1, 80},
                            {"engram", 6144, 1, {25600}, 1, 4}};
    std::mt19937_64 rng(4711);
    std::printf("shape,B,kernel,bytes,us_graph,GBs_graph,us_stream,GBs_stream,bitexact,ms_per_step_graph\n");
    int bad = 0;
    for (const Shape& sh : shapes) {
        const int k = sh.k, nsb = k / 32;
        const size_t ld = q6r::row_bytes(k);
        int rows = 0;
        for (int j = 0; j < sh.jobs; ++j) rows += sh.rows[j];
        const size_t bytes = (size_t) rows * ld;
        int copies = (int) std::max<size_t>(1, (48u << 20) / bytes + 1);
        {   // (VRAM guard: the GPUs serve production - leave DS4_BENCH_MARGIN_MB (default 300 MB) free, fewer copies or
            //  the shape skipped where it does not fit)
            const char* mv = std::getenv("DS4_BENCH_MARGIN_MB");
            const size_t margin = (size_t) (mv ? std::atoi(mv) : 300) << 20;
            size_t f = 0, t = 0;
            CU(cudaMemGetInfo(&f, &t));
            const size_t extra = (size_t) 64 << 20;   // (activations, outputs, f16 rows check, context slack)
            if (f < margin + extra + bytes) {
                std::fprintf(stderr, "SKIP %s: %.0f MB free, needs %.0f MB + margin %.0f MB\n", sh.name, f / 1e6,
                             (bytes + extra) / 1e6, margin / 1e6);
                continue;
            }
            copies = (int) std::min<size_t>((size_t) copies, (f - margin - extra) / bytes);
        }
        std::vector<uint8_t> w(bytes);
        for (auto& v : w) v = (uint8_t) rng();
        for (size_t b = 0; b < bytes / 210; ++b) {   // finite d, |d| ~ 2^-6 .. 2^-4 (as a model's)
            w[b * 210 + 209] = (uint8_t) ((w[b * 210 + 209] & 0x83u) | 0x2cu);
        }
        uint8_t* dw = nullptr;
        CU(cudaMalloc(&dw, bytes * copies));
        for (int c = 0; c < copies; ++c) CU(cudaMemcpy(dw + c * bytes, w.data(), bytes, cudaMemcpyHostToDevice));
        // activations: int8 rows (q8, +-127) and F32 scales per 32, [input][8 columns][k]
        std::vector<int8_t> xq((size_t) sh.inputs * 8 * k);
        for (auto& v : xq) v = (int8_t) ((int) (rng() % 255) - 127);
        std::vector<float> xd((size_t) sh.inputs * 8 * nsb);
        std::uniform_real_distribution<float> U(0.001f, 0.05f);
        for (auto& v : xd) v = U(rng);
        int8_t* dxq = nullptr;
        float *dxd = nullptr, *dy = nullptr, *dbias = nullptr;
        CU(cudaMalloc(&dxq, xq.size()));
        CU(cudaMalloc(&dxd, xd.size() * 4));
        CU(cudaMalloc(&dy, (size_t) rows * 8 * 4));
        CU(cudaMalloc(&dbias, (size_t) rows * 4));
        {
            std::vector<float> hb(rows);
            for (auto& v : hb) v = U(rng) - 0.025f;
            CU(cudaMemcpy(dbias, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice));
        }
        CU(cudaMemcpy(dxq, xq.data(), xq.size(), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(dxd, xd.data(), xd.size() * 4, cudaMemcpyHostToDevice));
        std::vector<std::vector<float>> ref(9), refb(9);   // (refb: alpha 0.7071, a bias)
        // the variants: 0 old, 1 fast (#27); after the repack: 2 repack R=2 (tail: its own R), 3 R=1, 4 R=4, 5 simple;
        // a shape with a tail (qb) also 6 / 7: TLLX_LIVE_q6k_repack_tail=0, R=2 / R=1 (the general kernel, a part step)
        const bool tail = nsb % 32 == 8 || nsb % 32 == 16;
        for (int phase = 0; phase < 2; ++phase) {
            if (phase == 1) {   // the repacked layout over the same buffers (host conversion, as the loader's)
                std::vector<uint8_t> wr = w;
                size_t off = 0;
                for (int j = 0; j < sh.jobs; ++j) {   // (each job a matrix of its own, as the loader's)
                    if (!q6r::repack_matrix(wr.data() + off, sh.rows[j], k)) {
                        std::fprintf(stderr, "repack refused\n");
                        return 3;
                    }
                    off += (size_t) sh.rows[j] * ld;
                }
                for (int c = 0; c < copies; ++c) CU(cudaMemcpy(dw + c * bytes, wr.data(), bytes, cudaMemcpyHostToDevice));
            }
            {   // the prompt path: f16_rows (cuBLAS's FP16 weights) of job 0's first rows, bit for bit, and its time
                const int fr = std::min(sh.rows[0], 1024);
                uint16_t* dh = nullptr;
                CU(cudaMalloc(&dh, (size_t) fr * k * 2));
                const int type = phase == 0 ? iq::kQ6_K : iq::kQ6_KR;
                if (!iq::f16_rows(type, dw, k, fr, dh, k, s)) {
                    std::fprintf(stderr, "%s: f16_rows refused (phase %d)\n", sh.name, phase);
                    return 5;
                }
                CU(cudaStreamSynchronize(s));
                CU(cudaGetLastError());
                std::vector<uint16_t> h((size_t) fr * k);
                CU(cudaMemcpy(h.data(), dh, h.size() * 2, cudaMemcpyDeviceToHost));
                static std::vector<uint16_t> h_ref;
                if (phase == 0) h_ref = h;
                const bool same = h == h_ref;
                if (!same) {
                    std::fprintf(stderr, "MISMATCH %s f16 rows\n", sh.name);
                    ++bad;
                }
                float t[7];
                for (float& us : t) {
                    CU(cudaEventRecord(e0, s));
                    for (int i = 0; i < 10; ++i) iq::f16_rows(type, dw, k, fr, dh, k, s);
                    CU(cudaEventRecord(e1, s));
                    CU(cudaEventSynchronize(e1));
                    CU(cudaEventElapsedTime(&us, e0, e1));
                    us *= 100.0f;   // (ms -> us, a launch: 1000 / 10)
                }
                std::sort(t, t + 7);
                const size_t fb = (size_t) fr * ld;
                std::printf("%s,0,%s,%zu,%.3f,%.1f,,,%d,\n", sh.name, phase == 0 ? "f16rows_old" : "f16rows_repack", fb,
                            t[3], fb / (1e3 * t[3]), same ? 1 : 0);
                CU(cudaFree(dh));
            }
            for (int B = 1; B <= 8; ++B) {
                if (quick && B != 1 && B != 2 && B != 5 && B != 8) continue;
                std::vector<int> vars = phase == 0 ? std::vector<int>{0, 1}
                                                   : tail ? std::vector<int>{2, 5, 6, 7} : std::vector<int>{2, 3, 4, 5};
                for (int var : vars) {
                    const int type = phase == 0 ? iq::kQ6_K : iq::kQ6_KR;
                    iq::q6k_set(var == 1 ? 1 : 0);
                    iq::q6k_repack_set(var == 5 ? 0 : 1);
                    iq::q6k_repack_rows_set(var == 3 || var == 7 ? 1 : var == 4 ? 4 : 2);
                    iq::q6k_repack_tail_set(var >= 6 ? 0 : 1);
                    auto jobs_for = [&](int copy, std::vector<iq::MvJob>& J, bool ab = false) {
                        J.assign(sh.jobs, iq::MvJob{});
                        size_t off = (size_t) copy * bytes;
                        int r0 = 0;
                        for (int j = 0; j < sh.jobs; ++j) {
                            iq::MvJob& b = J[j];
                            const int in = j % sh.inputs;
                            b.w = dw + off;
                            b.ld = ld;
                            b.type = type;
                            b.k = k;
                            b.n = sh.rows[j];
                            b.ncol = B;
                            b.xq = dxq + (size_t) in * 8 * k;
                            b.xd = dxd + (size_t) in * 8 * nsb;
                            b.y = dy + (size_t) r0 * B;
                            b.ycs = (size_t) sh.rows[j];
                            b.bias = ab ? dbias + r0 : nullptr;
                            b.alpha = ab ? 0.70710677f : 1.0f;
                            off += (size_t) sh.rows[j] * ld;
                            r0 += sh.rows[j];
                        }
                    };
                    std::vector<std::vector<iq::MvJob>> JJ(copies);
                    for (int c = 0; c < copies; ++c) jobs_for(c, JJ[c]);
                    // correctness: copy 0
                    CU(cudaMemsetAsync(dy, 0xff, (size_t) rows * B * 4, s));
                    if (!iq::mv(JJ[0].data(), sh.jobs, s)) {
                        std::fprintf(stderr, "%s B=%d var %d: mv refused\n", sh.name, B, var);
                        return 4;
                    }
                    CU(cudaStreamSynchronize(s));
                    CU(cudaGetLastError());
                    std::vector<float> y((size_t) rows * B);
                    CU(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
                    if (var == 0) ref[B] = y;
                    const bool same = std::memcmp(y.data(), ref[B].data(), y.size() * 4) == 0;
                    if (!same) {
                        size_t nd = 0, first = 0;
                        for (size_t i = 0; i < y.size(); ++i)
                            if (std::memcmp(&y[i], &ref[B][i], 4)) {
                                if (!nd) first = i;
                                ++nd;
                            }
                        std::fprintf(stderr, "MISMATCH %s B=%d var %d: %zu of %zu differ (first %zu: %.9g vs %.9g)\n",
                                     sh.name, B, var, nd, y.size(), first, y[first], ref[B][first]);
                        ++bad;
                    }
                    {   // the epilogue's other form: alpha 0.7071 and a bias
                        std::vector<iq::MvJob> JB;
                        jobs_for(0, JB, true);
                        CU(cudaMemsetAsync(dy, 0xff, (size_t) rows * B * 4, s));
                        if (!iq::mv(JB.data(), sh.jobs, s)) return 4;
                        CU(cudaStreamSynchronize(s));
                        std::vector<float> yb((size_t) rows * B);
                        CU(cudaMemcpy(yb.data(), dy, yb.size() * 4, cudaMemcpyDeviceToHost));
                        if (var == 0) refb[B] = yb;
                        if (std::memcmp(yb.data(), refb[B].data(), yb.size() * 4) != 0) {
                            std::fprintf(stderr, "MISMATCH (alpha, bias) %s B=%d var %d\n", sh.name, B, var);
                            ++bad;
                        }
                    }
                    // timing: 40 launches cycling the copies, as a graph and as stream launches
                    const int N = 40;
                    auto launch_all = [&] {
                        for (int i = 0; i < N; ++i) iq::mv(JJ[i % copies].data(), sh.jobs, s);
                    };
                    cudaGraph_t g;
                    cudaGraphExec_t ge;
                    CU(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
                    launch_all();
                    CU(cudaStreamEndCapture(s, &g));
                    CU(cudaGraphInstantiate(&ge, g, 0));
                    auto timeit = [&](bool graph) {
                        for (int i = 0; i < 3; ++i) graph ? (void) cudaGraphLaunch(ge, s) : launch_all();
                        float t[7];
                        for (float& us : t) {
                            CU(cudaEventRecord(e0, s));
                            graph ? (void) cudaGraphLaunch(ge, s) : launch_all();
                            CU(cudaEventRecord(e1, s));
                            CU(cudaEventSynchronize(e1));
                            CU(cudaEventElapsedTime(&us, e0, e1));
                            us *= 1000.0f / N;
                        }
                        std::sort(t, t + 7);
                        return t[3];
                    };
                    const float ug = timeit(true), us = timeit(false);
                    CU(cudaGraphExecDestroy(ge));
                    CU(cudaGraphDestroy(g));
                    static const char* names[] = {"old",       "fast27",        "repack_R2",          "repack_R1",
                                                  "repack_R4", "repack_simple", "repack_notail_R2", "repack_notail_R1"};
                    const char* nm = var == 2 && tail ? (nsb % 32 == 8 ? "repack_T4" : "repack_T2") : names[var];
                    std::printf("%s,%d,%s,%zu,%.3f,%.1f,%.3f,%.1f,%d,%.3f\n", sh.name, B, nm, bytes, ug, bytes / (1e3 * ug),
                                us, bytes / (1e3 * us), same ? 1 : 0, ug * sh.per_step / 1e3);
                    std::fflush(stdout);
                }
            }
        }
        CU(cudaFree(dw));
        CU(cudaFree(dxq));
        CU(cudaFree(dxd));
        CU(cudaFree(dy));
        CU(cudaFree(dbias));
    }
    iq::q6k_set(-1);
    iq::q6k_repack_set(-1);
    iq::q6k_repack_rows_set(0);
    iq::q6k_repack_tail_set(-1);
    std::fprintf(stderr, bad ? "q6k_bench: %d MISMATCHES\n" : "q6k_bench: every output bit-identical\n", bad);
    return bad ? 1 : 0;
}
