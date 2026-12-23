// Q6_K_R on Volta, synthetic TP2 shapes. Include the real GGUF Q8 producer,
// sharing, dispatch and stores in the comparison. No model or server needed.
#include "ds4_gguf.cuh"
#include "ds4_iq.cuh"
#include "ds4_q6k_repack.hpp"
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace gg = maya::ds4::gguf;
namespace iq = gg::iq;
namespace q6r = maya::ds4::q6r;
namespace x3 = gg::x3;
namespace maya::ds4 {
bool pdl_on() { return false; }
namespace graphs {
bool note(void (*)(), dim3, dim3, size_t, int, const unsigned short*, void* const*) { return false; }
}
}

#define CU(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e)); std::exit(2); \
} } while (0)

static void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(3);
    }
}

struct Shape {
    const char* name;
    int k, jobs, rows[4], inputs;
};

enum class Trial { planes, qb8, qb8_reused, triplet };

template<class Run>
static void compare(const Shape& sh, int width, cudaStream_t s, void* out, size_t bytes, Run run,
                    Trial trial = Trial::planes);

// Compare the Q-B consumer with an independently packed copy of the
// ordinary Q8 rounding. The producer is checked in ds4_multi_attn_test.
static void check_qb(const x3::MvJob& job, cudaStream_t s, bool qb8) {
    const int k = job.m->k, count = k * job.ncol;
    const size_t bytes = (size_t) job.m->n * job.ncol * sizeof(float);
    int8_t* q;
    float* d;
    CU(cudaMalloc(&q, count));
    CU(cudaMalloc(&d, count / 32 * sizeof(float)));
    for (int i = 0; i < job.ncol; ++i)
        gg::q8_round(job.xf + i * k, k, q + i * k, d + i * (k / 32), s);
    std::vector<int8_t> plain(count), packed(count);
    CU(cudaStreamSynchronize(s));
    CU(cudaMemcpy(plain.data(), q, count, cudaMemcpyDeviceToHost));
    for (int i = 0; i < count; ++i)
        packed[(i / k) * k + q6r::x_index(k, (i % k) / 32, i % 32)] = plain[i];
    CU(cudaMemcpy(q, packed.data(), count, cudaMemcpyHostToDevice));
    gg::PreQ8 pre{job.xf, q, d, k, job.ncol, true};
    q6r::x_planes.live.store(1);
    q6r::qb8.live.store(0);
    std::vector<uint8_t> ref(bytes), result(bytes);
    require(gg::mv(&job, 1, s), "Q-B reference refused");
    CU(cudaStreamSynchronize(s));
    CU(cudaMemcpy(ref.data(), job.y, bytes, cudaMemcpyDeviceToHost));
    if (qb8) {
        const Shape reused{"qb_reused", k, 1, {job.m->n}, 1};
        compare(reused, job.ncol, s, job.y, bytes, [&]() {
            require(gg::mv(&job, 1, s, &pre), "Q-B reuse refused");
        }, Trial::qb8_reused);
    }
    q6r::qb8.live.store(qb8);
    for (int mode : {0, 1, 2}) {
        if (mode == 1) {   // mismatch: stale bytes must not be used
            pre.x = job.xf + 1;
            CU(cudaMemsetAsync(q, 0, count, s));
        }
        if (mode == 2) {
            pre.x = job.xf;
            q6r::x_planes.live.store(0);
        }
        CU(cudaMemsetAsync(job.y, 0xa5, bytes, s));
        require(gg::mv(&job, 1, s, &pre), "Q-B reuse refused");
        CU(cudaStreamSynchronize(s));
        CU(cudaMemcpy(result.data(), job.y, bytes, cudaMemcpyDeviceToHost));
        require(result == ref, "Q-B result changed");
    }
    CU(cudaFree(q));
    CU(cudaFree(d));
}

static void reserve_check(size_t need = 0) {
    size_t f, t;
    CU(cudaMemGetInfo(&f, &t));
    require(f >= need + (300u << 20), "Insufficient VRAM for this shape and the 300 MiB reserve");
}

// A silent dispatch fallback would compare a kernel with itself. Also check
// that only the fresh-input arm pays for a Q8 conversion.
static void check_qb_graph(cudaGraph_t g, Trial trial, int arm, int rows, int width) {
    size_t count = 0;
    CU(cudaGraphGetNodes(g, nullptr, &count));
    require(count == (trial == Trial::qb8_reused ? 1u : 2u), "Unexpected Q-B graph size");
    cudaGraphNode_t nodes[2];
    CU(cudaGraphGetNodes(g, nodes, &count));
    int projections = 0;
    for (size_t i = 0; i < count; ++i) {
        cudaKernelNodeParams p{};
        CU(cudaGraphKernelNodeGetParams(nodes[i], &p));
        if (p.gridDim.x != (unsigned) rows / (arm ? 16 : 8) || p.blockDim.x != (arm ? 128u : 256u)) continue;
        ++projections;
        if (trial == Trial::qb8) {
            cudaFuncAttributes attr{};
            int blocks = 0;
            CU(cudaFuncGetAttributes(&attr, p.func));
            CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, p.func, p.blockDim.x, p.sharedMemBytes));
            std::fprintf(stderr, "Q-B B=%d arm=%d regs=%d local_bytes=%zu max_warps_per_sm=%u\n",
                         width, arm, attr.numRegs, attr.localSizeBytes, blocks * p.blockDim.x / 32);
        }
    }
    require(projections == 1, "Q-B launch geometry differs from the selected arm");
}

static void check_triplet_graph(cudaGraph_t g, const Shape& sh, int arm) {
    size_t count = 0;
    CU(cudaGraphGetNodes(g, nullptr, &count));
    std::vector<cudaGraphNode_t> nodes(count);
    CU(cudaGraphGetNodes(g, nodes.data(), &count));
    int projections = 0;
    const bool qb = sh.k == 1280;
    const size_t stage = 3u * (qb ? 40 : q6r::kTripletMaxK / 32) * 36;
    for (auto node : nodes) {
        cudaGraphNodeType type;
        CU(cudaGraphNodeGetType(node, &type));
        if (type != cudaGraphNodeTypeKernel) continue;
        cudaKernelNodeParams p{};
        CU(cudaGraphKernelNodeGetParams(node, &p));
        const unsigned tile = qb ? 16 : 8;
        if (p.gridDim.x != ((unsigned) sh.rows[0] + tile - 1) / tile || p.gridDim.y != (unsigned) sh.jobs ||
            p.blockDim.x != (qb ? 128u : 256u)) continue;
        cudaFuncAttributes attr{};
        CU(cudaFuncGetAttributes(&attr, p.func));
        require((attr.sharedSizeBytes >= stage) == (arm == 1), "Triplet activation staging fallback");
        ++projections;
    }
    require(projections == 1, "Missing or ambiguous triplet projection");
}

template<class Run>
static void compare(const Shape& sh, int width, cudaStream_t s, void* out, size_t bytes, Run run, Trial trial) {
    const bool qb8 = trial == Trial::qb8 || trial == Trial::qb8_reused;
    const bool graph = width == 3;   // time the other widths on the eager multi-client path
    const bool check_graph = graph || qb8;
    std::vector<uint8_t> ref(bytes), result(bytes);
    cudaGraphExec_t exec[2]{};
    auto select = [&](int arm) {
        q6r::triplet.live.store(trial == Trial::triplet && arm);
        if (trial == Trial::triplet) {
            q6r::x_planes.live.store(1);
            q6r::qb8.live.store(1);
            return;
        }
        q6r::x_planes.live.store(qb8 ? 1 : (width ? arm : 0));
        q6r::qb8.live.store(qb8 ? arm : 0);
        q6r::f16_warp.live.store(width ? 0 : arm);
    };
    for (int arm : {0, 1}) {
        select(arm);
        CU(cudaMemsetAsync(out, arm ? 0x5a : 0xa5, bytes, s));
        run();
        CU(cudaStreamSynchronize(s));
        if (check_graph) {
            std::vector<uint8_t> eager(bytes);
            CU(cudaMemcpy(eager.data(), out, bytes, cudaMemcpyDeviceToHost));
            cudaGraph_t g;
            CU(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            run();
            CU(cudaStreamEndCapture(s, &g));
            if (qb8) check_qb_graph(g, trial, arm, sh.rows[0], width);
            if (trial == Trial::triplet) check_triplet_graph(g, sh, arm);
            CU(cudaGraphInstantiate(&exec[arm], g, 0));
            CU(cudaGraphDestroy(g));
            CU(cudaMemsetAsync(out, arm ? 0x33 : 0xcc, bytes, s));
            CU(cudaGraphLaunch(exec[arm], s));
            CU(cudaStreamSynchronize(s));
            CU(cudaMemcpy(result.data(), out, bytes, cudaMemcpyDeviceToHost));
            require(eager == result, "Eager and graph results differ");
        }
        CU(cudaMemcpy((arm ? result : ref).data(), out, bytes, cudaMemcpyDeviceToHost));
    }
    if (ref != result) {
        const auto first = std::mismatch(ref.begin(), ref.end(), result.begin()).first - ref.begin();
        std::fprintf(stderr, "Mismatch %s B=%d at byte %td of %zu\n", sh.name, width, first, bytes);
        std::exit(4);
    }
    cudaEvent_t start, stop;
    CU(cudaEventCreate(&start));
    CU(cudaEventCreate(&stop));
    constexpr int repeats = 12;
    for (int round = 0; round < 4; ++round) {
        int position = 0;
        for (int arm : {0, 1, 1, 0}) {
            select(arm);
            auto invoke = [&]() {
                if (graph) CU(cudaGraphLaunch(exec[arm], s));
                else run();
            };
            for (int i = 0; i < 3; ++i) invoke();
            CU(cudaEventRecord(start, s));
            for (int i = 0; i < repeats; ++i) invoke();
            CU(cudaEventRecord(stop, s));
            CU(cudaEventSynchronize(stop));
            float ms = 0;
            CU(cudaEventElapsedTime(&ms, start, stop));
            std::printf("%s,%d,%d,%s,%d,%d,%d,%.4f\n", sh.name, sh.rows[0], width,
                        graph ? "graph" : "stream", round, position++, arm, ms * 1000 / repeats);
        }
    }
    CU(cudaEventDestroy(start));
    CU(cudaEventDestroy(stop));
    if (check_graph) for (auto instance : exec) CU(cudaGraphExecDestroy(instance));
    std::fflush(stdout);
}

int main(int argc, char** argv) {
    const bool small = argc == 2 && std::strcmp(argv[1], "--compact") == 0;
    const bool qb8 = argc == 2 && std::strcmp(argv[1], "--qb8") == 0;
    const bool triplet = argc == 2 && std::strcmp(argv[1], "--triplet") == 0;
    require(argc == 1 || small || qb8 || triplet, "usage: ds4_q6k_paths_bench [--compact | --qb8 | --triplet]");
    int devices = 0;
    CU(cudaGetDeviceCount(&devices));
    require(devices == 1, "Select a single GPU with CUDA_VISIBLE_DEVICES");
    cudaStream_t s;
    CU(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    reserve_check(32u << 20);
    require(gg::prepare(s), "Cannot allocate GGUF scratch");
    gg::q8_mode(3);
    require(!(triplet || qb8) || gg::q8_batch(), "Q-B activation planes require Q8 batching");
    iq::q6k_repack_set(1);
    iq::q6k_repack_rows_set(1);
    iq::q6k_repack_tail_set(0);
    const Shape shapes[] = {{"qa_kv", 5120, 2, {1280, 512}, 1}, {"qb", 1280, 1, {16384}, 1},
                            {"oa", 4096, 4, {1024, 1024, 1024, 1024}, 4}, {"ob", 4096, 1, {5120}, 1},
                            {"engram", 6144, 1, {small ? 4096 : 25600}, 1},
                            {"qb_partial", 1280, 1, {72}, 1}, {"qa_partial", 5120, 1, {70}, 1}};
    std::mt19937 rng(4711);
    std::printf("shape,rows0,B,launch,round,position,candidate,us\n");
    size_t decode = 0, prompt = 0;
    for (const auto& sh : shapes) {
        const int k = sh.k, rows = sh.rows[0] + sh.rows[1] + sh.rows[2] + sh.rows[3];
        const bool partial = rows < 128;
        if (partial && !triplet) continue;
        if (qb8 && k != 1280) continue;
        const size_t ld = q6r::row_bytes(k);
        const int fr = std::min(sh.rows[0], 1024);
        const size_t x_len = (size_t) sh.inputs * k * 16;
        const size_t out_bytes = std::max((size_t) rows * 16 * 4, (size_t) fr * k * 2);
        reserve_check(rows * ld + x_len * 4 + out_bytes + (16u << 20));
        // Every bit pattern in the code planes is valid. Keep d finite.
        std::vector<uint8_t> w(rows * ld);
        for (auto& v : w) v = (uint8_t) rng();
        for (int r = 0; r < rows; ++r) {
            const auto o = q6r::row_at(k, r, ld);
            for (int b = 0; b < k / 256; ++b) {
                uint8_t& hi = w[o.d + q6r::d_step(8 * b, o.step) + 1];
                hi = (hi & 0x83u) | 0x2cu;
            }
        }
        std::vector<float> x(x_len);
        for (auto& v : x) v = (float) ((int) (rng() % 2001) - 1000) / 997.0f;
        std::fill_n(x.begin(), 32, 0.0f);
        uint8_t* dw;
        float *dx, *out;
        CU(cudaMalloc(&dw, w.size()));
        CU(cudaMalloc(&dx, x_len * 4));
        CU(cudaMalloc(&out, out_bytes));
        CU(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(dx, x.data(), x_len * 4, cudaMemcpyHostToDevice));
        reserve_check();
        auto expand = [&]() {
            require(iq::f16_rows(iq::kQ6_KR, dw, k, fr, (uint16_t*) out, k, s), "FP16 rows refused");
        };
        if (&sh == shapes || qb8) {
            // Let the GPU leave its idle clock before the first timed shape.
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
            do {
                for (int i = 0; i < 16; ++i) expand();
                CU(cudaStreamSynchronize(s));
            } while (std::chrono::steady_clock::now() < deadline);
        }
        if (!qb8 && !triplet) {
            compare(sh, 0, s, out, (size_t) fr * k * 2, expand);
            prompt += (size_t) fr * k;
        }
        for (int width = 1; width <= 16; ++width) {
            if (triplet && width != 3) continue;
            if (qb8) require(q6r::can_qb8(sh.jobs, k, rows, width), "Ineligible Q-B benchmark shape");
            x3::Mat mats[4]{};
            x3::MvJob jobs[4]{};
            int off = 0;
            for (int j = 0; j < sh.jobs; ++j) {
                auto& m = mats[j];
                m.raw = dw + off * ld;
                m.fmt = gg::kFmtGG;
                m.gg_type = iq::kQ6_KR;
                m.n = sh.rows[j];
                m.k = k;
                m.ld = (int) ld;
                auto& job = jobs[j];
                job.m = &m;
                job.xf = dx + (j % sh.inputs) * k * 16;
                job.xf_cs = k;
                job.ncol = width;
                job.y = out + off * width;
                job.y_cs = m.n;
                if (width % 4 == 0 || partial) { job.alpha = 0.70710677f; job.bias = dx; }
                off += m.n;
            }
            compare(sh, width, s, out, (size_t) rows * width * 4, [&]() {
                require(gg::mv(jobs, sh.jobs, s), "GGUF quantization / GEMV refused");
            }, triplet ? Trial::triplet : qb8 ? Trial::qb8 : Trial::planes);
            if (!triplet && k == 1280 && sh.jobs == 1) check_qb(jobs[0], s, qb8);
            decode += (size_t) rows * width * (qb8 ? 2 : 1);
        }
        CU(cudaFree(out));
        CU(cudaFree(dx));
        CU(cudaFree(dw));
    }
    CU(cudaStreamDestroy(s));
    std::fprintf(stderr, "Parity OK: %zu Decode FP32 results, %zu Prefill FP16 weights\n", decode, prompt);
}
