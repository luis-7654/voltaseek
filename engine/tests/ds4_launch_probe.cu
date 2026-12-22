// What a chain of short kernels costs on one GPU while its second stream is idle, blocked or polling, and how much of
// that depends on the NUMA node the driver's host memory lies on. No model: 0.4 GB of VRAM and a few seconds.
//
//   ds4_launch_probe --dev 0 --node 0|1|-1 [--hold S]
//
// --node: where the context is made (-1: wherever the thread runs). --hold: seconds to stay at the end, for a look at
// /proc/PID/pagemap from outside.
//
// A decode window on two GPUs is 80 half layers of about 25 kernels. In the traces of two and three users each kernel
// of GPU 0's attention takes 16-19 us longer than the same kernel on GPU 1, whatever its size, and 3-7 us with one
// user. GPU 0 differs in three ways: its second stream runs the kernel that polls for the CPU lane's answer, that
// stream has a lower priority, and the driver's memory is on the other socket. Each is varied here on its own.
//
// Prints a JSON line per measurement: us is the median time per kernel, or per half layer's attention for "pattern".

#include "../src/ds4/ds4_near.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cuda.h>
#include <cuda_runtime.h>
#include <thread>

#define CK(x)                                                                                          \
    do {                                                                                               \
        const cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                       \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));    \
            std::exit(1);                                                                              \
        }                                                                                              \
    } while (0)

// Reads the whole buffer once, two blocks a multiprocessor: bound by memory, like the attention's projections.
__global__ void read_all(const float4* a, int per, float* out) {
    const size_t n = (size_t) gridDim.x * blockDim.x, id = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    float s = 0;
    for (int i = 0; i < per; ++i) {
        const float4 v = a[id + (size_t) i * n];
        s += v.x + v.y + v.z + v.w;
    }
    if (s == 12345.678f) *out = s;
}
__global__ void tiny(int* p) {
    if (threadIdx.x == 0 && *p == 77) *p = 78;
}
// ds4_gguf.cu's mx_wait_kernel
__global__ void wait_flag(const unsigned* p, unsigned v) {
    if (threadIdx.x != 0) return;
    while (*(volatile const unsigned*) p != v) __nanosleep(200);
    __threadfence_system();
}
__global__ void put_flag(unsigned* p, unsigned v) {
    __threadfence_system();
    if (threadIdx.x == 0) *(volatile unsigned*) p = v;
    __threadfence_system();
}
// The answer's rows from host memory into the GPU's, as the combine reads them.
__global__ void fetch(const float* h, float* d) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    d[i] = h[i];
}
// One thread, each read waits for the one before it.
__global__ void chase(const unsigned* h, int n, unsigned* out) {
    unsigned at = 0;
    for (int i = 0; i < n; ++i) at = *(volatile const unsigned*) (h + at);
    *out = at;
}

static double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static double median(std::vector<double> v) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

using WaitValue32 = CUresult (*)(CUstream, CUdeviceptr, cuuint32_t, unsigned int);
static WaitValue32 wait_value() {
    void* fp = nullptr;
    cudaDriverEntryPointQueryResult q{};
    if (cudaGetDriverEntryPointByVersion("cuStreamWaitValue32", &fp, 12000, cudaEnableDefault, &q) != cudaSuccess ||
        q != cudaDriverEntryPointSuccess)
        return nullptr;
    return (WaitValue32) fp;
}

enum Side { Idle, Event, Poll, Hardware };
static const char* const kSide[] = {"idle", "event", "poll", "hardware"};

struct Probe {
    static constexpr int kBlocks = 160, kThreads = 256;
    int dev = 0, node = -1;
    cudaStream_t a = nullptr, low = nullptr, high = nullptr;   // the layers' stream, a side stream of each priority
    float4* mem = nullptr;
    float *out = nullptr, *rows = nullptr;
    int* word = nullptr;
    unsigned* flags = nullptr;   // host: 0 the gate, 32 the side's release, 64 published, 96 on the answers' ring
    float* answer = nullptr;     // host
    unsigned tick = 0;
    WaitValue32 hw = nullptr;
#if defined(__linux__)
    cpu_set_t all{};   // the CPUs before --node
#endif

    static int answered(unsigned k) { return 96 + 16 * (int) (k % 16); }
    void line(const char* what, const char* side, const char* prio, double us, const char* more = "") const {
        std::printf("{\"dev\":%d,\"node\":%d,\"what\":\"%s\",\"side\":\"%s\",\"prio\":\"%s\",\"us\":%.3f%s}\n", dev, node, what,
                    side, prio, us, more);
        std::fflush(stdout);
    }
    void open() {
        CK(cudaSetDevice(dev));
        int least = 0, greatest = 0;
        CK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
        CK(cudaStreamCreateWithPriority(&a, cudaStreamNonBlocking, greatest));
        CK(cudaStreamCreateWithFlags(&low, cudaStreamNonBlocking));
        CK(cudaStreamCreateWithPriority(&high, cudaStreamNonBlocking, greatest));
        CK(cudaMalloc(&mem, (size_t) kBlocks * kThreads * 64 * sizeof(float4)));
        CK(cudaMemset(mem, 0, (size_t) kBlocks * kThreads * 64 * sizeof(float4)));
        CK(cudaMalloc(&out, 4096));
        CK(cudaMalloc(&word, 4096));
        CK(cudaMemset(word, 0, 4096));
        CK(cudaMalloc(&rows, 1 << 20));
        CK(cudaHostAlloc((void**) &flags, 4096, cudaHostAllocMapped | cudaHostAllocPortable));
        std::memset(flags, 0, 4096);
        CK(cudaHostAlloc((void**) &answer, 1 << 20, cudaHostAllocMapped | cudaHostAllocPortable));
        std::memset(answer, 0, 1 << 20);
        hw = wait_value();
    }
    void set(int at, unsigned v) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        *(volatile unsigned*) (flags + at) = v;
    }
    void work(int per, cudaStream_t s) const {
        if (per > 0) read_all<<<kBlocks, kThreads, 0, s>>>(mem, per, out);
        else tiny<<<1, 32, 0, s>>>(word);
    }
    bool block(Side side, int at, unsigned v, cudaStream_t s) const {
        if (side == Hardware) return hw && hw((CUstream) s, (CUdeviceptr) (flags + at), v, CU_STREAM_WAIT_VALUE_EQ) == CUDA_SUCCESS;
        wait_flag<<<1, 32, 0, s>>>(flags + at, v);
        return true;
    }

    // The same chain while `sides` other streams each wait for an event at its end.
    void beside(int per, int n, int sides) {
        std::vector<cudaStream_t> b((size_t) sides);
        for (auto& s : b) CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        cudaEvent_t t0, t1;
        CK(cudaEventCreate(&t0));
        CK(cudaEventCreate(&t1));
        std::vector<double> v;
        for (int r = 0; r < 7; ++r) {
            const unsigned k = ++tick;
            wait_flag<<<1, 32, 0, a>>>(flags, k);
            CK(cudaEventRecord(t0, a));
            for (int i = 0; i < n; ++i) work(per, a);
            CK(cudaEventRecord(t1, a));
            for (auto s : b) {
                CK(cudaStreamWaitEvent(s, t1, 0));
                tiny<<<1, 32, 0, s>>>(word + 8);
            }
            set(0, k);
            CK(cudaStreamSynchronize(a));
            for (auto s : b) CK(cudaStreamSynchronize(s));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, t0, t1));
            if (r) v.push_back(ms * 1000 / n);
        }
        char more[24];
        std::snprintf(more, sizeof more, ",\"sides\":%d", sides);
        line("beside", "event", "low", median(v), more);
        for (auto s : b) CK(cudaStreamDestroy(s));
        CK(cudaEventDestroy(t0));
        CK(cudaEventDestroy(t1));
    }

    // n kernels in a row, all queued before the first one starts.
    void chain(int per, int n, Side side, bool same_prio) {
        cudaEvent_t t0, t1;
        CK(cudaEventCreate(&t0));
        CK(cudaEventCreate(&t1));
        cudaStream_t b = same_prio ? high : low;
        std::vector<double> v;
        bool ok = true;
        for (int r = 0; r < 7 && ok; ++r) {
            const unsigned k = ++tick;
            if (side == Poll || side == Hardware) ok = block(side, 32, k, b);
            wait_flag<<<1, 32, 0, a>>>(flags, k);
            CK(cudaEventRecord(t0, a));
            for (int i = 0; i < n; ++i) work(per, a);
            CK(cudaEventRecord(t1, a));
            if (side == Event) CK(cudaStreamWaitEvent(b, t1, 0));
            tiny<<<1, 32, 0, b>>>(word + 8);
            set(0, k);
            CK(cudaEventSynchronize(t1));
            set(32, k);
            CK(cudaStreamSynchronize(b));
            CK(cudaStreamSynchronize(a));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, t0, t1));
            if (r) v.push_back(ms * 1000 / n);
        }
        if (ok) line(per ? "chain" : "tiny", kSide[side], same_prio ? "same" : "low", median(v));
        else line("refused", kSide[side], same_prio ? "same" : "low", 0);
        CK(cudaEventDestroy(t0));
        CK(cudaEventDestroy(t1));
    }

    // run_overlapped()'s half layers. a: 8 kernels of attention, publish, 3 kernels of experts. The side stream: the
    // half before's reduction after this attention, then this half's answer, waited for and fetched. The host answers
    // lane_us after it sees a request, in order. side Idle: no side stream at all, the answer inline.
    void pattern(int per, Side side, bool same_prio, int lane_us) {
        constexpr int H = 80, kAtt = 8, kExp = 3, kRow = 4 * 5120;
        cudaStream_t b = same_prio ? high : low;
        std::vector<cudaEvent_t> t0(H), t1(H), ar(H), post(H), done(H);
        for (int h = 0; h < H; ++h) {
            CK(cudaEventCreate(&t0[h]));
            CK(cudaEventCreate(&t1[h]));
            for (auto* e : {&ar[h], &post[h], &done[h]}) CK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
        }
        std::vector<double> att, whole;
        bool ok = true;
        for (int r = 0; r < 4 && ok; ++r) {
            const unsigned first = tick + 1;
            tick += H;
            std::thread lane([&] {
                for (unsigned k = first; k < first + H; ++k) {
                    while ((int) (*(volatile unsigned*) (flags + 64) - k) < 0) {}
                    for (const double t = now_us(); now_us() - t < lane_us;) {}
                    set(answered(k), k);
                }
            });
            wait_flag<<<1, 32, 0, a>>>(flags, first);
            const auto reduce = [&](int h) {
                tiny<<<1, 32, 0, b>>>(word + 8);
                CK(cudaEventRecord(done[h], b));
            };
            for (int h = 0; h < H; ++h) {
                const unsigned k = first + (unsigned) h;
                if (side != Idle && h >= 2) CK(cudaStreamWaitEvent(a, done[h - 2], 0));
                CK(cudaEventRecord(t0[h], a));
                for (int i = 0; i < kAtt; ++i) work(per, a);
                CK(cudaEventRecord(t1[h], a));
                CK(cudaEventRecord(ar[h], a));
                put_flag<<<1, 32, 0, a>>>(flags + 64, k);
                for (int i = 0; i < kExp; ++i) work(per, a);
                CK(cudaEventRecord(post[h], a));
                if (side == Idle) {
                    block(Poll, answered(k), k, a);
                    fetch<<<kRow / 128, 128, 0, a>>>(answer, rows);
                    tiny<<<1, 32, 0, a>>>(word + 8);
                } else {
                    if (h) {
                        CK(cudaStreamWaitEvent(b, ar[h], 0));
                        reduce(h - 1);
                    }
                    CK(cudaStreamWaitEvent(b, post[h], 0));
                    if (!block(side, answered(k), k, b)) {
                        ok = false;
                        block(Poll, answered(k), k, b);
                    }
                    fetch<<<kRow / 128, 128, 0, b>>>(answer, rows);
                }
                if (h == 8) set(0, first);   // (the gate opens with a backlog and closes the queue's limit out)
            }
            if (side != Idle) reduce(H - 1);
            CK(cudaStreamSynchronize(a));
            CK(cudaStreamSynchronize(b));
            lane.join();
            if (!r) continue;
            float ms = 0;
            for (int h = 12; h < H; ++h) {
                CK(cudaEventElapsedTime(&ms, t0[h], t1[h]));
                att.push_back(ms * 1000);
            }
            CK(cudaEventElapsedTime(&ms, t0[12], t0[H - 1]));
            whole.push_back(ms * 1000 / (H - 1 - 12));
        }
        char more[96];
        std::snprintf(more, sizeof more, ",\"lane_us\":%d,\"kernel_us\":%d,\"half_us\":%.1f", lane_us, per, median(whole));
        line(ok ? "pattern" : "refused", side == Idle ? "inline" : kSide[side], same_prio ? "same" : "low", median(att), more);
        for (int h = 0; h < H; ++h)
            for (cudaEvent_t e : {t0[h], t1[h], ar[h], post[h], done[h]}) CK(cudaEventDestroy(e));
    }

    // Host memory on each node, as this GPU reads it: one dependent read, and an all-reduce's 51 KB.
    void host_reads() {
        for (int n = 0; n < 2; ++n) {
            unsigned* h = nullptr;
            constexpr int kWords = 1 << 18;   // 1 MB
            std::thread([&] {   // (its own thread: this one may be bound to the other node)
#if defined(__linux__)
                sched_setaffinity(0, sizeof all, &all);
#endif
                const ds4_near::Scope at(n);
                CK(cudaSetDevice(dev));
                CK(cudaHostAlloc((void**) &h, kWords * 4, cudaHostAllocMapped | cudaHostAllocPortable));
                for (int i = 0; i < kWords; ++i) h[i] = (unsigned) ((i + 16 * 1021) % kWords);
            }).join();
            cudaEvent_t t0, t1;
            CK(cudaEventCreate(&t0));
            CK(cudaEventCreate(&t1));
            std::vector<double> one, many;
            for (int r = 0; r < 6; ++r) {
                float ms = 0;
                CK(cudaEventRecord(t0, a));
                chase<<<1, 1, 0, a>>>(h, 1000, (unsigned*) rows);
                CK(cudaEventRecord(t1, a));
                CK(cudaEventSynchronize(t1));
                CK(cudaEventElapsedTime(&ms, t0, t1));
                if (r) one.push_back(ms);   // (ms / 1000 reads = us a read)
                CK(cudaEventRecord(t0, a));
                fetch<<<51200 / 4 / 128, 128, 0, a>>>((const float*) h + r * 16384, rows);
                CK(cudaEventRecord(t1, a));
                CK(cudaEventSynchronize(t1));
                CK(cudaEventElapsedTime(&ms, t0, t1));
                if (r) many.push_back(ms * 1000);
            }
            char more[32];
            std::snprintf(more, sizeof more, ",\"memory\":%d", n);
            line("read", "idle", "same", median(one), more);
            line("rows", "idle", "same", median(many), more);
            CK(cudaEventDestroy(t0));
            CK(cudaEventDestroy(t1));
            CK(cudaFreeHost(h));
        }
    }
};

int main(int argc, char** argv) {
    Probe p;
    int hold = 0;
#if defined(__linux__)
    sched_getaffinity(0, sizeof p.all, &p.all);
#endif
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--dev")) p.dev = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--node")) p.node = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--hold")) hold = std::min(30, std::atoi(argv[i + 1]));
        else {
            std::fprintf(stderr, "usage: %s --dev N --node N [--hold S]\n", argv[0]);
            return 2;
        }
    }
    const ds4_near::Scope at(p.node);   // (for the whole run: the driver allocates some of it on demand)
    if (p.node >= 0 && !at.moved()) std::fprintf(stderr, "node %d: the thread could not move there\n", p.node);
    p.open();
    std::thread([] {   // a refused or lost release must not hang the window it runs in
        std::this_thread::sleep_for(std::chrono::seconds(60));
        std::fprintf(stderr, "gave up after 60 s\n");
        std::_Exit(3);
    }).detach();
    for (int per : {0, 32}) {
        p.chain(per, 300, Idle, false);
        p.chain(per, 300, Event, false);
        for (Side s : {Poll, Hardware})
            for (bool same : {false, true}) p.chain(per, 300, s, same);
    }
    for (int sides : {0, 1, 2, 3, 4, 6}) p.beside(32, 200, sides);
    for (int lane : {100, 700}) {
        p.pattern(32, Idle, false, lane);
        for (Side s : {Poll, Hardware})
            for (bool same : {false, true}) p.pattern(32, s, same, lane);
    }
    p.host_reads();
    std::fflush(stdout);
    if (hold > 0) std::this_thread::sleep_for(std::chrono::seconds(hold));
    std::_Exit(0);
}
