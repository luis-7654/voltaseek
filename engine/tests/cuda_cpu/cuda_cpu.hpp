// tests/cuda_cpu/cuda_cpu.hpp - the engine's CUDA kernels on the host, thread by thread, for bit-for-bit tests without
// a GPU: a test puts tests/cuda_cpu in front of the include path (its cuda_runtime.h, cuda_fp16.h, .. and mma.h are
// this file), defines DS4_CUDA_CPU and includes the kernels' own sources.
//
// A block's threads are fibers on one OS thread.  __syncthreads and every warp operation (shuffles, __syncwarp) are
// rendezvous of the threads still running: one that can never be met - a lane in a shuffle while its warp's others
// wait at a block barrier - ends the test with its message instead of hanging, as a warp-divergence bug would on a
// GPU.  The order the fibers run in is shuffled (seed): a read that races a write of the same phase shows up as
// different results.  Blocks run one after another, x first.  Shared memory is a static array a kernel instance.
// Arithmetic: IEEE single as written - build with -ffp-contract=off; nvcc may fuse a * b + c, so two kernels proven
// equal here are equal on the device where they round by the same intrinsics or the same expressions.  The kernels read
// vectors through pointers of other types: -fno-strict-aliasing.
// Two kernels that wait for each other (the all-reduces) run on two OS threads: the state is thread local.
#pragma once

#if !defined(__x86_64__)
#error "tests/cuda_cpu: x86-64 only (the fiber switch)"
#endif

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#define __device__
#define __host__
#define __global__
#define __constant__ static const
#define __forceinline__ inline __attribute__((always_inline))
#define __shared__ static thread_local
#define __align__(n) __attribute__((aligned(n)))
#define __launch_bounds__(...)

struct uint2 { unsigned x, y; } __align__(8);
struct uint3 { unsigned x, y, z; };
struct uint4 { unsigned x, y, z, w; } __align__(16);
struct int2 { int x, y; } __align__(8);
struct int4 { int x, y, z, w; } __align__(16);
struct float2 { float x, y; } __align__(8);
struct float4 { float x, y, z, w; } __align__(16);
struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};
inline uint2 make_uint2(unsigned a, unsigned b) { return {a, b}; }
inline uint4 make_uint4(unsigned a, unsigned b, unsigned c, unsigned d) { return {a, b, c, d}; }
inline int2 make_int2(int a, int b) { return {a, b}; }
inline int4 make_int4(int a, int b, int c, int d) { return {a, b, c, d}; }
inline float2 make_float2(float a, float b) { return {a, b}; }
inline float4 make_float4(float a, float b, float c, float d) { return {a, b, c, d}; }

namespace cuda_cpu {

constexpr size_t kStack = 192 * 1024;

extern "C" void cuda_cpu_switch(void** save, void* load);
__asm__(R"(
.text
.weak cuda_cpu_switch
.type cuda_cpu_switch,@function
cuda_cpu_switch:
    pushq %rbp
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    movq %rsp, (%rdi)
    movq %rsi, %rsp
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbx
    popq %rbp
    ret
.size cuda_cpu_switch,.-cuda_cpu_switch
)");

enum class At : uint8_t { kRun, kBlock, kWarp, kDone };

struct Thread {
    void* sp = nullptr;
    uint3 t{};
    int id = 0;
    At at = At::kDone;
    uint32_t op = 0;             // warp operations done (its parity picks the exchange slot)
};
struct Warp {
    uint64_t val[2][32];
    int in = 0, live = 0;        // lanes waiting in a warp operation, lanes still running
};
struct State {
    std::vector<Thread> th;
    std::vector<Warp> warp;
    std::unique_ptr<char[]> stacks;
    size_t n_stack = 0;
    void* sched = nullptr;
    Thread* cur = nullptr;
    uint3 block{}, bdim{}, gdim{};
    int live = 0, at_block = 0;
    std::function<void()> body;
    std::vector<int> order;
    std::mt19937 rng{1};
    uint64_t blocks = 0, switches = 0;
    const void* last = nullptr;   // the kernel launched last
};
inline State& st() {
    static thread_local State s;
    return s;
}
// a launch's dynamic shared memory
inline unsigned char* smem() {
    alignas(32) static thread_local unsigned char room[96 * 1024];
    return room;
}
// the order the threads run in: another seed, another interleaving (0: 0, 1, 2, ..)
inline unsigned& seed() {
    static thread_local unsigned s = 1;
    return s;
}
[[noreturn]] inline void die(const char* what) {
    State& s = st();
    std::fprintf(stderr, "cuda_cpu: %s (block %u,%u,%u thread %d)\n", what, s.block.x, s.block.y, s.block.z,
                 s.cur ? s.cur->id : -1);
    std::abort();
}
inline void park(At why) {   // to the scheduler, until this thread may go on
    State& s = st();
    Thread* t = s.cur;
    t->at = why;
    ++s.switches;
    cuda_cpu_switch(&t->sp, s.sched);
}
inline void sync_block() {
    State& s = st();
    if (++s.at_block == s.live) {   // the last one: everybody on
        s.at_block = 0;
        for (Thread& t : s.th)
            if (t.at == At::kBlock) t.at = At::kRun;
        return;
    }
    park(At::kBlock);
}
inline void sync_warp() {
    State& s = st();
    const int w = s.cur->id >> 5;
    Warp& W = s.warp[(size_t) w];
    if (++W.in == W.live) {
        W.in = 0;
        for (int l = 0; l < 32 && w * 32 + l < (int) s.th.size(); ++l) {
            Thread& t = s.th[(size_t) (w * 32 + l)];
            if (t.at == At::kWarp) t.at = At::kRun;
        }
        return;
    }
    park(At::kWarp);
}
// lane l's value of this operation, l from the caller's own lane
template <class T, class F>
inline T exchange(T v, F from) {
    static_assert(sizeof(T) <= 8);
    State& s = st();
    Thread* t = s.cur;
    Warp& W = s.warp[(size_t) (t->id >> 5)];
    if (W.live != 32) die("a shuffle over a warp with exited lanes");
    const int lane = t->id & 31, k = (int) (t->op++ & 1u);
    uint64_t u = 0;
    std::memcpy(&u, &v, sizeof v);
    W.val[k][lane] = u;
    sync_warp();
    const int src = from(lane);
    T r;
    std::memcpy(&r, &W.val[k][src & 31], sizeof r);
    return r;
}
inline void thread_main() {
    State& s = st();
    s.body();
    Thread* t = s.cur;
    t->at = At::kDone;
    --s.live;
    Warp& W = s.warp[(size_t) (t->id >> 5)];
    --W.live;
    // (a barrier the others already wait at counts the threads still running)
    if (s.live > 0 && s.at_block == s.live) {
        s.at_block = 0;
        for (Thread& o : s.th)
            if (o.at == At::kBlock) o.at = At::kRun;
    }
    if (W.live > 0 && W.in == W.live) die("lanes left a warp another lane waits for");
    cuda_cpu_switch(&t->sp, s.sched);
    std::abort();
}
inline void run_block() {
    State& s = st();
    const int n = (int) (s.bdim.x * s.bdim.y * s.bdim.z);
    ++s.blocks;
    if (s.n_stack < (size_t) n) {
        s.stacks.reset(new char[(size_t) n * kStack]);
        s.n_stack = (size_t) n;
    }
    s.th.assign((size_t) n, Thread{});
    s.warp.assign((size_t) (n + 31) / 32, Warp{});
    s.live = n;
    s.at_block = 0;
    s.order.resize((size_t) n);
    for (int i = 0; i < n; ++i) {
        Thread& t = s.th[(size_t) i];
        s.order[(size_t) i] = i;
        t.id = i;
        t.t = {(unsigned) i % s.bdim.x, (unsigned) i / s.bdim.x % s.bdim.y, (unsigned) i / (s.bdim.x * s.bdim.y)};
        t.at = At::kRun;
        ++s.warp[(size_t) i / 32].live;
        char* top = s.stacks.get() + (size_t) (i + 1) * kStack;
        top -= (uintptr_t) top & 15;
        void** sp = reinterpret_cast<void**>(top);
        *--sp = nullptr;
        *--sp = reinterpret_cast<void*>(&thread_main);
        for (int k = 0; k < 6; ++k) *--sp = nullptr;
        t.sp = sp;
    }
    if (seed()) std::shuffle(s.order.begin(), s.order.end(), s.rng);
    while (s.live > 0) {
        bool moved = false;
        for (int i : s.order) {
            Thread& t = s.th[(size_t) i];
            if (t.at != At::kRun) continue;
            moved = true;
            s.cur = &t;
            cuda_cpu_switch(&s.sched, t.sp);
        }
        if (!moved) die("deadlock: threads wait at different barriers");
    }
    s.cur = nullptr;
}
template <class... P, class... A>
inline void launch(void (*kernel)(P...), dim3 grid, dim3 block, A&&... args) {
    State& s = st();
    s.last = reinterpret_cast<const void*>(kernel);
    std::tuple<std::decay_t<P>...> a{static_cast<std::decay_t<P>>(args)...};   // (parameters by value, as a launch takes them)
    s.bdim = {block.x, block.y, block.z};
    s.gdim = {grid.x, grid.y, grid.z};
    s.rng.seed(seed());
    s.body = [&] { std::apply([&](auto... v) { kernel(v...); }, a); };
    for (unsigned z = 0; z < grid.z; ++z)
        for (unsigned y = 0; y < grid.y; ++y)
            for (unsigned x = 0; x < grid.x; ++x) {
                s.block = {x, y, z};
                run_block();
            }
}

inline uint16_t f2h(float f) {   // nearest even
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t s = (x >> 16) & 0x8000u;
    const int e = (int) ((x >> 23) & 255);
    uint32_t m = x & 0x7fffffu;
    if (e == 255) return (uint16_t) (s | 0x7c00u | (m ? 0x200u : 0));
    const int he = e - 112;
    if (he >= 31) return (uint16_t) (s | 0x7c00u);
    if (he <= 0) {
        if (he < -10) return (uint16_t) s;
        m |= 0x800000u;
        const int sh = 14 - he;
        uint32_t r = m >> sh;
        const uint32_t rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (r & 1))) ++r;
        return (uint16_t) (s | r);
    }
    uint32_t r = ((uint32_t) he << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1))) ++r;
    return (uint16_t) (s | r);
}
inline float h2f(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    uint32_t bits;
    if (e == 0) {
        float f = std::ldexp((float) m, -24);
        std::memcpy(&bits, &f, 4);
        bits |= s;
    } else if (e == 31) bits = s | 0x7f800000u | (m << 13);
    else bits = s | ((e + 112) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
}  // namespace cuda_cpu

#define threadIdx (::cuda_cpu::st().cur->t)
#define blockIdx (::cuda_cpu::st().block)
#define blockDim (::cuda_cpu::st().bdim)
#define gridDim (::cuda_cpu::st().gdim)

// ---- synchronisation
inline void __syncthreads() { ::cuda_cpu::sync_block(); }
inline void __syncwarp(unsigned = 0xffffffffu) { ::cuda_cpu::sync_warp(); }
inline void __threadfence() { std::atomic_thread_fence(std::memory_order_seq_cst); }
inline void __threadfence_system() { std::atomic_thread_fence(std::memory_order_seq_cst); }
inline void __nanosleep(unsigned) { std::this_thread::yield(); }
template <class T>
inline T __shfl_xor_sync(unsigned mask, T v, int x, int width = 32) {
    if (mask != 0xffffffffu) ::cuda_cpu::die("a shuffle over part of a warp");
    return ::cuda_cpu::exchange(v, [&](int l) { return x < width ? l ^ x : l; });
}
template <class T>
inline T __shfl_sync(unsigned mask, T v, int src, int width = 32) {
    if (mask != 0xffffffffu) ::cuda_cpu::die("a shuffle over part of a warp");
    return ::cuda_cpu::exchange(v, [&](int l) { return (l & ~(width - 1)) | (src & (width - 1)); });
}
template <class T>
inline T __shfl_down_sync(unsigned mask, T v, unsigned d, int width = 32) {
    if (mask != 0xffffffffu) ::cuda_cpu::die("a shuffle over part of a warp");
    return ::cuda_cpu::exchange(v, [&](int l) { return (l & (width - 1)) + (int) d < width ? l + (int) d : l; });
}
inline unsigned __ballot_sync(unsigned mask, bool on) {
    unsigned v = on ? 1u << (threadIdx.x & 31) : 0u;
    for (int o = 16; o > 0; o >>= 1) v |= __shfl_xor_sync(mask, v, o);
    return v;
}
template <class T>
inline T atomicAdd(T* p, T v) { return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST); }

// ---- loads, bits, integers
template <class T> inline T __ldg(const T* p) { return *p; }
template <class T> inline T __ldcv(const T* p) { return *const_cast<const T*>(p); }
inline float __uint_as_float(unsigned u) { float f; std::memcpy(&f, &u, 4); return f; }
inline unsigned __float_as_uint(float f) { unsigned u; std::memcpy(&u, &f, 4); return u; }
inline int __popc(unsigned v) { return __builtin_popcount(v); }
inline unsigned __funnelshift_r(unsigned lo, unsigned hi, unsigned sh) {
    return (unsigned) ((((uint64_t) hi << 32) | lo) >> (sh & 31u));
}
inline unsigned __funnelshift_l(unsigned lo, unsigned hi, unsigned sh) {
    return (unsigned) ((((uint64_t) hi << 32 | lo) << (sh & 31u)) >> 32);
}
inline unsigned __byte_perm(unsigned x, unsigned y, unsigned s) {
    const uint64_t v = ((uint64_t) y << 32) | x;
    unsigned r = 0;
    for (int i = 0; i < 4; ++i) r |= (unsigned) ((v >> (8 * ((s >> (4 * i)) & 7u))) & 255u) << (8 * i);
    return r;
}
inline int __dp4a(int a, int b, int c) {
    for (int e = 0; e < 4; ++e)
        c += (int) (int8_t) ((unsigned) a >> (8 * e)) * (int) (int8_t) ((unsigned) b >> (8 * e));
    return c;
}
template <class A, class B>
constexpr std::common_type_t<A, B> min(A a, B b) { return b < a ? (std::common_type_t<A, B>) b : (std::common_type_t<A, B>) a; }
template <class A, class B>
constexpr std::common_type_t<A, B> max(A a, B b) { return a < b ? (std::common_type_t<A, B>) b : (std::common_type_t<A, B>) a; }

// ---- floats, a rounding each
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fsub_rn(float a, float b) { return a - b; }
inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fdiv_rn(float a, float b) { return a / b; }
inline float __fmaf_rn(float a, float b, float c) { return __builtin_fmaf(a, b, c); }
inline int __float2int_rn(float a) { return (int) std::nearbyintf(a); }
inline float rsqrtf(float v) { return (float) (1.0 / std::sqrt((double) v)); }

struct __half_raw { unsigned short x; };
struct __half {
    uint16_t b;
    __half() = default;
    explicit __half(__half_raw r) : b(r.x) {}
};
struct __half2 { __half x, y; };
typedef __half half;
typedef __half2 half2;
inline float __half2float(__half h) { return ::cuda_cpu::h2f(h.b); }
inline __half __float2half_rn(float f) { return __half(__half_raw{::cuda_cpu::f2h(f)}); }
inline __half __ushort_as_half(unsigned short b) { return __half(__half_raw{b}); }
inline unsigned short __half_as_ushort(__half h) { return h.b; }
inline __half2 __floats2half2_rn(float a, float b) { return {__float2half_rn(a), __float2half_rn(b)}; }
inline __half2 __halves2half2(__half a, __half b) { return {a, b}; }
inline __half2 __hmul2(__half2 a, __half2 b) {   // (a product of two halves is exact in FP32: rounded once)
    return {__float2half_rn(__half2float(a.x) * __half2float(b.x)), __float2half_rn(__half2float(a.y) * __half2float(b.y))};
}
inline float2 __half22float2(__half2 h) { return {__half2float(h.x), __half2float(h.y)}; }

// ---- FP8, E4M3 (cuda_fp8.h): 7 a NaN's mantissa, 448 the largest value, ties to even
typedef unsigned char __nv_fp8_storage_t;
enum __nv_fp8_interpretation_t { __NV_E4M3 };
enum __nv_saturation_t { __NV_SATFINITE };
inline __half_raw __nv_cvt_fp8_to_halfraw(__nv_fp8_storage_t q, __nv_fp8_interpretation_t) {
    const unsigned e = (q >> 3) & 15u, m = q & 7u;
    const float v = e == 15u && m == 7u ? NAN : e == 0u ? (float) m * 0x1p-9f : std::ldexp(1.0f + (float) m / 8.0f, (int) e - 7);
    return {(unsigned short) (::cuda_cpu::f2h(v) | ((q & 0x80u) << 8))};
}
inline __nv_fp8_storage_t __nv_cvt_float_to_fp8(float v, __nv_saturation_t, __nv_fp8_interpretation_t) {
    const unsigned s = std::signbit(v) ? 0x80u : 0u;
    const float a = std::fabs(v);
    if (std::isnan(v)) return (__nv_fp8_storage_t) (s | 0x7fu);
    if (a >= 448.0f) return (__nv_fp8_storage_t) (s | 0x7eu);
    int e = -6;
    if (a >= 0x1p-6f) std::frexp(a, &e), --e;
    unsigned m = (unsigned) std::nearbyint((double) a * std::ldexp(1.0, 3 - e));   // (8 .. 16 for a normal value, 0 .. 8 below)
    if (m == 16) m = 8, ++e;
    if (e == -6 && m < 8) return (__nv_fp8_storage_t) (s | m);
    return (__nv_fp8_storage_t) std::min(s | 0x7eu, s | ((unsigned) (e + 7) << 3) | (m - 8));
}

// ---- the runtime calls the kernels' host parts make
typedef void* cudaStream_t;
typedef void* cudaEvent_t;
typedef int cudaError_t;
constexpr cudaError_t cudaSuccess = 0;
enum { cudaDevAttrMultiProcessorCount = 39, cudaDevAttrComputeCapabilityMajor = 75, cudaDevAttrComputeCapabilityMinor = 76 };
struct cudaDeviceProp { int multiProcessorCount = 80; char name[8] = "cpu"; };
constexpr cudaError_t cudaErrorNotReady = 600, cudaErrorMemoryAllocation = 2;
namespace cuda_cpu {
inline int& device() {   // (a thread's current device: any number, all of them this host)
    static thread_local int d = 0;
    return d;
}
}  // namespace cuda_cpu
inline cudaError_t cudaGetDevice(int* d) { return *d = ::cuda_cpu::device(), cudaSuccess; }
inline cudaError_t cudaSetDevice(int d) { return ::cuda_cpu::device() = d, cudaSuccess; }
// memory and copies: a stream's work is done when its call returns
enum cudaMemcpyKind { cudaMemcpyHostToHost, cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };
enum { cudaHostAllocPortable = 1, cudaHostAllocMapped = 2 };
template <class T>
inline cudaError_t cudaMalloc(T** p, size_t n) {
    *p = static_cast<T*>(std::aligned_alloc(256, (n + 255) / 256 * 256));
    return *p ? cudaSuccess : cudaErrorMemoryAllocation;
}
namespace cuda_cpu { inline void null_land(); }
inline cudaError_t cudaFree(void* p) { return ::cuda_cpu::null_land(), std::free(p), cudaSuccess; }
inline cudaError_t cudaHostAlloc(void** p, size_t n, unsigned) { return cudaMalloc(p, n); }
inline cudaError_t cudaFreeHost(void* p) { return cudaFree(p); }
// ... but for the null stream with late_null() on: a fill, and an upload out of pageable memory, may return before they
// are done, and a non-blocking stream (all of the engine's) does not wait for them.  Then the worst order CUDA allows:
// they land after the next launch - or before the null stream's next readback, which does wait
namespace cuda_cpu {
struct NullOp {
    void* d;
    std::vector<char> from;
};
inline bool& late_null() {
    static thread_local bool on = false;
    return on;
}
inline std::vector<NullOp>& null_ops() {
    static thread_local std::vector<NullOp> q;
    return q;
}
inline void null_land() {
    for (const NullOp& o : null_ops()) std::memcpy(o.d, o.from.data(), o.from.size());
    null_ops().clear();
}
}  // namespace cuda_cpu
inline cudaError_t cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind k) {
    if (::cuda_cpu::late_null() && k == cudaMemcpyHostToDevice) {
        const char* const c = static_cast<const char*>(s);
        return ::cuda_cpu::null_ops().push_back({d, std::vector<char>(c, c + n)}), cudaSuccess;
    }
    ::cuda_cpu::null_land();
    return std::memcpy(d, s, n), cudaSuccess;
}
inline cudaError_t cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind, cudaStream_t = nullptr) { return std::memcpy(d, s, n), cudaSuccess; }
inline cudaError_t cudaMemset(void* d, int v, size_t n) {
    if (::cuda_cpu::late_null()) return ::cuda_cpu::null_ops().push_back({d, std::vector<char>(n, (char) v)}), cudaSuccess;
    return std::memset(d, v, n), cudaSuccess;
}
inline cudaError_t cudaMemsetAsync(void* d, int v, size_t n, cudaStream_t = nullptr) { return std::memset(d, v, n), cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamQuery(cudaStream_t) { return cudaSuccess; }
enum cudaStreamCaptureStatus { cudaStreamCaptureStatusNone };
inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* c) { return *c = cudaStreamCaptureStatusNone, cudaSuccess; }
struct cudaFuncAttributes {};
enum { cudaFuncAttributeMaxDynamicSharedMemorySize, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared };
template <class F> inline cudaError_t cudaFuncGetAttributes(cudaFuncAttributes*, F*) { return cudaSuccess; }
template <class F> inline cudaError_t cudaFuncSetAttribute(F*, int, int) { return cudaSuccess; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaPeekAtLastError() { return cudaSuccess; }
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int) { return *p = cudaDeviceProp{}, cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int* v, int a, int) {   // (a Tesla V100)
    *v = a == cudaDevAttrMultiProcessorCount ? 80 : a == cudaDevAttrComputeCapabilityMajor ? 7 : 0;
    return cudaSuccess;
}

// ---- the tensor cores' 16 x 16 x 16 half -> float products (mma.h): an operand fragment holds its whole tile, an
// accumulator the lane's 8 elements
namespace nvcuda::wmma {
struct matrix_a {};
struct matrix_b {};
struct accumulator {};
struct row_major {};
struct col_major {};
enum layout_t { mem_row_major, mem_col_major };
template <class Use, int M, int N, int K, class T, class L = void>
struct fragment {
    static constexpr int num_elements = 256;
    T x[256];
};
template <int M, int N, int K, class T, class L>
struct fragment<accumulator, M, N, K, T, L> {
    static constexpr int num_elements = 8;
    T x[8];
};
template <int M, int N, int K, class L>
inline void fill_fragment(fragment<accumulator, M, N, K, float, L>& f, float v) {
    for (float& x : f.x) x = v;
}
template <class U, int M, int N, int K, class T, class L>
inline void load_matrix_sync(fragment<U, M, N, K, T, L>& f, const T* p, unsigned ld) {   // [row][col] of the operand
    ::cuda_cpu::sync_warp();
    for (int r = 0; r < 16; ++r)
        for (int c = 0; c < 16; ++c)
            f.x[r * 16 + c] = std::is_same_v<L, row_major> ? p[(size_t) r * ld + c] : p[(size_t) c * ld + r];
}
template <int M, int N, int K, class LA, class LB, class L>
inline void mma_sync(fragment<accumulator, M, N, K, float, L>& d, const fragment<matrix_a, M, N, K, __half, LA>& a,
                     const fragment<matrix_b, M, N, K, __half, LB>& b, const fragment<accumulator, M, N, K, float, L>& c) {
    const int lane = ::cuda_cpu::st().cur->id & 31;
    for (int i = 0; i < 8; ++i) {
        const int r = (lane * 8 + i) / 16, q = (lane * 8 + i) % 16;
        float s = c.x[i];
        for (int k = 0; k < 16; ++k) s = __builtin_fmaf(__half2float(a.x[r * 16 + k]), __half2float(b.x[k * 16 + q]), s);
        d.x[i] = s;
    }
}
template <int M, int N, int K, class L>
inline void store_matrix_sync(float* p, const fragment<accumulator, M, N, K, float, L>& f, unsigned ld, layout_t lay) {
    const int lane = ::cuda_cpu::st().cur->id & 31;
    for (int i = 0; i < 8; ++i) {
        const int r = (lane * 8 + i) / 16, q = (lane * 8 + i) % 16;
        p[lay == mem_row_major ? (size_t) r * ld + q : (size_t) q * ld + r] = f.x[i];
    }
    ::cuda_cpu::sync_warp();
}
template <int M, int N, int K, class L>
inline void load_matrix_sync(fragment<accumulator, M, N, K, float, L>& f, const float* p, unsigned ld, layout_t lay) {
    ::cuda_cpu::sync_warp();
    const int lane = ::cuda_cpu::st().cur->id & 31;
    for (int i = 0; i < 8; ++i) {
        const int r = (lane * 8 + i) / 16, q = (lane * 8 + i) % 16;
        f.x[i] = p[lay == mem_row_major ? (size_t) r * ld + q : (size_t) q * ld + r];
    }
}
}  // namespace nvcuda::wmma
