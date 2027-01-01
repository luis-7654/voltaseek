// Linux AVX2 streaming reference. Pin one reader to each of four distinct CPUs.
// Output columns: repetition, total bytes, elapsed ns, decimal GB/s.
#include <immintrin.h>
#include <sched.h>
#include <barrier>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

int main(int argc, char** argv) {
    constexpr size_t bytes = 128u << 20;
    constexpr int n = 4;
    int cpu[n];
    cpu_set_t allowed;
    if (argc != n + 1 || sched_getaffinity(0, sizeof(allowed), &allowed)) return 1;
    for (int j = 0; j < n; ++j) {
        const auto* arg = argv[j + 1];
        const auto* end = arg + std::strlen(arg);
        auto [p, ec] = std::from_chars(arg, end, cpu[j]);
        if (ec != std::errc{} || p != end || cpu[j] < 0 || cpu[j] >= CPU_SETSIZE || !CPU_ISSET(cpu[j], &allowed))
            return 1;
        CPU_CLR(cpu[j], &allowed);
    }
    auto* p = static_cast<unsigned char*>(std::aligned_alloc(4096, bytes));
    if (!p) return 2;
    std::barrier sync(n + 1);
    std::vector<std::thread> pool;
    for (int j = 0; j < n; ++j) pool.emplace_back([&, j] {
        cpu_set_t c;
        CPU_ZERO(&c);
        CPU_SET(cpu[j], &c);
        if (sched_setaffinity(0, sizeof(c), &c)) std::exit(3);
        unsigned char* a = p + j * (bytes / n);
        std::memset(a, 0x35 + j, bytes / n);
        for (int rep = -3; rep < 15; ++rep) {
            sync.arrive_and_wait();
            for (size_t i = 0; i < bytes / n; i += 256) {
                const auto* v = reinterpret_cast<const __m256i*>(a + i);
                // Keep all eight loads without adding arithmetic to the timed loop.
                asm volatile("" : : "x"(v[0]), "x"(v[1]), "x"(v[2]), "x"(v[3]),
                                    "x"(v[4]), "x"(v[5]), "x"(v[6]), "x"(v[7]) : "memory");
            }
            sync.arrive_and_wait();
        }
    });
    for (int rep = -3; rep < 15; ++rep) {
        const auto start = std::chrono::steady_clock::now();
        sync.arrive_and_wait();
        sync.arrive_and_wait();
        const auto elapsed = std::chrono::steady_clock::now() - start;
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
        if (rep >= 0) std::printf("%d,%zu,%lld,%.4f\n", rep, bytes, (long long) ns, bytes / double(ns));
    }
    for (auto& t : pool) t.join();
    std::free(p);
}
