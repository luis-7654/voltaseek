// tests/ds4_pool_test.cpp - maya::ds4::Pool (src/ds4/ds4_pool.hpp): every job of a batch runs once, with its own
// caller's fn, and run() returns only when they are done - one caller, and two threads on one pool at once (#1421).
// No GPU.  Build with -fsanitize=thread (or address) to have the sanitizer watch it too.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "../src/ds4/ds4_pool.hpp"

namespace {

std::atomic<int> failures{0};

void fail(const char* what, int a, int b) {
    if (failures.fetch_add(1) < 10) std::fprintf(stderr, "FAIL: %s (%d, %d)\n", what, a, b);
}

uint8_t pat_byte(size_t i) {
    uint64_t x = (uint64_t) (i + 1) * 0x9E3779B97F4A7C15ull;
    x ^= x >> 29;
    return (uint8_t) ((x * 0xBF58476D1CE4E5B9ull) >> 56);
}

void test_io_queue(bool iocp_direct) {
    namespace os = maya::ds4::os;
    const size_t file_sz = 131072 + 777;
    std::vector<uint8_t> data(file_sz);
    for (size_t i = 0; i < file_sz; ++i) data[i] = pat_byte(i);

    const std::string tag = std::to_string((long long) std::chrono::steady_clock::now().time_since_epoch().count());
    const std::string path = "ds4_pool_test_io." + tag + (iocp_direct ? ".iocp" : ".std") + ".bin";
    {
        std::FILE* f = std::fopen(path.c_str(), "wb");
        if (f == nullptr) { fail("fopen test file", iocp_direct ? 1 : 0, 0); return; }
        const size_t w = std::fwrite(data.data(), 1, data.size(), f);
        std::fclose(f);
        if (w != data.size()) { std::remove(path.c_str()); fail("fwrite test file", (int) w, (int) data.size()); return; }
    }

    const os::fd_t fd = os::open_par(path);
    const os::fd_t dfd = os::open_direct_par(path);
    if (fd == os::kBadFd) {
        if (dfd != os::kBadFd) os::close_fd(dfd);
        std::remove(path.c_str());
        fail("open_par", iocp_direct ? 1 : 0, 0);
        return;
    }

    // Direct overlapped unbuffered read check (misaligned offset + multi-page span) when dfd is available.
    if (dfd != os::kBadFd) {
        const uint64_t off = 517, len = 17003;
        const uint64_t span = os::direct_span(off, len);
        std::vector<uint8_t> raw((size_t) span + os::kDirectAlign);
        uint8_t* aligned = (uint8_t*) (((uintptr_t) raw.data() + os::kDirectAlign - 1) & ~(uintptr_t) (os::kDirectAlign - 1));
        if (!os::pread_direct(dfd, aligned, len, off)) {
            fail("pread_direct failed", (int) off, (int) len);
        } else if (std::memcmp(aligned + off % os::kDirectAlign, data.data() + off, (size_t) len) != 0) {
            fail("pread_direct byte mismatch", (int) off, (int) len);
        }
    }

    {
        maya::ds4::IoQueue io(4, iocp_direct);
#if defined(_WIN32)
        if (iocp_direct && !io.iocp_active()) fail("expected Windows IOCP active", 1, 0);
#endif
        constexpr int kJobs = 12;
        std::vector<std::vector<uint8_t>> raws(kJobs);
        std::vector<uint8_t*> dsts(kJobs, nullptr);
        std::vector<uint64_t> offs(kJobs), lens(kJobs);
        std::vector<bool> is_mem(kJobs, false);
        std::vector<maya::ds4::IoQueue::Job> jobs(kJobs);
        std::atomic<int> left{kJobs};
        std::atomic<bool> bad{false};
        for (int i = 0; i < kJobs; ++i) {
            offs[i] = (uint64_t) (313 + i * 7919);
            lens[i] = (uint64_t) (4321 + (i % 5) * 2048);
            is_mem[i] = (i % 3 == 0);   // mix memory copies (routed to mem_loop under IOCP) and file reads
            const uint64_t span = os::direct_span(offs[i], lens[i]);
            raws[i].resize((size_t) span + os::kDirectAlign);
            dsts[i] = (uint8_t*) (((uintptr_t) raws[i].data() + os::kDirectAlign - 1) & ~(uintptr_t) (os::kDirectAlign - 1));
            auto& j = jobs[i];
            j.fd = fd;
            j.dfd = dfd;
            j.off = offs[i];
            j.len = lens[i];
            j.dst = dsts[i];
            j.left = &left;
            j.bad = &bad;
            if (is_mem[i]) j.mem = data.data() + offs[i];
        }
        const auto seen = io.completion_epoch();
        // Push first half as demand and second half as prefetch.
        io.push(jobs.data(), kJobs / 2);
        io.push_prefetch(jobs.data() + kJobs / 2, kJobs - kJobs / 2);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (std::chrono::steady_clock::now() < deadline) {
            const auto epoch = io.completion_epoch();
            if (!left.load(std::memory_order_acquire)) break;
            io.wait_since(epoch, 200);
        }
        // No further work: an epoch captured before push must already be observable.
        if (io.completion_epoch() == seen) fail("lost completion epoch", kJobs, 0);
        io.wait_since(seen, 500);
        if (!left.load()) io.wait_left(left, true, 500);
        if (left.load() != 0 || bad.load()) fail("IoQueue jobs did not complete cleanly", left.load(), bad.load() ? 1 : 0);
        for (int i = 0; i < kJobs; ++i) {
            const uint64_t lead = is_mem[i] ? 0 : (offs[i] % os::kDirectAlign);
            if (std::memcmp(dsts[i] + lead, data.data() + offs[i], (size_t) lens[i]) != 0)
                fail("IoQueue byte mismatch", i, is_mem[i] ? 1 : 0);
        }
#if defined(_WIN32)
        if (iocp_direct && dfd != os::kBadFd && io.direct_bytes() == 0)
            fail("expected direct_bytes > 0 under Windows IOCP", 0, 0);
#endif
        io.clear_prefetch();
    }

    if (dfd != os::kBadFd) os::close_fd(dfd);
    os::close_fd(fd);
    std::remove(path.c_str());
}

// `rounds` batches of 1..64 jobs on the pool: each job's slot in this caller's own array counted once, checked when
// run() returns (a job still running then, or another caller's, shows as a count that is not 1)
void caller(maya::ds4::Pool& pool, int rounds, unsigned seed) {
    std::mt19937 rng(seed);
    std::vector<std::atomic<int>> hit(64);
    for (int r = 0; r < rounds && failures.load() == 0; ++r) {
        const int n = 1 + (int) (rng() % 64);
        for (int i = 0; i < 64; ++i) hit[(size_t) i].store(0);
        pool.run(n, [&](int i) {
            if (i < 0 || i >= n) {
                fail("job index out of the batch", i, n);
                return;
            }
            if ((i & 7) == 0) std::this_thread::yield();   // (some jobs slower: the batch's end is not the order)
            hit[(size_t) i].fetch_add(1);
        });
        for (int i = 0; i < 64; ++i) {
            const int h = hit[(size_t) i].load();
            if (h != (i < n ? 1 : 0)) fail("a job ran not exactly once (job, count)", i, h);
        }
    }
}

// run_nodes: both pools in flight, the caller helps only the first.  One entry's gate jobs on both nodes,
// one quant on node 0, then both nodes read the result.  Reuse the slots as soon as both waits return.
void two_pools(int rounds) {
    maya::ds4::Pool a(3, {}, 0), b(4, {}, 200);
    std::mt19937 rng(43);
    constexpr int cap = 256;
    std::atomic<int> hit[2][cap];
    int out[2][cap]{};
    for (int r = 0; r < rounds && !failures.load(); ++r) {
        const int n = (int) (rng() % (cap + 1)), gate = n / 3;
        for (auto& row : hit)
            for (auto& h : row) h.store(0, std::memory_order_relaxed);
        std::atomic<int> gu{0}, q{0};
        std::function<void(int)> f[2];
        for (int x = 0; x < 2; ++x) {
            f[x] = [&, x](int i) {
                if (i < 0 || i >= n) {
                    fail("two pools: index out of batch", i, n);
                    return;
                }
                if (hit[x][i].fetch_add(1, std::memory_order_relaxed)) {
                    fail("two pools: duplicate ticket", x, i);
                    return;
                }
                if ((i & 15) == 0) std::this_thread::yield();
                if (i < gate) {
                    gu.fetch_add(1, std::memory_order_release);
                } else if (i == gate) {
                    if (x == 0) {
                        while (gu.load(std::memory_order_acquire) < 2 * gate) std::this_thread::yield();
                        q.store(1, std::memory_order_release);
                    }
                } else {
                    while (!q.load(std::memory_order_acquire)) std::this_thread::yield();
                }
                out[x][i] = r + 1;
            };
        }
        if (r % 127 == 0) std::this_thread::sleep_for(std::chrono::microseconds(400));
        a.start(n, f[0]);
        b.start(n, f[1]);
        a.help();
        a.wait();
        b.wait();
        for (int x = 0; x < 2; ++x)
            for (int i = 0; i < cap; ++i) {
                const int h = hit[x][i].load(std::memory_order_relaxed);
                if (h != (i < n ? 1 : 0)) fail("two pools: wrong count", i, h);
                else if (i < n && out[x][i] != r + 1) fail("two pools: stale output", i, r);
            }
    }
}

// TLLX_LIVE_smt_sched: 4 workers and the caller with a core of their own, 3 workers that share one (with worker 0, worker
// 1 and the caller).  Every job once all the same; a batch's last five jobs never on a sharing worker; those asleep while
// there is nothing for them, awake again for the next large batch and when the switch goes off or the pool ends
void shared_cores(int rounds) {
    std::atomic<int>& on = maya::ds4::Pool::smt_sched();
    const std::vector<int> first{-1, -1, -1, -1, 0, 1, maya::ds4::Pool::kCaller};
    std::mutex mu;
    std::set<std::thread::id> any, last;
    const auto batches = [&](maya::ds4::Pool& pool, int count, int us) {
        any.clear(), last.clear();
        std::mt19937 rng(97);
        std::vector<std::atomic<int>> hit(64);
        for (int r = 0; r < count && !failures.load(); ++r) {
            const int n = 1 + (int) (rng() % 64);
            for (auto& h : hit) h.store(0);
            const int sum = r & 1 ? std::min(n, 10) : 0;
            const std::function<void(int)> job = [&](int i) {
                hit[(size_t) i].fetch_add(1);
                if (us > 0) std::this_thread::sleep_for(std::chrono::microseconds(us));
                std::lock_guard<std::mutex> lk(mu);
                any.insert(std::this_thread::get_id());
                if (i >= n - 5 - sum) last.insert(std::this_thread::get_id());
            };
            pool.start(n, job, sum);
            pool.help();
            pool.wait();
            for (int i = 0; i < 64; ++i)
                if (hit[(size_t) i].load() != (i < n ? 1 : 0)) fail("shared cores: a job ran not exactly once", i, hit[(size_t) i].load());
        }
    };
    for (int spin : {0, 200}) {
        maya::ds4::Pool pool(7, {}, spin);
        pool.set_shared(first, true);
#if defined(__linux__)
        if (pool.shared() != 3) fail("shared cores: the workers that share one", pool.shared(), 3);
        on.store(1);
        batches(pool, 300, 40);   // (jobs that sleep: every worker awake gets some, however few CPUs there are)
        if (last.size() > 5) fail("shared cores: a sharing worker took one of a batch's last tickets", (int) last.size(), 5);
        if (any.size() < 6) fail("shared cores: the sharing workers never woke", (int) any.size(), 6);
        on.store(0);
        batches(pool, 300, 40);
        if (last.size() < 6) fail("shared cores: the switch went off, the sharing workers still hold back", (int) last.size(), 6);
#endif
        std::atomic<bool> stop{false};
        std::thread knob([&] {   // (the switch flipped, the pool cut to fewer workers and back, while batches run)
            for (unsigned i = 0; !stop.load(); ++i) {
                on.store((int) (i & 1));
                pool.set_active(i % 7 == 3 ? 2 : i % 7 == 5 ? 5 : 0);
                std::this_thread::sleep_for(std::chrono::microseconds(60 + i % 5 * 40));
            }
        });
        std::atomic<bool> done{false};
        std::thread t([&] { caller(pool, rounds, 31u + (unsigned) spin), done = true; });
        for (int ms = 0; ms < 120000 && !done.load(); ms += 5) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        if (!done.load()) {
            std::fprintf(stderr, "FAIL: shared cores: a batch never ended\n");
            std::fflush(stderr);
            std::_Exit(2);
        }
        t.join();
        stop = true;
        knob.join();
        on.store(1);
        pool.set_active(0);
        batches(pool, 50, 0);   // (and the pool ends while they sleep)
    }
    on.store(0);
}

bool within(std::thread& t, std::atomic<bool>& done, int seconds) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
    while (!done.load() && std::chrono::steady_clock::now() < end) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    if (!done.load()) return false;
    t.join();
    return true;
}

}  // namespace

// A worker must steal before its wait() returns. A separate caller-only
// pool exercises help() even when no worker can claim a local ticket.
static void fetch_steal() {
    using maya::ds4::Pool;
    const char* v = std::getenv("MAYA_DS4_POOL_FETCH");
    if (!v) v = std::getenv("DS4_POOL_FETCH");
    if (!v || std::strcmp(v, "1")) return;
    for (int workers : {0, 2}) {
        Pool b(0), a(workers);
        a.set_siblings({&b});
        Pool::lane_steal().store(3);
        for (int fix : {0, 1}) {
            Pool::lane_steal_fix().store(fix);
            std::atomic<int> hits[9]{};
            std::function<void(int)> remote = [&](int i) { ++hits[i]; };
            std::function<void(int)> local = [](int) {};
            b.start(9, remote);
            a.start(9, local);
            if (!workers) a.help();
            a.wait();
            if (a.stolen() != (fix ? 7u : 0u)) fail("steal threshold", (int) a.stolen(), workers);
            b.help();
            b.wait();
            for (int i = 0; i < 9; ++i) if (hits[i] != 1) fail("remote ticket count", i, hits[i]);
        }
    }
    Pool::lane_steal().store(0);
    Pool::lane_steal_fix().store(0);
}

int main(int argc, char** argv) {
    fetch_steal();
    const int rounds = argc > 1 ? std::atoi(argv[1]) : 20000;
    {   // one caller, short spins (the workers sleep and wake between batches) and long ones
        for (int spin : {0, 50, 200}) {
            maya::ds4::Pool pool(7, {}, spin);
            caller(pool, rounds, 1u + (unsigned) spin);
        }
        if (failures.load()) return 1;
        std::printf("ds4_pool_test: one caller ok\n");
    }
    {   // the spin changed while the batches run (TLLX_LIVE_read_spin), from nothing to more than a batch takes
        maya::ds4::Pool pool(7, {}, 20000);
        std::atomic<bool> stop{false};
        std::thread knob([&] {
            for (unsigned i = 0; !stop.load(); ++i) {
                pool.set_spin((int) (i % 3) * 100);
                std::this_thread::sleep_for(std::chrono::microseconds(70));
            }
        });
        caller(pool, rounds, 23u);
        stop = true;
        knob.join();
        if (failures.load()) return 1;
        std::printf("ds4_pool_test: changing spin ok\n");
    }
    {   // two threads on one pool at once, as two GPU threads' copies could
        maya::ds4::Pool pool(7, {}, 50);
        std::atomic<bool> d0{false}, d1{false};
        std::thread a([&] { caller(pool, rounds, 7u); d0 = true; });
        std::thread b([&] { caller(pool, rounds, 11u); d1 = true; });
        if (!within(a, d0, 120) || !within(b, d1, 120)) {
            std::fprintf(stderr, "FAIL: two callers on one pool did not finish in 120 s (a batch never ended)\n");
            std::fflush(stderr);
            std::_Exit(2);
        }
        if (failures.load()) return 1;
        std::printf("ds4_pool_test: two callers ok\n");
    }
    two_pools(rounds);
    if (failures.load()) return 1;
    std::printf("ds4_pool_test: two pools ok\n");
    shared_cores(rounds / 4);
    if (failures.load()) return 1;
    std::printf("ds4_pool_test: shared cores ok\n");
    {   // IoQueue: standard workers + prefetch + direct I/O (+ Windows IOCP with decoupled mem_loop)
        test_io_queue(false);
        test_io_queue(true);
        if (failures.load()) return 1;
        std::printf("ds4_pool_test: io_queue ok\n");
    }
    {   // Preemptible background L3 prefetch (mode 1 prefetcht2 & mode 2 load touch) interleaved with real batches.
        maya::ds4::Pool pool(4, {}, 20000);
        std::vector<uint8_t> buf(4 << 20, 0x5Au);
        const maya::ds4::Pool::BgRange ranges[2] = {{buf.data(), 2 << 20}, {buf.data() + (2 << 20), 2 << 20}};
        for (int mode : {1, 2}) {
            const uint64_t before = pool.bg_chunks_done();
            for (int r = 0; r < 500; ++r) {
                pool.start_bg(ranges, 2, mode);
                if ((r & 7) == 0) std::this_thread::sleep_for(std::chrono::microseconds(50));
                int hits[16] = {};
                pool.run(16, [&](int i) { ++hits[i]; });
                for (int i = 0; i < 16; ++i)
                    if (hits[i] != 1) fail("bg preempt batch count", i, hits[i]);
            }
            if (pool.bg_chunks_done() == before) fail("bg prefetch made no progress", mode, 0);
        }
        pool.cancel_bg();
        if (failures.load()) return 1;
        std::printf("ds4_pool_test: bg_prefetch ok\n");
    }
    return 0;
}
