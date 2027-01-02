// src/ds4/ds4_pool.hpp - the DeepSeek engine's CPU workers: run(n, fn) runs fn(0..n-1) on the workers and the caller and
// returns when every job is done.  The design is glmfast::Workers' (src/core/glm_fast_state.hpp): one 64-bit ticket
// (generation << 32 | next index) claimed by CAS, so a worker that wakes late for an older batch can never take a job
// of the current one; idle workers spin for a while, then sleep on a condition variable.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "ds4_os.hpp"
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#if defined(__linux__)
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace maya::ds4 {

inline void cpu_relax() {
#if defined(_MSC_VER)
    _mm_pause();
#elif defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#elif defined(__powerpc64__) || defined(__ppc64__) || defined(__PPC64__)
    __asm__ __volatile__("or 27,27,27" ::: "memory");   // POWER9: the low-priority spin hint
#endif
}

class Pool {
public:
    explicit Pool(int n, const std::vector<int>& cpus = {}, int spin_us = 200) : spin_us_(spin_us) {
        // DS4_POOL_FETCH=1 (off by default, all Pools): after a worker's first ticket, claim one job at
        // a time without CAS retries. Read once per pool, before the workers start.
        const char* v = std::getenv("MAYA_DS4_POOL_FETCH");
        if (!v) v = std::getenv("DS4_POOL_FETCH");
        fetch_ = !v || std::strcmp(v, "0") != 0;
        for (int i = 0; i < n; ++i) {
            th_.emplace_back([this, i] { loop(i); });
            if (!cpus.empty()) os::pin_thread(th_.back(), cpus[(size_t) i % cpus.size()]);
        }
    }
    // (w10lane, all default off, live: the engine's TLLX_LIVE_lane_* lines)
    // lane_steal(k): a lane pool's worker (or the caller helping it) whose own batch has no ticket left takes the
    //   tickets of its sibling pools' batches (the other NUMA nodes' parts of the same call) while one has at least k
    //   unclaimed - each job its own rows and sums whichever thread runs it, so the same bits; 0 (default): never.
    // set_active(n): only the first n workers of this pool take tickets (the others sleep until the next batch after
    //   it is lifted); n <= 0: all (default).  The lane's pools list a core's first CPUs before their siblings, so a
    //   smaller n leaves the SMT siblings out first.
    static std::atomic<int>& lane_steal() {
        static std::atomic<int> k{0};
        return k;
    }
    static std::atomic<int>& lane_steal_fix() {
        static std::atomic<int> on{0};
        return on;
    }
    // lane_pause(n): an idle worker's poll for the next batch pauses n times between its looks (1: as before).  Broadwell's
    //   PAUSE is ~10 cycles, so a worker polling next to a busy SMT sibling takes a good share of that core's issue slots
    //   - the sibling's last jobs of a batch (the call's tail) run slower; a longer poll leaves them the core.  Every
    //   pool reads it (the readers' too); the next batch is seen at most n pauses later.
    static std::atomic<int>& lane_pause() {
        static std::atomic<int> n{1};
        return n;
    }
    // smt_sched (TLLX_LIVE_smt_sched=1): lane workers that share a core.  Two lane threads on one Broadwell core run at
    //   about half speed each, so a call ends on whichever of them drew one of its last bands; and one that only waits,
    //   PAUSE or not, still holds half of the core's load buffer (its partner's block 19.9 -> 32.5 ns).  So a worker whose
    //   core has a lane thread already (set_shared) leaves a batch's last tickets, one for every thread with a core of its
    //   own, to those, and sleeps in the kernel as soon as it has no ticket.  The first worker of its core wakes it at the
    //   next batch, if that has more than two tickets for each of them - never the caller, whose start() is on the
    //   decode's path.  Tickets are single bands as ever: a faster thread simply takes more of them.
    static std::atomic<int>& smt_sched() {
        static std::atomic<int> on{0};
        return on;
    }
    // first[i]: the worker whose core worker i shares (the first one there), kCaller for the caller's core, -1 for a core
    // of its own; caller: a caller helps this pool's batches from a core of its own.  Once, by the pool's owner
    static constexpr int kCaller = -2;
    void set_shared(const std::vector<int>& first, bool caller) {
#if defined(__linux__)
        auto s = std::make_unique<Smt>();
        s->weak.assign(th_.size(), 0);
        s->wakes.resize(th_.size());
        s->word = std::make_unique<Smt::Word[]>(th_.size());
        int lead = -1;
        for (size_t i = 0; i < th_.size() && i < first.size(); ++i) s->weak[i] = first[i] != -1;
        for (size_t i = th_.size(); i-- > 0;)
            if (!s->weak[i]) ++s->strong, lead = (int) i;
        if (lead < 0) return;   // (nobody to wake the others)
        for (size_t i = 0; i < th_.size(); ++i)
            if (s->weak[i]) {
                const int f = first[i];
                s->wakes[(size_t) (f >= 0 && f < (int) th_.size() && !s->weak[(size_t) f] ? f : lead)].push_back((int) i);
            }
        s->strong += caller ? 1 : 0;
        smt_own_ = std::move(s);
        smt_.store(smt_own_.get(), std::memory_order_release);
#else
        (void) first, (void) caller;
#endif
    }
    // the workers that share a core (set_shared)
    int shared() const {
        const Smt* s = smt_.load(std::memory_order_acquire);
        return s != nullptr ? (int) std::count(s->weak.begin(), s->weak.end(), 1) : 0;
    }
    void set_siblings(const std::vector<Pool*>& sib) {
        nsib_ = 0;
        for (Pool* p : sib)
            if (p != nullptr && p != this && nsib_ < 4) sib_[nsib_++] = p;
    }
    // how long an idle worker spins before it sleeps, from its next look at the clock on
    void set_spin(int us) { spin_us_.store(us, std::memory_order_relaxed); }
    void set_active(int n) { active_.store(n <= 0 ? 0x7fffffff : n, std::memory_order_relaxed); }
    int active() const {
        const int a = active_.load(std::memory_order_relaxed);
        return a >= (int) th_.size() ? (int) th_.size() : a;
    }
    // (w10lane) the workers pinned again, worker i on cpus[i % size] (empty: left as they are) - any time, from any
    // thread: the kernel moves a running worker at its next tick
    void repin(const std::vector<int>& cpus) {
        if (cpus.empty()) return;
        for (size_t i = 0; i < th_.size(); ++i) os::pin_thread(th_[i], cpus[i % cpus.size()]);
    }
    // (stats) the tickets this pool's workers and its caller took from siblings since construction
    uint64_t stolen() const { return stolen_.load(std::memory_order_relaxed); }
    struct BgRange {
        const uint8_t* ptr = nullptr;
        size_t len = 0;
    };
    static constexpr int kMaxBgRanges = 32;
    static constexpr size_t kBgChunkBytes = 65536;
    static constexpr size_t kBgSubBytes = 4096;

    ~Pool() {
        bg_cancel_.store(true, std::memory_order_seq_cst);
        quit_.store(true);
        if (Smt* s = smt_.load(std::memory_order_acquire))
            for (size_t i = 0; i < th_.size(); ++i) s->ring(i);
        {
            std::lock_guard<std::mutex> lk(mu_);
        }
        cv_.notify_all();
        for (auto& t : th_) t.join();
    }
    int size() const { return (int) th_.size() + 1; }

    /// Fire-and-forget preemptible background L3 prefetch on already-awake workers.
    /// Never wakes sleeping workers, never blocks start(), and skips cleanly if a previous wave is still exiting.
    bool start_bg(const BgRange* ranges, int n, int mode) {
        if (n <= 0 || mode <= 0 || th_.empty()) return false;
        bg_cancel_.store(true, std::memory_order_seq_cst);
        if (bg_in_.load(std::memory_order_seq_cst) != 0) return false;
        int cnt = 0;
        uint32_t total_chunks = 0;
        for (int i = 0; i < n && cnt < kMaxBgRanges; ++i) {
            if (!ranges[i].ptr || ranges[i].len == 0) continue;
            const uint32_t c = (uint32_t) ((ranges[i].len + kBgChunkBytes - 1) / kBgChunkBytes);
            bg_ranges_[cnt] = ranges[i];
            bg_prefix_[cnt] = total_chunks;
            total_chunks += c;
            ++cnt;
        }
        if (cnt == 0 || total_chunks == 0) return false;
        bg_n_ = cnt;
        bg_total_chunks_ = total_chunks;
        bg_mode_ = mode;
        bg_cursor_.store(0, std::memory_order_relaxed);
        bg_cancel_.store(false, std::memory_order_release);
        bg_gen_.fetch_add(1, std::memory_order_release);
        return true;
    }
    void cancel_bg() noexcept { bg_cancel_.store(true, std::memory_order_relaxed); }
    uint64_t bg_chunks_done() const noexcept { return bg_done_chunks_.load(std::memory_order_relaxed); }

    /// One batch at a time: the pool has one batch's state (fn_, n_, done_), so a second thread's run() waits for the
    /// first's to end (#1421: two threads in run() at once mixed their batches - a worker called the other caller's fn,
    /// a caller returned while its own jobs still ran).  Uncontended, the lock is all it costs.
    void run(int n, const std::function<void(int)>& fn) {
        std::unique_lock<std::mutex> lk(call_mu_, std::try_to_lock);
        if (!lk.owns_lock()) {
            if (!shared_said_.exchange(true))
                std::fprintf(stderr, "ds4: two threads ran one CPU worker pool at once: the second waits for the first\n");
            lk.lock();
        }
        start(n, fn);
        help();
        wait();
    }
    /// The batch goes to the workers; the caller may help() and must wait() before fn goes out of scope.  (Two pools
    /// - one a NUMA node - run at once this way: start both, help one, wait for both.)
    void start(int n, const std::function<void(int)>& fn, int sum = 0) {
        bg_cancel_.store(true, std::memory_order_relaxed);
        n_ = n;
        if (n <= 0) return;
        const uint64_t g = (gen_.load(std::memory_order_relaxed) + 1) & 0xffffffffu;
        ticket_.store((g << 32) | 0x7fffffffu, std::memory_order_seq_cst);
        fn_ = &fn;
        sum_.store(sum, std::memory_order_relaxed);
        total_.store(n, std::memory_order_release);
        done_.store(0, std::memory_order_relaxed);
        ticket_.store(g << 32, std::memory_order_release);
        gen_.store(g, std::memory_order_release);
        // (store -> load: without the fence x86 may read sleeping_ before gen_ is visible, and a worker going to sleep
        // at that instant - its fetch_add, then gen_ - misses both the generation and the notify)
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
    }
    void help() {
        if (n_ > 0) {
            work(gen_.load(std::memory_order_acquire), 0, true);
        } else steal();   // (a caller whose own batch is empty helps the siblings, w10lane lane_steal)
    }
    void wait() {
        if (n_ <= 0) return;
        while (done_.load(std::memory_order_acquire) < n_) cpu_relax();
        n_ = 0;
    }

private:
    // (smt_sched) what set_shared made of the workers' cores, and each one's bell
    struct Smt {
        struct alignas(64) Word {
            std::atomic<uint32_t> bell{0}, asleep{0};
        };
        std::vector<char> weak;                // worker i shares its core
        std::vector<std::vector<int>> wakes;   // the ones worker i wakes
        std::unique_ptr<Word[]> word;
        int strong = 0;                        // threads with a core of their own, the caller's too
        void ring(size_t i) {
#if defined(__linux__)
            word[i].bell.fetch_add(1, std::memory_order_seq_cst);
            syscall(SYS_futex, reinterpret_cast<uint32_t*>(&word[i].bell), FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
#else
            (void) i;
#endif
        }
        void wait(size_t i, uint32_t old) {
#if defined(__linux__)
            syscall(SYS_futex, reinterpret_cast<uint32_t*>(&word[i].bell), FUTEX_WAIT_PRIVATE, old, nullptr, nullptr, 0);
#else
            (void) i, (void) old;
#endif
        }
    };
    // a sharing worker with nothing to do: asleep until its core's first worker rings.  (asleep, then gen_, against
    // gen_, then asleep there: one of the two sees the other.  A bell missed all the same would cost this worker one
    // batch: it holds no ticket, the others run them all)
    void nap(Smt& s, size_t i, uint64_t seen) {
        Smt::Word& w = s.word[i];
        const uint32_t bell = w.bell.load(std::memory_order_seq_cst);
        w.asleep.store(1, std::memory_order_seq_cst);
        if (gen_.load(std::memory_order_seq_cst) == seen && !quit_.load(std::memory_order_seq_cst)) s.wait(i, bell);
        w.asleep.store(0, std::memory_order_relaxed);
    }
    // the first worker of a core at a new batch: the ones it wakes, where the batch needs them or the switch went off
    void wake_shared(Smt& s, size_t i) {
        if (s.wakes[i].empty()) return;
        if (smt_sched().load(std::memory_order_relaxed) && total_.load(std::memory_order_acquire) <= 2 * s.strong) return;
        for (int w : s.wakes[i])
            if (s.word[(size_t) w].asleep.load(std::memory_order_seq_cst)) s.ring((size_t) w);
    }
    int work_fetch(uint64_t g, uint32_t n) {
        // A late worker still needs the generation-checked CAS. On failure retry with the value CAS returned.
        uint64_t t = ticket_.load(std::memory_order_acquire);
        do {
            if ((t >> 32) != g || (uint32_t) t >= n) return 0;
        } while (!ticket_.compare_exchange_weak(t, t + 1, std::memory_order_acq_rel));

        // Until we publish the first job's completion the caller cannot finish this batch. One excess ticket
        // per participant at most (n and the worker count both fit in int, plus the caller): no carry into g.
        int local_done = 0;
        uint32_t i = (uint32_t) t;
        do {
            (*fn_)((int) i);
            ++local_done;
            i = (uint32_t) ticket_.fetch_add(1, std::memory_order_relaxed);
        } while (i < n);
        return local_done;
    }
    // hold > 0 (smt_sched, a worker that shares its core): the batch's last `hold` tickets are left to the others
    void work(uint64_t g, int hold = 0, bool caller = false) {
        int local_done = 0;
        const int n = total_.load(std::memory_order_acquire);
        if (fetch_ && hold == 0) {
            local_done = work_fetch(g, (uint32_t) n);
            // Keep a ticket outstanding while touching siblings. A late worker with
            // no ticket cannot extend the batch lifetime, but help() owns the batch.
            if ((local_done || caller) && lane_steal_fix().load(std::memory_order_relaxed)) steal();
            if (local_done) done_.fetch_add(local_done, std::memory_order_acq_rel);
            return;
        }
        const int nthr = (int) th_.size() + 1;
        // One job a ticket, as before #1717: contiguous blocks of n / (2 x threads) jobs measured 13.6% slower decode
        // on 3 V100s with DeepSeek-V4.1-Flash-1214 Maya-XS (CPU lane: ~4,200 experts a token, 20 threads; 49.8 vs
        // 57.7 tok/s, back to 56.9 with this; Jupiter, 15 Dec 2026) - uneven expert costs leave threads idle at the
        // end of a block.  (nthr is kept for a measured return to blocks.)
        (void) nthr;
        const int chunk = 1;
        for (;;) {
            uint64_t t = ticket_.load(std::memory_order_acquire);
            if ((t >> 32) != g) break;
            const int i0 = (int) (t & 0xffffffffu);
            if (i0 >= n - hold) break;
            const int take = std::min(chunk, n - i0);
            if (!ticket_.compare_exchange_weak(t, t + (uint64_t) take, std::memory_order_acq_rel)) continue;
            for (int i = i0; i < i0 + take; ++i) (*fn_)(i);
            local_done += take;
        }
        if (local_done > 0) done_.fetch_add(local_done, std::memory_order_acq_rel);
        if (hold == 0) steal();
    }
    // (w10lane, lane_steal) the siblings' unclaimed tickets, each claimed by the same generation-checked CAS their own
    // workers use: a claim succeeds only while that batch is the sibling's current one and the ticket is below its size
    // (its start() publishes fn_ and total_ before the ticket's release store), so fn_ is that batch's and alive - the
    // sibling's caller waits for done_ to reach the size, and this thread's count is part of it.  A job only waits on
    // jobs of tickets claimed before it (both pools' orders), and a thread steals only after its own pool's tickets are
    // all claimed, so every wait still ends.
    void steal() {
        if (nsib_ == 0) return;
        const int k = lane_steal().load(std::memory_order_relaxed);
        if (k <= 0) return;
        for (int s = 0; s < nsib_; ++s) {
            Pool& p = *sib_[s];
            int took = 0;
            for (;;) {
                uint64_t t = p.ticket_.load(std::memory_order_acquire);
                const uint32_t i0 = (uint32_t) t;
                if (i0 == 0x7fffffffu) break;   // (a start() under way)
                const int n = p.total_.load(std::memory_order_acquire);
                if (i0 >= (uint32_t) n || n - (int) i0 < k) break;
                if (!p.ticket_.compare_exchange_weak(t, t + 1, std::memory_order_acq_rel)) continue;
                (*p.fn_)((int) i0);
                ++took;
            }
            if (took > 0) {
                p.done_.fetch_add(took, std::memory_order_acq_rel);
                stolen_.fetch_add((uint64_t) took, std::memory_order_relaxed);
            }
        }
    }
    void run_bg(uint64_t bg, uint64_t seen) {
        bg_in_.fetch_add(1, std::memory_order_seq_cst);
        if (!bg_cancel_.load(std::memory_order_seq_cst) && bg_gen_.load(std::memory_order_acquire) == bg &&
            gen_.load(std::memory_order_relaxed) == seen && !quit_.load(std::memory_order_relaxed)) {
            const int n = bg_n_;
            const uint32_t total = bg_total_chunks_;
            const int mode = bg_mode_;
            uint64_t done = 0;
            uint64_t sink_acc = 0;
            for (;;) {
                if (bg_cancel_.load(std::memory_order_relaxed) || gen_.load(std::memory_order_relaxed) != seen ||
                    quit_.load(std::memory_order_relaxed))
                    break;
                const uint32_t ch = bg_cursor_.fetch_add(1, std::memory_order_relaxed);
                if (ch >= total) break;
                int ri = 0;
                while (ri + 1 < n && bg_prefix_[ri + 1] <= ch) ++ri;
                const size_t off0 = (size_t) (ch - bg_prefix_[ri]) * kBgChunkBytes;
                const uint8_t* p = bg_ranges_[ri].ptr + off0;
                const size_t rem = bg_ranges_[ri].len > off0 ? std::min(kBgChunkBytes, bg_ranges_[ri].len - off0) : 0;
                for (size_t s = 0; s < rem; s += kBgSubBytes) {
                    if (bg_cancel_.load(std::memory_order_relaxed) || gen_.load(std::memory_order_relaxed) != seen ||
                        quit_.load(std::memory_order_relaxed))
                        break;
                    const size_t sub = std::min(kBgSubBytes, rem - s);
                    const uint8_t* sp = p + s;
                    if (mode == 1) {
#if defined(__GNUC__) || defined(__clang__)
                        for (size_t k = 0; k < sub; k += 64) __builtin_prefetch(sp + k, 0, 1);
#else
                        for (size_t k = 0; k + 8 <= sub; k += 64) {
                            uint64_t w;
                            std::memcpy(&w, sp + k, 8);
                            sink_acc += w;
                        }
#endif
                    } else {
                        uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                        size_t k = 0;
                        for (; k + 256 <= sub; k += 256) {
                            uint64_t w0, w1, w2, w3;
                            std::memcpy(&w0, sp + k, 8);
                            std::memcpy(&w1, sp + k + 64, 8);
                            std::memcpy(&w2, sp + k + 128, 8);
                            std::memcpy(&w3, sp + k + 192, 8);
                            a0 += w0; a1 += w1; a2 += w2; a3 += w3;
                        }
                        for (; k + 8 <= sub; k += 64) {
                            uint64_t w;
                            std::memcpy(&w, sp + k, 8);
                            a0 += w;
                        }
                        sink_acc += (a0 + a1) + (a2 + a3);
                    }
                }
                ++done;
            }
            if (mode != 1 && sink_acc) {
                volatile uint64_t sink = sink_acc;
                (void) sink;
            }
            if (done) bg_done_chunks_.fetch_add(done, std::memory_order_relaxed);
        }
        bg_in_.fetch_sub(1, std::memory_order_release);
    }
    void loop(int idx) {
        uint64_t seen = 0;   // (gen_ at construction: a batch start()ed before this thread first ran is still new)
        uint64_t bg_seen = 0;
        for (;;) {
            std::chrono::steady_clock::time_point t0{};
            bool have_t0 = false;
            uint64_t g;
            unsigned spin = 0;   // (the clock read every 256 spins only: the loop itself is a few ns, the vDSO
            Smt* s_cached = smt_.load(std::memory_order_acquire);
            bool is_weak = s_cached != nullptr && s_cached->weak[(size_t) idx];
            for (;;) {           //  clock_gettime it made each iteration was a third of the lane's samples)
                g = gen_.load(std::memory_order_acquire);
                if (g != seen || quit_.load(std::memory_order_relaxed)) break;
                if (is_weak && smt_sched().load(std::memory_order_relaxed)) {
                    nap(*s_cached, (size_t) idx, seen);
                    continue;
                }
                const bool parked = idx >= active_.load(std::memory_order_relaxed);
                if (!parked) {
                    const uint64_t bg = bg_gen_.load(std::memory_order_acquire);
                    if (bg != bg_seen && !bg_cancel_.load(std::memory_order_relaxed)) {
                        bg_seen = bg;
                        run_bg(bg, seen);
                        continue;
                    }
                }
                cpu_relax();
                for (int k = lane_pause().load(std::memory_order_relaxed); k > 1; --k) cpu_relax();   // (w10lane)
                // (w10lane set_active: a parked worker sleeps at once - its core's sibling keeps the core's ports)
                bool sleep_now = parked;
                if (!sleep_now && (++spin & 0xffu) == 0) {
                    const auto now = std::chrono::steady_clock::now();
                    if (!have_t0) { t0 = now; have_t0 = true; }
                    else if (now - t0 > std::chrono::microseconds(spin_us_.load(std::memory_order_relaxed))) sleep_now = true;
                }
                if (sleep_now) {
                    std::unique_lock<std::mutex> lk(mu_);
                    sleeping_.fetch_add(1);
                    cv_.wait(lk, [&] { return gen_.load() != seen || quit_.load(); });
                    sleeping_.fetch_sub(1);
                    s_cached = smt_.load(std::memory_order_acquire);
                    is_weak = s_cached != nullptr && s_cached->weak[(size_t) idx];
                }
            }
            if (quit_.load()) return;
            seen = g;
            if (idx >= active_.load(std::memory_order_relaxed)) continue;   // (parked: this batch is the others')
            Smt* const s = smt_.load(std::memory_order_acquire);
            if (s != nullptr) wake_shared(*s, (size_t) idx);
            const bool leave = s != nullptr && s->weak[(size_t) idx] && smt_sched().load(std::memory_order_relaxed);
            work(g, leave ? s->strong + sum_.load(std::memory_order_relaxed) : 0);
        }
    }

    std::vector<std::thread> th_;
    std::atomic<int> spin_us_;
    bool fetch_;
    int n_ = 0;   // the current batch's size (the caller's side)
    const std::function<void(int)>* fn_ = nullptr;
    // Wave 7: 128-byte isolation of hot written atomics (Intel Broadwell adjacent-line prefetcher = 128 B!)
    // separates done_/sleeping_/stolen_ from read-mostly quit_/active_/smt_ so spinning workers take zero RFO invalidations.
    alignas(128) std::atomic<uint64_t> ticket_{0};
    alignas(128) std::atomic<uint64_t> gen_{0};
    alignas(128) std::atomic<int> total_{0};
    std::atomic<int> sum_{0};   // trailing reductions, published with the batch generation
    alignas(128) std::atomic<int> done_{0};
    alignas(128) std::atomic<int> sleeping_{0};
    alignas(128) std::atomic<uint64_t> stolen_{0};
    alignas(128) std::atomic<bool> quit_{false};
    Pool* sib_[4] = {nullptr, nullptr, nullptr, nullptr};   // (w10lane lane_steal: the other nodes' lane pools)
    int nsib_ = 0;
    std::atomic<int> active_{0x7fffffff};   // (w10lane set_active)
    std::unique_ptr<Smt> smt_own_;          // (smt_sched: set_shared's, read through smt_ by the running workers)
    std::atomic<Smt*> smt_{nullptr};
    std::mutex mu_;
    std::condition_variable cv_;
    std::mutex call_mu_;                     // run()'s callers, one at a time
    std::atomic<bool> shared_said_{false};   // (its log line once)
    // Preemptible idle-time L3 prefetch state (isolated from hot batch atomics).
    alignas(128) std::atomic<bool> bg_cancel_{true};
    alignas(128) std::atomic<uint64_t> bg_gen_{0};
    alignas(128) std::atomic<int> bg_in_{0};
    alignas(128) std::atomic<uint32_t> bg_cursor_{0};
    alignas(128) std::atomic<uint64_t> bg_done_chunks_{0};
    BgRange bg_ranges_[kMaxBgRanges]{};
    uint32_t bg_prefix_[kMaxBgRanges]{};
    int bg_n_ = 0;
    uint32_t bg_total_chunks_ = 0;
    int bg_mode_ = 0;
};

/// (DS4_FLOW_DOWN_PART) rows [0, rows) of a matrix `pitch` bytes a row: each row's bytes [off, off + len) moved to the
/// front of the same buffer, side by side (row r to r len).  In place: row r's target ends at (r + 1) len, never past
/// row r + 1's bytes ((r + 1) pitch + off, len <= pitch), and memmove takes a row's overlap with itself
inline void compact_rows(uint8_t* base, size_t rows, size_t pitch, size_t off, size_t len) {
    for (size_t r = 0; r < rows; ++r) std::memmove(base + r * len, base + r * pitch + off, len);
}
/// (DS4_FLOW_DOWN_PART, a copy) rows [0, rows) of a matrix `pitch` bytes a row at src: each row's bytes [off, off + len)
/// straight to dst, side by side (row r to r len) - what a whole copy then compact_rows leaves at dst's front, without
/// the other columns ever crossing the RAM or dst's bytes past rows x len being written.  (A copy's NUMA parts each put
/// their rows' columns at their own place in one staging region: a whole copy of part 0's rows there overran part 1's)
inline void copy_cols(uint8_t* dst, const uint8_t* src, size_t rows, size_t pitch, size_t off, size_t len) {
    for (size_t r = 0; r < rows; ++r) std::memcpy(dst + r * len, src + r * pitch + off, len);
}

/// File reads on threads of their own, in the order they were pushed, the pusher never waiting: the prompt path's
/// streamed experts (each part of an expert a job), unbuffered where the job has a direct descriptor and its range is
/// not all in the page cache already (the disk straight into dst, the cache neither used nor disturbed), buffered
/// otherwise or when the unbuffered read fails - the bytes land at dst + off % os::kDirectAlign either way.  A job's `left` is
/// counted down when it is done (`bad` set if it failed); wait_any() sleeps until some job finished or the timeout.
class IoQueue {
public:
    struct Job {
        os::fd_t fd = os::kBadFd, dfd = os::kBadFd;
        uint64_t off = 0, len = 0;
        uint8_t* dst = nullptr;
        std::atomic<int>* left = nullptr;
        std::atomic<bool>* bad = nullptr;
        const uint8_t* mem = nullptr;   // non-null: a copy of len bytes from memory to dst instead of a read
        const void* map = nullptr;      // the range in the file's mapping: all in the page cache, it is read buffered
        uint8_t* keep = nullptr;        // non-null (a read): the len bytes read copied here as well
        // non-null: a copy of len bytes out of device ddev's memory to dst by dcopy (the caller's, so this header
        // needs no GPU runtime) instead of a read - DS4_FLOW_HELPER's experts out of the helper's pool
        const void* dmem = nullptr;
        int ddev = -1;
        bool (*dcopy)(int dev, void* dst, const void* src, size_t n) = nullptr;
        // non-null (a buffered read several readers share - DS4_FLOW_DOWN_SHARE): counted once read (or failed); the
        // share_n-th count drops the range from the page cache (fd, off, len) and starts the count again
        std::atomic<uint8_t>* share = nullptr;
        int share_n = 0;
        // nonzero (DS4_FLOW_DOWN_PART): once read (or copied), the bytes are crows rows cpitch apart, of which each
        // row's [coff, coff + clen) is kept - compacted to the front of where they landed (compact_rows), before `left`
        // counts.  A copy from memory (mem) with clen nonzero takes those columns alone, row by row, straight to dst
        // (copy_cols: crows x clen bytes; len is not used) - no whole copy, no compaction after
        size_t crows = 0, cpitch = 0, coff = 0, clen = 0;
        int source_node = -1;
    };
    explicit IoQueue(int n, bool iocp_direct = false) {
#if defined(_WIN32)
        const char* iv = std::getenv("DS4_IO_IOCP");
        const bool iocp_env = !(iv != nullptr && std::atoi(iv) == 0);
        if (iocp_direct && iocp_env) {
            iocp_ = CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, 1);
            if (iocp_ != nullptr) {
                const char* qe = std::getenv("DS4_IO_QD");
                const char* qpe = std::getenv("DS4_IO_QD_PRE");
                iocp_qd_ = qe != nullptr ? std::max(8, std::min(64, std::atoi(qe))) : 24;
                iocp_qd_pre_ = qpe != nullptr ? std::max(4, std::min(iocp_qd_, std::atoi(qpe)))
                                              : std::min(iocp_qd_, std::max(8, iocp_qd_ - 8));
                use_iocp_ = true;
                th_.emplace_back([this] { iocp_loop(); });
                const int mem_th = std::max(2, std::min(6, n));
                for (int i = 0; i < mem_th; ++i) th_.emplace_back([this] { mem_loop(); });
                return;
            }
        }
#else
        (void) iocp_direct;
#endif
        for (int i = 0; i < n; ++i) th_.emplace_back([this, i] { loop(i); });
    }
    // Between windows. Keep the exact inherited mask for each thread.
    bool reader_nodes(const std::vector<std::vector<os::Core>>& nodes, int parts) {
#if defined(__linux__)
        std::lock_guard<std::mutex> lk(mu_);
        if (!parts && original_.empty()) return true;
        if (parts < 0 || (size_t) parts > std::min(nodes.size(), th_.size())) return false;
        if (original_.empty()) {
            std::vector<Mask> masks(th_.size());
            for (size_t i = 0; i < th_.size(); ++i)
                if (pthread_getaffinity_np(th_[i].native_handle(), sizeof(cpu_set_t), &masks[i].set)) return false;
            original_ = std::move(masks);
        }
        bool ok = true;
        for (size_t i = 0; i < th_.size(); ++i) {
            cpu_set_t mask = original_[i].set;
            if (parts) {
                CPU_ZERO(&mask);
                for (const auto& core : nodes[i % parts])
                    for (int cpu : core.cpus)
                        if (cpu >= 0 && cpu < CPU_SETSIZE) CPU_SET(cpu, &mask);
            }
            if (pthread_setaffinity_np(th_[i].native_handle(), sizeof mask, &mask)) ok = false;
        }
        if (!ok && parts)
            for (size_t i = 0; i < th_.size(); ++i)
                pthread_setaffinity_np(th_[i].native_handle(), sizeof(cpu_set_t), &original_[i].set);
        reader_parts_ = ok ? parts : 0;
        if (ok && !parts) original_.clear();
        return ok;
#else
        (void) nodes;
        return parts == 0;
#endif
    }
    ~IoQueue() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_ = true;
        }
#if defined(_WIN32)
        if (use_iocp_ && iocp_ != nullptr) PostQueuedCompletionStatus(iocp_, 0, kWakeKey, nullptr);
#endif
        cv_.notify_all();
        for (auto& t : th_) t.join();
#if defined(_WIN32)
        if (iocp_ != nullptr) CloseHandle(iocp_);
#endif
    }
    bool iocp_active() const {
#if defined(_WIN32)
        return use_iocp_;
#else
        return false;
#endif
    }
    void push(const Job* jobs, int n) {
#if defined(_WIN32)
        if (use_iocp_) {
            int n_io = 0, n_mem = 0;
            {
                std::lock_guard<std::mutex> lk(mu_);
                for (int i = 0; i < n; ++i) {
                    if (jobs[i].mem != nullptr || jobs[i].dmem != nullptr) {
                        mq_.push_back(jobs[i]);
                        ++n_mem;
                    } else {
                        q_.push_back(jobs[i]);
                        ++n_io;
                    }
                }
            }
            if (n_io > 0 && iocp_inflight_.load(std::memory_order_seq_cst) < iocp_qd_)
                PostQueuedCompletionStatus(iocp_, 0, kWakeKey, nullptr);
            if (n_mem == 1) cv_.notify_one();
            else if (n_mem > 1) cv_.notify_all();
            return;
        }
#endif
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (int i = 0; i < n; ++i) q_.push_back(jobs[i]);
        }
        if (n == 1) cv_.notify_one();
        else cv_.notify_all();
    }
    void push_prefetch(const Job* jobs, int n) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (int i = 0; i < n; ++i) pq_.push_back(jobs[i]);
        }
#if defined(_WIN32)
        if (use_iocp_) {
            if (iocp_inflight_.load(std::memory_order_seq_cst) < iocp_qd_)
                PostQueuedCompletionStatus(iocp_, 0, kWakeKey, nullptr);
            return;
        }
#endif
        if (n == 1) cv_.notify_one();
        else cv_.notify_all();
    }
    void clear_prefetch() {
        std::deque<Job> dropped;
        {
            std::lock_guard<std::mutex> lk(mu_);
            dropped.swap(pq_);
        }
        for (const Job& j : dropped) {
            if (j.bad != nullptr) j.bad->store(true, std::memory_order_release);
            if (j.left != nullptr) j.left->fetch_sub(1, std::memory_order_acq_rel);
        }
    }
    uint64_t completion_epoch() const { return done_.load(std::memory_order_acquire); }
    void wait_any(int us) { wait_since(completion_epoch(), us); }
    void wait_left(const std::atomic<int>& left, bool epoch, int us) {
        if (!epoch) {
            while (left.load(std::memory_order_acquire) != 0) wait_any(us);
            return;
        }
        for (;;) {
            const uint64_t seen = completion_epoch();
            if (!left.load(std::memory_order_acquire)) return;
            wait_since(seen, us);
        }
    }
    void wait_since(uint64_t seen, int us) {
        // Short spin avoids OS condition_variable wakeup latency (~0.3-0.5 ms on Windows) when NVMe completions
        // arrive every ~0.1-0.2 ms.
        for (int s = 0; s < 256; ++s) {
            if (done_.load(std::memory_order_acquire) != seen) return;
            cpu_relax();
        }
        waiters_.fetch_add(1, std::memory_order_seq_cst);
        {
            std::unique_lock<std::mutex> lk(done_mu_);
            done_cv_.wait_for(lk, std::chrono::microseconds(us),
                              [&] { return done_.load(std::memory_order_seq_cst) != seen; });
        }
        waiters_.fetch_sub(1, std::memory_order_release);
    }
    double busy_ms() const { return busy_us_.load(std::memory_order_relaxed) / 1000.0; }
    uint64_t direct_bytes() const { return direct_.load(std::memory_order_relaxed); }
    uint64_t buffered_bytes() const { return buffered_.load(std::memory_order_relaxed); }
    uint64_t device_bytes() const { return device_.load(std::memory_order_relaxed); }

private:
    void notify_done() {
        done_.fetch_add(1, std::memory_order_seq_cst);
        if (waiters_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(done_mu_);
            done_cv_.notify_all();
        }
    }
    // a copy from memory with its columns cut (DS4_FLOW_DOWN_PART): copy_cols, nothing compacted after
    static bool mem_cols(const Job& j) { return j.mem != nullptr && j.crows > 0 && j.clen > 0; }
    // job j's copy from memory into dst: its len bytes whole, or (mem_cols) each row's columns alone - false (the job
    // bad) for columns that do not lie within a row
    static bool copy_mem(const Job& j) {
        if (!mem_cols(j)) {
            std::memcpy(j.dst, j.mem, (size_t) j.len);
            return true;
        }
        if (j.coff > j.cpitch || j.clen > j.cpitch - j.coff) return false;
        copy_cols(j.dst, j.mem, j.crows, j.cpitch, j.coff, j.clen);
        return true;
    }
    int reader_parts_ = 0;
#if defined(__linux__)
    struct Mask {   // (named: nvcc's front end crashes on a vector of the C typedef)
        cpu_set_t set;
    };
    std::vector<Mask> original_;
#endif
    void loop(int worker) {
        for (;;) {
            Job j;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return quit_ || !q_.empty() || !pq_.empty(); });
                if (quit_ && q_.empty() && pq_.empty()) return;
                if (!q_.empty()) {
                    auto it = q_.begin();
                    if (reader_parts_ && it->source_node >= 0) {
                        // Prefer the local part, steal from the head if it is all remote.
                        const int node = worker % reader_parts_;
                        const auto local = std::find_if(it, q_.end(), [node](const Job& x) { return x.source_node == node; });
                        if (local != q_.end()) it = local;
                    }
                    j = *it;
                    if (it == q_.begin()) q_.pop_front();
                    else q_.erase(it);
                } else {
                    j = pq_.front();
                    pq_.pop_front();
                }
            }
            const auto t0 = std::chrono::steady_clock::now();
            const uint64_t lead = j.off % os::kDirectAlign;
            bool ok = false;
            if (j.dmem != nullptr) {
                ok = j.dcopy != nullptr && j.dcopy(j.ddev, j.dst, j.dmem, (size_t) j.len);
                if (ok) device_.fetch_add(j.len, std::memory_order_relaxed);
            } else if (j.mem != nullptr) {
                ok = copy_mem(j);
            } else if (j.dfd != os::kBadFd && !(j.map != nullptr && os::resident(j.map, (size_t) j.len)) &&
                       os::pread_direct(j.dfd, j.dst, j.len, j.off)) {   // (the page cache's ones: buffered, below)
                ok = true;
                direct_.fetch_add(j.len, std::memory_order_relaxed);
            } else if (os::pread_par(j.fd, j.dst + lead, j.len, j.off)) {
                ok = true;
                buffered_.fetch_add(j.len, std::memory_order_relaxed);
            }
            if (ok && j.keep != nullptr && j.mem == nullptr && j.dmem == nullptr)
                std::memcpy(j.keep, j.dst + lead, (size_t) j.len);
            if (ok && j.crows > 0 && !mem_cols(j))   // (a copy's bytes land at dst, a read's at dst + lead)
                compact_rows(j.dst + (j.mem != nullptr || j.dmem != nullptr ? 0 : lead), j.crows, j.cpitch, j.coff,
                             j.clen);
            if (j.share != nullptr && (int) j.share->fetch_add(1, std::memory_order_acq_rel) + 1 >= j.share_n) {
                j.share->store(0, std::memory_order_release);
                if (j.fd != os::kBadFd) os::advise(j.fd, j.off, j.len, false);
            }
            busy_us_.fetch_add((uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                                   std::chrono::steady_clock::now() - t0).count(),
                               std::memory_order_relaxed);
            if (!ok && j.bad != nullptr) j.bad->store(true, std::memory_order_release);
            if (j.left != nullptr) j.left->fetch_sub(1, std::memory_order_acq_rel);
            notify_done();
        }
    }
#if defined(_WIN32)
    static constexpr ULONG_PTR kWakeKey = 1;
    static constexpr ULONG_PTR kIoKey = 2;
    void finish_job(const Job& j, bool ok, uint64_t lead, bool direct) {
        if (ok && direct) direct_.fetch_add(j.len, std::memory_order_relaxed);
        if (ok && j.keep != nullptr && j.mem == nullptr && j.dmem == nullptr)
            std::memcpy(j.keep, j.dst + lead, (size_t) j.len);
        if (ok && j.crows > 0 && !mem_cols(j))
            compact_rows(j.dst + (j.mem != nullptr || j.dmem != nullptr ? 0 : lead), j.crows, j.cpitch, j.coff, j.clen);
        if (j.share != nullptr && (int) j.share->fetch_add(1, std::memory_order_acq_rel) + 1 >= j.share_n) {
            j.share->store(0, std::memory_order_release);
            if (j.fd != os::kBadFd) os::advise(j.fd, j.off, j.len, false);
        }
        if (!ok && j.bad != nullptr) j.bad->store(true, std::memory_order_release);
        if (j.left != nullptr) j.left->fetch_sub(1, std::memory_order_acq_rel);
        notify_done();
    }
    void run_sync_job(const Job& j) {
        const uint64_t lead = j.off % os::kDirectAlign;
        bool ok = false;
        if (j.dmem != nullptr) {
            ok = j.dcopy != nullptr && j.dcopy(j.ddev, j.dst, j.dmem, (size_t) j.len);
            if (ok) device_.fetch_add(j.len, std::memory_order_relaxed);
        } else if (j.mem != nullptr) {
            ok = copy_mem(j);
        } else if (j.dfd != os::kBadFd && !(j.map != nullptr && os::resident(j.map, (size_t) j.len)) &&
                   os::pread_direct(j.dfd, j.dst, j.len, j.off)) {
            finish_job(j, true, lead, true);
            return;
        } else if (os::pread_par(j.fd, j.dst + lead, j.len, j.off)) {
            ok = true;
            buffered_.fetch_add(j.len, std::memory_order_relaxed);
        }
        finish_job(j, ok, lead, false);
    }
    void iocp_loop() {
        struct Slot {
            OVERLAPPED ov{};
            Job j{};
            HANDLE ph = INVALID_HANDLE_VALUE;
            uint64_t a0 = 0, need = 0, want = 0, got = 0;
            bool active = false;
        };
        const int Q = iocp_qd_;
        const int Q_pre = iocp_qd_pre_;
        std::vector<Slot> slots((size_t) Q);
        std::vector<int> free_list;
        free_list.reserve((size_t) Q);
        for (int i = Q - 1; i >= 0; --i) free_list.push_back(i);
        std::vector<std::pair<os::fd_t, HANDLE>> bound_fds;
        std::vector<os::fd_t> bad_fds;
        auto get_priv_handle = [&](os::fd_t f) -> HANDLE {
            for (const auto& kv : bound_fds) if (kv.first == f) return kv.second;
            for (os::fd_t b : bad_fds) if (b == f) return INVALID_HANDLE_VALUE;
            wchar_t path[4096];
            const DWORD plen = GetFinalPathNameByHandleW((HANDLE) f, path, 4096, FILE_NAME_NORMALIZED);
            HANDLE ph = (plen > 0 && plen < 4096)
                            ? CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                          FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr)
                            : INVALID_HANDLE_VALUE;
            if (ph != INVALID_HANDLE_VALUE && CreateIoCompletionPort(ph, iocp_, kIoKey, 0) != nullptr) {
                bound_fds.push_back({f, ph});
                return ph;
            }
            if (ph != INVALID_HANDLE_VALUE) CloseHandle(ph);
            bad_fds.push_back(f);
            return INVALID_HANDLE_VALUE;
        };
        struct ClosePriv {
            std::vector<std::pair<os::fd_t, HANDLE>>& v;
            ~ClosePriv() { for (const auto& kv : v) CloseHandle(kv.second); }
        } close_priv_{bound_fds};
        auto issue_chunk = [&](Slot& sl, HANDLE ph) -> bool {
            const uint64_t cur = sl.a0 + sl.got;
            const DWORD chunk = (DWORD) std::min<uint64_t>(sl.need - sl.got, 1ull << 30);
            std::memset(&sl.ov, 0, sizeof(OVERLAPPED));
            sl.ov.Offset = (DWORD) (cur & 0xffffffffu);
            sl.ov.OffsetHigh = (DWORD) (cur >> 32);
            const BOOL ok = ReadFile(ph, sl.j.dst + sl.got, chunk, nullptr, &sl.ov);
            return ok || GetLastError() == ERROR_IO_PENDING;
        };

        int inflight = 0;
        auto last_t = std::chrono::steady_clock::now();
        for (;;) {
            // Drain queues: demand q_ uses up to Q slots; prefetch pq_ capped at Q_pre so demand misses never starve.
            while (!free_list.empty()) {
                Job j;
                bool have = false;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    if (!q_.empty()) { j = q_.front(); q_.pop_front(); have = true; }
                    else if (!pq_.empty() && inflight < Q_pre) { j = pq_.front(); pq_.pop_front(); have = true; }
                }
                if (!have) break;
                HANDLE ph = INVALID_HANDLE_VALUE;
                const bool can_direct = j.dmem == nullptr && j.mem == nullptr && j.dfd != os::kBadFd &&
                                        j.dst != nullptr && j.len > 0 &&
                                        (((uintptr_t) j.dst & (os::kDirectAlign - 1)) == 0) &&
                                        !(j.map != nullptr && os::resident(j.map, (size_t) j.len)) &&
                                        (ph = get_priv_handle(j.dfd)) != INVALID_HANDLE_VALUE;
                if (!can_direct) {
                    run_sync_job(j);
                    continue;
                }
                const int si = free_list.back();
                Slot& sl = slots[(size_t) si];
                sl.j = j;
                sl.ph = ph;
                sl.a0 = j.off & ~(os::kDirectAlign - 1);
                sl.need = os::direct_span(j.off, j.len);
                sl.want = (j.off - sl.a0) + j.len;
                sl.got = 0;
                if (issue_chunk(sl, ph)) {
                    free_list.pop_back();
                    sl.active = true;
                    ++inflight;
                    iocp_inflight_.store(inflight, std::memory_order_seq_cst);
                } else {
                    run_sync_job(j);
                }
            }

            if (inflight == 0) {
                std::lock_guard<std::mutex> lk(mu_);
                if (quit_ && q_.empty() && pq_.empty()) return;
                if (!q_.empty() || !pq_.empty()) continue;
            }
            DWORD bytes = 0;
            ULONG_PTR key = 0;
            LPOVERLAPPED ov = nullptr;
            const BOOL ok = GetQueuedCompletionStatus(iocp_, &bytes, &key, &ov, INFINITE);
            const auto t_now = std::chrono::steady_clock::now();
            if (inflight > 0) {
                const uint64_t dt_us =
                    (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(t_now - last_t).count();
                busy_us_.fetch_add(dt_us * (uint64_t) inflight, std::memory_order_relaxed);
            }
            last_t = t_now;
            if (key == kWakeKey || ov == nullptr) continue;

            // Process this completion and immediately drain any other ready completions without blocking.
            BOOL ok_cur = ok;
            for (;;) {
                Slot* sl = reinterpret_cast<Slot*>(ov);
                const int si = (int) (sl - slots.data());
                bool completed = true;
                bool read_ok = false;
                if (ok_cur) {
                    sl->got += (uint64_t) bytes;
                    if (sl->got < sl->need && bytes > 0 && ((uint64_t) bytes % os::kDirectAlign) == 0) {
                        if (issue_chunk(*sl, sl->ph)) completed = false;
                    } else {
                        read_ok = sl->got >= sl->want;
                    }
                }
                if (completed) {
                    const Job cj = sl->j;
                    sl->active = false;
                    free_list.push_back(si);
                    --inflight;
                    iocp_inflight_.store(inflight, std::memory_order_seq_cst);
                    const uint64_t lead = cj.off % os::kDirectAlign;
                    if (read_ok) {
                        finish_job(cj, true, lead, true);
                    } else {
                        // Fallback to buffered pread_par if direct failed.
                        const bool bok = os::pread_par(cj.fd, cj.dst + lead, cj.len, cj.off);
                        if (bok) buffered_.fetch_add(cj.len, std::memory_order_relaxed);
                        finish_job(cj, bok, lead, false);
                    }
                }
                // Non-blocking drain of any already-queued completions before submitting next batch.
                bytes = 0;
                key = 0;
                ov = nullptr;
                ok_cur = GetQueuedCompletionStatus(iocp_, &bytes, &key, &ov, 0);
                if (ov == nullptr || key == kWakeKey) break;
            }
        }
    }
    void mem_loop() {
        for (;;) {
            Job j;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return quit_ || !mq_.empty(); });
                if (quit_ && mq_.empty()) return;
                j = mq_.front();
                mq_.pop_front();
            }
            run_sync_job(j);
        }
    }
    HANDLE iocp_ = nullptr;
    bool use_iocp_ = false;
    int iocp_qd_ = 24;
    int iocp_qd_pre_ = 16;
    std::atomic<int> iocp_inflight_{0};
    std::deque<Job> mq_;
#endif
    std::vector<std::thread> th_;
    std::mutex mu_, done_mu_;
    std::condition_variable cv_, done_cv_;
    std::deque<Job> q_, pq_;
    std::atomic<uint64_t> done_{0};
    std::atomic<int> waiters_{0};
    bool quit_ = false;
    std::atomic<uint64_t> busy_us_{0}, direct_{0}, buffered_{0}, device_{0};
};

}  // namespace maya::ds4
