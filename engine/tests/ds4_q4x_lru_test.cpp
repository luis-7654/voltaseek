// tests/ds4_q4x_lru_test.cpp - deterministic + multi-threaded unit tests for Wave 19 q4x quiesced LRU & VRAM-reclaim.
#include "ds4_q4x_lru.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace {

int g_failed = 0;
#define CHECK(c)                                                                \
    do {                                                                        \
        if (!(c)) {                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);   \
            ++g_failed;                                                         \
        }                                                                       \
    } while (0)

using maya::ds4::Q4xLruCache;
using maya::ds4::Q4xReadGuard;

void test_preload_and_free_accounting() {
    Q4xLruCache c;
    constexpr size_t kMB = 1024ull * 1024ull;
    c.init(20 * kMB);
    CHECK(c.register_preloaded(5, 10, 0, 4 * kMB, 5, 2, 3) >= 0);
    CHECK(c.register_preloaded(5, 11, 4 * kMB, 4 * kMB, 5, 2, 2) >= 0);
    CHECK(c.register_preloaded(25, 3, 8 * kMB, 6 * kMB, 6, 6, 1) >= 0);
    const auto st = c.stats();
    CHECK(st.active_slots == 3);
    CHECK(st.used_bytes == 14 * kMB);
    CHECK(st.free_bytes == 6 * kMB);
    CHECK(st.used_bytes + st.free_bytes == st.slab_bytes);
    CHECK(c.has_active(5, 10) && c.has_active(25, 3) && !c.has_active(5, 99));
    // Overlapping preload must be rejected.
    CHECK(c.register_preloaded(5, 12, 2 * kMB, 4 * kMB, 5, 2, 1) < 0);
}

void test_vram_reclaim_and_quiescence() {
    Q4xLruCache c;
    constexpr size_t kMB = 1024ull * 1024ull;
    c.init(8 * kMB);
    CHECK(c.register_preloaded(10, 1, 0, 4 * kMB, 5, 2, 10) >= 0);
    CHECK(c.register_preloaded(10, 2, 4 * kMB, 4 * kMB, 5, 2, 20) >= 0);

    int retired_il = -1, retired_e = -1;
    CHECK(c.retire_expert(10, 1, true, [&](int il, int e) {
        retired_il = il;
        retired_e = e;
    }));
    CHECK(retired_il == 10 && retired_e == 1);
    CHECK(!c.has_active(10, 1) && c.retired_count() == 1);

    // While a reader is active, quiesce_reclaim(false) MUST NOT free the retired span.
    CHECK(c.quiesce_reclaim(false) == 0);
    CHECK(c.retired_count() == 1);
    auto acq_busy = c.acquire_fill(
        10, 3, 4 * kMB, 5, 2, /*now_clock=*/25, /*min_age=*/100,
        [](int, int) -> uint64_t { return 0; },
        []() { return false; },
        [](int, int) {});
    CHECK(acq_busy.status == Q4xLruCache::AcquireStatus::kDeferred);

    // Once readers drain to zero, quiesce_reclaim frees [0, 4MB) and acquire_fill reuses it immediately.
    CHECK(c.quiesce_reclaim(true) == 1);
    CHECK(c.retired_count() == 0);
    auto acq_ok = c.acquire_fill(
        10, 3, 4 * kMB, 5, 2, /*now_clock=*/25, /*min_age=*/100,
        [](int, int) -> uint64_t { return 0; },
        []() { return true; },
        [](int, int) {});
    CHECK(acq_ok.status == Q4xLruCache::AcquireStatus::kAcquired);
    CHECK(acq_ok.off == 0 && acq_ok.cap == 4 * kMB);
    CHECK(c.publish_fill(acq_ok.slot_id, 26));
    CHECK(c.has_active(10, 3));
    const auto st = c.stats();
    CHECK(st.vram_reclaimed == 1 && st.reused_free == 1 && st.used_bytes == 8 * kMB && st.free_bytes == 0);
}

void test_lru_eviction_and_min_age() {
    Q4xLruCache c;
    constexpr size_t kMB = 1024ull * 1024ull;
    c.init(12 * kMB);
    CHECK(c.register_preloaded(10, 0, 0, 4 * kMB, 5, 2, 10) >= 0);
    CHECK(c.register_preloaded(10, 1, 4 * kMB, 4 * kMB, 5, 2, 20) >= 0);
    CHECK(c.register_preloaded(10, 2, 8 * kMB, 4 * kMB, 5, 2, 30) >= 0);

    // Touch expert 0 so its last_use becomes 100 (hotter than 1 and 2).
    uint64_t atomic_use[4] = {100, 20, 30, 0};
    auto sync = [&](int, int e) -> uint64_t { return atomic_use[e]; };

    // With now_clock=50 and min_age=40, all slots are protected (50-20=30 < 40) -> kNoRoom (no thrashing).
    int evicted_e = -1;
    auto no_room = c.acquire_fill(10, 3, 4 * kMB, 5, 2, 50, 40, sync, [] { return true; },
                                  [&](int, int e) { evicted_e = e; });
    CHECK(no_room.status == Q4xLruCache::AcquireStatus::kNoRoom);
    CHECK(evicted_e == -1);

    // Advance now_clock to 120 with min_age=40: expert 1 (use=20) is coldest (expert 0 was touched to 100!).
    // If readers are active, victim is retired and kDeferred is returned (no overwrite!).
    auto deferred = c.acquire_fill(10, 3, 4 * kMB, 5, 2, 120, 40, sync, [] { return false; },
                                   [&](int, int e) { evicted_e = e; });
    CHECK(deferred.status == Q4xLruCache::AcquireStatus::kDeferred);
    CHECK(evicted_e == 1);
    CHECK(!c.has_active(10, 1) && c.has_active(10, 0) && c.has_active(10, 2));
    CHECK(c.retired_count() == 1);

    // Next attempt with readers == 0 reclaims the retired slot without evicting a second victim!
    evicted_e = -1;
    auto ok = c.acquire_fill(10, 3, 4 * kMB, 5, 2, 121, 40, sync, [] { return true; },
                             [&](int, int e) { evicted_e = e; });
    CHECK(ok.status == Q4xLruCache::AcquireStatus::kAcquired);
    CHECK(evicted_e == -1);
    CHECK(ok.off == 4 * kMB && ok.cap == 4 * kMB);
    CHECK(c.publish_fill(ok.slot_id, 122));
    CHECK(c.has_active(10, 3));
    CHECK(c.stats().lru_evicted == 1 && c.stats().deferred_evicts == 1);
}

void test_size_classes_and_coalescing() {
    Q4xLruCache c;
    constexpr size_t kMB = 1024ull * 1024ull;
    c.init(14 * kMB);
    // Two adjacent 4 MB L05-19 slots + one 6 MB L20-39 slot.
    CHECK(c.register_preloaded(5, 0, 0, 4 * kMB, 5, 2, 10) >= 0);
    CHECK(c.register_preloaded(5, 1, 4 * kMB, 4 * kMB, 5, 2, 20) >= 0);
    CHECK(c.register_preloaded(25, 0, 8 * kMB, 6 * kMB, 6, 6, 500) >= 0);

    // A 6 MB request cannot evict a single 4 MB slot while the 6 MB slot is hot (min_age=100, now=520).
    auto nope = c.acquire_fill(25, 1, 6 * kMB, 6, 6, 520, 100, [](int, int) -> uint64_t { return 0; },
                               [] { return true; }, [](int, int) {});
    CHECK(nope.status == Q4xLruCache::AcquireStatus::kNoRoom);

    // VRAM-reclaim expert (5, 0) -> [0, 4MB) becomes free.
    CHECK(c.retire_expert(5, 0, true, [](int, int) {}));
    CHECK(c.quiesce_reclaim(true) == 1);
    CHECK(c.stats().free_bytes == 4 * kMB);

    // Now expert (5, 1) at [4MB, 8MB) is adjacent to free [0, 4MB) -> coalesced 8 MB >= 6 MB!
    int evicted_il = -1, evicted_e = -1;
    auto coal = c.acquire_fill(25, 1, 6 * kMB, 6, 6, 520, 100, [](int, int) -> uint64_t { return 0; },
                               [] { return true; }, [&](int il, int e) { evicted_il = il; evicted_e = e; });
    CHECK(coal.status == Q4xLruCache::AcquireStatus::kAcquired);
    CHECK(evicted_il == 5 && evicted_e == 1);
    CHECK(coal.off == 0 && coal.cap == 6 * kMB);
    CHECK(c.publish_fill(coal.slot_id, 521));
    CHECK(c.stats().free_bytes == 2 * kMB && c.stats().used_bytes == 12 * kMB);
}

void test_fill_cancel_on_vram_promotion() {
    Q4xLruCache c;
    constexpr size_t kMB = 1024ull * 1024ull;
    c.init(8 * kMB);
    auto acq = c.acquire_fill(12, 7, 4 * kMB, 5, 2, 10, 0, [](int, int) -> uint64_t { return 0; },
                              [] { return true; }, [](int, int) {});
    CHECK(acq.status == Q4xLruCache::AcquireStatus::kAcquired);
    // Duplicate while kFilling must be rejected.
    auto dup = c.acquire_fill(12, 7, 4 * kMB, 5, 2, 11, 0, [](int, int) -> uint64_t { return 0; },
                              [] { return true; }, [](int, int) {});
    CHECK(dup.status == Q4xLruCache::AcquireStatus::kDuplicate);
    // Promote (12, 7) to VRAM mid-conversion: cancels fill.
    CHECK(c.retire_expert(12, 7, true, [](int, int) {}));
    CHECK(!c.publish_fill(acq.slot_id, 12));
    CHECK(!c.has_active(12, 7));
    const auto st = c.stats();
    CHECK(st.used_bytes == 0 && st.free_bytes == 8 * kMB && st.fill_cancelled == 1);
}

void test_preload_weighting_l20_39() {
    constexpr size_t kIq1Need = 4700000;   // ~4.48 MiB/node (iq1_lut + iq1x)
    constexpr size_t kQ3xNeed = 6800000;   // ~6.48 MiB/node (q3x + q3x)
    // Legacy weights: 2.5 vs 1.5 (1.67x skew against L20-39).
    const double leg_iq1 = Q4xLruCache::preload_layer_weight(5, 2, kIq1Need, false);
    const double leg_q3x = Q4xLruCache::preload_layer_weight(6, 6, kQ3xNeed, false);
    CHECK(leg_iq1 == 2.5 && leg_q3x == 1.5);
    // Balanced weights: ratio near ~1.20x instead of 1.67x.
    const double bal_iq1 = Q4xLruCache::preload_layer_weight(5, 2, kIq1Need, true);
    const double bal_q3x = Q4xLruCache::preload_layer_weight(6, 6, kQ3xNeed, true);
    const double ratio = bal_iq1 / bal_q3x;
    CHECK(ratio > 1.05 && ratio < 1.35);

    // Simulate 40-layer preload with realistic Zipf-like profile across L00-39 and 4 GiB/node slab.
    struct Cand { double score; int il; size_t need; };
    std::vector<Cand> cands;
    for (int il = 0; il < 40; ++il) {
        const bool is_iq1 = il >= 5 && il < 20;
        const size_t need = is_iq1 ? kIq1Need : kQ3xNeed;
        const double w = Q4xLruCache::preload_layer_weight(is_iq1 ? 5 : 6, is_iq1 ? 2 : 6, need, true);
        for (int e = 0; e < 128; ++e) {
            const double hits = 1000.0 / (1.0 + 0.15 * e);
            cands.push_back({hits * w, il, need});
        }
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.score > b.score; });
    size_t budget = (size_t) (3.4 * 1024.0 * 1024.0 * 1024.0), used = 0;
    size_t total = 0, l20_39 = 0;
    for (const auto& x : cands) {
        if (used + x.need > budget) continue;
        used += x.need;
        ++total;
        if (x.il >= 20) ++l20_39;
    }
    const double share_l20_39 = total > 0 ? (double) l20_39 / (double) total : 0.0;
    CHECK(share_l20_39 >= 0.35 && share_l20_39 <= 0.55);
}

void test_multithreaded_quiescence_stress() {
    // 16 slots of 64 bytes each (1024-byte slab), 64 logical experts constantly rotated, evicted, and VRAM-reclaimed
    // while 4 reader threads hold Q4xReadGuard and verify every byte matches the expert's immutable stamp.
    constexpr int kExp = 64;
    constexpr size_t kSlotBytes = 64;
    constexpr size_t kSlabBytes = 16 * kSlotBytes;
    std::vector<uint8_t> slab(kSlabBytes, 0);
    std::atomic<uint8_t*> ptrs[kExp];
    std::atomic<uint64_t> last_use[kExp];
    for (int e = 0; e < kExp; ++e) {
        ptrs[e].store(nullptr, std::memory_order_relaxed);
        last_use[e].store(0, std::memory_order_relaxed);
    }

    Q4xLruCache cache;
    cache.init(kSlabBytes);
    std::mutex mu;
    std::atomic<int> readers{0};
    std::atomic<uint64_t> clock{1};
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> reads_ok{0};
    std::atomic<uint64_t> uaf_errors{0};

    auto reader_fn = [&](int tid) {
        uint64_t rng = 0x9e3779b97f4a7c15ull ^ (uint64_t) (tid + 1) * 0x1000193ull;
        while (!stop.load(std::memory_order_relaxed)) {
            Q4xReadGuard guard(&readers);
            for (int step = 0; step < 8; ++step) {
                rng = rng * 6364136223846793005ull + 1442695040888963407ull;
                const int e = (int) ((rng >> 32) % kExp);
                const uint8_t* p = ptrs[e].load(std::memory_order_acquire);
                if (p == nullptr) continue;
                last_use[e].store(clock.fetch_add(1, std::memory_order_relaxed), std::memory_order_relaxed);
                // Verify all 64 bytes hold expert e's tag without tearing or overwrite.
                const uint8_t want = (uint8_t) (0xA0u ^ (unsigned) e);
                for (size_t i = 0; i < kSlotBytes; ++i) {
                    if (p[i] != want) {
                        uaf_errors.fetch_add(1, std::memory_order_relaxed);
                        break;
                    }
                }
                reads_ok.fetch_add(1, std::memory_order_relaxed);
            }
        }
    };

    std::vector<std::thread> rth;
    for (int t = 0; t < 4; ++t) rth.emplace_back(reader_fn, t);

    // Writer + VRAM-reclaimer loop.
    uint64_t rng = 0x123456789abcdef0ull;
    int published = 0;
    for (int iter = 0; iter < 4000; ++iter) {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        const int e = (int) ((rng >> 32) % kExp);
        if (iter % 7 == 0) {
            // Simulate session_swap promoting expert e to VRAM.
            std::lock_guard<std::mutex> lk(mu);
            cache.retire_expert(0, e, true, [&](int, int re) {
                ptrs[re].store(nullptr, std::memory_order_seq_cst);
            });
            if (readers.load(std::memory_order_seq_cst) == 0) cache.quiesce_reclaim(true);
            continue;
        }
        Q4xLruCache::AcquireResult acq;
        {
            std::lock_guard<std::mutex> lk(mu);
            const uint64_t now_c = clock.fetch_add(1, std::memory_order_relaxed);
            acq = cache.acquire_fill(
                0, e, kSlotBytes, 5, 2, now_c, /*min_age=*/4,
                [&](int, int se) -> uint64_t { return last_use[se].load(std::memory_order_relaxed); },
                [&]() { return readers.load(std::memory_order_seq_cst) == 0; },
                [&](int, int re) { ptrs[re].store(nullptr, std::memory_order_seq_cst); });
        }
        if (acq.status != Q4xLruCache::AcquireStatus::kAcquired) continue;
        // Lock-free write into reserved kFilling span.
        std::memset(slab.data() + acq.off, (int) (0xA0u ^ (unsigned) e), kSlotBytes);
        {
            std::lock_guard<std::mutex> lk(mu);
            const uint64_t pub_c = clock.fetch_add(1, std::memory_order_relaxed);
            if (cache.publish_fill(acq.slot_id, pub_c)) {
                last_use[e].store(pub_c, std::memory_order_relaxed);
                ptrs[e].store(slab.data() + acq.off, std::memory_order_release);
                ++published;
            }
        }
    }

    stop.store(true, std::memory_order_relaxed);
    for (auto& t : rth) t.join();

    // Quiesce everything remaining.
    CHECK(readers.load() == 0);
    {
        std::lock_guard<std::mutex> lk(mu);
        cache.quiesce_reclaim(true);
        const auto st = cache.stats();
        CHECK(st.used_bytes + st.free_bytes == st.slab_bytes);
        CHECK(st.retired_slots == 0 && st.filling_slots == 0);
    }
    CHECK(uaf_errors.load() == 0);
    CHECK(reads_ok.load() > 1000);
    CHECK(published > 50);
}

}  // namespace

int main() {
    test_preload_and_free_accounting();
    test_vram_reclaim_and_quiescence();
    test_lru_eviction_and_min_age();
    test_size_classes_and_coalescing();
    test_fill_cancel_on_vram_promotion();
    test_preload_weighting_l20_39();
    test_multithreaded_quiescence_stress();
    if (g_failed) {
        std::fprintf(stderr, "ds4_q4x_lru_test: %d failures\n", g_failed);
        return 1;
    }
    std::printf("ds4_q4x_lru_test: ALL OK\n");
    return 0;
}
