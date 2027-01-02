// tests/ds4_q4x_lru_test.cpp - deterministic + multi-threaded unit tests for Wave 19 / 19.1 q4x quiesced LRU,
// Zero-Thrash LFU hysteresis, VRAM-reclaim, parallel burst reserve/publish, and L20-39 preload balancing.
#include "ds4_q4x_lru.hpp"
#include "ds4_copy_cache.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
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

void test_request_epoch_min_age_and_hysteresis() {
    Q4xLruCache c;
    constexpr size_t kMB = 1024ull * 1024ull;
    c.init(8 * kMB);
    // Two preloaded slots initialized at Request-Epoch 1.
    CHECK(c.register_preloaded(10, 0, 0, 4 * kMB, 5, 2, /*init_use=*/1) >= 0);
    CHECK(c.register_preloaded(10, 1, 4 * kMB, 4 * kMB, 5, 2, /*init_use=*/1) >= 0);

    uint64_t last_use[8] = {1, 1, 0, 0, 0, 0, 0, 0};
    uint64_t hits[8] = {10, 10, 0, 0, 0, 0, 0, 0};
    auto sync_u = [&](int, int e) -> uint64_t { return last_use[e]; };
    auto sync_h = [&](int, int e) -> uint64_t { return hits[e]; };

    // Requests 1..3 (ep = 2, 3, 4) with min_age = 4: age < 4 protects preloaded slots even against cand_hits = 100.
    for (uint64_t ep = 2; ep <= 4; ++ep) {
        int evicted = -1;
        auto r = c.acquire_fill_hysteresis(
            10, 2, 4 * kMB, 5, 2, ep, /*min_age=*/4, /*cand_hits=*/100, /*margin=*/1.5, /*hit_bias=*/2,
            sync_u, sync_h, [] { return true; }, [&](int, int e) { evicted = e; });
        CHECK(r.status == Q4xLruCache::AcquireStatus::kNoRoom);
        CHECK(evicted == -1);
    }

    // Request 4 (ep = 5): age == 4 >= min_age, now LFU hysteresis protects equally hot experts (hits=10 vs cand=10..16).
    for (uint64_t ch : {uint64_t{10}, uint64_t{12}, uint64_t{16}}) {
        int evicted = -1;
        auto r = c.acquire_fill_hysteresis(
            10, 2, 4 * kMB, 5, 2, /*ep=*/5, /*min_age=*/4, ch, /*margin=*/1.5, /*hit_bias=*/2,
            sync_u, sync_h, [] { return true; }, [&](int, int e) { evicted = e; });
        CHECK(r.status == Q4xLruCache::AcquireStatus::kNoRoom);
        CHECK(evicted == -1);
    }

    // Ping-pong stress: two candidates with equal heat (10 hits) over 20 requests MUST cause 0 thrash evictions.
    for (uint64_t ep = 6; ep < 26; ++ep) {
        auto r = c.acquire_fill_hysteresis(
            10, (ep & 1) ? 2 : 3, 4 * kMB, 5, 2, ep, /*min_age=*/4, /*cand_hits=*/10, /*margin=*/1.5, /*hit_bias=*/2,
            sync_u, sync_h, [] { return true; }, [](int, int) {});
        CHECK(r.status == Q4xLruCache::AcquireStatus::kNoRoom);
    }
    CHECK(c.stats().lru_evicted == 0);

    // Give expert 0 higher heat (hits=20) so expert 1 (hits=10) is the colder victim.
    hits[0] = 20;
    // Candidate with hits = 17 >= 10 * 1.5 + 2 = 17 MUST evict expert 1 (not expert 0!).
    int evicted = -1;
    auto ok = c.acquire_fill_hysteresis(
        10, 2, 4 * kMB, 5, 2, /*ep=*/26, /*min_age=*/4, /*cand_hits=*/17, /*margin=*/1.5, /*hit_bias=*/2,
        sync_u, sync_h, [] { return true; }, [&](int, int e) { evicted = e; });
    CHECK(ok.status == Q4xLruCache::AcquireStatus::kAcquired);
    CHECK(evicted == 1);
    CHECK(c.publish_fill(ok.slot_id, 26));
    hits[2] = 17;
    last_use[2] = 26;
    CHECK(c.has_active(10, 0) && c.has_active(10, 2) && !c.has_active(10, 1));
    CHECK(c.stats().lru_evicted == 1);

    // Simulate gentle decay (h = (h * 3) / 4) cooling down stale expert 0 (20 -> 15 -> 11 -> 8 -> 6 -> 4).
    for (int step = 0; step < 5; ++step) hits[0] = (hits[0] * 3) / 4;
    CHECK(hits[0] == 4);
    // Now a fresh session expert 3 with hits = 8 >= 4 * 1.5 + 2 = 8 cleanly replaces cooled expert 0 (while expert 2 is still young).
    evicted = -1;
    auto ok2 = c.acquire_fill_hysteresis(
        10, 3, 4 * kMB, 5, 2, /*ep=*/28, /*min_age=*/4, /*cand_hits=*/8, /*margin=*/1.5, /*hit_bias=*/2,
        sync_u, sync_h, [] { return true; }, [&](int, int e) { evicted = e; });
    CHECK(ok2.status == Q4xLruCache::AcquireStatus::kAcquired);
    CHECK(evicted == 0);
    CHECK(c.publish_fill(ok2.slot_id, 28));
    CHECK(c.has_active(10, 2) && c.has_active(10, 3) && !c.has_active(10, 0));
}

void test_vram_reclaim_bypasses_hysteresis() {
    Q4xLruCache c;
    constexpr size_t kMB = 1024ull * 1024ull;
    c.init(8 * kMB);
    CHECK(c.register_preloaded(12, 0, 0, 4 * kMB, 5, 2, 10) >= 0);
    CHECK(c.register_preloaded(12, 1, 4 * kMB, 4 * kMB, 5, 2, 10) >= 0);

    auto sync_u = [](int, int) -> uint64_t { return 10; };
    auto sync_h = [](int, int) -> uint64_t { return 50; };

    // Full slab with hot young slots: low-hit candidate (3 hits) cannot evict.
    auto blocked = c.acquire_fill_hysteresis(
        12, 2, 4 * kMB, 5, 2, /*ep=*/10, /*min_age=*/4, /*cand_hits=*/3, /*margin=*/1.5, /*hit_bias=*/2,
        sync_u, sync_h, [] { return true; }, [](int, int) {});
    CHECK(blocked.status == Q4xLruCache::AcquireStatus::kNoRoom);

    // Promote expert (12, 0) to VRAM -> retired -> reclaimed immediately into free_spans.
    CHECK(c.retire_expert(12, 0, /*vram_reclaim=*/true, [](int, int) {}));
    // Even with min_age=100 and cand_hits=1 (and try_acquire_free), the reclaimed span fills immediately!
    auto free_acq = c.try_acquire_free(12, 2, 4 * kMB, 5, 2, /*ep=*/10, [] { return true; });
    CHECK(free_acq.status == Q4xLruCache::AcquireStatus::kAcquired);
    CHECK(free_acq.off == 0 && free_acq.cap == 4 * kMB);
    CHECK(c.publish_fill(free_acq.slot_id, 10));
    CHECK(c.has_active(12, 2) && c.has_active(12, 1));
    CHECK(c.stats().vram_reclaimed == 1 && c.stats().lru_evicted == 0 && c.stats().reused_free == 1);

    // Also verify acquire_fill_hysteresis uses a VRAM-reclaimed span with zero hysteresis/eviction.
    CHECK(c.retire_expert(12, 1, /*vram_reclaim=*/true, [](int, int) {}));
    auto hyst_reclaim = c.acquire_fill_hysteresis(
        12, 3, 4 * kMB, 5, 2, /*ep=*/10, /*min_age=*/100, /*cand_hits=*/1, /*margin=*/10.0, /*hit_bias=*/99,
        sync_u, sync_h, [] { return true; }, [](int, int) {});
    CHECK(hyst_reclaim.status == Q4xLruCache::AcquireStatus::kAcquired);
    CHECK(hyst_reclaim.off == 4 * kMB);
    CHECK(c.publish_fill(hyst_reclaim.slot_id, 10));
    CHECK(c.stats().vram_reclaimed == 2 && c.stats().lru_evicted == 0);
}

void test_parallel_multi_expert_burst_reserve_publish() {
    // Simulates Wave 19.1 q4x_burst():
    //   - 12-slot slab (2 NUMA nodes), 8 preloaded (4 hot + 4 cold), 2 VRAM-reclaimed + 2 free = 4 free spans.
    //   - Reserves 8 candidates in two phases (4 via try_acquire_free, 4 via acquire_fill_hysteresis).
    //   - Converts all 8 in parallel across 8 threads into disjoint slab spans on both NUMA nodes.
    //   - Cancels 1 (simulated late VRAM promotion) and publishes 7 atomically.
    constexpr size_t kSlotBytes = 256;
    constexpr size_t kSlabBytes = 12 * kSlotBytes;
    std::vector<uint8_t> slab0(kSlabBytes, 0), slab1(kSlabBytes, 0);

    Q4xLruCache c;
    c.init(kSlabBytes);
    uint64_t last_use[32] = {};
    uint64_t hits[32] = {};

    // Preload 10 experts [0..9] at epoch 1; leave slots [10..11] free (2 free slots).
    for (int e = 0; e < 10; ++e) {
        CHECK(c.register_preloaded(20, e, (size_t) e * kSlotBytes, kSlotBytes, 6, 6, /*init_use=*/1) >= 0);
        last_use[e] = 1;
        // Experts 0..3 are hot (hits=20, protected); experts 4..7 are cold (hits=0, evictable); 8..9 will be VRAM-reclaimed.
        hits[e] = (e < 4) ? 20 : 0;
    }
    // VRAM-reclaim experts 8 and 9 -> total 4 free/reclaimed spans.
    CHECK(c.retire_expert(20, 8, true, [](int, int) {}));
    CHECK(c.retire_expert(20, 9, true, [](int, int) {}));
    CHECK(c.quiesce_reclaim(true) == 2);

    struct BatchItem {
        int e = -1;
        int slot_id = -1;
        size_t off = 0;
    };
    std::vector<BatchItem> batch;
    const uint64_t ep = 10;
    auto sync_u = [&](int, int e) -> uint64_t { return last_use[e]; };
    auto sync_h = [&](int, int e) -> uint64_t { return hits[e]; };
    auto rzero = []() { return true; };
    std::vector<int> evicted;

    // Phase 1: try_acquire_free for candidates 16..23 -> must reserve exactly 4 spans (zero evictions).
    int cand_e = 16;
    for (; cand_e < 24 && batch.size() < 8; ++cand_e) {
        auto acq = c.try_acquire_free(20, cand_e, kSlotBytes, 6, 6, ep, rzero);
        if (acq.status != Q4xLruCache::AcquireStatus::kAcquired) break;
        batch.push_back({cand_e, acq.slot_id, acq.off});
    }
    CHECK(batch.size() == 4);
    CHECK(c.stats().lru_evicted == 0);

    // Phase 2: acquire_fill_hysteresis for remaining 4 candidates (hits=12) -> evicts cold 4..7, protects hot 0..3.
    for (; cand_e < 24 && batch.size() < 8; ++cand_e) {
        auto acq = c.acquire_fill_hysteresis(
            20, cand_e, kSlotBytes, 6, 6, ep, /*min_age=*/4, /*cand_hits=*/12, /*margin=*/1.5, /*hit_bias=*/2,
            sync_u, sync_h, rzero, [&](int, int re) { evicted.push_back(re); });
        CHECK(acq.status == Q4xLruCache::AcquireStatus::kAcquired);
        batch.push_back({cand_e, acq.slot_id, acq.off});
    }
    CHECK(batch.size() == 8);
    CHECK(evicted.size() == 4);
    for (int re : evicted) CHECK(re >= 4 && re <= 7);

    // Verify all 8 reserved spans are pairwise disjoint.
    for (size_t i = 0; i < batch.size(); ++i) {
        CHECK(batch[i].off + kSlotBytes <= kSlabBytes);
        for (size_t j = i + 1; j < batch.size(); ++j)
            CHECK(batch[i].off + kSlotBytes <= batch[j].off || batch[j].off + kSlotBytes <= batch[i].off);
    }

    // Parallel conversion across 8 threads (each writes a unique byte pattern to both NUMA slabs).
    std::vector<std::thread> workers;
    workers.reserve(batch.size());
    for (size_t i = 0; i < batch.size(); ++i) {
        workers.emplace_back([&, i] {
            const uint8_t tag0 = (uint8_t) (0x40u ^ (unsigned) batch[i].e);
            const uint8_t tag1 = (uint8_t) (0x80u ^ (unsigned) batch[i].e);
            std::memset(slab0.data() + batch[i].off, (int) tag0, kSlotBytes);
            std::memset(slab1.data() + batch[i].off, (int) tag1, kSlotBytes);
        });
    }
    for (auto& t : workers) t.join();

    // Cancel batch[7] (e.g. VRAM promotion / budget cutoff) and publish batch[0..6].
    c.cancel_fill(batch[7].slot_id);
    for (size_t i = 0; i < 7; ++i) {
        CHECK(c.publish_fill(batch[i].slot_id, ep));
        CHECK(c.has_active(20, batch[i].e));
        const uint8_t tag0 = (uint8_t) (0x40u ^ (unsigned) batch[i].e);
        const uint8_t tag1 = (uint8_t) (0x80u ^ (unsigned) batch[i].e);
        for (size_t b = 0; b < kSlotBytes; ++b) {
            CHECK(slab0[batch[i].off + b] == tag0);
            CHECK(slab1[batch[i].off + b] == tag1);
        }
    }
    CHECK(!c.has_active(20, batch[7].e));
    // All 4 hot preloaded slots (0..3) MUST remain active.
    for (int e = 0; e < 4; ++e) CHECK(c.has_active(20, e));
    const auto st = c.stats();
    CHECK(st.active_slots == 11 && st.filling_slots == 0 && st.retired_slots == 0);
    CHECK(st.used_bytes == 11 * kSlotBytes && st.free_bytes == kSlotBytes);
    CHECK(st.used_bytes + st.free_bytes == st.slab_bytes);
    CHECK(st.fill_cancelled == 1 && st.vram_reclaimed == 2 && st.lru_evicted == 4);
}

void test_preload_weighting_l20_39() {
    // Realistic UD-IQ1_M per-node sizes (2 NUMA nodes -> ~5.2 MiB total for iq1_lut vs ~10.6 MiB total for q3x).
    constexpr size_t kIq1Node = 2726400;   // ~2.60 MiB/node (5.20 MiB total across 2 nodes)
    constexpr size_t kQ3xNode = 5557504;   // ~5.30 MiB/node (10.60 MiB total across 2 nodes)

    // Legacy weights stay unchanged (2.5 vs 1.5).
    CHECK(Q4xLruCache::preload_layer_weight(5, 2, kIq1Node, false) == 2.5);
    CHECK(Q4xLruCache::preload_layer_weight(6, 6, kQ3xNode, false) == 1.5);
    // Wave 19.1 balanced weights do NOT penalize q3x by dividing by need_bytes.
    CHECK(Q4xLruCache::preload_layer_weight(6, 6, kQ3xNode, true) >
          Q4xLruCache::preload_layer_weight(5, 2, kIq1Node, true));

    // Scenario 1: Realistic 40-layer profile where L05-19 has 3x HIGHER hits than L20-39 (the exact W141 starvation case).
    std::vector<Q4xLruCache::PreloadCandidate> cands;
    for (int il = 5; il < 40; ++il) {
        const bool is_iq1 = il < 20;
        const size_t need = is_iq1 ? kIq1Node : kQ3xNode;
        const uint8_t gk = is_iq1 ? 5 : 6;
        const uint8_t dk = is_iq1 ? 2 : 6;
        const double mult = is_iq1 ? 3.0 : 1.0;
        for (int e = 0; e < 128; ++e) {
            const double prof = mult * (1000.0 / (1.0 + 0.12 * e)) + (double) (40 - il) * 0.01;
            cands.push_back({il, e, prof, need, gk, dk});
        }
    }
    const size_t cap = (size_t) (4.25 * 1024.0 * 1024.0 * 1024.0);   // 8.5 GiB total across 2 nodes (85% of 10 GiB)
    const auto picks = Q4xLruCache::plan_preload_balanced(cands, cap, /*l20_pct=*/38);
    CHECK(!picks.empty());
    size_t used_total = 0, used_l20 = 0, cnt_l20 = 0, cnt_base = 0;
    std::vector<uint8_t> chosen_mask(cands.size(), 0);
    for (size_t idx : picks) {
        chosen_mask[idx] = 1;
        used_total += cands[idx].need;
        if (cands[idx].il >= 20) {
            used_l20 += cands[idx].need;
            ++cnt_l20;
        } else {
            ++cnt_base;
        }
    }
    CHECK(used_total <= cap);
    CHECK(cnt_l20 > 200 && cnt_base > 500);
    const double l20_byte_share = (double) used_l20 / (double) cap;
    CHECK(l20_byte_share >= 0.37 && l20_byte_share <= 0.39);
    CHECK((double) used_total / (double) cap > 0.99);

    // Within each band, every picked expert must have prof_score >= every unpicked expert of that band.
    double min_picked_base = 1e30, max_unpicked_base = -1.0;
    double min_picked_l20 = 1e30, max_unpicked_l20 = -1.0;
    for (size_t i = 0; i < cands.size(); ++i) {
        if (cands[i].il >= 20) {
            if (chosen_mask[i]) min_picked_l20 = std::min(min_picked_l20, cands[i].prof_score);
            else max_unpicked_l20 = std::max(max_unpicked_l20, cands[i].prof_score);
        } else {
            if (chosen_mask[i]) min_picked_base = std::min(min_picked_base, cands[i].prof_score);
            else max_unpicked_base = std::max(max_unpicked_base, cands[i].prof_score);
        }
    }
    CHECK(min_picked_base >= max_unpicked_base);
    CHECK(min_picked_l20 >= max_unpicked_l20);

    // Scenario 2: Spillover when L20-39 has very few candidates -> unused L20 budget falls back to L05-19!
    std::vector<Q4xLruCache::PreloadCandidate> sparse_l20;
    for (int e = 0; e < 400; ++e) sparse_l20.push_back({10, e, 1000.0 - e, kIq1Node, 5, 2});
    for (int e = 0; e < 5; ++e) sparse_l20.push_back({25, e, 500.0 - e, kQ3xNode, 6, 6});
    const size_t cap2 = 200 * kIq1Node;   // ~520 MiB/node
    const auto picks2 = Q4xLruCache::plan_preload_balanced(sparse_l20, cap2, /*l20_pct=*/38);
    size_t u2 = 0, l20_2 = 0;
    for (size_t idx : picks2) {
        u2 += sparse_l20[idx].need;
        if (sparse_l20[idx].il >= 20) ++l20_2;
    }
    CHECK(l20_2 == 5);
    CHECK(u2 <= cap2 && (double) u2 / (double) cap2 > 0.98);

    // Scenario 3: Fallback when one group is completely empty (only L20+ q3x, or only L05-19 iq1_lut).
    std::vector<Q4xLruCache::PreloadCandidate> only_q3x;
    for (int e = 0; e < 100; ++e) only_q3x.push_back({25, e, 100.0 - e, kQ3xNode, 6, 6});
    const auto p_q3 = Q4xLruCache::plan_preload_balanced(only_q3x, 10 * kQ3xNode, /*l20_pct=*/38);
    CHECK(p_q3.size() == 10);

    std::vector<Q4xLruCache::PreloadCandidate> only_iq1;
    for (int e = 0; e < 100; ++e) only_iq1.push_back({10, e, 100.0 - e, kIq1Node, 5, 2});
    const auto p_i1 = Q4xLruCache::plan_preload_balanced(only_iq1, 10 * kIq1Node, /*l20_pct=*/38);
    CHECK(p_i1.size() == 10);

    // Scenario 4: l20_pct == 0 disables band split (pure prof_score order).
    const auto p_off = Q4xLruCache::plan_preload_balanced(cands, 20 * kIq1Node, /*l20_pct=*/0);
    CHECK(p_off.size() == 20);
    for (size_t idx : p_off) CHECK(cands[idx].il < 20);

    // Scenario 5 (Wave 20 fix): only_q3x mode (L05-19 DOWN-only gu_kind=0, dn_kind=6 with 4x raw profile counts,
    // L20-39 full GU+DN gu_kind=6, dn_kind=6). Even with !has_iq1, l20_pct must still reserve its share for L20-39!
    std::vector<Q4xLruCache::PreloadCandidate> only_q3x_mixed;
    const size_t kQ3xDnOnly = 2u << 20;
    for (int il = 5; il < 20; ++il)
        for (int e = 0; e < 120; ++e)
            only_q3x_mixed.push_back({il, e, 4000.0 / (1.0 + 0.08 * e), kQ3xDnOnly, 0, 6});
    for (int il = 20; il < 40; ++il)
        for (int e = 0; e < 120; ++e)
            only_q3x_mixed.push_back({il, e, 1000.0 / (1.0 + 0.08 * e), kQ3xNode, 6, 6});
    const size_t cap5 = 3400ull << 20;   // ~3.4 GiB/node (85% of 8 GiB total)
    const auto p_mix = Q4xLruCache::plan_preload_balanced(only_q3x_mixed, cap5, /*l20_pct=*/70);
    size_t u5_l20 = 0, c5_l20 = 0, c5_base = 0;
    for (size_t idx : p_mix) {
        if (only_q3x_mixed[idx].il >= 20) { u5_l20 += only_q3x_mixed[idx].need; ++c5_l20; }
        else ++c5_base;
    }
    const double l20_share5 = (double) u5_l20 / (double) cap5;
    CHECK(c5_l20 > 350 && c5_base > 300);
    CHECK(l20_share5 >= 0.69 && l20_share5 <= 0.71);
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

    // Give reclamation an actual grace period even on oversubscribed runners.
    // Readers park outside their guard and race the writer between checkpoints.
    std::atomic<bool> pause{false};
    std::atomic<int> parked{0};
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    auto wait_for = [&](auto ready) {
        while (!ready()) {
            if (std::chrono::steady_clock::now() >= deadline) return false;
            std::this_thread::yield();
        }
        return true;
    };
    auto reader_fn = [&](int tid) {
        uint64_t rng = 0x9e3779b97f4a7c15ull ^ (uint64_t) (tid + 1) * 0x1000193ull;
        while (!stop.load(std::memory_order_relaxed)) {
            if (pause.load()) {
                ++parked;
                while (pause.load() && !stop.load()) std::this_thread::yield();
                --parked;
                continue;
            }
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
        if (iter % 256 == 0) {
            pause.store(true);
            if (!wait_for([&] { return parked.load() == 4; })) { CHECK(false); break; }
            CHECK(readers.load() == 0);
            cache.quiesce_reclaim(true);
        } else if (iter % 256 == 32) {
            const auto before = reads_ok.load();
            pause.store(false);
            if (!wait_for([&] { return parked.load() == 0 && reads_ok.load() >= before + 80; })) {
                CHECK(false);
                break;
            }
        }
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

static void test_inplace_tmpfs_punch_and_restore() {
#if defined(MAYA_DS4_TMPFS_CACHE)
    // Non-4K-aligned slot stride (256-byte aligned, just like real cp_lay[il][3]).
    constexpr size_t kSlotBytes = 128 * 1024 + 768;
    constexpr int kSlots = 3;
    char tmpl[] = "/dev/shm/ds4_ip_test_XXXXXX";
    const int fd = ::mkstemp(tmpl);
    if (fd < 0) return;   // skip only if /dev/shm unavailable
    ::unlink(tmpl);
    const size_t total = kSlotBytes * kSlots;
    CHECK(::ftruncate(fd, (off_t) total) == 0);
    uint8_t* map = (uint8_t*) ::mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    CHECK(map != MAP_FAILED);
    if (map != MAP_FAILED) {
        std::memset(map + 0 * kSlotBytes, 0xA1, kSlotBytes);
        std::memset(map + 1 * kSlotBytes, 0xB2, kSlotBytes);
        std::memset(map + 2 * kSlotBytes, 0xC3, kSlotBytes);
        struct stat st0{};
        CHECK(::fstat(fd, &st0) == 0);
        const size_t before_b = (size_t) st0.st_blocks * 512;
        const size_t freed = maya::ds4::copy_cache::punch_slot_pages(map + 1 * kSlotBytes, kSlotBytes);
        CHECK(freed >= 120 * 1024);
        struct stat st1{};
        CHECK(::fstat(fd, &st1) == 0);
        const size_t after_b = (size_t) st1.st_blocks * 512;
        CHECK(before_b >= after_b + freed);
        // Every single byte of adjacent slots 0 and 2 must remain bit-for-bit intact.
        for (size_t i = 0; i < kSlotBytes; ++i) {
            if (map[i] != 0xA1) { CHECK(false); break; }
            if (map[2 * kSlotBytes + i] != 0xC3) { CHECK(false); break; }
        }
        // Restoring slot 1 produces identical CRC32C checksum.
        uint8_t* part_arr[1] = {map + 1 * kSlotBytes};
        std::memset(map + 1 * kSlotBytes, 0xB2, kSlotBytes);
        const uint32_t crc1 = maya::ds4::copy_cache::checksum(7, part_arr, 1, kSlotBytes);
        std::vector<uint8_t> ref(kSlotBytes, 0xB2);
        uint8_t* ref_arr[1] = {ref.data()};
        CHECK(crc1 == maya::ds4::copy_cache::checksum(7, ref_arr, 1, kSlotBytes));
        ::munmap(map, total);
    }
    ::close(fd);
#endif
}

}  // namespace

int main() {
    test_preload_and_free_accounting();
    test_vram_reclaim_and_quiescence();
    test_lru_eviction_and_min_age();
    test_size_classes_and_coalescing();
    test_fill_cancel_on_vram_promotion();
    test_request_epoch_min_age_and_hysteresis();
    test_vram_reclaim_bypasses_hysteresis();
    test_parallel_multi_expert_burst_reserve_publish();
    test_preload_weighting_l20_39();
    test_multithreaded_quiescence_stress();
    test_inplace_tmpfs_punch_and_restore();
    if (g_failed) {
        std::fprintf(stderr, "ds4_q4x_lru_test: %d failures\n", g_failed);
        return 1;
    }
    std::printf("ds4_q4x_lru_test: ALL OK\n");
    return 0;
}
