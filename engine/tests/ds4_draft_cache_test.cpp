// tests/ds4_draft_cache_test.cpp - unit tests for Wave 19 draft_preconf graph cache & draft_winner min_cum (CPU only).
#include "ds4_draft_cache.hpp"
#include "ds4_mk_sample.hpp"

#define DS4_DRAFT_POLICY_ONLY 1
#include "w15/draft.inc"
#undef DS4_DRAFT_POLICY_ONLY

#include <cstdio>
#include <cstdlib>
#include <utility>

namespace {

int g_failed = 0;
#define CHECK(c)                                                                \
    do {                                                                        \
        if (!(c)) {                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);   \
            ++g_failed;                                                         \
        }                                                                       \
    } while (0)

struct MockGraphEntry {
    inline static int live_count = 0;
    inline static int destroyed_count = 0;
    int id = 0;
    bool owned = false;

    MockGraphEntry() = default;
    explicit MockGraphEntry(int v) : id(v), owned(true) { ++live_count; }
    MockGraphEntry(const MockGraphEntry&) = delete;
    MockGraphEntry& operator=(const MockGraphEntry&) = delete;
    MockGraphEntry(MockGraphEntry&& o) noexcept : id(o.id), owned(o.owned) {
        o.id = 0;
        o.owned = false;
    }
    MockGraphEntry& operator=(MockGraphEntry&& o) noexcept {
        if (this != &o) {
            release();
            id = o.id;
            owned = o.owned;
            o.id = 0;
            o.owned = false;
        }
        return *this;
    }
    void release() noexcept {
        if (owned) {
            --live_count;
            ++destroyed_count;
            owned = false;
            id = 0;
        }
    }
    ~MockGraphEntry() { release(); }
};

maya::ds4::DraftPreconfKey base_key() {
    maya::ds4::DraftPreconfKey k{};
    k.n = 2;
    k.dev_id[0] = 0;
    k.dev_id[1] = 1;
    k.live_gen = 7;
    k.sampled_mask = 0x3;
    k.markov_q8 = 1;
    k.topk_fast = 1;
    k.head_cols_gguf = 8;
    k.keff[0] = 20;
    k.keff[1] = 64;
    k.keff[2] = 0;
    k.q_offset[0] = 0;
    k.q_offset[1] = 5;
    k.q_offset[2] = 0;
    k.draft_active = 0x1000;
    k.d_specq = 0x2000;
    k.h_mk_embed = 0x3000;
    k.mk_slots = 0x4000;
    k.mk_topk_slots = 0x5000;
    for (int m = 0; m < 2; ++m) {
        auto& r = k.rank[m];
        const uintptr_t p = (uintptr_t) (m + 1) << 20;
        r.ao = p + 0x100;
        r.head_raw = p + 0x200;
        r.logits = p + 0x300;
        r.mk_erow = p + 0x400;
        r.mk_ints = p + 0x500;
        r.mk_share = p + 0x600;
        r.topk_scr = p + 0x700;
        r.dyn = p + 0x800;
        r.mk_v0 = m * 64640;
        r.mk_vn = 64640;
    }
    return k;
}

void test_key_sensitivity() {
    const auto a = base_key();
    CHECK(a == base_key());
    auto mut = [&](auto fn) {
        auto b = base_key();
        fn(b);
        CHECK(a != b);
        CHECK(!(a == b));
    };
    mut([](auto& k) { k.n = 3; });
    mut([](auto& k) { k.dev_id[0] = 2; });
    mut([](auto& k) { k.dev_id[1] = 3; });
    mut([](auto& k) { k.live_gen = 8; });
    mut([](auto& k) { k.sampled_mask = 0x1; });
    mut([](auto& k) { k.markov_q8 = 0; });
    mut([](auto& k) { k.topk_fast = 0; });
    mut([](auto& k) { k.batched = 1; });
    mut([](auto& k) { k.head_cols_gguf = 4; });
    mut([](auto& k) { k.keff[0] = 64; });
    mut([](auto& k) { k.keff[1] = 20; });
    mut([](auto& k) { k.keff[2] = 10; });
    mut([](auto& k) { k.keff[7] = 32; });
    mut([](auto& k) { k.q_offset[0] = 1; });
    mut([](auto& k) { k.q_offset[1] = 10; });
    mut([](auto& k) { k.q_offset[2] = 15; });
    mut([](auto& k) { k.q_offset[7] = 35; });
    mut([](auto& k) { k.draft_active = 0x1004; });
    mut([](auto& k) { k.d_specq = 0x9999; });   // draft_second swaps d_specq <-> chain_q
    mut([](auto& k) { k.h_mk_embed = 0x3004; });
    mut([](auto& k) { k.mk_slots = 0x4004; });
    mut([](auto& k) { k.mk_topk_slots = 0x5004; });
    for (int m = 0; m < 2; ++m) {
        mut([m](auto& k) { k.rank[m].ao += 16; });
        mut([m](auto& k) { k.rank[m].head_raw += 16; });
        mut([m](auto& k) { k.rank[m].logits += 16; });
        mut([m](auto& k) { k.rank[m].mk_erow += 16; });
        mut([m](auto& k) { k.rank[m].mk_ints += 16; });
        mut([m](auto& k) { k.rank[m].mk_share += 16; });
        mut([m](auto& k) { k.rank[m].topk_scr = 0; });
        mut([m](auto& k) { k.rank[m].dyn += 16; });
        mut([m](auto& k) { k.rank[m].mk_v0 += 1; });
        mut([m](auto& k) { k.rank[m].mk_vn -= 1; });
    }
}

void test_lru_cache_and_raii() {
    MockGraphEntry::live_count = 0;
    MockGraphEntry::destroyed_count = 0;
    {
        maya::ds4::DraftPreconfCache<MockGraphEntry, 3> cache;
        auto k1 = base_key();
        auto k2 = base_key(); k2.n = 3;
        auto k3 = base_key(); k3.d_specq = 0x8000;
        auto k4 = base_key(); k4.live_gen = 99;

        CHECK(cache.find(k1) == nullptr);
        CHECK(cache.misses() == 1 && cache.hits() == 0 && cache.size() == 0);

        auto& e1 = cache.insert(k1, MockGraphEntry(101));
        CHECK(e1.id == 101 && cache.size() == 1 && MockGraphEntry::live_count == 1);
        cache.insert(k2, MockGraphEntry(102));
        cache.insert(k3, MockGraphEntry(103));
        CHECK(cache.size() == 3 && MockGraphEntry::live_count == 3 && cache.evictions() == 0);

        // Touch k1 so k2 becomes the LRU victim.
        auto* hit1 = cache.find(k1);
        CHECK(hit1 != nullptr && hit1->id == 101 && cache.hits() == 1);

        // Inserting k4 must evict k2 (id 102) and destroy it cleanly.
        cache.insert(k4, MockGraphEntry(104));
        CHECK(cache.size() == 3 && cache.evictions() == 1 && MockGraphEntry::live_count == 3);
        CHECK(MockGraphEntry::destroyed_count == 1);
        CHECK(cache.find(k2) == nullptr);
        CHECK(cache.find(k1) != nullptr && cache.find(k1)->id == 101);
        CHECK(cache.find(k3) != nullptr && cache.find(k3)->id == 103);
        CHECK(cache.find(k4) != nullptr && cache.find(k4)->id == 104);

        // Replacing existing key k3 destroys old entry without eviction count increment.
        const uint64_t ev_before = cache.evictions();
        cache.insert(k3, MockGraphEntry(203));
        CHECK(cache.evictions() == ev_before);
        CHECK(cache.find(k3) != nullptr && cache.find(k3)->id == 203);
        CHECK(MockGraphEntry::live_count == 3);

        // clear() releases every entry immediately.
        cache.clear();
        CHECK(cache.size() == 0 && MockGraphEntry::live_count == 0);
        cache.reset_stats();
        CHECK(cache.hits() == 0 && cache.misses() == 0 && cache.evictions() == 0);
    }
    CHECK(MockGraphEntry::live_count == 0);
}

void test_draft_winner_min_cum() {
    const int keep[2] = {5, 4};   // used = 2 + 5 + 4 = 11; 11 + 5 = 16 <= kWin
    const int rooms[2] = {20, 20};
    const float prod[2] = {0.52f, 0.45f};
    // Default threshold (0.65): user 0 (0.52 < 0.65) does not qualify.
    CHECK(draft_winner(2, 5, 16, keep, rooms, prod) == -1);
    // Live threshold 0.48: user 0 (0.52 >= 0.48) qualifies.
    CHECK(draft_winner(2, 5, 16, keep, rooms, prod, 0.48f) == 0);
    // Strict threshold 0.55: user 0 (0.52 < 0.55) does not qualify.
    CHECK(draft_winner(2, 5, 16, keep, rooms, prod, 0.55f) == -1);
    // Higher product wins when both qualify (3 users: keep {5, 5, 1} -> 3+11=14, win=19 -> 14+5=19).
    const int keep3[3] = {5, 5, 1};
    const int rooms3[3] = {20, 20, 20};
    const float prod3[3] = {0.52f, 0.60f, 0.99f};
    CHECK(draft_winner(3, 5, 19, keep3, rooms3, prod3, 0.48f) == 1);
    // Window overflow guard: keep {5, 5} with win=16 -> 2+5+5+5=17 > 16 -> -1 even with low min_cum.
    const int keep_full[2] = {5, 5};
    CHECK(draft_winner(2, 5, 16, keep_full, rooms, prod, 0.10f) == -1);
}

void test_dyn_struct() {
    maya::ds4::DraftPreconfDyn dyn{};
    CHECK(dyn.seq == 0u);
    CHECK(dyn.mp[0][0].top_k == 20);
    CHECK(dyn.mp[2][4].min_keep == 1);
}

}  // namespace

int main() {
    test_key_sensitivity();
    test_lru_cache_and_raii();
    test_draft_winner_min_cum();
    test_dyn_struct();
    if (g_failed) {
        std::fprintf(stderr, "ds4_draft_cache_test: %d failures\n", g_failed);
        return 1;
    }
    std::printf("ds4_draft_cache_test: ALL OK\n");
    return 0;
}
