// src/ds4/ds4_draft_cache.hpp - persistent LRU cache for draft_preconf conditional CUDA graphs (Wave 19).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace maya::ds4 {

// Complete static identity of a captured draft_preconf conditional graph set (2 ranks x 5 stages).
// Dynamic per-round inputs (mk_seq, MarkSampleParams) live in device memory (DraftPreconfDyn) and are
// read indirectly by the *_dyn kernels so steady-state rounds incur zero graph create/destroy overhead.
struct DraftPreconfKey {
    struct RankPtrs {
        uintptr_t ao = 0;
        uintptr_t head_raw = 0;
        uintptr_t logits = 0;
        uintptr_t mk_erow = 0;
        uintptr_t mk_ints = 0;
        uintptr_t mk_share = 0;
        uintptr_t topk_scr = 0;
        uintptr_t dyn = 0;
        int mk_v0 = 0;
        int mk_vn = 0;

        bool operator==(const RankPtrs& o) const noexcept {
            return ao == o.ao && head_raw == o.head_raw && logits == o.logits && mk_erow == o.mk_erow &&
                   mk_ints == o.mk_ints && mk_share == o.mk_share && topk_scr == o.topk_scr && dyn == o.dyn &&
                   mk_v0 == o.mk_v0 && mk_vn == o.mk_vn;
        }
        bool operator!=(const RankPtrs& o) const noexcept { return !(*this == o); }
    };

    int n = 0;
    int dev_id[2] = {-1, -1};
    uint32_t live_gen = 0;
    uint8_t sampled_mask = 0;
    uint8_t markov_q8 = 0;
    uint8_t topk_fast = 0;
    int head_cols_gguf = 0;
    int keff[3] = {0, 0, 0};
    int q_offset[3] = {0, 0, 0};
    uintptr_t draft_active = 0;
    uintptr_t d_specq = 0;
    uintptr_t h_mk_embed = 0;
    uintptr_t mk_slots = 0;
    uintptr_t mk_topk_slots = 0;
    RankPtrs rank[2] = {};

    bool operator==(const DraftPreconfKey& o) const noexcept {
        return n == o.n && dev_id[0] == o.dev_id[0] && dev_id[1] == o.dev_id[1] && live_gen == o.live_gen &&
               sampled_mask == o.sampled_mask && markov_q8 == o.markov_q8 && topk_fast == o.topk_fast &&
               head_cols_gguf == o.head_cols_gguf && keff[0] == o.keff[0] && keff[1] == o.keff[1] &&
               keff[2] == o.keff[2] && q_offset[0] == o.q_offset[0] && q_offset[1] == o.q_offset[1] &&
               q_offset[2] == o.q_offset[2] && draft_active == o.draft_active && d_specq == o.d_specq &&
               h_mk_embed == o.h_mk_embed && mk_slots == o.mk_slots && mk_topk_slots == o.mk_topk_slots &&
               rank[0] == o.rank[0] && rank[1] == o.rank[1];
    }
    bool operator!=(const DraftPreconfKey& o) const noexcept { return !(*this == o); }
};

template <class Entry, size_t Capacity = 6>
class DraftPreconfCache {
public:
    static_assert(Capacity >= 1, "DraftPreconfCache capacity must be positive");

    Entry* find(const DraftPreconfKey& key) noexcept {
        for (auto& s : slots_) {
            if (s.valid && s.key == key) {
                s.stamp = ++clock_;
                ++hits_;
                return &s.entry;
            }
        }
        ++misses_;
        return nullptr;
    }

    Entry& insert(const DraftPreconfKey& key, Entry&& entry) {
        size_t target = Capacity;
        for (size_t i = 0; i < Capacity; ++i) {
            if (slots_[i].valid && slots_[i].key == key) {
                target = i;
                break;
            }
            if (!slots_[i].valid && target == Capacity) target = i;
        }
        if (target == Capacity) {
            target = 0;
            for (size_t i = 1; i < Capacity; ++i)
                if (slots_[i].stamp < slots_[target].stamp) target = i;
            ++evictions_;
        }
        auto& s = slots_[target];
        s.entry = std::move(entry);
        s.key = key;
        s.valid = true;
        s.stamp = ++clock_;
        return s.entry;
    }

    void clear() {
        for (auto& s : slots_) {
            if (s.valid) s.entry = Entry{};
            s.key = {};
            s.valid = false;
            s.stamp = 0;
        }
    }

    size_t size() const noexcept {
        size_t count = 0;
        for (const auto& s : slots_) count += s.valid ? 1u : 0u;
        return count;
    }
    uint64_t hits() const noexcept { return hits_; }
    uint64_t misses() const noexcept { return misses_; }
    uint64_t evictions() const noexcept { return evictions_; }
    void reset_stats() noexcept { hits_ = misses_ = evictions_ = 0; }

private:
    struct Slot {
        bool valid = false;
        uint64_t stamp = 0;
        DraftPreconfKey key{};
        Entry entry{};
    };
    std::array<Slot, Capacity> slots_{};
    uint64_t clock_ = 0;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t evictions_ = 0;
};

}  // namespace maya::ds4
