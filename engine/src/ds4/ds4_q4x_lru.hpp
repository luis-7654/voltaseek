// src/ds4/ds4_q4x_lru.hpp - quiesced LRU + VRAM-reclaim slab allocator for the q4x/iq1x/q3x recode cache (Wave 19 / 19.1).
//
// Pure C++17/20 (no CUDA dependencies), shared between ds4_model.cu and tests/ds4_q4x_lru_test.cpp.
//
// Wave 19.1 Zero-Thrash upgrades:
//   - try_acquire_free() reserves free / VRAM-reclaimed spans without ever evicting active slots.
//   - acquire_fill_hysteresis() enforces both Request-Epoch min_age and LFU hit hysteresis
//     (cand_hits >= victim_hits * margin + hit_bias) before evicting an active victim.
//   - plan_preload_balanced() guarantees a configurable byte-budget share (default 38%) for L20-39 q3x
//     alongside L05-19 iq1_lut/iq1x with automatic spillover of any unused band budget.
//
// Race-free reclamation protocol (Dekker / seq_cst):
//   1. Readers (cpu_experts_iq, chunk_cpu_experts) hold Q4xReadGuard(&q4x_readers), which increments
//      q4x_readers with memory_order_seq_cst BEFORE loading gu_p/dn_p and decrements with seq_cst AFTER
//      finishing all accesses to the slab.
//   2. Retiring an active slot calls on_retire(il, e), which stores nullptr into gu_p/dn_p across all
//      NUMA nodes with memory_order_seq_cst, then moves the slot to kRetired.
//   3. quiesce_reclaim(readers_zero) moves kRetired slots back into coalesced free_spans ONLY when
//      q4x_readers.load(memory_order_seq_cst) == 0 strictly AFTER step 2.
//   4. Filling a new expert reserves a span in kFilling (never evicted, never visible to readers) while
//      conversion runs lock-free, then publishes atomically via publish_fill() or rolls back via cancel_fill().
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace maya::ds4 {

class Q4xReadGuard {
public:
    explicit Q4xReadGuard(std::atomic<int>* readers) noexcept : readers_(readers) {
        if (readers_ != nullptr) readers_->fetch_add(1, std::memory_order_seq_cst);
    }
    Q4xReadGuard(const Q4xReadGuard&) = delete;
    Q4xReadGuard& operator=(const Q4xReadGuard&) = delete;
    ~Q4xReadGuard() {
        if (readers_ != nullptr) readers_->fetch_sub(1, std::memory_order_seq_cst);
    }

private:
    std::atomic<int>* readers_ = nullptr;
};

class Q4xLruCache {
public:
    enum State : uint8_t {
        kFree = 0,
        kFilling = 1,
        kActive = 2,
        kRetired = 3,
    };

    struct Slot {
        size_t off = 0;
        size_t cap = 0;
        int il = -1;
        int e = -1;
        uint8_t gu_kind = 0;
        uint8_t dn_kind = 0;
        uint8_t state = kFree;
        bool cancelled = false;
        uint64_t last_use = 0;
    };

    struct FreeSpan {
        size_t off = 0;
        size_t len = 0;
    };

    struct Stats {
        size_t slab_bytes = 0;
        size_t used_bytes = 0;
        size_t active_slots = 0;
        size_t filling_slots = 0;
        size_t retired_slots = 0;
        size_t free_spans = 0;
        size_t free_bytes = 0;
        uint64_t vram_reclaimed = 0;
        uint64_t lru_evicted = 0;
        uint64_t reused_free = 0;
        uint64_t deferred_evicts = 0;
        uint64_t fill_cancelled = 0;
    };

    enum class AcquireStatus : uint8_t {
        kAcquired = 0,   // Reserved in kFilling; caller converts lock-free then calls publish_fill / cancel_fill
        kDeferred = 1,   // Victim retired (or retired slots pending), waiting for readers == 0
        kNoRoom = 2,     // Request exceeds slab or all active slots are younger than min_age
        kDuplicate = 3,  // Expert (il, e) is already kActive or kFilling (non-cancelled)
    };

    struct AcquireResult {
        AcquireStatus status = AcquireStatus::kNoRoom;
        int slot_id = -1;
        size_t off = 0;
        size_t cap = 0;
    };

    void init(size_t slab_bytes) {
        slots_.clear();
        free_spans_.clear();
        slab_bytes_ = slab_bytes;
        used_bytes_ = 0;
        high_water_ = 0;
        active_slots_ = 0;
        filling_slots_ = 0;
        retired_slots_ = 0;
        vram_reclaimed_ = 0;
        lru_evicted_ = 0;
        reused_free_ = 0;
        deferred_evicts_ = 0;
        fill_cancelled_ = 0;
        if (slab_bytes_ > 0) free_spans_.push_back({0, slab_bytes_});
    }

    // Register an already-placed expert (from q4x_init preload or legacy bump) into the LRU slab map.
    int register_preloaded(int il, int e, size_t off, size_t cap, uint8_t gu_kind, uint8_t dn_kind, uint64_t init_use) {
        if (cap == 0 || off > slab_bytes_ || cap > slab_bytes_ - off) return -1;
        if (!carve_exact_range(off, cap)) return -1;
        const int id = alloc_slot_record();
        Slot& s = slots_[(size_t) id];
        s.off = off;
        s.cap = cap;
        s.il = il;
        s.e = e;
        s.gu_kind = gu_kind;
        s.dn_kind = dn_kind;
        s.state = kActive;
        s.cancelled = false;
        s.last_use = init_use;
        used_bytes_ += cap;
        ++active_slots_;
        if (off + cap > high_water_) high_water_ = off + cap;
        return id;
    }

    // Move all kRetired slots back into coalesced free_spans when readers_zero == true.
    size_t quiesce_reclaim(bool readers_zero) {
        if (!readers_zero || retired_slots_ == 0) return 0;
        size_t reclaimed = 0;
        for (Slot& s : slots_) {
            if (s.state != kRetired) continue;
            insert_free_span(s.off, s.cap);
            used_bytes_ -= s.cap;
            --retired_slots_;
            s = Slot{};
            ++reclaimed;
        }
        return reclaimed;
    }

    // Retire an expert (e.g. promoted into permanent VRAM by session_swap).
    // Calls on_retire(il, e) before moving kActive -> kRetired so pointers become nullptr with seq_cst first.
    template <class OnRetire>
    bool retire_expert(int il, int e, bool vram_reclaim, OnRetire&& on_retire) {
        bool found = false;
        for (Slot& s : slots_) {
            if (s.il != il || s.e != e) continue;
            if (s.state == kActive) {
                on_retire(il, e);
                s.state = kRetired;
                s.il = -1;
                s.e = -1;
                --active_slots_;
                ++retired_slots_;
                if (vram_reclaim) ++vram_reclaimed_;
                found = true;
            } else if (s.state == kFilling && !s.cancelled) {
                s.cancelled = true;
                if (vram_reclaim) ++vram_reclaimed_;
                found = true;
            }
        }
        return found;
    }

    // Reserve a slab span strictly from free_spans (reclaiming retired slots first if readers_zero()).
    // Never evicts active slots and requires no hysteresis (pure net gain for free / VRAM-reclaimed space).
    template <class ReadersZero>
    AcquireResult try_acquire_free(int il, int e, size_t need, uint8_t gu_kind, uint8_t dn_kind, uint64_t now_clock,
                                   ReadersZero&& readers_zero) {
        AcquireResult res{};
        if (need == 0 || need > slab_bytes_) return res;
        for (const Slot& s : slots_) {
            if ((s.state == kActive || (s.state == kFilling && !s.cancelled)) && s.il == il && s.e == e) {
                res.status = AcquireStatus::kDuplicate;
                return res;
            }
        }
        if (try_carve_fill(il, e, need, gu_kind, dn_kind, now_clock, res)) return res;
        if (retired_slots_ > 0 && readers_zero()) {
            quiesce_reclaim(true);
            if (try_carve_fill(il, e, need, gu_kind, dn_kind, now_clock, res)) return res;
        }
        res.status = retired_slots_ > 0 ? AcquireStatus::kDeferred : AcquireStatus::kNoRoom;
        return res;
    }

    // Reserve a slab span of exact size `need` in state kFilling with Request-Epoch min_age and LFU hysteresis:
    //   1. Exact-size / best-fit match in free_spans (after quiesce_reclaim if readers_zero()), with NO hysteresis.
    //   2. If none fits, select the coldest eligible kActive victim:
    //        - age: (now_clock - s.last_use) >= min_age
    //        - hysteresis (when margin > 0 || hit_bias > 0): cand_hits >= victim_hits * margin + hit_bias
    //        - capacity: own cap >= need (pass 0), else cap + adjacent free spans >= need (pass 1)
    //      Retire it via on_retire(il, e), and reclaim immediately if readers_zero() strictly AFTER on_retire.
    template <class SyncLastUse, class SyncHits, class ReadersZero, class OnRetire>
    AcquireResult acquire_fill_hysteresis(int il, int e, size_t need, uint8_t gu_kind, uint8_t dn_kind,
                                          uint64_t now_clock, uint64_t min_age, uint64_t cand_hits, double margin,
                                          uint64_t hit_bias, SyncLastUse&& sync_last_use, SyncHits&& sync_hits,
                                          ReadersZero&& readers_zero, OnRetire&& on_retire) {
        AcquireResult res = try_acquire_free(il, e, need, gu_kind, dn_kind, now_clock, readers_zero);
        if (res.status == AcquireStatus::kAcquired || res.status == AcquireStatus::kDuplicate) return res;
        if (need == 0 || need > slab_bytes_) return res;

        const bool use_hyst = (margin > 0.0) || (hit_bias > 0);
        // Sync recency from atomic timestamps before victim selection.
        for (Slot& s : slots_) {
            if (s.state != kActive) continue;
            const uint64_t u = sync_last_use(s.il, s.e);
            if (u > s.last_use) s.last_use = u;
        }
        // Prefer coldest eligible active slot whose own cap >= need; fallback to one coalescing with adjacent free spans.
        int victim = -1;
        uint64_t victim_hits = 0;
        for (int pass = 0; pass < 2 && victim < 0; ++pass) {
            for (size_t i = 0; i < slots_.size(); ++i) {
                const Slot& s = slots_[i];
                if (s.state != kActive) continue;
                if (now_clock < s.last_use || (now_clock - s.last_use) < min_age) continue;
                const size_t avail = pass == 0 ? s.cap : s.cap + adjacent_free_bytes(s.off, s.cap);
                if (avail < need) continue;
                const uint64_t sh = use_hyst ? sync_hits(s.il, s.e) : 0;
                if (use_hyst) {
                    const double req = (double) sh * margin + (double) hit_bias;
                    if ((double) cand_hits < req) continue;
                }
                if (victim < 0) {
                    victim = (int) i;
                    victim_hits = sh;
                } else {
                    const Slot& v = slots_[(size_t) victim];
                    bool better = false;
                    if (use_hyst && sh != victim_hits) {
                        better = sh < victim_hits;
                    } else if (s.last_use != v.last_use) {
                        better = s.last_use < v.last_use;
                    } else {
                        better = s.cap < v.cap;
                    }
                    if (better) {
                        victim = (int) i;
                        victim_hits = sh;
                    }
                }
            }
        }
        if (victim < 0) {
            res.status = retired_slots_ > 0 ? AcquireStatus::kDeferred : AcquireStatus::kNoRoom;
            return res;
        }
        Slot& v = slots_[(size_t) victim];
        const int vil = v.il, ve = v.e;
        on_retire(vil, ve);
        v.state = kRetired;
        v.il = -1;
        v.e = -1;
        --active_slots_;
        ++retired_slots_;
        ++lru_evicted_;
        // Check quiescence strictly AFTER on_retire's seq_cst nullptr publication.
        if (readers_zero()) {
            quiesce_reclaim(true);
            if (try_carve_fill(il, e, need, gu_kind, dn_kind, now_clock, res)) return res;
        }
        ++deferred_evicts_;
        res.status = AcquireStatus::kDeferred;
        return res;
    }

    // Legacy 10-argument overload (pure min_age LRU without hit hysteresis).
    template <class SyncLastUse, class ReadersZero, class OnRetire>
    AcquireResult acquire_fill(int il, int e, size_t need, uint8_t gu_kind, uint8_t dn_kind, uint64_t now_clock,
                               uint64_t min_age, SyncLastUse&& sync_last_use, ReadersZero&& readers_zero,
                               OnRetire&& on_retire) {
        return acquire_fill_hysteresis(
            il, e, need, gu_kind, dn_kind, now_clock, min_age, /*cand_hits=*/0, /*margin=*/0.0, /*hit_bias=*/0,
            sync_last_use, [](int, int) -> uint64_t { return 0; }, readers_zero, on_retire);
    }

    // Transition kFilling -> kActive. Returns false (and releases span) if cancelled while converting.
    bool publish_fill(int slot_id, uint64_t now_clock) {
        if (slot_id < 0 || (size_t) slot_id >= slots_.size()) return false;
        Slot& s = slots_[(size_t) slot_id];
        if (s.state != kFilling) return false;
        if (s.cancelled) {
            cancel_fill(slot_id);
            return false;
        }
        s.state = kActive;
        s.last_use = now_clock;
        --filling_slots_;
        ++active_slots_;
        return true;
    }

    // Release a never-published kFilling span straight back into free_spans (zero readers ever saw it).
    void cancel_fill(int slot_id) {
        if (slot_id < 0 || (size_t) slot_id >= slots_.size()) return;
        Slot& s = slots_[(size_t) slot_id];
        if (s.state != kFilling) return;
        insert_free_span(s.off, s.cap);
        used_bytes_ -= s.cap;
        --filling_slots_;
        ++fill_cancelled_;
        s = Slot{};
    }

    bool has_active(int il, int e) const noexcept {
        for (const Slot& s : slots_)
            if (s.state == kActive && s.il == il && s.e == e) return true;
        return false;
    }

    size_t retired_count() const noexcept { return retired_slots_; }

    bool has_free_span() const noexcept { return !free_spans_.empty(); }

    struct PreloadCandidate {
        int il = 0;
        int e = 0;
        double prof_score = 0.0;
        size_t need = 0;
        uint8_t gu_kind = 0;
        uint8_t dn_kind = 0;
    };

    static bool is_iq1_kind(uint8_t gu_kind, uint8_t dn_kind) noexcept {
        return gu_kind == 2 || gu_kind == 5 || dn_kind == 2;
    }

    static bool is_q3x_kind(uint8_t gu_kind, uint8_t dn_kind) noexcept {
        return (gu_kind >= 6 && gu_kind <= 8) || (dn_kind >= 6 && dn_kind <= 8);
    }

    // Deterministic band-budget preload planner (Wave 19.1):
    // When both L05-19 (iq1_lut/iq1x) and L20+ (q3x / non-iq1) candidates are present and l20_pct > 0:
    //   - Reserves l20_pct% of `cap` bytes for L20+ candidates (purely sorted by prof_score desc).
    //   - Reserves (100 - l20_pct)% of `cap` bytes for remaining candidates (purely sorted by prof_score desc).
    //   - Any unused remainder from either band automatically spills over to the other band.
    // When one band is empty (or l20_pct <= 0), packs all candidates by prof_score desc up to `cap`.
    // Returns indices into `cands` sorted deterministically by descending prof_score.
    static std::vector<size_t> plan_preload_balanced(const std::vector<PreloadCandidate>& cands, size_t cap,
                                                     int l20_pct) {
        std::vector<size_t> out;
        if (cap == 0 || cands.empty()) return out;
        const int pct = std::max(0, std::min(100, l20_pct));
        auto cmp = [&](size_t a, size_t b) {
            if (cands[a].prof_score != cands[b].prof_score) return cands[a].prof_score > cands[b].prof_score;
            if (cands[a].il != cands[b].il) return cands[a].il < cands[b].il;
            return cands[a].e < cands[b].e;
        };
        std::vector<size_t> grp_l20, grp_base;
        bool has_iq1 = false;
        for (size_t i = 0; i < cands.size(); ++i) {
            if (cands[i].need == 0 || cands[i].need > cap) continue;
            if (cands[i].il >= 20 && !is_iq1_kind(cands[i].gu_kind, cands[i].dn_kind)) {
                grp_l20.push_back(i);
            } else {
                if (is_iq1_kind(cands[i].gu_kind, cands[i].dn_kind)) has_iq1 = true;
                grp_base.push_back(i);
            }
        }
        std::sort(grp_l20.begin(), grp_l20.end(), cmp);
        std::sort(grp_base.begin(), grp_base.end(), cmp);

        if (pct <= 0 || !has_iq1 || grp_l20.empty() || grp_base.empty()) {
            std::vector<size_t> all;
            all.reserve(grp_l20.size() + grp_base.size());
            all.insert(all.end(), grp_base.begin(), grp_base.end());
            all.insert(all.end(), grp_l20.begin(), grp_l20.end());
            std::sort(all.begin(), all.end(), cmp);
            size_t used = 0;
            for (size_t idx : all) {
                if (used + cands[idx].need > cap) continue;
                used += cands[idx].need;
                out.push_back(idx);
            }
            return out;
        }

        const size_t cap_l20 = (size_t) ((double) cap * (double) pct / 100.0);
        const size_t cap_base = cap - cap_l20;
        std::vector<uint8_t> picked(cands.size(), 0);
        size_t used_base = 0, used_l20 = 0;
        for (size_t idx : grp_base) {
            if (used_base + cands[idx].need > cap_base) continue;
            used_base += cands[idx].need;
            picked[idx] = 1;
            out.push_back(idx);
        }
        for (size_t idx : grp_l20) {
            if (used_l20 + cands[idx].need > cap_l20) continue;
            used_l20 += cands[idx].need;
            picked[idx] = 1;
            out.push_back(idx);
        }
        size_t total_used = used_base + used_l20;
        if (total_used < cap) {
            std::vector<size_t> rem;
            for (size_t idx : grp_base)
                if (!picked[idx]) rem.push_back(idx);
            for (size_t idx : grp_l20)
                if (!picked[idx]) rem.push_back(idx);
            std::sort(rem.begin(), rem.end(), cmp);
            for (size_t idx : rem) {
                if (total_used + cands[idx].need > cap) continue;
                total_used += cands[idx].need;
                picked[idx] = 1;
                out.push_back(idx);
            }
        }
        std::sort(out.begin(), out.end(), cmp);
        return out;
    }

    Stats stats() const noexcept {
        Stats st{};
        st.slab_bytes = slab_bytes_;
        st.used_bytes = used_bytes_;
        st.active_slots = active_slots_;
        st.filling_slots = filling_slots_;
        st.retired_slots = retired_slots_;
        st.free_spans = free_spans_.size();
        for (const FreeSpan& fs : free_spans_) st.free_bytes += fs.len;
        st.vram_reclaimed = vram_reclaimed_;
        st.lru_evicted = lru_evicted_;
        st.reused_free = reused_free_;
        st.deferred_evicts = deferred_evicts_;
        st.fill_cancelled = fill_cancelled_;
        return st;
    }

    // Preload layer weighting:
    //   balanced == false: legacy Wave-18 weights (2.5 for iq1x/iq1_lut, 1.5 for q3x, 1.0 otherwise).
    //   balanced == true : Wave-19.1 role-gain weights without dividing by need_bytes (so L20-39 q3x is not penalized
    //                      for being 2x larger than L05-19 iq1_lut; band-budget allocation uses plan_preload_balanced()).
    static double preload_layer_weight(uint8_t gu_kind, uint8_t dn_kind, size_t need_bytes, bool balanced) noexcept {
        (void) need_bytes;
        const bool is_iq1 = is_iq1_kind(gu_kind, dn_kind);
        const bool is_q3x = is_q3x_kind(gu_kind, dn_kind);
        if (!balanced) return is_iq1 ? 2.5 : is_q3x ? 1.5 : 1.0;
        auto role_gain = [](uint8_t kind, bool is_gu) noexcept -> double {
            const double m = is_gu ? 2.0 : 1.0;
            if (kind == 2 || kind == 5) return 0.75 * m;            // iq1x / iq1_lut: 2.25 combined
            if (kind >= 6 && kind <= 8) return 0.88 * m;            // q3x (IQ2_XXS/XS/S): 2.64 combined
            if (kind == 1 || kind == 3 || kind == 4) return 0.40 * m;  // q4x / q4x16: 1.20 combined
            return 0.0;
        };
        const double gain = role_gain(gu_kind, true) + role_gain(dn_kind, false);
        return gain > 0.0 ? gain : 0.0;
    }

private:
    int alloc_slot_record() {
        for (size_t i = 0; i < slots_.size(); ++i)
            if (slots_[i].state == kFree) return (int) i;
        slots_.push_back(Slot{});
        return (int) slots_.size() - 1;
    }

    bool carve_exact_range(size_t off, size_t len) {
        const size_t end = off + len;
        for (size_t i = 0; i < free_spans_.size(); ++i) {
            const FreeSpan fs = free_spans_[i];
            if (off < fs.off || end > fs.off + fs.len) continue;
            if (off == fs.off && end == fs.off + fs.len) {
                free_spans_.erase(free_spans_.begin() + (ptrdiff_t) i);
            } else if (off == fs.off) {
                free_spans_[i].off = end;
                free_spans_[i].len -= len;
            } else if (end == fs.off + fs.len) {
                free_spans_[i].len -= len;
            } else {
                free_spans_[i].len = off - fs.off;
                free_spans_.insert(free_spans_.begin() + (ptrdiff_t) i + 1, {end, (fs.off + fs.len) - end});
            }
            return true;
        }
        return false;
    }

    void insert_free_span(size_t off, size_t len) {
        if (len == 0) return;
        auto it = std::lower_bound(free_spans_.begin(), free_spans_.end(), off,
                                   [](const FreeSpan& a, size_t b) { return a.off < b; });
        it = free_spans_.insert(it, {off, len});
        // Merge with previous span if adjacent.
        if (it != free_spans_.begin()) {
            auto prev = it - 1;
            if (prev->off + prev->len == it->off) {
                prev->len += it->len;
                it = free_spans_.erase(it) - 1;
            }
        }
        // Merge with next span if adjacent.
        if (it + 1 != free_spans_.end()) {
            auto next = it + 1;
            if (it->off + it->len == next->off) {
                it->len += next->len;
                free_spans_.erase(next);
            }
        }
    }

    size_t adjacent_free_bytes(size_t off, size_t cap) const noexcept {
        size_t extra = 0;
        const size_t end = off + cap;
        for (const FreeSpan& fs : free_spans_) {
            if (fs.off + fs.len == off) extra += fs.len;
            else if (fs.off == end) extra += fs.len;
        }
        return extra;
    }

    bool try_carve_fill(int il, int e, size_t need, uint8_t gu_kind, uint8_t dn_kind, uint64_t now_clock,
                        AcquireResult& out) {
        size_t best = free_spans_.size();
        for (size_t i = 0; i < free_spans_.size(); ++i) {
            if (free_spans_[i].len < need) continue;
            if (free_spans_[i].len == need) {
                best = i;
                break;   // exact-size class match first
            }
            if (best == free_spans_.size() || free_spans_[i].len < free_spans_[best].len) best = i;
        }
        if (best == free_spans_.size()) return false;
        const size_t off = free_spans_[best].off;
        if (free_spans_[best].len == need) {
            free_spans_.erase(free_spans_.begin() + (ptrdiff_t) best);
        } else {
            free_spans_[best].off += need;
            free_spans_[best].len -= need;
        }
        const int id = alloc_slot_record();
        Slot& s = slots_[(size_t) id];
        s.off = off;
        s.cap = need;
        s.il = il;
        s.e = e;
        s.gu_kind = gu_kind;
        s.dn_kind = dn_kind;
        s.state = kFilling;
        s.cancelled = false;
        s.last_use = now_clock;
        used_bytes_ += need;
        ++filling_slots_;
        if (off < high_water_) ++reused_free_;
        if (off + need > high_water_) high_water_ = off + need;
        out.status = AcquireStatus::kAcquired;
        out.slot_id = id;
        out.off = off;
        out.cap = need;
        return true;
    }

    std::vector<Slot> slots_;
    std::vector<FreeSpan> free_spans_;
    size_t slab_bytes_ = 0;
    size_t used_bytes_ = 0;
    size_t high_water_ = 0;
    size_t active_slots_ = 0;
    size_t filling_slots_ = 0;
    size_t retired_slots_ = 0;
    uint64_t vram_reclaimed_ = 0;
    uint64_t lru_evicted_ = 0;
    uint64_t reused_free_ = 0;
    uint64_t deferred_evicts_ = 0;
    uint64_t fill_cancelled_ = 0;
};

}  // namespace maya::ds4
