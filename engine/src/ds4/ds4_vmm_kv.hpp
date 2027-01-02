// src/ds4/ds4_vmm_kv.hpp - CUDA VMM hardware-MMU demand-paged KV pool (DS4_PAGED_KV_MB, Wave 20).
//
// Each slot's ckv/ik buffers reserve contiguous virtual addresses (0 B physical VRAM via cuMemAddressReserve)
// backed lazily by a shared pool of 2 MiB physical VRAM pages (cuMemCreate + cuMemMap + cuMemSetAccess).
// Every CUDA kernel (index_score, sparse_attn, finish, prefill, slot_save/restore) keeps its exact contiguous
// pointer and 0-ULP bit-identity while --parallel 6..8 shares the same VRAM budget as 3 static slots.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#if !defined(MAYA_USE_HIP) && !defined(DS4_CUDA_CPU) && defined(__CUDACC__)
#include "ds4_peer_vmm.hpp"
#define DS4_VMM_KV_CUDA 1
#else
#define DS4_VMM_KV_CUDA 0
#endif

namespace maya::ds4 {

// Pure C++ page-pool state machine (unit-tested without GPU in tests/ds4_vmm_kv_test.cpp).
class PagedKvTracker {
public:
    struct DevPool {
        size_t gran = 2ull << 20;
        size_t total_pages = 0;
        std::vector<int> free_pages;
        std::vector<int> refcount;
    };
    struct Region {
        int di = 0;
        size_t va_bytes = 0;
        bool failed = false;
        std::vector<int> pages;   // physical page index per mapped virtual page
    };
    struct Stats {
        size_t total_pages = 0;
        size_t free_pages = 0;
        size_t mapped_vpages = 0;
        size_t shared_vpages = 0;
        size_t gran = 0;
    };

    void init(const std::vector<size_t>& pages_per_dev, size_t gran) {
        devs_.clear();
        regions_.clear();
        devs_.resize(pages_per_dev.size());
        for (size_t di = 0; di < pages_per_dev.size(); ++di) {
            DevPool& dp = devs_[di];
            dp.gran = gran;
            dp.total_pages = pages_per_dev[di];
            dp.refcount.assign(dp.total_pages, 0);
            dp.free_pages.resize(dp.total_pages);
            for (size_t i = 0; i < dp.total_pages; ++i) dp.free_pages[i] = (int) (dp.total_pages - 1 - i);
        }
    }

    int add_region(int di, size_t va_bytes) {
        const size_t gran = devs_[(size_t) di].gran;
        const size_t aligned = (va_bytes + gran - 1) / gran * gran;
        regions_.push_back({di, aligned, false, {}});
        return (int) regions_.size() - 1;
    }

    bool usable(int rid) const noexcept {
        return rid >= 0 && (size_t) rid < regions_.size() && !regions_[(size_t) rid].failed;
    }

    size_t mapped_bytes(int rid) const noexcept {
        if (rid < 0 || (size_t) rid >= regions_.size()) return 0;
        const Region& r = regions_[(size_t) rid];
        return r.pages.size() * devs_[(size_t) r.di].gran;
    }

    size_t region_va_bytes(int rid) const noexcept {
        return (rid >= 0 && (size_t) rid < regions_.size()) ? regions_[(size_t) rid].va_bytes : 0;
    }

    // Reserve physical pages needed to cover [0, need_bytes). Returns false if pool exhausted (state unchanged).
    bool alloc_ensure(int rid, size_t need_bytes, size_t& first_page, std::vector<int>& new_pages) {
        new_pages.clear();
        if (rid < 0 || (size_t) rid >= regions_.size()) return false;
        Region& r = regions_[(size_t) rid];
        DevPool& dp = devs_[(size_t) r.di];
        if (r.failed || need_bytes > r.va_bytes) return false;
        const size_t want_pages = need_bytes / dp.gran + (need_bytes % dp.gran != 0);
        first_page = r.pages.size();
        if (want_pages <= first_page) return true;
        const size_t need = want_pages - first_page;
        if (dp.free_pages.size() < need) return false;
        r.pages.reserve(want_pages);
        new_pages.reserve(need);
        for (size_t i = 0; i < need; ++i) {
            const int p = dp.free_pages.back();
            dp.free_pages.pop_back();
            dp.refcount[(size_t) p] = 1;
            r.pages.push_back(p);
            new_pages.push_back(p);
        }
        return true;
    }

    // Roll back a failed map of pages just returned by alloc_ensure.
    void rollback_ensure(int rid, size_t first_page) {
        if (rid < 0 || (size_t) rid >= regions_.size()) return;
        Region& r = regions_[(size_t) rid];
        DevPool& dp = devs_[(size_t) r.di];
        while (r.pages.size() > first_page) {
            const int p = r.pages.back();
            r.pages.pop_back();
            if (--dp.refcount[(size_t) p] == 0) dp.free_pages.push_back(p);
        }
    }

    // Release only confirmed unmapped tails. On failure retain the mapping
    // and its reference, and refuse all future admissions for this region.
    template<class Unmap>
    bool trim_checked(int rid, size_t keep_bytes, Unmap unmap) {
        if (rid < 0 || (size_t) rid >= regions_.size()) return false;
        Region& r = regions_[(size_t) rid];
        const size_t gran = devs_[(size_t) r.di].gran;
        const size_t keep = keep_bytes / gran + (keep_bytes % gran != 0);
        while (r.pages.size() > keep) {
            const size_t i = r.pages.size() - 1;
            if (!unmap(i)) {
                r.failed = true;
                return false;
            }
            rollback_ensure(rid, i);
        }
        return true;
    }

    // Trim mapped pages above keep_bytes. Returns first page index unmapped and count of unmapped pages.
    size_t trim(int rid, size_t keep_bytes, size_t& first_unmap) {
        if (rid < 0 || (size_t) rid >= regions_.size()) return 0;
        Region& r = regions_[(size_t) rid];
        DevPool& dp = devs_[(size_t) r.di];
        const size_t keep_pages = (std::min(keep_bytes, r.va_bytes) + dp.gran - 1) / dp.gran;
        if (keep_pages >= r.pages.size()) {
            first_unmap = r.pages.size();
            return 0;
        }
        first_unmap = keep_pages;
        const size_t removed = r.pages.size() - keep_pages;
        for (size_t i = keep_pages; i < r.pages.size(); ++i) {
            const int p = r.pages[i];
            if (--dp.refcount[(size_t) p] == 0) dp.free_pages.push_back(p);
        }
        r.pages.resize(keep_pages);
        return removed;
    }

    // Share full prefix pages [0, n_pages) from src into empty dst (CoW refcount++).
    bool share_prefix(int dst_rid, int src_rid, size_t n_pages, std::vector<int>& shared_pages) {
        shared_pages.clear();
        if (dst_rid < 0 || src_rid < 0 || (size_t) dst_rid >= regions_.size() || (size_t) src_rid >= regions_.size())
            return false;
        Region& dst = regions_[(size_t) dst_rid];
        const Region& src = regions_[(size_t) src_rid];
        if (dst.di != src.di || !dst.pages.empty() || n_pages > src.pages.size()) return false;
        DevPool& dp = devs_[(size_t) dst.di];
        if (dst.failed || src.failed || n_pages > dst.va_bytes / dp.gran) return false;
        dst.pages.reserve(n_pages);
        shared_pages.reserve(n_pages);
        for (size_t i = 0; i < n_pages; ++i) {
            const int p = src.pages[i];
            ++dp.refcount[(size_t) p];
            dst.pages.push_back(p);
            shared_pages.push_back(p);
        }
        return true;
    }

    // Break CoW on page `page_idx` of `rid` before writing into it.
    // Returns true if a copy is needed (filling old_phys and new_phys), false if already exclusive or OOM (ok=false).
    bool cow_page(int rid, size_t page_idx, int& old_phys, int& new_phys, bool& ok) {
        ok = true;
        if (rid < 0 || (size_t) rid >= regions_.size()) { ok = false; return false; }
        Region& r = regions_[(size_t) rid];
        if (r.failed || page_idx >= r.pages.size()) { ok = false; return false; }
        DevPool& dp = devs_[(size_t) r.di];
        const int cur = r.pages[page_idx];
        if (dp.refcount[(size_t) cur] <= 1) return false;
        if (dp.free_pages.empty()) { ok = false; return false; }
        const int np = dp.free_pages.back();
        dp.free_pages.pop_back();
        --dp.refcount[(size_t) cur];
        dp.refcount[(size_t) np] = 1;
        r.pages[page_idx] = np;
        old_phys = cur;
        new_phys = np;
        return true;
    }

    // Undo an uncommitted CoW allocation after a failed copy, before
    // publishing the new mapping. The old page still has its other owner.
    bool rollback_cow(int rid, size_t index, int old_phys, int new_phys) {
        if (!usable(rid)) return false;
        Region& r = regions_[(size_t) rid];
        DevPool& dp = devs_[(size_t) r.di];
        if (index >= r.pages.size() || r.pages[index] != new_phys || old_phys == new_phys ||
            (size_t) old_phys >= dp.total_pages || !dp.refcount[old_phys] || dp.refcount[new_phys] != 1)
            return false;
        r.pages[index] = old_phys;
        ++dp.refcount[old_phys];
        dp.refcount[new_phys] = 0;
        dp.free_pages.push_back(new_phys);
        return true;
    }

    void mark_pages(int rid, char owner, std::string& map) const {
        if (rid < 0 || (size_t) rid >= regions_.size()) return;
        const Region& r = regions_[(size_t) rid];
        for (int p : r.pages) if ((size_t) p < map.size())
            map[(size_t) p] = devs_[(size_t) r.di].refcount[(size_t) p] > 1 ? '9' : owner;
    }

    Stats stats(int di) const noexcept {
        Stats s{};
        if (di < 0 || (size_t) di >= devs_.size()) return s;
        const DevPool& dp = devs_[(size_t) di];
        s.total_pages = dp.total_pages;
        s.free_pages = dp.free_pages.size();
        s.gran = dp.gran;
        for (const Region& r : regions_) {
            if (r.di != di) continue;
            s.mapped_vpages += r.pages.size();
            for (int p : r.pages)
                if (dp.refcount[(size_t) p] > 1) ++s.shared_vpages;
        }
        return s;
    }

private:
    std::vector<DevPool> devs_;
    std::vector<Region> regions_;
};

// One transaction per sequence admission, including all sources and devices.
// Record growth before mapping so even a host allocation failure unwinds it.
template<class Pool>
class KvAdmission {
    struct Growth { int rid; size_t before; };
    Pool& pool_;
    std::vector<Growth> growth_;
public:
    explicit KvAdmission(Pool& pool) : pool_(pool) {}
    KvAdmission(const KvAdmission&) = delete;
    ~KvAdmission() {
        for (auto i = growth_.rbegin(); i != growth_.rend(); ++i)
            pool_.trim(i->rid, i->before);
    }
    bool ensure(int rid, size_t bytes, std::string& err) {
        const size_t before = pool_.mapped_bytes(rid);
        if (bytes <= before) return pool_.ensure(rid, bytes, err);
        growth_.push_back({rid, before});
        if (pool_.ensure(rid, bytes, err)) return true;
        growth_.pop_back();  // ensure already rolled back or quarantined this region
        return false;
    }
    void commit() { growth_.clear(); }
};

// Tail-evictable monotonic expert packing over two TP2 VMM lending regions (unit-tested in ds4_vmm_kv_test.cpp).
// Experts are appended monotonically from offset 0 upward on both GPUs so reclaiming K pages for KV growth
// always pops from the back of `items` and cleanly trims both VMM regions via VmmKvPool::trim().
struct VmmLendPut {
    int layer = 0, expert = 0;
    size_t off[2] = {0, 0};
    size_t sz[2] = {0, 0};
    bool live = false;
};

class VmmLendPlanner {
public:
    std::vector<VmmLendPut> items;
    size_t tail[2] = {0, 0};

    void clear() {
        items.clear();
        tail[0] = tail[1] = 0;
    }

    static size_t align256(size_t x) noexcept { return (x + 255u) & ~size_t(255u); }
    static size_t align_up(size_t x, size_t g) noexcept { return g ? ((x + g - 1) / g) * g : x; }
    static size_t align_down(size_t x, size_t g) noexcept { return g ? (x / g) * g : x; }

    int push(int layer, int expert, size_t sz0, size_t sz1, const size_t limit[2]) {
        const size_t o0 = align256(tail[0]);
        const size_t o1 = align256(tail[1]);
        if (sz0 == 0 || sz1 == 0 || o0 + sz0 > limit[0] || o1 + sz1 > limit[1]) return -1;
        VmmLendPut p{};
        p.layer = layer;
        p.expert = expert;
        p.off[0] = o0;
        p.off[1] = o1;
        p.sz[0] = sz0;
        p.sz[1] = sz1;
        p.live = false;
        tail[0] = o0 + sz0;
        tail[1] = o1 + sz1;
        items.push_back(p);
        return (int) items.size() - 1;
    }

    void shrink_to(const size_t keep_bytes[2], std::vector<VmmLendPut>& evicted) {
        evicted.clear();
        while (!items.empty()) {
            const VmmLendPut& back = items.back();
            if (back.off[0] + back.sz[0] <= keep_bytes[0] && back.off[1] + back.sz[1] <= keep_bytes[1]) break;
            evicted.push_back(back);
            items.pop_back();
        }
        if (items.empty()) {
            tail[0] = tail[1] = 0;
        } else {
            const VmmLendPut& back = items.back();
            tail[0] = back.off[0] + back.sz[0];
            tail[1] = back.off[1] + back.sz[1];
        }
    }

    size_t needed_mapped(int m, size_t gran) const noexcept {
        return (m == 0 || m == 1) ? align_up(tail[m], gran) : 0;
    }
};

#if DS4_VMM_KV_CUDA
class VmmKvPool {
public:
    bool active = false;

    ~VmmKvPool() { destroy(); }

    bool init(const std::vector<int>& dev_ids, size_t mb_per_gpu, std::string& err) {
        destroy();
        if (mb_per_gpu == 0 || dev_ids.empty()) return true;
        const vmm::Api& a = vmm::api();
        if (!a.ok) {
            err = "DS4_PAGED_KV_MB: CUDA VMM unavailable (" + a.why + ")";
            return false;
        }
        int saved_dev = 0;
        (void) cudaGetDevice(&saved_dev);
        dev_ids_ = dev_ids;
        phys_.resize(dev_ids.size());
        std::vector<size_t> pages_per_dev(dev_ids.size(), 0);
        gran_ = 0;
        for (size_t di = 0; di < dev_ids.size(); ++di) {
            const int id = dev_ids[di];
            if (cudaSetDevice(id) != cudaSuccess) {
                err = "DS4_PAGED_KV_MB: cudaSetDevice failed";
                destroy();
                (void) cudaSetDevice(saved_dev);
                return false;
            }
            (void) cudaFree(nullptr);
            CUmemAllocationProp prop{};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = id;
            size_t g = 0;
            const CUresult rg = a.granularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
            if (rg != CUDA_SUCCESS || g == 0) {
                err = "DS4_PAGED_KV_MB: cuMemGetAllocationGranularity failed on GPU" + std::to_string(id);
                destroy();
                (void) cudaSetDevice(saved_dev);
                return false;
            }
            if (gran_ == 0) gran_ = g;
            else if (gran_ != g) {
                err = "DS4_PAGED_KV_MB: mismatched VMM granularity across GPUs";
                destroy();
                (void) cudaSetDevice(saved_dev);
                return false;
            }
            const size_t n_pages = std::max<size_t>(1, (mb_per_gpu << 20) / gran_);
            phys_[di].reserve(n_pages);
            for (size_t i = 0; i < n_pages; ++i) {
                CUmemGenericAllocationHandle h = 0;
                const CUresult rc = a.create(&h, gran_, &prop, 0);
                if (rc != CUDA_SUCCESS) {
                    err = "DS4_PAGED_KV_MB: cuMemCreate failed at page " + std::to_string(i) + "/" +
                          std::to_string(n_pages) + " on GPU" + std::to_string(id);
                    destroy();
                    (void) cudaSetDevice(saved_dev);
                    return false;
                }
                phys_[di].push_back(h);
            }
            pages_per_dev[di] = n_pages;
        }
        (void) cudaSetDevice(saved_dev);
        tracker_.init(pages_per_dev, gran_);
        active = true;
        return true;
    }

    size_t pool_bytes(size_t di) const noexcept {
        return di < phys_.size() ? phys_[di].size() * gran_ : 0;
    }
    void mark_pages(int rid, char owner, std::string& map) const { tracker_.mark_pages(rid, owner, map); }
    size_t granularity() const noexcept { return gran_; }

    int reserve_buf(int di, size_t bytes, uint8_t*& out_ptr, std::string& err) {
        out_ptr = nullptr;
        if (!active || di < 0 || (size_t) di >= dev_ids_.size() || bytes == 0) return -1;
        const vmm::Api& a = vmm::api();
        const size_t aligned = (bytes + gran_ - 1) / gran_ * gran_;
        CUdeviceptr ptr = 0;
        const CUresult r = a.reserve(&ptr, aligned, gran_, 0, 0);
        if (r != CUDA_SUCCESS) {
            err = "DS4_PAGED_KV_MB: cuMemAddressReserve failed (CUresult " + std::to_string((int) r) + ")";
            return -1;
        }
        const int rid = tracker_.add_region(di, aligned);
        va_.push_back({di, ptr, aligned});
        out_ptr = (uint8_t*) ptr;
        return rid;
    }

    bool ensure(int rid, size_t need_bytes, std::string& err) {
        if (!active || !tracker_.usable(rid) || (size_t) rid >= va_.size()) {
            err = "DS4_PAGED_KV_MB: invalid or failed region";
            return false;
        }
        if (need_bytes > va_[(size_t) rid].bytes) {
            err = "DS4_PAGED_KV_MB: request exceeds reserved VA";
            return false;
        }
        if (need_bytes <= tracker_.mapped_bytes(rid)) return true;
        const vmm::Api& a = vmm::api();
        size_t first_page = 0;
        std::vector<int> pages;
        if (!tracker_.alloc_ensure(rid, need_bytes, first_page, pages)) {
            const auto st = tracker_.stats(va_[(size_t) rid].di);
            err = "DS4_PAGED_KV_MB pool exhausted on GPU" + std::to_string(dev_ids_[(size_t) va_[(size_t) rid].di]) +
                  " (" + std::to_string(st.total_pages * st.gran / (1 << 20)) + " MiB)";
            return false;
        }
        const VaRec& vr = va_[(size_t) rid];
        const int dev = dev_ids_[(size_t) vr.di];
        CUmemAccessDesc acc{};
        acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        acc.location.id = dev;
        acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        size_t mapped = 0;
        for (size_t i = 0; i < pages.size(); ++i) {
            const CUdeviceptr addr = vr.ptr + (first_page + i) * gran_;
            const CUresult rm = a.map(addr, gran_, 0, phys_[(size_t) vr.di][(size_t) pages[i]], 0);
            if (rm != CUDA_SUCCESS) {
                tracker_.rollback_ensure(rid, first_page + mapped);
                trim(rid, first_page * gran_);
                err = "DS4_PAGED_KV_MB: cuMemMap failed (CUresult " + std::to_string((int) rm) + ")";
                return false;
            }
            ++mapped;
        }
        const CUresult rs = a.set_access(vr.ptr + first_page * gran_, pages.size() * gran_, &acc, 1);
        if (rs != CUDA_SUCCESS) {
            trim(rid, first_page * gran_);
            err = "DS4_PAGED_KV_MB: cuMemSetAccess failed (CUresult " + std::to_string((int) rs) + ")";
            return false;
        }
        return true;
    }

    size_t mapped_bytes(int rid) const noexcept { return tracker_.mapped_bytes(rid); }

    // Caller must synchronize the GPU stream before trimming active KV pages.
    bool trim(int rid, size_t keep_bytes) {
        if (!active || rid < 0 || (size_t) rid >= va_.size()) return false;
        const VaRec& vr = va_[(size_t) rid];
        return tracker_.trim_checked(rid, keep_bytes, [&](size_t i) {
            const CUresult rc = vmm::api().unmap(vr.ptr + i * gran_, gran_);
            if (rc == CUDA_SUCCESS) return true;
            std::fprintf(stderr, "DS4_PAGED_KV_MB: cuMemUnmap failed (%d), region %d disabled\n", (int) rc, rid);
            return false;
        });
    }

    PagedKvTracker::Stats stats(int di) const noexcept { return tracker_.stats(di); }

    void destroy() {
        const vmm::Api& a = vmm::api();
        if (a.ok) {
            for (size_t rid = 0; rid < va_.size(); ++rid) {
                if (!trim((int) rid, 0)) continue;
                if (va_[rid].ptr) (void) a.addr_free(va_[rid].ptr, va_[rid].bytes);
            }
            for (auto& v : phys_)
                for (CUmemGenericAllocationHandle h : v)
                    if (h) (void) a.release(h);
        }
        va_.clear();
        phys_.clear();
        dev_ids_.clear();
        gran_ = 0;
        active = false;
    }

private:
    struct VaRec {
        int di = 0;
        CUdeviceptr ptr = 0;
        size_t bytes = 0;
    };
    std::vector<int> dev_ids_;
    std::vector<std::vector<CUmemGenericAllocationHandle>> phys_;
    std::vector<VaRec> va_;
    PagedKvTracker tracker_;
    size_t gran_ = 0;
};
#else
class VmmKvPool {
public:
    bool active = false;
    bool init(const std::vector<int>&, size_t, std::string& err) {
        err = "DS4_PAGED_KV_MB requires CUDA build";
        return false;
    }
    size_t pool_bytes(size_t) const noexcept { return 0; }
    void mark_pages(int, char, std::string&) const {}
    size_t granularity() const noexcept { return 0; }
    int reserve_buf(int, size_t, uint8_t*& p, std::string&) { p = nullptr; return -1; }
    size_t mapped_bytes(int) const noexcept { return 0; }
    bool ensure(int, size_t, std::string&) { return false; }
    void trim(int, size_t) {}
    PagedKvTracker::Stats stats(int) const noexcept { return {}; }
    void destroy() { active = false; }
};
#endif

}  // namespace maya::ds4
