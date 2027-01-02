// tests/ds4_vmm_kv_test.cpp - CPU unit tests for Wave 20 PagedKvTracker (demand paging, trim, CoW prefix sharing).
#include "../src/ds4/ds4_vmm_kv.hpp"

#include "../src/ds4/ds4_flow.hpp"
#include <cstdio>
#include <vector>

namespace {
int g_fail = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++g_fail; } } while (0)
}  // namespace

int main() {
    using maya::ds4::PagedKvTracker;
    constexpr size_t kGran = 2ull << 20;
    PagedKvTracker tr;
    tr.init({10, 10}, kGran);

    const int r0 = tr.add_region(0, 16ull << 20);
    const int r1 = tr.add_region(0, 20ull << 20);
    const int r2 = tr.add_region(1, 16ull << 20);
    CHECK(r0 == 0 && r1 == 1 && r2 == 2);
    CHECK(tr.mapped_bytes(r0) == 0);

    size_t first = 0;
    std::vector<int> pages;
    CHECK(tr.alloc_ensure(r0, 5ull << 20, first, pages));
    CHECK(first == 0 && pages.size() == 3);
    CHECK(tr.mapped_bytes(r0) == 6ull << 20);
    CHECK(tr.stats(0).free_pages == 7);

    // Ensure within mapped range is a no-op.
    CHECK(tr.alloc_ensure(r0, 6ull << 20, first, pages));
    CHECK(pages.empty() && tr.stats(0).free_pages == 7);

    // Share first 2 pages of r0 with empty r1 (CoW refcount = 2).
    std::vector<int> shared;
    const int small = tr.add_region(0, kGran);
    CHECK(!tr.alloc_ensure(-1, 0, first, pages));
    CHECK(!tr.alloc_ensure(99, 1, first, pages));
    CHECK(!tr.alloc_ensure(r0, (16ull << 20) + 1, first, pages));
    CHECK(!tr.share_prefix(small, r0, 2, shared));
    CHECK(shared.empty() && tr.mapped_bytes(small) == 0 && tr.stats(0).shared_vpages == 0);
    CHECK(tr.mapped_bytes(r0) == 3 * kGran && tr.stats(0).free_pages == 7);
    CHECK(tr.share_prefix(r1, r0, 2, shared));
    CHECK(shared.size() == 2 && tr.mapped_bytes(r1) == 4ull << 20);
    CHECK(tr.stats(0).free_pages == 7 && tr.stats(0).shared_vpages == 4);

    const auto owners = [&] {
        std::string map(10, '0');
        tr.mark_pages(r0, '1', map);
        tr.mark_pages(r1, '2', map);
        return map;
    };
    CHECK(owners() == "9910000000");
    // Break CoW on page 1 of r1 -> consumes 1 free page.
    int old_p = -1, new_p = -1;
    bool ok = false;
    CHECK(tr.cow_page(r1, 1, old_p, new_p, ok) && ok && old_p != new_p);
    CHECK(tr.stats(0).free_pages == 6 && tr.stats(0).shared_vpages == 2);

    CHECK(owners() == "9112000000");
    // Inject a failed copy before committing the new mapping.
    CHECK(tr.rollback_cow(r1, 1, old_p, new_p));
    CHECK(!tr.rollback_cow(r1, 1, old_p, new_p));
    CHECK(owners() == "9910000000" && tr.stats(0).free_pages == 7 && tr.stats(0).shared_vpages == 4);
    CHECK(tr.cow_page(r1, 1, old_p, new_p, ok) && ok);
    // Second write on page 1 of r1 is already exclusive (no new page).
    CHECK(!tr.cow_page(r1, 1, old_p, new_p, ok) && ok);

    // Exhaustion check does not leak pages (r1 has 2 mapped, 6 free; 10 pages needs 8 > 6).
    CHECK(!tr.alloc_ensure(r1, 20ull << 20, first, pages));
    CHECK(tr.stats(0).free_pages == 6);

    // Trim r0 to 0: shared page 0 stays allocated for r1, exclusive pages 1 and 2 return to pool.
    size_t u0 = 0;
    CHECK(tr.trim(r0, 0, u0) == 3 && u0 == 0);
    CHECK(tr.stats(0).free_pages == 8 && tr.stats(0).shared_vpages == 0);

    CHECK(owners() == "2002000000");
    // Trim r1 to 0: all 10 pages back in pool.
    CHECK(tr.trim(r1, 0, u0) == 2 && u0 == 0);
    CHECK(tr.stats(0).free_pages == 10 && tr.stats(0).mapped_vpages == 0);

    // Rollback check on GPU 1.
    CHECK(tr.alloc_ensure(r2, 4ull << 20, first, pages) && pages.size() == 2);
    tr.rollback_ensure(r2, first);
    CHECK(tr.stats(1).free_pages == 10 && tr.mapped_bytes(r2) == 0);

    CHECK(owners() == "0000000000");
    // Use the production transaction and release path with synthetic CUDA failures.
    struct FakePool {
        PagedKvTracker& tracker;
        int fail_unmap = -1;
        size_t mapped_bytes(int rid) const { return tracker.mapped_bytes(rid); }
        bool ensure(int rid, size_t bytes, std::string&) {
            std::vector<int> fresh;
            size_t start;
            return tracker.alloc_ensure(rid, bytes, start, fresh);
        }
        bool trim(int rid, size_t bytes) {
            return tracker.trim_checked(rid, bytes, [&](size_t i) { return rid != fail_unmap || i != 1; });
        }
    } pool{tr};
    std::string err;
    {
        maya::ds4::KvAdmission<FakePool> txn(pool);
        CHECK(txn.ensure(r0, kGran, err));
        txn.commit();
    }
    for (bool fail : {false, true}) {
        pool.fail_unmap = fail ? r2 : -1;
        {
            maya::ds4::KvAdmission<FakePool> txn(pool);
            CHECK(txn.ensure(r0, 3 * kGran, err));
            CHECK(txn.ensure(r2, 3 * kGran, err));
            CHECK(!txn.ensure(r1, 10 * kGran, err)); // GPU 0 exhausted after GPU 1 grew
        }
        CHECK(tr.mapped_bytes(r0) == kGran && tr.stats(0).free_pages == 9);
        CHECK(tr.mapped_bytes(r2) == (fail ? 2 * kGran : 0));
        CHECK(tr.stats(1).free_pages == (fail ? 8u : 10u));
    }
    CHECK(!tr.usable(r2) && !pool.ensure(r2, kGran, err));
    const int other = tr.add_region(1, 10 * kGran);
    CHECK(!pool.ensure(other, 9 * kGran, err)); // no reuse of the failed mapping
    CHECK(pool.ensure(other, 8 * kGran, err));
    CHECK(!pool.trim(r2, 0) && tr.stats(1).free_pages == 0);
    pool.fail_unmap = -1;
    CHECK(pool.trim(r2, 0) && tr.stats(1).free_pages == 2);

    maya::ds4::flow::Rate rate{100};
    CHECK(rate.sample(500, 8) == 0);
    CHECK(rate.sample(1100, 20) == 200);
    CHECK(rate.sample(2100, 20) == 0);
    maya::ds4::flow::Frame frame;
    frame.devices.push_back({kGran, owners()});
    frame.slots.push_back({maya::ds4::flow::Lane::prefill, 200, 100, 150, 0, 500});
    CHECK(frame.json().find("\"done\":150") != std::string::npos);
    frame.devices[0].owners = "invalid";
    CHECK(frame.json().empty());
    // VmmLendPlanner + PagedKvTracker integrated dynamic KV <-> expert lending & instant reclaim stress test.
    {
        using maya::ds4::VmmLendPlanner;
        using maya::ds4::VmmLendPut;
        PagedKvTracker pool;
        pool.init({64, 64}, kGran);   // 128 MiB per GPU
        const int kv0 = pool.add_region(0, 128ull << 20);
        const int kv1 = pool.add_region(1, 128ull << 20);
        const int exp0 = pool.add_region(0, 128ull << 20);
        const int exp1 = pool.add_region(1, 128ull << 20);

        VmmLendPlanner pl;
        size_t first_p = 0;
        std::vector<int> new_p;
        // Borrow 48 pages (96 MiB) per GPU while KV is empty (keeping 32 MiB headroom).
        CHECK(pool.alloc_ensure(exp0, 96ull << 20, first_p, new_p) && new_p.size() == 48);
        CHECK(pool.alloc_ensure(exp1, 96ull << 20, first_p, new_p) && new_p.size() == 48);
        const size_t lim[2] = {96ull << 20, 96ull << 20};
        for (int i = 0; i < 20; ++i) {
            const size_t sz = (4ull << 20) + (size_t) (i % 3) * 131072;   // ~4.0-4.25 MiB per expert half
            const int idx = pl.push(i % 40, i, sz, sz, lim);
            CHECK(idx == i);
            pl.items[(size_t) idx].live = true;
        }
        CHECK(pl.items.size() == 20);
        // Trim unused tail pages above needed_mapped.
        size_t u0 = 0;
        pool.trim(exp0, pl.needed_mapped(0, kGran), u0);
        pool.trim(exp1, pl.needed_mapped(1, kGran), u0);
        CHECK(pool.mapped_bytes(exp0) == pl.needed_mapped(0, kGran));

        // Now KV suddenly demands 80 MiB (40 pages) on both GPUs -> exceeds free_pages -> shrink tail experts!
        const size_t kv_need = 80ull << 20;
        const size_t cur_e0 = pool.mapped_bytes(exp0);
        const size_t free0 = pool.stats(0).free_pages * kGran;
        CHECK(free0 < kv_need);
        const size_t drop = kv_need - free0 + (4ull << 20);
        const size_t keep[2] = {cur_e0 > drop ? cur_e0 - drop : 0, cur_e0 > drop ? cur_e0 - drop : 0};
        std::vector<VmmLendPut> ev;
        pl.shrink_to(keep, ev);
        CHECK(!ev.empty());
        // Verify LIFO tail eviction order and remaining monotonic bounds.
        for (size_t i = 1; i < ev.size(); ++i) CHECK(ev[i - 1].off[0] > ev[i].off[0]);
        for (const auto& it : pl.items) CHECK(it.off[0] + it.sz[0] <= keep[0]);
        pool.trim(exp0, pl.needed_mapped(0, kGran), u0);
        pool.trim(exp1, pl.needed_mapped(1, kGran), u0);
        CHECK(pool.alloc_ensure(kv0, kv_need, first_p, new_p));
        CHECK(pool.alloc_ensure(kv1, kv_need, first_p, new_p));

        // Now KV trims back to 0 -> all lent capacity can regrow cleanly without leaking a single page.
        pool.trim(kv0, 0, u0);
        pool.trim(kv1, 0, u0);
        const size_t zero[2] = {0, 0};
        pl.shrink_to(zero, ev);
        pool.trim(exp0, 0, u0);
        pool.trim(exp1, 0, u0);
        CHECK(pl.items.empty() && pl.tail[0] == 0 && pl.tail[1] == 0);
        CHECK(pool.stats(0).free_pages == 64 && pool.stats(1).free_pages == 64);
    }

    if (g_fail) return 1;
    std::puts("ds4_vmm_kv_test: ALL OK");
    return 0;
}
