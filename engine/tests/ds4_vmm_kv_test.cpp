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
    if (g_fail) return 1;
    std::puts("ds4_vmm_kv_test: ALL OK");
    return 0;
}
