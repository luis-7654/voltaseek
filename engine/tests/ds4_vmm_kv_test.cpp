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
