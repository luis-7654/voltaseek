#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../src/ds4/ds4_full_draft.hpp"
#include "../src/ds4/ds4_lane_pipe.hpp"

#include <array>
#include <cassert>
#include <cstdio>
#include <vector>

using namespace maya::ds4;

static void check_tokens(const FullDraft& run) {
    // Compare every possible first rejection against a serial verifier.
    int ids[] = {101, 102, 103, 104, 105};
    for (int accepted = 0; accepted <= run.count; ++accepted) {
        const int prefix = std::min(accepted, run.rows - 1);
        const int next = prefix < accepted ? ids[prefix] : 42;
        assert(run.kept(prefix, next, ids) == accepted);
        std::vector<int> expected(ids, ids + accepted);
        if (accepted < run.rows) expected.push_back(42);
        std::vector<int> got(ids, ids + prefix);
        got.push_back(next);
        assert(got == expected);
        assert((int) got.size() == prefix + 1);
        assert(prefix + 1 <= run.rows);
    }
}

static void check_layout() {
    std::array<int, 3> perm{0, 1, 2};
    do {
        for (int code = 0; code < 216; ++code) {
            int bonus[3] = {};
            for (unsigned turn = 0; turn < 3; ++turn) {
                FullDraft run[3];
                int counts = code, slots[3], lengths[3], lookup[16] = {};
                const int* ptr[3];
                for (int i = 0; i < 3; ++i, counts /= 6) {
                    const int j = perm[i];
                    run[i] = {j, j ? .8f : 0.f, .95f, .01f, 16 + j, uint64_t(91 + j),
                              (uint64_t(1) << 34) + j, counts % 6};
                }
                assert(draft_layout(run, 3, 5, 16, turn));
                int total = 0, q = 0;
                for (int i = 0; i < 3; ++i) {
                    const auto& d = run[i];
                    assert(d.offset == q);
                    if (d.count) q += 5;
                    if (d.sampled()) {
                        for (int k = 0; k < d.count; ++k)
                            assert(!lookup[d.offset + k]++);
                    }
                    assert(d.sampled() == (d.count && d.seq));
                    slots[i] = d.seq;
                    lengths[i] = d.rows;
                    ptr[i] = &run[i].seq;
                    total += d.rows;
                    bonus[i] += !d.no_bonus();
                    check_tokens(d);
                }
                assert(total <= 16 && q <= 16);
                ds4_lane_pipe::VerifyOrder order(true, 3, slots, ptr, lengths);
                for (int j = 0; j < 3; ++j) {
                    const FullDraft& d = run[order.run(j)];
                    assert(*ptr[j] == d.seq);
                    auto valid = [&](int slot, uint64_t counter) {
                        return d.matches(slot, lengths[j], d.count, 16, d.temperature, d.top_p, d.top_k, d.min_p,
                                         d.seed, counter);
                    };
                    assert(valid(slots[j], d.counter));
                    assert(!valid((slots[j] + 1) % 3, d.counter));
                    assert(!valid(slots[j], d.counter + 1));
                }
                if (code == 215) assert(total == 16 && q == 15);
            }
            if (code == 215) for (int b : bonus) assert(b == 1);
        }
    } while (std::next_permutation(perm.begin(), perm.end()));
}

int main() {
    for (int n = 1; n <= 8; ++n) {
        for (int left = n; left;) {
            const int size = draft_group(left, 5, 16);
            assert(size >= (n == 1 ? 1 : 2) && size <= 3 && size <= left);
            FullDraft group[3];
            for (auto& r : group) r.count = 5;
            assert(draft_layout(group, size, 5, 16, 0));
            for (int i = 0; i < size; ++i) {
                assert(group[i].count == 5 && group[i].rows >= 5);
                if (size <= 2) assert(group[i].rows == 6);
            }
            left -= size;
        }
    }
    assert(FullDraft::available(true, 5, 5, 9, 6) == 5);
    assert(FullDraft::available(false, 5, 5, 9, 6) == 0);
    assert(FullDraft::available(true, 5, 5, 4, 6) == 0);
    assert(FullDraft::available(true, 5, 5, 9, 1) == 0);
    assert(FullDraft::available(true, 5, 5, 9, 3) == 2);
    assert(FullDraft::available(true, 5, 2, 9, 6) == 2);
    FullDraft bad[4];
    assert(!draft_layout(bad, 4, 5, 16, 0));
    bad[0].count = 6;
    assert(!draft_layout(bad, 1, 5, 16, 0));
    check_layout();
    std::puts("ds4_full_draft_test: ok");
}
