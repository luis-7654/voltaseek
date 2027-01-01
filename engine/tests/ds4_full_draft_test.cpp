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

static void check_solo() {
    assert(VerifyHistory::check_prefix());
    SoloVerify hard, easy;
    for (int i = 0; i < 80; ++i) {
        const int n = hard.choose(5, false);
        if (i < 8 || i % 16 == 0) assert(n == 5);
        if (i > 32 && i % 16) assert(n == 2);
        hard.observe(n, 0, 0);
        assert(easy.choose(5, true) == 5);
        easy.observe(5, 5, 45);
        assert(hard.choose(4, false) == 4);
    }
    const float unseen = hard.history.reach[4];
    for (int i = 0; i < 3; ++i) hard.observe(2, 2, 0);
    assert(hard.history.reach[4] == unseen && hard.choose(5, false) == 5);
    SoloVerify timed;
    for (int i = 0; i < 48; ++i) {
        timed.observe(5, 0, i ? 40 : 2000);
        timed.observe(3, 0, 44);
        timed.observe(2, 0, 45);
    }
    timed.observe(5, 0, 40);
    assert(timed.choose(5, true) == 5);   // a slower narrow kernel
    assert(timed.choose(5, false) == 2);  // sampling ignores elapsed time
    assert(timed.ms[5] == 40);
}

static void check_layout() {
    FullDraft suffix;
    suffix.offset = 10;
    suffix.count = 8;
    suffix.rows = 9;
    suffix.points = 3;
    auto valid = [&] { return suffix.matches(-1, suffix.rows, 8, 16, 0, 1, 0, 0, 0, 0); };
    assert(valid() && suffix.prefix_rows() == 5);
    --suffix.rows;
    assert(!valid());
    ++suffix.rows;
    --suffix.points;
    assert(!valid());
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

static void check_prefixes() {
    VerifyHistory easy, hard, fresh;
    for (int i = 0; i < 31; ++i) {
        easy.observe(5, 5);
        hard.observe(5, 1);
    }
    assert(!hard.probe() && !easy.probe() && fresh.probe());
    // The positions beyond a successful short verification are censored.
    const float tail = hard.reach[2];
    hard.observe(2, 2);
    assert(hard.probe() && hard.reach[2] == tail);
    hard.observe(5, 0);
    VerifyHistory recovering = hard;
    recovering.observe(2, 2);
    recovering.observe(2, 2);
    assert(!recovering.probe());
    recovering.observe(2, 2);
    assert(recovering.probe());
    recovering.observe(5, 5);
    assert(!recovering.probe() && recovering.reach[2] > hard.reach[2]);
    const VerifyHistory* hist[3];
    for (int n : {2, 3}) {
        for (int code = 0; code < (n == 3 ? 27 : 9); ++code) {
            for (unsigned turn = 0; turn < 3; ++turn) {
                FullDraft original[3], runs[3];
                int h = code;
                for (int i = 0; i < n; ++i, h /= 3) {
                    hist[i] = h % 3 == 0 ? &hard : h % 3 == 1 ? &easy : &fresh;
                    original[i] = {(i + 1) % n, .7f, .9f, .01f, 20, 77u + i, 100u + i, 5};
                }
                assert(draft_layout(original, n, 5, 16, turn));
                std::copy_n(original, n, runs);
                plan_verify(runs, hist, n, 5, 16, turn);
                int total = 0;
                for (int i = 0; i < n; ++i) {
                    const auto& d = runs[i];
                    assert(original[i].count == 5 && d.offset == i * 5);
                    assert(d.count >= 2 && d.count <= 5 && d.rows >= d.count && d.rows <= d.count + 1);
                    assert(d.matches(original[i].seq, d.rows, d.count, 16, .7f, .9f, 20, .01f, 77u + i, 100u + i));
                    if (hist[i] == &fresh) assert(d.count == 5);
                    if (code == 0) assert(d.count == 2);
                    if (code == (n == 3 ? 13 : 4)) assert(d.count == 5);
                    check_tokens(d);
                    total += d.rows;
                }
                assert(total <= 16);
            }
        }
    }
    FullDraft tails[3];
    for (int i = 0; i < 3; ++i) tails[i].count = i ? 5 : 1, hist[i] = &hard;
    assert(draft_layout(tails, 3, 5, 16, 0));
    plan_verify(tails, hist, 3, 5, 16, 0);
    assert(tails[0].count == 1 && tails[1].count == 5 && tails[2].count == 5);
}

static void check_triple_head() {
    FullDraft runs[3];
    for (int code = 0; code < 64; ++code) {
        int v = code;
        for (int i = 0; i < 3; ++i, v /= 4) {
            runs[i].seq = (i + 2) % 3;
            runs[i].count = 2 + v % 4;
        }
        assert(draft_layout(runs, 3, 5, 16, code));
        auto p = TripleHead::plan(runs, 3, 5);
        assert(!TripleHead::plan(runs, 2, 5).rows && !TripleHead::plan(runs, 3, 4).rows);
        if (code == 63) { assert(!p.rows); continue; }
        int row = 0;
        for (int i = 0; i < 3; ++i) {
            assert(p.start[i] == row && runs[i].offset == i * 5);
            row += runs[i].count;
        }
        assert(p.rows == row && row >= 6 && row < 15);
    }
    for (int count : {0, 1, 6}) {
        runs[1].count = count;
        assert(!TripleHead::plan(runs, 3, 5).rows);
    }
    runs[1].count = 2;
    runs[2].offset = 7;
    assert(!TripleHead::plan(runs, 3, 5).rows);
}

int main() {
    check_triple_head();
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
    check_solo();
    check_prefixes();
    // Wave 20: wide decode window (win=48) packs up to 8 users in one single group (each 5 drafts + 1 bonus = 48 rows).
    for (int n = 1; n <= 8; ++n) {
        assert(draft_group(n, 5, 48) == n);
        FullDraft g8[8];
        for (int i = 0; i < n; ++i) g8[i] = {i, .7f, .95f, .01f, 20, 100u + i, 50u + i, 5};
        assert(draft_layout(g8, n, 5, 48, 0));
        int tot = 0;
        for (int i = 0; i < n; ++i) {
            assert(g8[i].rows == 6 && g8[i].offset == i * 5);
            tot += g8[i].rows;
        }
        assert(tot == n * 6 && tot <= 48);
    }
    assert(draft_group(9, 5, 48) == 7);   // avoids singleton tail for 9 users -> 7 + 2
    std::puts("ds4_full_draft_test: ok");
}
