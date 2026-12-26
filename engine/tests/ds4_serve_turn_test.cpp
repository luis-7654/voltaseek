// CPU checks for full-block continuation, token publication and read pacing.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../src/ds4/ds4_decode_first.hpp"
#include "../src/ds4/ds4_fly.hpp"
#include "../src/ds4/ds4_full_suffix.hpp"
#include "../src/ds4/ds4_qcal.hpp"

#include <cassert>
#include <cstdio>
#include <string>

using namespace maya::ds4;

static void check_solo() {
    for (int mode : {1, 2}) {
        assert(solo_qcal_mode(mode, true, true, 0.6f, 0) == mode);
        assert(!solo_qcal_mode(mode, false, true, 0.6f, 0));
        assert(!solo_qcal_mode(mode, true, false, 0.6f, 0));
        assert(!solo_qcal_mode(mode, true, true, 0, 0));
        assert(solo_qcal_mode(mode, true, true, 0.6f, 2) == 2);
    }
    assert(!solo_qcal_mode(3, true, true, 0.6f, 0));
    SoloCopy copy;
    maya::spec::SuffixDrafter source(3, 64, 256);
    for (int i = 1; i <= 40; ++i) source.append(i);
    for (int i = 1; i <= 12; ++i) source.append(i);
    const std::vector<int> block{13, 14, 15, 16, 17};
    auto d = block;
    assert(append_full_suffix(source, d, 5, 16, 16, 17, 0, 10, &copy) == 10);
    copy.observe(5, 10, 4);
    assert(copy.limit == 10);
    copy.observe(5, 10, 5);
    assert(copy.limit == 2);
    copy.observe(5, 2, 7);
    assert(copy.limit == 4 && copy.cap(8, 5) == 2);
    assert(solo_alternative(source, block, 16, 16, 256, 0).empty());
    for (int mismatch = 0; mismatch < 5; ++mismatch) {
        auto wrong = block;
        wrong[mismatch] = 90;
        const auto alt = solo_alternative(source, wrong, 16, 16, 256, 0);
        assert(alt.size() == 9 && alt.front() == 13 && alt.back() == 21);
        for (int kept = 0; kept <= 5; ++kept)
            for (int other = 0; other <= 9; ++other) {
                assert(prefer_alternative(wrong, kept, 13 + kept, alt, other) ==
                       (kept == mismatch && other > kept));
                assert(!prefer_alternative(wrong, kept, 99, alt, other));
            }
        assert(solo_alternative(source, wrong, mismatch + 2, 16, 256, 0).empty());
        assert(solo_alternative(source, wrong, 16, 8 + mismatch, 256, 0).empty());
        assert(solo_alternative(source, wrong, 16, 16, mismatch + 3, 0).empty());
    }
}

static void check_suffix() {
    assert(check_group_suffix());
    assert(valid_full_suffix(13, 8, 5, true, true, true, 5));
    assert(valid_full_suffix(13, 8, 5, false, false, false, 0));
    assert(!valid_full_suffix(13, 8, 5, true, true, false, 5)); // different seed, counter or distribution
    assert(!valid_full_suffix(13, 8, 5, true, false, true, 5));
    assert(!valid_full_suffix(13, 8, 5, false, true, true, 5));
    assert(!valid_full_suffix(13, 8, 5, true, true, true, 4));
    assert(!valid_full_suffix(13, 7, 5, true, true, true, 5));
    assert(!valid_full_suffix(5, 0, 5, true, true, true, 5));
    maya::spec::SuffixDrafter source(3, 64, 256), other(3, 64, 256);
    for (int i = 1; i <= 30; ++i) source.append(i);
    for (int i = 1; i <= 3; ++i) {
        source.append(i);
        other.append(i);
    }
    const std::vector<int> block{4, 5, 6, 7, 8};
    int32_t before[16], after[16];
    const int base = source.propose(16, before), match = source.last_match();
    for (int room = 0; room <= 22; ++room)
        for (int width = 1; width <= 16; ++width)
            for (int max_tail : {0, 1, 4, 8, 15}) {
                auto d = block;
                const int n = append_full_suffix(source, d, 5, room, width, 4096, 0, max_tail);
                assert(n == std::max(0, std::min({room - 6, width - 6, max_tail})));
                assert((int) d.size() == n + 5);
                for (int i = 0; i < (int) d.size(); ++i) assert(d[i] == 4 + i);
                assert(source.last_match() == match);
            }
    for (int left = 0; left <= 20; ++left) {
        auto d = block;
        const int n = append_full_suffix(source, d, 5, 16, 16, left, 0, 8);
        assert(n == std::clamp(left - 7, 0, 8));
        if (n) assert((int) d.size() + 1 < left);
    }
    assert(source.propose(16, after) == base && std::equal(before, before + base, after));
    auto d = block;
    assert(!append_full_suffix(source, d, 5, 16, 16, 4096, 9, 8));
    assert(!append_full_suffix(other, d, 5, 16, 16, 4096, 0, 8));
    d.back() = 99;
    assert(!append_full_suffix(source, d, 5, 16, 16, 4096, 0, 8));
    d.pop_back();
    assert(!append_full_suffix(source, d, 5, 16, 16, 4096, 0, 8));
    source.reset();
    d = block;
    for (int i = 1; i <= 16; ++i) source.append(i);
    source.append(999);
    source.append(2);
    source.append(3);
    assert(!append_full_suffix(source, d, 5, 16, 16, 4096, 0, 8)); // only two committed tokens match
}

// A synthetic edit at every possible position in the copy. A stale copy
// must stop on the new token and never enter subsequent lookup history.
static void check_edit() {
    std::vector<int> original;
    for (int i = 1; i <= 80; ++i) original.push_back(i);
    for (int edit = 0; edit < (int) original.size(); ++edit) {
        auto target = original;
        target[edit] = 900;
        maya::spec::SuffixDrafter source(3, 64, 256);
        source.append(original.data(), original.size());
        std::vector<int> output;
        int copied = 0;
        while (output.size() < target.size()) {
            const int pos = (int) output.size(), room = (int) target.size() - pos;
            const int ds = std::min(room - 1, 5);
            // Simulate an unchanged DSpark block and exact target verdicts.
            std::vector<int> drafts(original.begin() + pos, original.begin() + pos + ds);
            const int extra = append_full_suffix(source, drafts, 5, room, 16, 512 - pos, 0, 8);
            const int kept = verified_prefix(target.data() + pos, drafts.data(), ds + extra, 0,
                                             [](int, int) { assert(false); return 0; });
            copied += std::max(0, kept - ds);
            output.insert(output.end(), drafts.begin(), drafts.begin() + kept);
            output.push_back(target[pos + kept]);
            source.append(output.data() + pos, kept + 1);
        }
        assert(output == target && copied > 0);
    }
}

static void check_verdicts() {
    const int d[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    for (int n = 5; n <= 15; ++n) {
        // All patterns of agreements, including mismatches beyond a rejection.
        for (unsigned mask = 0; mask < (1u << n); ++mask) {
            int picks[16] = {};
            int exact = n;
            for (int i = 0; i < n; ++i) {
                picks[i] = mask & (1u << i) ? 42 : d[i];
                if (picks[i] != d[i]) exact = std::min(exact, i);
            }
            picks[n] = 100;
            auto check = [&](int limit) {
                int raw = -1;
                const int verdict = verified_prefix(picks, d, n, limit, [&](int first, int end) {
                    assert(end == limit && first == exact);
                    return fly_extend(first, end, picks, d, FlyCfg{1, 0, 0}, [](int, int) { return true; });
                }, &raw);
                assert(raw == exact);
                // Only the first five proposal rows own sampling distributions.
                // Neither deferred mismatches nor a correct tail add observations.
                assert(qcal_rows(raw, 5) == std::min(exact + 1, 5));
                return verdict;
            };
            const auto fly = [&](int end) {
                return fly_extend(0, end, picks, d, FlyCfg{1, 0, 0}, [](int, int) { return true; });
            };
            assert(check(0) == exact);
            assert(check(n) == fly(n)); // original window
            int expected = fly(5);
            while (expected >= 5 && expected < n && d[expected] == picks[expected]) ++expected;
            const int kept = check(5);
            assert(kept == expected && (kept == n || picks[kept] != d[kept]));
            if (exact >= 4) assert(kept == exact); // no FLy lookahead into the copied rows
        }
    }
}

static void check_publication() {
    struct Act {
        bool reading = false, done = false, inflight = false, held = false;
        std::string finish;
        std::vector<int> got, sent;
        int tok = 0, logprob_row = 0;
    };
    for (int n = 1; n <= 16; ++n)
        for (int stop = 0; stop <= n + 1; ++stop)
            for (bool flush : {false, true}) {
                Act a;
                for (int i = n - 1; i; --i) a.got.push_back(i);
                auto write = [&](bool several, bool pause) {
                    return write_ready(a, several, pause, [&] { return (int) a.sent.size() == stop; },
                        [&](Act& x) {
                            assert(x.tok == x.logprob_row && x.tok == (int) x.sent.size());
                            x.sent.push_back(x.tok);
                        },
                        [](Act& x) {
                            x.tok = x.got.back();
                            x.got.pop_back();
                            ++x.logprob_row;
                        });
                };
                assert(DecodeFirst::ready(a));
                if (flush) {
                    assert(!write(true, true));
                    assert(!DecodeFirst::ready(a));
                    assert(!write(true, true));
                } else {
                    while (!a.done && !a.got.empty()) assert(!write(false, false));
                }
                const bool advance = write(false, false);
                assert((int) a.sent.size() == std::min(stop, n));
                assert(advance == (stop > n || (!flush && stop == n)));
                assert(a.finish == (advance ? "" : "cancel"));
            }
    Act a;
    auto run = [&] {
        return write_ready(a, true, true, [] { return false; }, [](Act& x) { x.done = true; },
                           [](Act&) { assert(false); });
    };
    a.got.push_back(1);
    a.inflight = true;
    assert(!run() && !a.done);
    a.inflight = false;
    a.reading = true;
    assert(!run() && !a.done);
    a.reading = false;
    assert(!run() && a.done && !a.held && a.got.size() == 1); // EOS before the next row
}

static void check_budget() {
    // Replace each winner by a fresh short request. Even the longest
    // of eight readers must get a turn despite continuous arrivals.
    ReadChoice line[8] = {};
    for (size_t i = 0; i < 8; ++i) line[i].left = i + 1;
    for (int turn = 0; turn < 10; ++turn) {
        auto* pick = std::min_element(line, line + 8, [](ReadChoice a, ReadChoice b) { return a.before(b); });
        if (turn < 3) assert(pick == line);
        for (auto& r : line) ++r.skipped;
        *pick = {1, 0};
    }
    for (auto r : line) assert(r.left == 1);
    for (int mode : {1, 2}) {
        ShareClock clock;
        int ms = 0;
        for (int n = 1; n <= 100; ++n) {
            clock.begin(mode, .5, true);
            int rounds = 0;
            while (!DecodeFirst::due(rounds, rounds * 60 + clock.surplus, 100, 1, .5, 750)) {
                clock.record(60);
                ++rounds;
            }
            ms += 60 * rounds;
            assert(rounds >= 1 && clock.queued == 60 * rounds && ms >= 100 * n);
            clock.take(mode, 60 * rounds, 100);
        }
        assert(ms == (mode == 1 ? 12000 : 10020));
        clock.begin(mode, .4, true);
        assert(clock.surplus == 0);
    }
    DecodeFirst pace;
    ReadBudget read;
    assert(!pace.due(0, 0, 0, 1, 0, 750));
    assert(pace.due(1, 70, 0, 1, 0, 750));
    assert(!pace.due(3, 210, 300, 1, 0, 750));
    assert(pace.due(5, 350, 300, 1, 0, 750));
    assert(pace.due(10, 750, 3000, 1, 0, 750));
    assert(!pace.due(1, 800, 300, 2, 0, 750));
    assert(!pace.due(3, 899, 300, 1, .75, 750));
    assert(pace.due(3, 900, 300, 1, .75, 750));
    pace.record(1, 70);
    pace.record(2, 120);
    pace.record(2, 100);
    assert(pace.budget(1, 750) == 680 && pace.budget(2, 750) == 642);
    assert(pace.budget(3, 750) == 750);
    assert(pace.budget(2, 50) == 1);
    const auto fresh = read.choose(0, false, 2500, 4096, 680);
    read.record(0, false, fresh, 1200);
    assert(read.choose(0, false, 2500, 4096, 680) < fresh);
    assert(read.choose(0, true, 2500, 4096, 680) == fresh);
    for (size_t p : {0, 8192, 32768, 131072})
        for (bool reused : {false, true})
            for (int limit : {64, 512, 2048, 8704})
                for (int left : {0, 1, 127, 128, 172, 513, 2555, 65536}) {
                    size_t start = p, rest = left;
                    while (rest) {
                        const size_t q = read.choose(start, reused, rest, limit, 640);
                        assert(q > 0 && q <= rest && q <= (size_t) limit);
                        assert(q <= 128 || read.estimate(start, reused, q) <= 640);
                        rest -= q;
                        start += q;
                    }
                    assert(start == p + left);
                }
}

int main() {
    check_solo();
    check_suffix();
    check_edit();
    check_verdicts();
    check_publication();
    check_budget();
    std::puts("Full suffix, verified output, pause/resume and read pacing passed");
}
