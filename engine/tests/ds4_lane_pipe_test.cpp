#include "ds4_adaptive.hpp"
#include "ds4_lane_pipe.hpp"
#include "ds4_multi_graphs.hpp"
#include "ds4_step_trace.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define REQUIRE(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)
namespace lp = ds4_lane_pipe;

// Simulate the ring crossing during one window. Each side needs the
// previous layer's output and the preceding rows' K/V at this layer.
static void schedule(int layers) {
    int pending[2] = {-1, -1}, done[2] = {-1, -1}, kv[2] = {-1, -1};
    int slots[64] = {}, high = 0, outstanding = 0, issued = 0, joined = 0;
    auto post = [&](int l, int b) {
        REQUIRE(pending[b] == -1 && done[b] == l - 1);
        REQUIRE(!b || kv[0] == l);
        REQUIRE(issued == l * 2 + b);
        int& slot = slots[(61 + issued) % 64];
        REQUIRE(!slot);
        slot = ++issued;
        pending[b] = l;
        kv[b] = l;
        high = std::max(high, ++outstanding);
        return true;
    };
    auto finish = [&](int l, int b) {
        REQUIRE(pending[b] == l && joined == l * 2 + b);
        int& slot = slots[(61 + joined) % 64];
        REQUIRE(slot == joined + 1);
        slot = 0;
        ++joined;
        pending[b] = -1;
        done[b] = l;
        --outstanding;
        return true;
    };
    REQUIRE(lp::run(layers, post, finish));
    REQUIRE(high == 2 && !outstanding && joined == 2 * layers);
    REQUIRE(done[0] == layers - 1 && done[1] == layers - 1);
}

static void split_replies() {
    struct Reply { unsigned seq; int cpu[2]; float part[2][4]; } ring[64]{};
    struct Args { unsigned wait_val; const unsigned* wait_ptr; const int* cpu_flag; const float* cpu_part; };
    for (int reader : {0, 1}) {
        for (unsigned seq : {0u, 63u, 64u, 65u, 127u, 128u}) {
            int waits = 0;
            for (int mi : {0, 1}) {
                const auto* r = lp::reply_for(ring, 64, seq, mi, reader);
                REQUIRE(r == (seq && mi == reader ? &ring[seq % 64] : nullptr));
                waits += r != nullptr;
                Args a{seq, r ? &r->seq : nullptr, r ? r->cpu : nullptr, r ? r->part[0] : nullptr};
                REQUIRE(lp::valid_reply(a, ring, 64, seq, mi, reader));
                REQUIRE(!lp::valid_reply(a, ring, 64, seq + 64, mi, reader));
                if (seq) REQUIRE(!lp::valid_reply(a, ring, 64, seq, mi, 1 - reader));
                auto& stale = ring[(seq + 1) % 64];
                auto bad = a;
                bad.cpu_flag = stale.cpu;
                REQUIRE(!lp::valid_reply(bad, ring, 64, seq, mi, reader));
                bad = a;
                bad.cpu_part = stale.part[0];
                REQUIRE(!lp::valid_reply(bad, ring, 64, seq, mi, reader));
                bad = a;
                bad.wait_ptr = &stale.seq;
                REQUIRE(!lp::valid_reply(bad, ring, 64, seq, mi, reader));
            }
            REQUIRE(waits == (seq != 0));
        }
    }

    // One CPU contribution before each reader's shared expert and TP.
    // 2^24 + 1 rounds to 2^24, while -2^24 + 1 is exact.
    ring[1].cpu[0] = 1;
    ring[1].part[0][0] = 1.f;
    auto sum = [&](int reader, int row, float v0, float v1) {
        float v[] = {v0, v1};
        for (int mi : {0, 1}) {
            const auto* r = lp::reply_for(ring, 64, 1, mi, reader);
            if (r && r->cpu[row]) v[mi] += r->part[row][0];
        }
        return v[0] + v[1];
    };
    for (int reader : {0, 1}) {
        REQUIRE(sum(reader, 0, 2.f, 3.f) == 6.f);
        REQUIRE(sum(reader, 1, 2.f, 3.f) == 5.f);
        REQUIRE(sum(reader, 0, 16777216.f, -16777216.f) == float(reader));
    }
}

static void graph_keys() {
    auto key = [](int split, int pa, int pb, bool mailbox = true) {
        lp::GraphKey k{6, split, 0, 0, 1, true, true, 12, {}};
        for (int ratio : {0, 1, 2, 4}) k.layer(ratio, pa, pb, mailbox);
        return k;
    };
    const auto ref = key(3, 64, 76);
    REQUIRE(key(3, 68, 80) == ref);   // new positions, same shapes
    REQUIRE(!(key(2, 64, 76) == ref));
    REQUIRE(!(key(3, 65, 76) == ref));
    REQUIRE(!(key(3, 64, 77) == ref));
    REQUIRE(!(key(3, 64, 76, false) == ref));
    // Same total completions, opposite halves.
    REQUIRE(!(key(3, 65, 76) == key(3, 64, 77)));
    for (int field = 0; field < 7; ++field) {
        auto changed = ref;
        switch (field) {
            case 0: ++changed.rows; break;
            case 1: ++changed.bound; break;
            case 2: ++changed.tune; break;
            case 3: changed.spec = false; break;
            case 4: changed.multi = false; break;
            case 5: changed.b = changed.a; break;
            case 6: std::swap(changed.a, changed.b); break;
        }
        REQUIRE(!(changed == ref));
    }
}

static void graph_generations(int layers, unsigned start) {
    std::vector<unsigned> ar;
    auto prepare = [&](int l, int b, unsigned generation) {
        REQUIRE((int) ar.size() == 2 * l + b);
        ar.push_back(generation);
        return true;
    };
    REQUIRE(lp::prepare(layers, start, prepare));
    auto post = [&](int l, int b) {
        REQUIRE(ar[2 * l + b] == ++start);
        return true;
    };
    auto finish = [&](int, int) { ++start; return true; };
    REQUIRE(lp::run(layers, post, finish));
    for (int fail = 0; fail < 2 * layers; ++fail) {
        int calls = 0;
        auto refuse = [&](int, int, unsigned) { return calls++ != fail; };
        REQUIRE(!lp::prepare(layers, start, refuse));
        REQUIRE(calls == fail + 1);
    }
}

static void adaptive() {
    using namespace ds4_adaptive;
    for (int rows = 2; rows <= 16; ++rows) {
        Balance policy;
        const int center = (rows + 1) / 2;
        for (int i = 0; i < 96; ++i) {
            const int c = policy.choose(rows);
            REQUIRE(0 < c && c < rows && std::abs(c - center) <= 1);
            if (rows < 4) REQUIRE(c == center);
            const auto left = lp::half(rows, nullptr, c, 0), right = lp::half(rows, nullptr, c, 1);
            REQUIRE(left.n + right.n == rows && right.row == c && right.continuation);
            policy.observe(rows, c, c == center - 1 ? 40 : 60);
        }
        if (rows >= 4) REQUIRE(policy.preferred == 1);
    }
    Balance flat;
    for (int i = 0; i < 96; ++i) {
        const int c = flat.choose(6);
        flat.observe(6, c, c == 3 ? 100 : 98);
    }
    REQUIRE(flat.preferred == 0);
    Admission a;
    lp::GraphKey key{6,3,0,0,0,false,true,0,{}};
    key.layer(4,64,67,true);
    int eager = 0, hits = 0;
    for (int i = 0; i < 96; ++i) {
        bool on = a.admit(key, true);
        if (on) ++hits; else ++eager;
        a.finish(on, !on, on ? 105 : 90);
    }
    REQUIRE(hits >= 4 && eager > 60);
    ++key.tune;
    REQUIRE(!a.admit(key, true));
    a.finish(false, false, 500);
    REQUIRE(!a.admit(key, true));
    a.finish(false, true, 80);
    REQUIRE(a.admit(key, true));
    REQUIRE(a.current->eager.samples == 1 && a.current->replay.samples == 0);
    for (int i = 2; i < 90; ++i) { key.tune = i; REQUIRE(!a.admit(key, true)); }
    key.tune = 1;
    REQUIRE(!a.admit(key, true));
    Admission churn;
    for (int i = 1; i <= 11; ++i) {
        const bool resident = i == 4;
        bool on = churn.admit(key, resident);
        REQUIRE(on == (i == 3 || resident || i == 11));
        churn.finish(on && resident, !on, 100);
    }
    Horizon h;
    h.observe(0,0);
    REQUIRE(h.rounds == 0 && h.limit(10) == 10);
    for (int i = 0; i < 8; ++i) h.observe(5,1);
    REQUIRE(h.limit(10) == 2 && h.limit(1) == 1);
    for (int i = 0; i < 8; ++i) h.observe(3,2);
    REQUIRE(h.limit(10) == 10 && h.probes == 1);
    h.observe(5,5);
    REQUIRE(h.limit(10) == 5);
    for (int i = 0; i < 7; ++i) h.observe(5,5);
    REQUIRE(h.limit(10) == 10);
}

static void trace_test() {
    using namespace ds4_trace;
    REQUIRE(interval(nullptr) == 0 && interval("0") == 0 && interval("-1") == 0);
    REQUIRE(interval("64\n") == 64 && interval("12x") == 0 && interval("1000001") == 0);
    // One unit per interval, recorded in execution order but stored by half.
    std::vector<double> t(4 + 80*Width);
    int tick = 0;
    t[0] = tick++;
    t[1] = tick++;
    auto stamp = [&](int l, int b, int first, int end) {
        for (int k = first; k < end; ++k) t[2 + Width*(2*l+b) + k] = tick++;
        return true;
    };
    REQUIRE(lp::run(40, [&](int l, int b) { return stamp(l,b,Post,Finish); },
                        [&](int l, int b) { return stamp(l,b,Finish,Width); }));
    t[t.size()-2] = tick++;
    t.back() = tick;
    Timeline a, b;
    REQUIRE(a.build(t, 40, 0.5, tick+1));
    REQUIRE(a.sync[Embed] == 0.5 && a.sync[Wait] == 80 && a.sync[Outside] == 1);
    REQUIRE(a.sync[Attention] == 160 && a.sync[Tp] == 160 && a.sync[Gap] == 161);
    double total = 0;
    for (double ms : a.sync) total += ms;
    REQUIRE(total == tick+0.5);
    // Peer in TP across a single half's wait. Clip to the host sync.
    b.spans.push_back({t[2+Finish]+0.25, t[2+Ready]+1, Tp});
    REQUIRE(peer_overlap(a,b) == 0.75 && peer_overlap(b,a) == 0.75);
    Timeline clipped;
    REQUIRE(clipped.build(t, 40, t[2+Finish]+0.5, t[2+Ready]));
    REQUIRE(clipped.sync[Wait] == 0.5 && peer_overlap(clipped,b) == 0.5);
    t[2+Ready] = -1;
    Timeline invalid;
    REQUIRE(!invalid.build(t, 40, 0, tick));
}

// Attention parts: one unit per sub-interval, in stream order inside each
// post. They must add up to attn exactly and never change the sections.
static void trace_parts_test() {
    using namespace ds4_trace;
    const int layers = 40;
    std::vector<double> t(4 + 2*layers*Width), sub(2*layers*SubWidth);
    double tick = 0;
    t[0] = tick++;
    t[1] = tick++;
    auto post = [&](int l, int b) {
        double* m = &t[2 + Width*(2*l+b)];
        double* s = &sub[SubWidth*(2*l+b)];
        m[Post] = tick++;
        for (int k = 0; k < SubWidth; ++k) s[k] = tick++;
        for (int k = ArBegin; k < Finish; ++k) m[k] = tick++;
        return true;
    };
    auto finish = [&](int l, int b) {
        for (int k = Finish; k < Width; ++k) t[2 + Width*(2*l+b) + k] = tick++;
        return true;
    };
    REQUIRE(lp::run(layers, post, finish));
    t[t.size()-2] = tick++;
    t.back() = tick;
    Timeline plain, split;
    REQUIRE(plain.build(t, layers, 0, tick) && !plain.parts);
    REQUIRE(split.build(t, layers, 0, tick, &sub) && split.parts);
    REQUIRE(split.full == plain.full && split.sync == plain.sync);
    const double halves = 2*layers;
    REQUIRE(split.part_full[PartEngram] == halves && split.part_full[PartHc] == halves);
    REQUIRE(split.part_full[PartProj] == 2*halves && split.part_full[PartWin] == 2*halves);
    REQUIRE(split.part_full[PartIdx] == halves && split.part_full[PartTopk] == halves);
    REQUIRE(split.part_full[PartSparse] == halves && split.part_full[PartOut] == 3*halves);
    REQUIRE(split.part_full[PartRest] == halves);
    double sum = 0, sync = 0;
    for (int k = 0; k < PartCount; ++k) sum += split.part_full[k], sync += split.part_sync[k];
    REQUIRE(sum == split.full[Attention] && sync == split.sync[Attention]);
    for (int k = 0; k < DetailCount; ++k) REQUIRE(split.detail_full[k] == halves);
    // Clipped to a host sync that starts inside layer 0's first post.
    Timeline clipped;
    const double lo = sub[SubHc] + 0.5;
    REQUIRE(clipped.build(t, layers, lo, tick, &sub) && clipped.parts);
    sync = 0;
    for (int k = 0; k < PartCount; ++k) sync += clipped.part_sync[k];
    REQUIRE(sync == clipped.sync[Attention] && clipped.part_sync[PartHc] == halves - 1);
    REQUIRE(clipped.part_sync[PartEngram] == halves - 1 && clipped.part_sync[PartProj] == 2*halves - 0.5);
    // A stale sub-mark drops the parts, not the step.
    sub[SubWidth*7 + SubSparse] = -1;
    Timeline stale;
    REQUIRE(stale.build(t, layers, 0, tick, &sub) && !stale.parts && stale.sync == plain.sync);
    // Too few sub-marks: no parts.
    sub.resize(10);
    Timeline shortened;
    REQUIRE(shortened.build(t, layers, 0, tick, &sub) && !shortened.parts);
}

// DS4_MULTI_PIPE: runs, the most even conversation boundary, each half's first snapshot; DS4_MULTI_GRAPHS' parse and
// recurrence table
static void multi_test() {
    REQUIRE(lp::runs(0, nullptr) == 0 && lp::runs(5, nullptr) == 1);
    int one[] = {3, 3, 3, 3};
    REQUIRE(lp::runs(4, one) == 1 && lp::cut_multi(4, one) == 0 && lp::cut_multi(4, nullptr) == 0);
    int two[] = {1, 1, 1, 0, 0};
    REQUIRE(lp::runs(5, two) == 2 && lp::cut_multi(5, two) == 3 && lp::cut(5, two) == 3);
    // four conversations of 4 rows: the middle boundary
    int four[16];
    for (int t = 0; t < 16; ++t) four[t] = t / 4;
    REQUIRE(lp::runs(16, four) == 4 && lp::cut(16, four) == 0 && lp::cut_multi(16, four) == 8);
    auto a = lp::half(16, four, 8, 0), b = lp::half(16, four, 8, 1);
    REQUIRE(a.row == 0 && a.n == 8 && a.snapshot == 0 && !a.continuation);
    REQUIRE(b.row == 8 && b.n == 8 && b.snapshot == 2 && !b.continuation);
    REQUIRE(lp::runs(b.n, four + b.row) == 2);
    // 1 + 5 + 2 rows: the boundary at 6 (6 against 2) is more even than the one at 1 (1 against 7)
    int three[] = {7, 2, 2, 2, 2, 2, 5, 5};
    REQUIRE(lp::runs(8, three) == 3 && lp::cut_multi(8, three) == 6);
    b = lp::half(8, three, 6, 1);
    REQUIRE(b.snapshot == 2 && !b.continuation && b.n == 2);
    // a tie keeps the earlier boundary
    int tie[] = {0, 1, 1, 2};
    REQUIRE(lp::cut_multi(4, tie) == 1 || lp::cut_multi(4, tie) == 3);
    REQUIRE(lp::cut_multi(4, tie) == 1);
    // every split of every 2..4 conversation layout: whole conversations each side, the second half's first snapshot
    // is its first run's index
    std::mt19937 rng(7);
    for (int it = 0; it < 2000; ++it) {
        const int nconv = 2 + (int) (rng() % 3);
        int seq[16], rows = 0;
        for (int c = 0; c < nconv && rows < 16; ++c) {
            const int n = 1 + (int) (rng() % 4);
            for (int j = 0; j < n && rows < 16; ++j) seq[rows++] = 10 + c;
        }
        const int cut = lp::cut_multi(rows, seq);
        if (lp::runs(rows, seq) < 2) {
            REQUIRE(cut == 0);
            continue;
        }
        REQUIRE(cut > 0 && cut < rows && seq[cut] != seq[cut - 1]);
        const auto h = lp::half(rows, seq, cut, 1);
        REQUIRE(h.snapshot == lp::runs(cut, seq) && !h.continuation);
        for (int i = 1; i < rows; ++i)   // no boundary is more even
            if (seq[i] != seq[i - 1]) REQUIRE(std::abs(2 * i - rows) >= std::abs(2 * cut - rows));
    }
    namespace mg = ds4_multi_graphs;
    REQUIRE(mg::parse(nullptr) == -1 && mg::parse("") == -1 && mg::parse("3") == -1 && mg::parse("1x") == -1);
    REQUIRE(mg::parse("0") == 0 && mg::parse("1\n") == 1 && mg::parse("2 \r\n") == 2);
    mg::Seen seen;
    auto key = [](int rows, int split) {
        lp::GraphKey k{rows, split, 0, 0, 1, true, true, 1, {}};
        k.layer(4, 64, 64 + split, true);
        return k;
    };
    REQUIRE(!seen.visit(key(8, 4)) && !seen.visit(key(8, 4)) && seen.visit(key(8, 4)) && seen.visit(key(8, 4)));
    REQUIRE(!seen.visit(key(9, 4)));
    // kRecent other shapes, each once, push it out: it starts again; clear() forgets all
    seen.clear();
    for (int i = 0; i < 3; ++i) seen.visit(key(8, 4));
    for (int i = 0; i < mg::Seen::kRecent; ++i) REQUIRE(!seen.visit(key(10 + i / 8, 1 + i % 8)));
    REQUIRE(!seen.visit(key(8, 4)));
    REQUIRE(!seen.visit(key(8, 4)) && seen.visit(key(8, 4)));
    seen.clear();
    REQUIRE(!seen.visit(key(8, 4)));
}

int main() {
    split_replies();
    multi_test();
    trace_test();
    trace_parts_test();
    adaptive();
    graph_keys();
    for (int n : {1, 2, 40, 64}) {
        graph_generations(n, 61);
        graph_generations(n, ~7u);
    }
    REQUIRE(lp::cut(1, nullptr) == 0);
    int three[] = {1, 2, 3};
    REQUIRE(lp::cut(3, three) == 0);
    for (int rows = 2; rows <= 16; ++rows) {
        for (int boundary = 0; boundary < rows; ++boundary) {
            int seq[16] = {};
            for (int t = 0; t < rows; ++t) seq[t] = boundary && t >= boundary ? 0 : 1;
            const int cut = lp::cut(rows, seq);
            REQUIRE(cut == (boundary ? boundary : lp::cut(rows, nullptr)));
            const auto a = lp::half(rows, seq, cut, 0), b = lp::half(rows, seq, cut, 1);
            REQUIRE(a.n && b.n && !a.row && b.row == a.n && a.n + b.n == rows);
            REQUIRE(!a.snapshot && !a.continuation);
            REQUIRE(b.snapshot == !!boundary && b.continuation == !boundary);
        }
    }
    for (int n : {1, 2, 40, 64}) schedule(n);
    for (int fail = 0; fail < 160; ++fail) {
        int calls = 0;
        auto event = [&](int, int) { return calls++ != fail; };
        REQUIRE(!lp::run(40, event, event));
        REQUIRE(calls == fail + 1);
    }
    std::mt19937 rng(1701);
    for (int n = 0; n < 1000; ++n) {
        std::vector<std::pair<int, int>> sorted;
        int left[8] = {}, right[8] = {};
        const int boundary = 1 + (int)(rng() % 15);
        for (int t = 0; t < 16; ++t)
            for (int e = 0; e < 8; ++e)
                if (n && rng() % 3) {
                    sorted.emplace_back(e, 8 * t + e);
                    ++(t < boundary ? left : right)[e];
                }
        std::sort(sorted.begin(), sorted.end());
        lp::Sharing s;
        s.add(sorted, boundary * 8, 8);
        int shared = 0, distinct = 0, entries = 0, split = 0;
        for (int e = 0; e < 8; ++e) {
            shared += left[e] && right[e];
            distinct += left[e] || right[e];
            entries += (left[e] + right[e] + 7) / 8;
            split += (left[e] + 7) / 8 + (right[e] + 7) / 8;
        }
        REQUIRE(s.requests == 1 && s.picks == (long long) sorted.size());
        REQUIRE(s.shared == shared && s.distinct == distinct);
        REQUIRE(s.entries == entries && s.split_entries == split);
    }
}
