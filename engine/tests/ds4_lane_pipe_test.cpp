#include "ds4_adaptive.hpp"
#include "ds4_lane_pipe.hpp"
#include "ds4_multi_graphs.hpp"
#include "ds4_step_trace.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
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

// The two streams must present the same sequence of collectives as run().
// A rank waiting on a different generation can deadlock the other GPU.
static void overlapped(int layers) {
    std::vector<int> reference, actual;
    auto attention = [&](int l, int b) { reference.push_back(4*l + 2*b); return true; };
    auto moe = [&](int l, int b) { reference.push_back(4*l + 2*b + 1); return true; };
    REQUIRE(lp::run(layers, attention, moe));
    int posted[2] = {-1,-1}, combined[2] = {-1,-1}, reduced[2] = {-1,-1}, joined[2] = {-1,-1};
    int ring[64] = {}, handoff = -1;
    auto launch = [&](int l, int b, bool prev) {
        REQUIRE(joined[b] == l-1 && posted[b] == l-1 && handoff == -1);
        const int id = 2*l+b;
        REQUIRE(prev == (id != 0));
        if (prev) {
            REQUIRE(combined[1-b] == (id-1)/2);
            handoff = id-1;
        }
        REQUIRE(!ring[(61+id)%64]);
        ring[(61+id)%64] = id+1;
        actual.push_back(2*id);
        posted[b] = l;
        return true;
    };
    auto combine = [&](int l, int b) {
        REQUIRE(handoff == -1 && posted[b] == l && combined[b] == l-1);
        const int id = 2*l+b;
        REQUIRE(ring[(61+id)%64] == id+1);
        combined[b] = l;
        return true;
    };
    auto reduce = [&](int l, int b, bool wait) {
        const int id = 2*l+b;
        REQUIRE(wait ? handoff == id : id == 2*layers-1);
        REQUIRE(combined[b] == l && reduced[b] == l-1);
        handoff = -1;
        actual.push_back(2*id+1);
        reduced[b] = l;
        return true;
    };
    auto join = [&](int l, int b) {
        REQUIRE(reduced[b] == l && joined[b] == l-1);
        ring[(61+2*l+b)%64] = 0;
        joined[b] = l;
        return true;
    };
    REQUIRE(lp::run_overlapped(layers, launch, combine, reduce, join));
    REQUIRE(actual == reference && joined[0] == layers-1 && joined[1] == layers-1);
    for (int fail = 0; fail < 8*layers; ++fail) {
        int calls = 0;
        auto event = [&](int, int, bool = false) { return calls++ != fail; };
        REQUIRE(!lp::run_overlapped(layers, event, event, event, event));
        REQUIRE(calls == fail+1);
    }
}

// MAYA_DS4_FRONT_SIDE: a side's next attention front is offered right after
// its reduction is queued and before its next post. Every (layer, side) gets
// exactly one offer except both sides' first layer, and the collective order
// does not change.
static void overlapped_front(int layers) {
    std::vector<int> reference, actual;
    auto attention = [&](int l, int b) { reference.push_back(4*l + 2*b); return true; };
    auto moe = [&](int l, int b) { reference.push_back(4*l + 2*b + 1); return true; };
    REQUIRE(lp::run(layers, attention, moe));
    int posted[2] = {-1,-1}, reduced[2] = {-1,-1}, joined[2] = {-1,-1}, fronted[2] = {0,0};
    std::vector<int> offers(2 * layers, 0);
    auto launch = [&](int l, int b, bool) {
        // The front of this post, if any, was offered before it.
        REQUIRE(l == 0 || fronted[b] == l);
        actual.push_back(2*(2*l+b));
        posted[b] = l;
        return true;
    };
    auto combine = [&](int, int) { return true; };
    auto reduce = [&](int l, int b, bool) {
        actual.push_back(2*(2*l+b)+1);
        reduced[b] = l;
        return true;
    };
    auto join = [&](int l, int b) {
        joined[b] = l;
        return true;
    };
    auto front = [&](int l, int b) {
        REQUIRE(l >= 1 && l < layers && reduced[b] == l-1 && posted[b] == l-1 && joined[b] <= l-2);
        ++offers[2*l+b];
        fronted[b] = l;
        return true;
    };
    REQUIRE(lp::run_overlapped(layers, launch, combine, reduce, join, front));
    REQUIRE(actual == reference);
    for (int l = 0; l < layers; ++l)
        for (int b = 0; b < 2; ++b) REQUIRE(offers[2*l+b] == (l ? 1 : 0));
    // A refused front stops the traversal like any other step.
    int calls = 0;
    auto refuse = [&](int l, int b) { fronted[b] = l; return ++calls < 2; };
    posted[0] = posted[1] = reduced[0] = reduced[1] = joined[0] = joined[1] = -1;
    fronted[0] = fronted[1] = 0;
    if (layers > 1) REQUIRE(!lp::run_overlapped(layers, launch, combine, reduce, join, refuse));
}

// MAYA_DS4_HALF_SHARE_STATS: distinct experts per half and those both halves use.
static void half_share() {
    lp::HalfShare h;
    lp::HalfShare::Layer layer;
    auto vram = [](int e) { return e % 2 == 0; };
    const int k = 2, stride = 3;
    const int a[] = {4, 5, -1, 4, 7, -1};    // rows {4,5}, {4,7}: VRAM 4; CPU 5, 7
    const int b[] = {7, 8, -1, 9, 4, -1};    // rows {7,8}, {9,4}: VRAM 8, 4; CPU 7, 9
    h.add(layer, false, 10, 16, 2, k, a, stride, vram);
    h.add(layer, true, 12, 16, 2, k, b, stride, vram);   // not the request right after: ignored
    REQUIRE(h.pairs == 0);
    h.add(layer, false, 20, 16, 2, k, a, stride, vram);
    h.add(layer, true, 21, 16, 2, k, b, stride, vram);
    REQUIRE(h.pairs == 1 && h.vram[0] == 1 && h.cpu[0] == 2 && h.vram[1] == 2 && h.cpu[1] == 2);
    REQUIRE(h.vram_both == 1 && h.cpu_both == 1);
    h.add(layer, true, 22, 16, 2, k, b, stride, vram);   // a second half without a first: ignored
    REQUIRE(h.pairs == 1);
}

static void balance_three() {
    // Enumerate all positive triples that fit in a verification window.
    for (int a = 1; a <= 14; ++a) for (int b = 1; a+b <= 15; ++b) for (int c = 1; a+b+c <= 16; ++c) {
        const int original[] = {a,b,c}, rows = a+b+c;
        const int ids[] = {7,1,4};
        for (int n : {2,3}) for (bool enabled : {false,true}) {
            int lengths[] = {a,b,c}, slots[] = {7,1,4}, seq[16];
            const int* ptr[] = {ids,ids+1,ids+2};
            lp::VerifyOrder layout(enabled, n, slots, ptr, lengths);
            REQUIRE(layout.swapped == (enabled && n == 3 && b > a && b > c));
            for (int j = 0, t = 0; j < 3; ++j) {
                const int r = layout.run(j);
                REQUIRE(slots[r] == ids[j] && *ptr[r] == ids[j] && lengths[r] == original[j]);
                for (int q = 0; q < lengths[j]; ++q) seq[t++] = slots[j];
            }
            if (!enabled || n != 3) continue;
            const int split = lp::cut_multi(rows, seq);
            for (int width : original) REQUIRE(std::abs(rows-2*split) <= std::abs(rows-2*width));
            const auto right = lp::half(rows, seq, split, 1);
            REQUIRE(!right.continuation && right.snapshot == (split == lengths[0] ? 1 : 2));
        }
    }
}

static void tp_balance() {
    for (const char* v : {"", "0", "32", "-1", "99", "2x", " 3"}) REQUIRE(lp::balance_mode(v) == 0);
    REQUIRE(lp::balance_mode(nullptr) == 0);
    REQUIRE(lp::balance_mode("1") == 1 && lp::balance_mode("2 \r\n") == 2 && lp::balance_mode("3") == 3);
    REQUIRE(lp::balance_mode("4") == 4 && lp::balance_mode("5") == 5 && lp::balance_mode("8") == 8 &&
            lp::balance_mode("15") == 15 && lp::balance_mode("21") == 21 && lp::balance_mode("31") == 31);
    for (int mode = 0; mode <= 31; ++mode) {
        for (bool split : {false, true}) for (bool same : {false, true}) {
            unsigned next = 61;
            int ring[64] = {};
            auto post = [&](int layer, int side) {
                const unsigned seq = layer % 11 == 0 ? 0 : next++;
                const bool a = lp::publishes(mode, split, 0, seq, same);
                const bool b = lp::publishes(mode, split, 1, seq, same);
                REQUIRE(int(a) + int(b) == int(seq != 0));
                const bool ca = lp::consumes(mode, split, 0, layer, seq);
                const bool cb = lp::consumes(mode, split, 1, layer, seq);
                REQUIRE(int(ca) + int(cb) == int(seq != 0));
                if (seq) {
                    const bool active = split || ((mode & lp::UnsplitPeer) != 0);
                    REQUIRE(b == (active && same && ((mode & lp::PeerPublish) != 0)));
                    const bool want_cb = active && ((mode & lp::AltConsume) ? ((layer & 1) != 0)
                                                                            : ((mode & lp::PeerConsume) != 0));
                    REQUIRE(cb == want_cb);
                    REQUIRE(!ring[seq % 64]);
                    ring[seq % 64] = 2 * layer + side + 1;
                }
                return true;
            };
            unsigned consume = next;
            auto finish = [&](int layer, int side) {
                if (layer % 11 == 0) return true;
                int& slot = ring[consume++ % 64];
                REQUIRE(slot == 2 * layer + side + 1);
                slot = 0;
                return true;
            };
            REQUIRE(lp::run(40, post, finish));
            REQUIRE(next == consume && next > 128);
        }
        for (int flags = 0; flags < 16; ++flags) {
            const bool enabled = lp::kv_side(mode, flags & 1, flags & 2, flags & 4, flags & 8);
            REQUIRE(enabled == (((mode & lp::KvSide) != 0) && flags == 8));
        }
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

// Let every early combine complete immediately, the maximum overlap of live
// outputs. Alternate mailbox and inline layers so B(l) must survive A(l+1)
// and an inline B(l) must not clobber A(l+1). Compare to serial finish.
static void early_combine_test() {
    for (int rows = 2; rows <= 16; ++rows) for (int cut = 1; cut < rows; ++cut) {
        float out[16] = {};
        auto sum = [](int l, int r) {
            const float gpu = std::fma(0.13f, float(16*l+r), -42.1f);
            // (r+1)/16 is exact for every row, so contracting the multiply with
            // the following add in just one inlined copy cannot change the bits.
            const float cpu = l % 3 ? 0.0625f * (r+1) : 0.0f;
            return (gpu + cpu) + 1.7f;
        };
        auto combine = [&](int l, int side) {
            auto h = lp::half(rows, nullptr, cut, side);
            for (int i = 0; i < h.n; ++i)
                out[lp::output_row(cut, side) + i] = sum(l, h.row+i);
        };
        auto post = [&](int l, int side) {
            if (l % 3) combine(l, side);
            return true;
        };
        auto finish = [&](int l, int side) {
            if (!(l % 3)) combine(l, side);
            auto h = lp::half(rows, nullptr, cut, side);
            for (int i = 0; i < h.n; ++i) {
                const float expected = sum(l, h.row+i);
                float& actual = out[h.row+i];
                REQUIRE(std::memcmp(&actual, &expected, sizeof(float)) == 0);
                actual = 0;  // an in-place collective may overwrite every output
            }
            return true;
        };
        REQUIRE(lp::run(40, post, finish));
    }
}

static void slot_rates() {
    using W = ds4_trace::SlotWindows;
    W w;
    std::vector<W::Counts> samples;
    auto add = [&](int t, W::Counts c) { w.sample(t, c, [&](W::Counts x) { samples.push_back(x); }); };
    add(0, {1});
    add(6000, {200, 1});
    add(11000, {401, 200, 1});   // new output belongs to the next interval
    add(15999, {601, 421, 177});
    add(26000, {610, 424, 180}); // two full intervals with no new output
    add(27000, {612, 0, 183});
    add(28000, {614, 1, 200});   // reuse after cancellation
    add(32000, {815, 203, 403});
    add(33000, {});
    REQUIRE(samples.size() == 5);
    REQUIRE(samples[0][0] == 0 && samples[0][1] == 0 && samples[0][2] == -1);
    REQUIRE(samples[1][0] == 200 && samples[1][1] == 221 && samples[1][2] == 176);
    for (int i = 2; i < 4; ++i) REQUIRE(!samples[i][0] && !samples[i][1] && !samples[i][2]);
    REQUIRE(samples[4][0] == 201 && samples[4][1] == 202 && samples[4][2] == 203);
}

static void path_test() {
    using namespace ds4_trace;
    REQUIRE(Path::check());
    REQUIRE(Residency::check());
    REQUIRE(BlockEstimate::check());
    Path p;
    p.layers = 1;
    p.halves.resize(2);
    auto& a = p.halves[0];
    a.seq = 1;
    a.publisher = 1;
    a.seen = 9;
    a.answered = 17;
    for (int r = 0; r < 2; ++r) {
        auto& c = a.card[r];
        c.consumes = r == 1;
        c.at[ArBegin] = 4 + r;
        c.at[ArEnd] = 7;
        c.at[Experts] = 8;
        c.at[Posted] = 11;
        c.at[Ready] = r ? 17 : 11;
        c.at[Combined] = c.at[Ready] + 1;
        c.at[Reduced] = p.end[r] = 21;
    }
    REQUIRE(p.saving(Path::Nothing) == 0);
    REQUIRE(p.saving(Path::Cpu) == 6);  // peer waits in AR over the same six
    REQUIRE(p.saving(Path::Exchange) == 5);
    a.self = true;  // GPU already answered, the host reply is irrelevant
    REQUIRE(p.saving(Path::Cpu) == 0 && p.saving(Path::Exchange) == 5);
    a.self = false;
    REQUIRE(p.saving(Path::Engram) == 0);
    a.card[0].at[Combined] = 17;
    REQUIRE(p.saving(Path::Cpu) == 1);  // peer still busy
    a.card[0].at[Combined] = 12;
    a.card[1].eg_end = 3;
    REQUIRE(p.saving(Path::Engram) == 1);  // other rank arrives at four
    a.card[1].at[Post] = 3;
    REQUIRE(p.saving(Path::Engram) == 0);  // entirely hidden
    p.submitted = 20;
    REQUIRE(p.saving(Path::Cpu) == 1);
    p.submitted = 0;

    // Both halves published before either finish. B queues behind A,
    // so saving both attention reductions advances its reply by only one.
    p.split = true;
    for (int b = 0; b < 2; ++b) {
        auto& h = p.halves[b];
        h.seq = b+1;
        h.publisher = 0;
        h.previous_free = b ? 12 : 0;
        h.seen = b ? 12 : 2;
        h.answered = b ? 18 : 12;
        for (int r = 0; r < 2; ++r) {
            auto& c = h.card[r];
            c = {};
            c.consumes = r == 1;
            c.at[ArBegin] = 1 + 3*b;
            c.at[ArEnd] = c.at[Experts] = 2 + 3*b;
            c.at[Finish] = 8 + 8*b;
            c.at[Ready] = r ? h.answered : c.at[Finish];
            c.at[Combined] = c.at[Ready] + 1;
            c.at[Reduced] = 15 + 6*b;
        }
    }
    REQUIRE(p.saving(Path::Nothing) == 0);
    REQUIRE(p.saving(Path::Cpu) == 6);
    REQUIRE(p.saving(Path::Exchange) == 3);
    p.halves[1].card[1].submit[Finish] = 16;
    REQUIRE(p.saving(Path::Cpu) == 2);
}

static void trace_test() {
    using namespace ds4_trace;
    REQUIRE(check_slots());
    REQUIRE(RoundTimes::check());
    REQUIRE(interval(nullptr) == 0 && interval("0") == 0 && interval("-1") == 0);
    REQUIRE(interval("64\n") == 64 && interval("12x") == 0 && interval("1000001") == 0);
    {   // No second half. Ignore unused marks, even after a split trace.
        std::vector<double> one(4 + 4*Width, -1);
        int tick = 0;
        one[0] = tick++;
        one[1] = tick++;
        for (int l = 0; l < 2; ++l)
            for (auto k : {Post, ArBegin, ArEnd, Route, Experts, Posted, Ready, Combined, Reduced, Finish, Done})
                one[2 + 2*l*Width + k] = tick++;
        one[one.size()-2] = tick++;
        one.back() = tick;
        Timeline solo;
        REQUIRE(solo.build(one, 2, 0, tick, nullptr, true));
        REQUIRE(solo.sync[Wait] == 4 && solo.sync[Combine] == 2 && solo.sync[Tp] == 4);
        REQUIRE(solo.sync[Attention] == 4 && solo.sync[Vram] == 2 && solo.sync[Outside] == 0);
        Timeline ranks[2] = {{}, solo};
        DeviceTimes device;
        REQUIRE(device.mean(1) == 0);
        device.add(ranks);
        ranks[1].full[Wait] = 6;
        device.add(ranks);
        REQUIRE(device.samples == 2 && device.mean(device.wait[0]) == 0 && device.mean(device.wait[1]) == 5);
        one[2 + Ready] = 0;
        REQUIRE(!Timeline{}.build(one, 2, 0, tick, nullptr, true));
    }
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
    REQUIRE(ready_time(NoWait, 5, 99) == 5);
    REQUIRE(ready_time(SideWait, 5, 7) == 7);
    REQUIRE(ready_time(InlineWait, 5, 4) == 4);
    for (auto k : {SplitWait, SplitLocal}) {
        for (auto mark : {Ready, Combined, Reduced}) {
            REQUIRE(finish_time(k, mark, 5, 3) == 5);
            REQUIRE(finish_time(k, mark, 5, 8) == (k == SplitLocal && mark == Ready ? 5 : 8));
        }
    }
    t[2+Ready] = ready_time(SideWait, t[2+Finish], t[2+Posted]);
    Timeline hidden;
    REQUIRE(hidden.build(t, 40, 0, tick));
    REQUIRE(hidden.full[Wait] == 79 && hidden.full[Combine] == 81);
    REQUIRE(hidden.full[Tp] == a.full[Tp]);
    for (auto mark : {Ready, Combined, Reduced})
        t[2+mark] = finish_time(SplitWait, mark, t[2+Finish], t[2+Posted]);
    Timeline early;
    REQUIRE(early.build(t, 40, 0, tick));
    REQUIRE(early.full[Wait] == 79 && early.full[Combine] == 79 && early.full[Tp] == 159);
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

static void solo_graph_reuse() {
    namespace mg = ds4_multi_graphs;
    mg::SoloReuse history;
    const auto shape = [](int pos) {
        lp::GraphKey key{8, 4, 0, 0, 0, false, true, 1, {}};
        key.layer(4, pos, pos + 4, true);
        key.layer(64, pos, pos + 4, false);
        return key;
    };
    const auto a = shape(60), b = shape(64);
    REQUIRE(!(a == b));
    struct Bucket { lp::GraphKey key; std::vector<int> mem; uint64_t used = 0; };
    std::vector<Bucket> pool{{a, {1}}, {b, {1}}, {a, {1}}};
    const auto spare = [&](const Bucket* active) { return history.spare(pool, a.tune, active); };
    REQUIRE(!spare(nullptr));   // every key is current
    pool[0].key.split = 0;
    ++pool[0].key.tune;
    REQUIRE(!spare(nullptr));   // an ordinary bucket uses its own key
    ++pool[1].key.tune;
    REQUIRE(!spare(&pool[1]));  // pinned
    REQUIRE(spare(nullptr) == &pool[1]);
    pool[2].mem.clear();
    REQUIRE(spare(nullptr) == &pool[2]);   // empty beats stale
    auto wide = a;
    wide.rows = 6;
    wide.split = 3;
    REQUIRE(history.capture(wide, false, true));
    REQUIRE(history.capture(a, false, false));
    REQUIRE(!history.capture(a, false, true));
    REQUIRE(!history.capture(b, false, true));
    REQUIRE(history.capture(a, true, true));
    std::vector<Bucket> live{{wide, {1}, 2}, {b, {1}, 5}, {a, {1}, 4}};
    const Bucket* pinned = nullptr;
    REQUIRE(history.victim(live, 6, pinned) == &live[2]);
    pinned = &live[2];
    REQUIRE(history.victim(live, 6, pinned) == &live[1]);
    REQUIRE(!history.victim(live, 18, pinned));
    live[1].key.multi = true;
    REQUIRE(!history.victim(live, 6, pinned));
    live[1].used = 1;
    REQUIRE(!history.victim(live, 6, pinned));
    history.clear();
    REQUIRE(history.admit(a, false));   // free bucket
    REQUIRE(!history.admit(a, true));   // full, first encounter
    auto multi = a;
    multi.multi = true;
    REQUIRE(history.admit(multi, true));
    REQUIRE(!history.admit(b, true));   // same width but a different compressor phase
    REQUIRE(history.admit(a, true));
    REQUIRE(!history.admit(a, true));   // a later eviction requires a fresh pair
    auto tuned = a;
    ++tuned.tune;
    REQUIRE(!history.admit(tuned, true));
    history.clear();
    REQUIRE(!history.admit(a, true));
    for (unsigned i = 0; i < mg::SoloReuse::kRecent; ++i) {
        auto rare = b;
        rare.tune += i;
        REQUIRE(!history.admit(rare, true));
    }
    REQUIRE(!history.admit(a, true));   // aged out
    REQUIRE(history.admit(a, true));
    // Check wraparound and admission against a FIFO of misses, consuming
    // both occurrences when a key is promoted.
    history.clear();
    std::vector<int> fifo;
    std::mt19937 rng(4242);
    for (int i = 0; i < 5000; ++i) {
        auto key = a;
        const int id = int(rng() % 21);
        key.tune = (uint32_t) id;
        const auto it = std::find(fifo.begin(), fifo.end(), id);
        const bool repeat = it != fifo.end();
        if (repeat) *it = -1;
        fifo.push_back(repeat ? -1 : id);
        if (fifo.size() > mg::SoloReuse::kRecent) fifo.erase(fifo.begin());
        REQUIRE(history.admit(key, true) == repeat);
    }
}

// Wave 16 pipe_unsplit_v2=2 gating & UnsplitPeer parity symmetry:
// - 2-user multi steps (runs == 2) unsplit cleanly, while 3-user steps (runs == 3) stay split
//   even when trimmed to T <= 10 (avoiding pipe_min_t=11's 3-user regression).
// - UnsplitPeer forces unsplit multi windows onto the exact same tp_balance publisher & consumer
//   rank as split windows (preserving FP32 reduction associativity across split vs unsplit).
#define DS4_PIPE_POLICY_ONLY
#include "w15/pipe.inc"
#undef DS4_PIPE_POLICY_ONLY

#define DS4_DRAFT_POLICY_ONLY
#include "w15/draft.inc"
#undef DS4_DRAFT_POLICY_ONLY

static void asymmetric_draft_test() {
    int keep[] = {5, 4, 1}, room[] = {11, 16, 16};
    float product[] = {.65f, .98f, .99f};
    REQUIRE(draft_winner(2, 5, 16, keep, room, product) == 0);   // exactly 16 rows
    REQUIRE(draft_winner(3, 5, 16, keep, room, product) == -1);
    keep[1] = 5;
    REQUIRE(draft_winner(2, 5, 16, keep, room, product) == -1);
    keep[0] = 2;
    REQUIRE(draft_winner(3, 5, 16, keep, room, product) == 1);
    room[1] = 10;
    REQUIRE(draft_winner(3, 5, 16, keep, room, product) == -1);
    room[1] = 11;
    product[1] = .649f;
    REQUIRE(draft_winner(3, 5, 16, keep, room, product) == -1);
}

static void unsplit_v2_policy_test() {
    auto cut_for_v2 = [](int rows, const int* seq, int mode) {
        if (pipe_unsplit_window(rows, seq, mode)) return 0;
        const int c = lp::cut(rows, seq);
        if (c || !seq) return c;
        return lp::runs(rows, seq) > 2 ? lp::cut_multi(rows, seq) : 0;
    };
    // All 2-user shapes (T = 2..16): mode 2 unsplits every one; mode 1 stays split.
    for (int a = 1; a <= 15; ++a)
        for (int b = 1; a + b <= 16; ++b) {
            int seq[16];
            for (int t = 0; t < a; ++t) seq[t] = 1;
            for (int t = 0; t < b; ++t) seq[a + t] = 2;
            REQUIRE(lp::runs(a + b, seq) == 2);
            REQUIRE(cut_for_v2(a + b, seq, 1) == a);
            REQUIRE(cut_for_v2(a + b, seq, 2) == 0);
            REQUIRE(cut_for_v2(a + b, seq, 3) == 0);
        }
    // All 3-user shapes (including trimmed T = 3..10): mode 2 keeps EVERY one split!
    for (int a = 1; a <= 14; ++a)
        for (int b = 1; a + b <= 15; ++b)
            for (int c = 1; a + b + c <= 16; ++c) {
                int seq[16];
                for (int t = 0; t < a; ++t) seq[t] = 1;
                for (int t = 0; t < b; ++t) seq[a + t] = 2;
                for (int t = 0; t < c; ++t) seq[a + b + t] = 3;
                const int rows = a + b + c;
                REQUIRE(lp::runs(rows, seq) == 3);
                REQUIRE(cut_for_v2(rows, seq, 3) == 0);
                const int split = cut_for_v2(rows, seq, 2);
                REQUIRE(split == lp::cut_multi(rows, seq) && split > 0 && split < rows);
            }
    const int four[17] = {0, 1, 2, 3};
    REQUIRE(!pipe_unsplit_window(4, four, 3));
    REQUIRE(!pipe_unsplit_window(17, four, 3));
    REQUIRE(!pipe_unsplit_window(11, nullptr, 3));
    // Solo (seq == nullptr): unaffected by mode 2.
    for (int rows = 2; rows <= 16; ++rows) REQUIRE(cut_for_v2(rows, nullptr, 2) == lp::cut(rows, nullptr));
    // UnsplitPeer rank parity with split across all tp_balance modes.
    for (int tb = 0; tb <= 31; ++tb) {
        const int tb_unsplit = tb ? (tb | lp::UnsplitPeer) : 0;
        for (int mi = 0; mi < 2; ++mi)
            for (int layer : {0, 1, 2, 39})
                for (bool same : {false, true}) {
                    REQUIRE(lp::consumes(tb_unsplit, false, mi, layer, 1u) == lp::consumes(tb, true, mi, layer, 1u));
                    REQUIRE(lp::publishes(tb_unsplit, false, mi, 1u, same) == lp::publishes(tb, true, mi, 1u, same));
                    REQUIRE(!lp::consumes(tb_unsplit, false, mi, layer, 0u));
                    REQUIRE(!lp::publishes(tb_unsplit, false, mi, 0u, same));
                }
    }
}

static void generations() {
    using namespace ds4_progress;
    for (uint64_t boundary : {lane_period, uint64_t(1) << 32, 2 * lane_period}) {
        for (uint64_t gen = boundary - 16; gen <= boundary + 16; ++gen) {
            const unsigned seq = wire(gen);
            REQUIRE(seq && seq % 256 == gen % 256);
            REQUIRE(seq == (wire(gen - 1) == lane_period ? 1u : wire(gen - 1) + 1u));
            REQUIRE(lp::publishes(0, false, 0, seq, false));
            REQUIRE(lp::consumes(0, false, 0, 0, seq));
        }
    }
    const uint64_t issued = lane_period + 1;
    std::atomic<uint64_t> service{issued - 1};
    std::atomic<bool> response_ready{false}, resume{false};
    int heat = 0;
    std::thread worker([&] {
        response_ready.store(true);
        while (!resume.load()) std::this_thread::yield();
        heat = 42;
        service.store(issued, std::memory_order_release);
    });
    while (!response_ready.load()) std::this_thread::yield();
    REQUIRE(!retired(service, issued));
    resume.store(true);
    while (!retired(service, issued)) std::this_thread::yield();
    REQUIRE(heat == 42);
    worker.join();
}

int main() {
    generations();
    slot_rates();
    balance_three();
    unsplit_v2_policy_test();
    asymmetric_draft_test();
    for (int n : {0, 1, 2, 40, 64}) overlapped(n);
    for (int n : {0, 1, 2, 3, 40}) overlapped_front(n);
    half_share();
    early_combine_test();
    multi_test();
    path_test();
    trace_test();
    trace_parts_test();
    adaptive();
    tp_balance();
    graph_keys();
    solo_graph_reuse();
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
