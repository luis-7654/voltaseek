// Which experts the prompt path's room takes, and that a prompt gets it back clean while threads still copy.
#include "../src/ds4/ds4_room.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <set>
#include <thread>

static int fails = 0;
#define EXPECT(x) do { if (!(x)) { std::printf("line %d: %s\n", __LINE__, #x); ++fails; } } while (0)

using namespace ds4_room;

static void packing() {
    // layers below 2 give GPU 0 one third, the others two thirds; layer 3's experts are twice as large
    const auto size = [](int layer, int m) -> size_t {
        const size_t u = layer == 3 ? 512 : 256;
        return (layer < 2) == (m == 0) ? u : 2 * u;
    };
    std::vector<Want> w;
    for (int l = 0; l < 4; ++l)
        for (int e = 0; e < 40; ++e) w.push_back({float((e * 7 + l * 3) % 41), l, e});
    const size_t room[2] = {256 * 40, 256 * 33};
    const auto p = pack(w, room, size);
    size_t used[2] = {0, 0};
    std::set<std::pair<int, int>> seen;
    double last = 1e9;
    for (const Put& x : p) {
        EXPECT(seen.insert({x.layer, x.expert}).second);
        for (int m = 0; m < 2; ++m) {
            EXPECT(x.at[m] == used[m]);   // (packed: no gap, no overlap)
            used[m] += size(x.layer, m);
        }
        const double worth = double((x.expert * 7 + x.layer * 3) % 41) / double(size(x.layer, 0) + size(x.layer, 1));
        EXPECT(worth <= last);
        last = worth;
    }
    EXPECT(used[0] <= room[0] && used[1] <= room[1]);
    EXPECT(room[0] - used[0] < 512 || room[1] - used[1] < 512);   // (one of the two is full)
    const size_t none[2] = {0, 4096};
    EXPECT(pack(w, none, size).empty());
    EXPECT(pack({}, room, size).empty());
    // the same candidates in another order give the same plan
    std::vector<Want> r(w.rbegin(), w.rend());
    const auto q = pack(r, room, size);
    EXPECT(q.size() == p.size());
    for (size_t i = 0; i < p.size() && i < q.size(); ++i)
        EXPECT(p[i].layer == q[i].layer && p[i].expert == q[i].expert && p[i].at[0] == q[i].at[0] && p[i].at[1] == q[i].at[1]);
    {
        const size_t main[2] = {512, 768}, ring[2] = {256, 1024};
        auto part = [](int l, int m) -> size_t { return l == 1 && m == 0 ? 0 : 256; };
        std::vector<Want> wants;
        for (int i = 0; i < 80; ++i) wants.push_back({100.f - i, 0, i});
        for (int i = 0; i < 5; ++i) wants.push_back({1.f, 1, i});
        auto plan = pack(wants, main, part, ring);
        EXPECT(plan.size() == 7);
        for (size_t i = 0; i < plan.size(); ++i) {
            EXPECT(plan[i].layer == (i >= 3));
            EXPECT(plan[i].at[1] == i * 256);
            if (i < 3) EXPECT(plan[i].at[0] == i * 256);
        }
        const size_t tiny[2] = {128, 128};
        EXPECT(pack(wants, tiny, part, tiny).empty());
    }
    // DS4_PLACE_COST_W: cost weight prefers higher-cost layer at equal heat and size
    {
        std::vector<Want> cw = {{10.0f, 0, 0, 1.0f}, {10.0f, 1, 0, 1.5f}};
        const auto sz = [](int, int) -> size_t { return 256; };
        const size_t one_slot[2] = {256, 256};
        const auto pc = pack(cw, one_slot, sz);
        EXPECT(pc.size() == 1 && pc[0].layer == 1 && pc[0].expert == 0);
    }
    // Wave 20: top-down packing places hottest experts at highest offsets in room[m] with zero overlap.
    {
        const size_t td_room[2] = {1024, 1024}, td_ring[2] = {512, 512};
        const auto sz = [](int, int) -> size_t { return 256; };
        std::vector<Want> tw = {{10.f, 0, 0}, {9.f, 0, 1}, {8.f, 0, 2}, {7.f, 0, 3}, {6.f, 0, 4}, {5.f, 0, 5}};
        const auto pt = pack(tw, td_room, sz, td_ring, /*top_down=*/true);
        EXPECT(pt.size() == 6);
        EXPECT(pt[0].expert == 0 && pt[0].at[0] == 768 && pt[0].at[1] == 768);
        EXPECT(pt[1].expert == 1 && pt[1].at[0] == 512 && pt[1].at[1] == 512);
        EXPECT(pt[2].expert == 2 && pt[2].at[0] == 256 && pt[2].at[1] == 256);
        EXPECT(pt[3].expert == 3 && pt[3].at[0] == 0 && pt[3].at[1] == 0);
        EXPECT(pt[4].expert == 4 && pt[4].at[0] == 1024 && pt[4].at[1] == 1024);
        EXPECT(pt[5].expert == 5 && pt[5].at[0] == 1280 && pt[5].at[1] == 1280);
    }
}

static void filling() {
    Filler f;
    constexpr size_t N = 400;
    std::vector<std::atomic<int>> copied(N);
    std::atomic<bool> mine{true};   // the room is the filling's; a copy while it is a prompt's is the bug to find
    std::atomic<int> bad{0};
    std::atomic<size_t> refuse{N};
    std::vector<std::thread> th;
    for (int t = 0; t < 3; ++t)
        th.emplace_back([&] {
            size_t i;
            while (f.take(i)) {
                bad += !mine.load();
                std::this_thread::sleep_for(std::chrono::microseconds(20));
                ++copied[i];
                bad += !mine.load();
                f.finish(i, i != refuse.load());
            }
        });
    // one filling to its end
    f.start(N);
    std::set<size_t> got;
    while (!f.complete())
        for (size_t i : f.ready()) EXPECT(got.insert(i).second);
    EXPECT(got.size() == N);
    for (auto& c : copied) EXPECT(c.exchange(0) == 1);
    // prompts that arrive while it runs
    for (int round = 0; round < 60; ++round) {
        f.start(N);
        size_t n = 0;
        for (int k = 0; k < round % 7; ++k) {
            n += f.ready().size();
            std::this_thread::sleep_for(std::chrono::microseconds(50 * (round % 5)));
        }
        f.end();
        mine.store(false);
        EXPECT(f.ready().empty());
        std::this_thread::sleep_for(std::chrono::microseconds(100));
        size_t c = 0;
        for (auto& x : copied) c += (size_t) x.exchange(0);
        EXPECT(n <= c && c <= N);
        mine.store(true);
    }
    // a copy that fails ends the filling, the next one starts afresh
    refuse.store(5);
    f.start(N);
    while (!f.failed()) std::this_thread::yield();
    f.end();
    refuse.store(N);
    for (auto& x : copied) x.store(0);
    f.start(10);
    EXPECT(!f.failed());
    size_t n = 0;
    while (!f.complete()) n += f.ready().size();
    EXPECT(n == 10);
    f.start(0);
    EXPECT(f.complete());
    f.end();
    f.quit();
    for (auto& t : th) t.join();
    EXPECT(bad.load() == 0);
    // Parity stops all workers. Resuming must neither replay old work nor
    // leave the replacement worker stuck on a permanent quit flag.
    f.restart();
    f.start(1);
    std::thread resumed([&] {
        size_t i;
        if (f.take(i)) f.finish(i, true);
    });
    resumed.join();
    EXPECT(f.ready() == std::vector<size_t>{0});
    EXPECT(f.complete());
    f.end();
    f.quit();
}

static void startup() {
    int total[2]{}, first = 0, count = 0;
    for (int l = 0; l < 40; ++l) {
        const std::vector<int> w = l % 2 ? std::vector<int>{5,4} : std::vector<int>{4,5};
        int end = 0;
        for (int m = 0; m < 2; ++m) {
            EXPECT(split_ff(w, 2304, 256, m, first, count));
            EXPECT(first == end && count == 256 * w[m]);
            end += count;
            total[m] += count;
        }
        EXPECT(end == 2304);
    }
    EXPECT(total[0] == 20 * 2304 && total[0] == total[1]);
    EXPECT(!split_ff({1,1}, 2304, 256, 1, first, count));
    EXPECT(!split_ff({0,9}, 2304, 256, 0, first, count));
    EXPECT(!split_ff({1,std::numeric_limits<int>::max()}, 2304, 256, 0, first, count));
    EXPECT(!split_ff({}, 2304, 256, 0, first, count));
    EXPECT(ring_slots_mb(26, 4u << 20, 4) == 4);
    EXPECT(ring_slots_mb(64, 4u << 20, 4) == 16);
    EXPECT(ring_slots_mb(1, 4u << 20, 4) == 4);
    EXPECT(ring_slots_mb((size_t) -1, 256, 2) == 0);
}

int main() {
    startup();
    packing();
    filling();
    std::printf(fails ? "FAILED %d\n" : "ok\n", fails);
    return fails != 0;
}
