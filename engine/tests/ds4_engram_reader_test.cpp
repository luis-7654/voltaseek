// maya-ds4's Engram reader (src/ds4/ds4_engram_io.hpp): a batch read ahead (submit low) waits behind the others - a
// prompt's next part's rows behind the decode's - and every read gives the file's bytes either way.  A file in the
// temp folder, the reader's own threads; no model, no GPU.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../src/ds4/ds4_engram_io.hpp"

#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <future>
#include <memory>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <unistd.h>
#if defined(__linux__)
#include <sys/wait.h>
#endif
#include <vector>

using maya::ds4::EgBatch;
using maya::ds4::EgRead;
using maya::ds4::EgReader;
using maya::ds4::EgRowCache;

namespace {

constexpr uint32_t kRow = 64;
std::vector<uint8_t> data;

void test_row_cache(bool bench) {
#if defined(__linux__)
    char dir[] = "/dev/shm/ds4-rows-XXXXXX";
    if (::mkdtemp(dir)) {
        const std::string path = std::string(dir) + "/cache";
        const auto open_cache = [&](EgRowCache& c, uint64_t model) {
            c.init(5000, 210);
            return c.persist(path.c_str(), model);
        };
        {
            EgRowCache c, other;
            assert(open_cache(c, 42) && !open_cache(other, 42));
            for (size_t i = 0; i < 5100; ++i) std::memset(c.put(i), (int) (i & 255), 210);
        }
        {
            EgRowCache c;
            assert(open_cache(c, 42) && c.size() == 5000 && !c.find(0));
            for (size_t i = 100; i < 5100; ++i) {
                uint8_t expected[210];
                std::memset(expected, (int) (i & 255), 210);
                assert(std::memcmp(c.find(i), expected, sizeof expected) == 0);
            }
        }
        int f = ::open(path.c_str(), O_WRONLY);
        assert(f >= 0 && ::pwrite(f, "x", 1, 4096) == 1);
        ::close(f);
        {
            EgRowCache c;
            assert(open_cache(c, 42) && !c.size());
            std::memset(c.put(1), 19, 210);
        }
        {
            EgRowCache c;
            assert(open_cache(c, 43) && !c.size());
            std::memset(c.put(2), 20, 210);
        }
        const pid_t child = ::fork();
        assert(child >= 0);
        if (!child) {
            EgRowCache c;
            assert(open_cache(c, 43) && c.size() == 1);
            std::memset(c.put(2), 21, 210);
            ::_exit(0);   // no clean stop
        }
        int status = 0;
        assert(::waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
        {
            EgRowCache c;
            assert(open_cache(c, 43) && !c.size());
        }
        assert(::unlink(path.c_str()) == 0 && ::rmdir(dir) == 0);
    }
#endif
    // Cross the legacy first growth boundary, then evict the same rows in both tables.
    {
        const size_t cap = 1500000;
        EgRowCache a, b;
        a.init(cap, 1);
        b.init(cap, 1, true);
        const size_t slots = b.index_slots();
        assert(slots > a.index_slots());
        for (size_t i = 0; i < cap + 128; ++i) {
            *a.put(i) = *b.put(i) = (uint8_t) i;
            if (i % 3 == 0) assert(*a.find(i) == *b.find(i));
        }
        assert(b.index_slots() == slots);
        for (size_t i = 0; i < cap + 128; ++i) {
            const auto* x = a.find(i);
            const auto* y = b.find(i);
            assert(x ? y && *x == *y : !y);
        }
    }
    // 1. Edge cases: cap=0, cap=1, key=0, duplicate put
    {
        EgRowCache c0;
        c0.init(0, 210);
        assert(c0.find(0) == nullptr && c0.put(0) == nullptr && c0.size() == 0);
        EgRowCache c1;
        c1.init(1, 16);
        uint8_t* p0 = c1.put(0);
        assert(p0 != nullptr);
        std::memset(p0, 0x42, 16);
        assert(c1.find(0) == p0 && p0[0] == 0x42 && c1.size() == 1);
        assert(c1.put(0) == p0);
        uint8_t* p1 = c1.put(99);
        assert(p1 != nullptr && c1.size() == 1);
        std::memset(p1, 0x77, 16);
        assert(c1.find(0) == nullptr && c1.find(99) == p1 && p1[0] == 0x77);
    }
    // 2. Stress test flat open-addressed table + clock eviction + backward-shift delete against std::unordered_map oracle
    {
        constexpr size_t kCap = 2500, kBytes = 32;
        EgRowCache cache;
        cache.init(kCap, kBytes);
        std::unordered_map<uint64_t, uint64_t> oracle;
        std::vector<uint64_t> keys;
        std::vector<uint8_t> ref;
        uint32_t hand = 0;
        std::mt19937_64 rng(20261225);
        for (int step = 0; step < 60000; ++step) {
            const uint64_t k = (rng() % 5000) * 8 + (rng() & 1);
            if ((step & 1) == 0) {
                const uint8_t* got = cache.find(k);
                auto it = oracle.find(k);
                if (it == oracle.end()) {
                    assert(got == nullptr);
                } else {
                    assert(got != nullptr);
                    uint64_t v = 0;
                    std::memcpy(&v, got, 8);
                    assert(v == (k ^ 0x5a5a5a5a5a5a5a5aull));
                    ref[(size_t) it->second] = 1;
                }
            } else {
                uint8_t* dst = cache.put(k);
                assert(dst != nullptr);
                const uint64_t tag = k ^ 0x5a5a5a5a5a5a5a5aull;
                std::memcpy(dst, &tag, 8);
                auto it = oracle.find(k);
                if (it == oracle.end()) {
                    if (keys.size() < kCap) {
                        uint32_t s = (uint32_t) keys.size();
                        keys.push_back(k);
                        ref.push_back(0);
                        oracle.emplace(k, s);
                    } else {
                        while (ref[hand]) {
                            ref[hand] = 0;
                            hand = (hand + 1) % (uint32_t) kCap;
                        }
                        uint32_t s = hand;
                        hand = (hand + 1) % (uint32_t) kCap;
                        oracle.erase(keys[s]);
                        keys[s] = k;
                        ref[s] = 0;
                        oracle.emplace(k, s);
                    }
                }
            }
            assert(cache.size() == oracle.size());
        }
        // Final full verification of every live key
        for (const auto& kv : oracle) {
            const uint8_t* got = cache.find(kv.first);
            assert(got != nullptr);
            uint64_t v = 0;
            std::memcpy(&v, got, 8);
            assert(v == (kv.first ^ 0x5a5a5a5a5a5a5a5aull));
        }
    }
    if (bench) {
        constexpr size_t kCap = 200000, kBytes = 210, kOps = 2000000;
        EgRowCache cache;
        cache.init(kCap, kBytes);
        std::vector<uint64_t> ks(kOps);
        std::mt19937_64 rng(42);
        for (size_t i = 0; i < kOps; ++i) ks[i] = (rng() % (kCap * 3 / 2)) * 8 + (i & 1);
        uint8_t row[kBytes];
        std::memset(row, 0x3c, sizeof row);
        const auto t0 = std::chrono::steady_clock::now();
        size_t hits = 0;
        for (size_t i = 0; i < kOps; ++i) {
            if (const uint8_t* p = cache.find(ks[i])) {
                hits += p[0] == 0x3c;
            } else if (uint8_t* dst = cache.put(ks[i])) {
                std::memcpy(dst, row, kBytes);
            }
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("EgRowCache bench: %zu ops (cap=%zu x %zu B), %.1f ms (%.1f ns/op, hits=%zu)\n",
                    kOps, kCap, kBytes, ms, ms * 1e6 / (double) kOps, hits);
    }
}

// n rows of the file into dst, row i from a hashed offset
void fill(EgBatch& b, std::vector<uint8_t>& dst, int n, uint64_t salt) {
    dst.assign((size_t) n * kRow, 0);
    b.clear();
    for (int i = 0; i < n; ++i) {
        EgRead r;
        r.file = 0;
        r.off = ((uint64_t) i * 2654435761u + salt) % (data.size() - kRow);
        r.n = kRow;
        r.dst = dst.data() + (size_t) i * kRow;
        b.reads.push_back(r);
    }
}
bool same(const EgBatch& b) {
    for (size_t i = 0; i < b.reads.size(); ++i)
        if (!b.ok[i] || std::memcmp(b.reads[i].dst, data.data() + b.reads[i].off, kRow) != 0) return false;
    return true;
}

// Compare a full speculative flight with the verification window fetching
// only its retained rows. Include shared history, picture boundaries, repeated
// rows and separate scale bytes. The expected bytes come from the file image.
void cut_prefix(const char* name) {
    using namespace maya::ds4;
    assert(eg_row_key(19, 8, 9) != eg_row_key(20, 0, 9));
    assert(eg_row_key(19, 3, 4) == 19 * 8 + 3);
    const int64_t mult[] = {7, 11, 17, 19, 23, 29, 31, 37};
    const int tokens[] = {3, 7, -1, 3, 7, 1, 7, 1, 7, 1, 7, 1};
    auto keys = [&](int start, int count) {
        std::vector<uint64_t> out;
        for (int p = start; p < start + count; ++p) {
            if (tokens[p] < 0) continue;
            int64_t prod[8];
            eg_products(prod, 8, 13, mult, [&](int s) { return s > p ? -1 : tokens[p - s]; });
            int64_t roll = 0, expected = 0;
            bool pad = false;
            for (int s = 0; s < 8; ++s) {
                pad = pad || p < s || tokens[p - s] < 0;
                expected ^= (pad ? 13 : tokens[p - s]) * mult[s];
                roll ^= prod[s];
                assert(roll == expected);
                if (s) out.push_back(eg_row_key(roll % 199 + 199 * s, 2, 4));
            }
        }
        return out;
    };
    EgReader rd;
    rd.start({name}, 2);
    constexpr size_t codes = 64, scales = 2, stride = codes + scales;
    const auto row = [](uint64_t key, uint8_t* dst) {
        EgRead r;
        r.file = r.file2 = 0;
        r.key = key;
        r.off = key * stride;
        r.off2 = r.off + codes;
        r.n = codes;
        r.n2 = scales;
        r.dst = dst;
        r.scales = dst ? dst + codes : nullptr;
        return r;
    };
    // A discarded draft is still pending. Its completion must not be a
    // dependency of the first token. Bound a regression instead of hanging.
    {
        EgBatch flight, prefix;
        uint8_t got[stride]{};
        flight.by_row = true;
        flight.reads = {row(1, data.data() + stride), row(2, nullptr)};
        flight.ok = {1, 0};
        flight.left.store(1);
        flight.ready.reset(new std::atomic<int>[2]{});
        flight.ready[0].store(1, std::memory_order_release);
        prefix.shared.push_back({&flight, 0, got, got + codes});
        auto done = std::async(std::launch::async, [&] { rd.take_shared(prefix, codes, scales); });
        assert(done.wait_for(std::chrono::seconds(2)) == std::future_status::ready);
        done.get();
        assert(flight.left.load() == 1 && !std::memcmp(got, data.data() + stride, stride));
    }
    for (bool by_row : {false, true}) {
        EgFlight fly;
        auto& f = *fly.take();
        std::unordered_set<uint64_t> seen;
        for (auto k : keys(0, 12))
            if (seen.insert(k).second) f.b.reads.push_back(row(k, nullptr));
        fly.enter(f, stride, codes);
        rd.submit(f.b, kEgNext, by_row);
        for (int keep = 0; keep <= 8; ++keep) {
            auto retained = keys(0, keep);
            const auto other = keys(4, 8 - keep);
            retained.insert(retained.end(), other.begin(), other.end());
            std::vector<uint8_t> direct(retained.size() * stride, 0xa5), shared(direct.size(), 0x5a);
            EgBatch cut, full;
            cut.time_wait = full.time_wait = true;
            for (size_t j = 0; j < retained.size(); ++j) {
                const auto* src = fly.find(retained[j]);
                assert(src);
                uint8_t* dst = shared.data() + j * stride;
                full.shared.push_back({src->first, src->second, dst, dst + codes});
                cut.reads.push_back(row(retained[j], direct.data() + j * stride));
            }
            rd.submit(cut);
            rd.take_shared(full, codes, scales);
            rd.wait(cut);
            assert(cut.io_ns(3, 7) == 4 && full.io_ns(3, 7) == 4);
            assert(shared == direct);
            for (size_t j = 0; j < retained.size(); ++j)
                assert(!std::memcmp(shared.data() + j * stride, data.data() + retained[j] * stride, stride));
        }
        fly.harvest(true, [&](EgBatch& batch) { rd.wait(batch); });
    }
    rd.stop();
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    test_row_cache(bench);
    char name[] = "/tmp/maya-engram-reader-XXXXXX";
    const int fd = mkstemp(name);
    assert(fd >= 0);
    close(fd);
    data.resize(4 << 20);
    for (size_t i = 0; i < data.size(); ++i) data[i] = (uint8_t) ((i * 131) ^ (i >> 9));
    {
        std::ofstream f(name, std::ios::binary);
        f.write((const char*) data.data(), (std::streamsize) data.size());
    }
    cut_prefix(name);
    // one thread: a large batch read ahead, then a small one asked for - the small one is done first (it waits for at
    // most the job the thread is on), the large one after it; both the file's bytes
    {
        EgReader rd;
        rd.start({name}, 1);
        auto ahead = std::make_unique<EgBatch>();
        auto now = std::make_unique<EgBatch>();
        std::vector<uint8_t> a, b;
        fill(*ahead, a, 20000, 7);
        fill(*now, b, 64, 99);
        rd.submit(*ahead, true);
        rd.submit(*now);
        rd.wait(*now);
        rd.wait(*ahead);
        assert(same(*now) && same(*ahead));
        assert(now->t1.load() <= ahead->t1.load());
        rd.stop();
    }
    // several threads: batches read ahead alone (nothing else queued) are read at once; mixed ones all land
    {
        EgReader rd;
        rd.start({name}, 4);
        std::vector<std::unique_ptr<EgBatch>> bs;
        std::vector<std::vector<uint8_t>> dst(6);
        for (int i = 0; i < 6; ++i) {
            bs.emplace_back(new EgBatch());
            fill(*bs.back(), dst[(size_t) i], 3000 + 500 * i, (uint64_t) i * 1000003u);
            rd.submit(*bs.back(), i % 2 == 0);
        }
        for (auto& b : bs) rd.wait(*b);
        for (auto& b : bs) assert(same(*b));
        auto alone = std::make_unique<EgBatch>();
        std::vector<uint8_t> c;
        fill(*alone, c, 5000, 12345);
        rd.submit(*alone, true);
        rd.wait(*alone);
        assert(same(*alone));
        auto none = std::make_unique<EgBatch>();   // (an empty batch: done at once, either queue)
        rd.submit(*none, true);
        rd.wait(*none);
        rd.stop();
    }
    // kEgNext between the two: one thread held on a first batch, then low, next and now queued - done now, next, low
    {
        EgReader rd;
        rd.start({name}, 1);
        std::vector<std::unique_ptr<EgBatch>> bs;
        std::vector<std::vector<uint8_t>> dst(4);
        const int prio[4] = {maya::ds4::kEgNow, maya::ds4::kEgLow, maya::ds4::kEgNext, maya::ds4::kEgNow};
        const int rows[4] = {20000, 256, 256, 256};
        for (int i = 0; i < 4; ++i) {
            bs.emplace_back(new EgBatch());
            fill(*bs.back(), dst[(size_t) i], rows[i], (uint64_t) i * 77003u + 5);
        }
        for (int i = 0; i < 4; ++i) rd.submit(*bs[(size_t) i], prio[i]);
        for (auto& b : bs) rd.wait(*b);
        for (auto& b : bs) assert(same(*b));
        assert(bs[3]->t1.load() <= bs[2]->t1.load() && bs[2]->t1.load() <= bs[1]->t1.load());
        rd.stop();
    }
    {
        EgReader rd;
        rd.start({name}, 3);
        std::vector<std::unique_ptr<EgBatch>> batches;
        rd.wait_all(batches);
        std::vector<uint8_t> rows[3];
        for (int i = 0; i < 3; ++i) {
            batches.emplace_back(new EgBatch());
            fill(*batches.back(), rows[i], i * 301, 7);
            rd.submit(*batches.back(), maya::ds4::kEgLow);
        }
        rd.wait_all(batches);
        for (const auto& b : batches) assert(b->left.load() == 0 && same(*b));
    }
    // (TLLX_LIVE_eg_early=4) EgFlight: rounds of rows read ahead and windows that share them.  Every window row is the
    // file's bytes, no row is read twice while on its way, a failed shared read is read again, a slot's rows leave the
    // table when it is harvested
    {
        EgReader rd;
        rd.start({name}, 4);
        maya::ds4::EgFlight fly;
        std::mt19937_64 rng(4242);
        const size_t nrow = data.size() / kRow;
        std::unordered_map<uint64_t, std::vector<uint8_t>> cache;
        const auto harvest = [&](bool wait) {
            fly.harvest(wait, [&](EgBatch& b) {
                rd.wait(b);
                for (size_t i = 0; i < b.reads.size(); ++i)
                    if (b.ok[i] == 1) cache[b.reads[i].key].assign(b.reads[i].dst, b.reads[i].dst + kRow);
            });
        };
        const auto read_of = [&](uint64_t key, bool bad) {
            EgRead r;
            r.file = bad ? 7 : 0;   // (7: no such file - the read fails)
            r.key = key;
            r.n = kRow;
            r.off = key * kRow;
            return r;
        };
        int64_t shares = 0, full = 0;
        for (int round = 0; round < 3000; ++round) {
            harvest(false);
            if (cache.size() > 3000) cache.clear();
            std::vector<uint64_t> want;
            for (int k = 0; k < 40; ++k) want.push_back(rng() % std::min<size_t>(nrow, 6000));
            for (int part = 0; part < 3; ++part) {   // (token 0, then the drafts' stages)
                auto* f = fly.take();
                if (f == nullptr) {
                    ++full;
                    continue;
                }
                std::unordered_set<uint64_t> mine;
                for (int k = part * 10; k < part * 10 + 10; ++k)
                    if (!cache.count(want[(size_t) k]) && fly.find(want[(size_t) k]) == nullptr && mine.insert(want[(size_t) k]).second)
                        f->b.reads.push_back(read_of(want[(size_t) k], false));
                if (f->b.reads.empty()) continue;
                fly.enter(*f, kRow + 8, kRow);
                rd.submit(f->b, part % 2 ? maya::ds4::kEgNext : maya::ds4::kEgNow, (round & 1) != 0);
            }
            EgBatch w;
            std::vector<uint8_t> out(want.size() * kRow, 0xee);
            for (size_t k = 0; k < want.size(); ++k) {
                uint8_t* dst = out.data() + k * kRow;
                if (cache.count(want[k])) std::memcpy(dst, cache[want[k]].data(), kRow);
                else if (const auto* on = fly.find(want[k])) w.shared.push_back({on->first, on->second, dst, nullptr}), ++shares;
                else {
                    EgRead r = read_of(want[k], false);
                    r.dst = dst;
                    w.reads.push_back(r);
                }
            }
            rd.submit(w);
            rd.wait(w);
            rd.take_shared(w, kRow, 0);
            for (size_t k = 0; k < want.size(); ++k)
                assert(std::memcmp(out.data() + k * kRow, data.data() + want[k] * kRow, kRow) == 0);
        }
        harvest(true);
        assert(fly.empty() && shares > 1000);
        // a failed read ahead whose file is there for the window's retry, and one that fails again (zeros)
        auto* f = fly.take();
        f->b.reads.push_back(read_of(11, true));
        f->b.reads.push_back(read_of(12, true));
        fly.enter(*f, kRow, kRow);
        rd.submit(f->b, maya::ds4::kEgNow, true);
        rd.wait(f->b);
        assert(f->b.ok[0] == 0 && f->b.ok[1] == 0);
        f->b.reads[0].file = 0;
        EgBatch w;
        std::vector<uint8_t> out(2 * kRow, 0xee);
        w.shared.push_back({&f->b, 0, out.data(), nullptr});
        w.shared.push_back({&f->b, 1, out.data() + kRow, nullptr});
        rd.take_shared(w, kRow, 0);
        assert(std::memcmp(out.data(), data.data() + 11 * kRow, kRow) == 0);
        for (uint32_t i = 0; i < kRow; ++i) assert(out[kRow + i] == 0);
        harvest(true);
        assert(fly.empty() && fly.find(11) == nullptr);
        rd.stop();
        std::printf("ds4_engram_reader_test: %lld rows shared in flight, %lld read-aheads without a slot\n",
                    (long long) shares, (long long) full);
    }
    std::remove(name);
    std::printf("ds4_engram_reader_test: all checks passed\n");
    return 0;
}
