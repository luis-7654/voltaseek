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
#include <memory>
#include <random>
#include <unordered_map>
#include <unistd.h>
#include <vector>

using maya::ds4::EgBatch;
using maya::ds4::EgRead;
using maya::ds4::EgReader;
using maya::ds4::EgRowCache;

namespace {

constexpr uint32_t kRow = 64;
std::vector<uint8_t> data;

void test_row_cache(bool bench) {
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
    std::remove(name);
    std::printf("ds4_engram_reader_test: all checks passed\n");
    return 0;
}
