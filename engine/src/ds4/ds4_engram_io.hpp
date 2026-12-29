// src/ds4/ds4_engram_io.hpp - DeepSeek's Engram (n-gram memory) rows read off the decode's critical path.
//
// A token's Engram rows depend only on the token ids, so they are asked for as soon as the window's tokens are known
// and collected only right before the layer that adds them (layer 1's hide behind the embedding and layer 0, layer
// 14's behind layers 0-13).  The reads run on the reader's own threads, each with its own handles to the model's files
// (on Windows the ReadFile calls on one synchronous handle run one at a time), FIFO: the first Engram layer's rows
// first.  A bounded row cache (clock eviction) keeps rows already fetched: a row that recurs (the same n-gram again,
// in the prompt or later) is a copy, not a read.  The rows are the file's bytes either way, so the output is the same.
#pragma once
#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/resource.h>
#if defined(__linux__)
#include <sys/file.h>
#include <sys/vfs.h>
#include <linux/magic.h>
#endif
#endif

#include "ds4_os.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cstdio>
#include <limits>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace maya::ds4 {

inline int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// A flight and a demand read must agree even at a picture or the start
// of a conversation. Do not fetch any earlier token after either boundary.
template<class Lookback>
inline void eg_products(int64_t (&prod)[8], int n, int pad, const int64_t* mult, Lookback at) {
    bool blocked = false;
    for (int s = 0; s < n; ++s) {
        const int64_t token = blocked ? -1 : at(s);
        blocked = token < 0;
        prod[s] = (blocked ? pad : token) * mult[s];
    }
}

// Preserve existing snapshot keys for models with up to eight tables.
inline uint64_t eg_row_key(int64_t row, int layer, int layers) {
    return (uint64_t) row * (uint64_t) std::max(8, layers) + (uint64_t) layer;
}

/// Rows already fetched: key -> `bytes` of payload, at most `cap` rows (grown on demand in blocks), clock eviction.
/// Flat power-of-two open-addressed index table (4 B/slot, zero per-entry heap nodes). Not thread-safe (the caller locks).
class EgRowCache {
public:
    ~EgRowCache() { close_store(); }
    void init(size_t cap, size_t bytes, bool preindex = false) {
        close_store();
        cap_ = cap;
        bytes_ = bytes;
        hand_ = 0;
        keys_.clear();
        ref_.clear();
        blocks_.clear();
        tab_.clear();
        if (cap_ == 0 || bytes_ == 0) return;
        size_t want = 1024;
        const size_t initial_cap = preindex ? cap_ : std::min<size_t>(cap_, 1u << 20);
        while (want * 7 < initial_cap * 10 && want < (size_t{1} << 29)) want <<= 1;
        if (preindex) {
            keys_.reserve(cap_);
            ref_.reserve(cap_);
            blocks_.reserve((cap_ + kBlock - 1) / kBlock);
        }
        tab_.assign(want, 0u);
    }
    size_t index_slots() const { return tab_.size(); }
    size_t capacity() const { return cap_; }
    size_t size() const { return keys_.size(); }
    size_t row_bytes() const { return bytes_; }
#if defined(__linux__)
    // The mapping replaces anonymous blocks. Only a clean stop publishes a snapshot.
    // Keep exclusive ownership until unmap, and never truncate an unrelated file.
    bool persist(const char* path, uint64_t model) {
        if (!cap_ || !bytes_ || size() || mapped_ || cap_ > UINT32_MAX ||
            bytes_ > (INT64_MAX - kPage) / cap_ - sizeof(uint64_t)) return false;
        const std::string name(path);
        struct statfs fs{};
        if (name.empty() || name.front() != '/' ||
            ::statfs(name.substr(0, name.rfind('/') + 1).c_str(), &fs) || fs.f_type != TMPFS_MAGIC) return false;
        const int flags = O_RDWR | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK;
        int fd = ::open(path, flags | O_CREAT | O_EXCL, 0600);
        const bool fresh = fd >= 0;
        if (!fresh && errno == EEXIST) fd = ::open(path, flags);
        if (fd < 0) return false;
        const auto fail = [&] { ::close(fd); return false; };
        struct stat st{};
        if (::flock(fd, LOCK_EX | LOCK_NB) || ::fstat(fd, &st) || ::fstatfs(fd, &fs) ||
            fs.f_type != TMPFS_MAGIC || !S_ISREG(st.st_mode) || st.st_uid != ::geteuid() ||
            st.st_nlink != 1 || (st.st_mode & 0077)) return fail();
        Snapshot h{};
        if (!fresh && (::pread(fd, &h, sizeof h, 0) != sizeof h || h.magic != kMagic)) return fail();
        const size_t span = cap_ * bytes_;
        const off_t tail = (off_t) (kPage + span);
        const bool reuse = h.model == model && h.row == bytes_ && h.cap == cap_ && h.count && h.count <= cap_ &&
                           st.st_size == tail + (off_t) (h.count * sizeof(uint64_t));
        const Snapshot dirty{kMagic, model, bytes_, cap_, 0, 0};
        if (::pwrite(fd, &dirty, sizeof dirty, 0) != sizeof dirty) return fail();
        if (!reuse && (::ftruncate(fd, kPage) || ::ftruncate(fd, tail))) return fail();
        void* base = ::mmap(nullptr, span, PROT_READ | PROT_WRITE, MAP_SHARED, fd, kPage);
        if (base == MAP_FAILED) return fail();
        mapped_ = (uint8_t*) base;
        file_ = fd;
        model_ = model;
        if (reuse) {
            keys_.resize(h.count);
            const size_t n = keys_.size() * sizeof(uint64_t);
            if (::pread(fd, keys_.data(), n, tail) != (ssize_t) n ||
                !reserve_rows(keys_.size()) || checksum() != h.sum) {
                keys_.clear();
                std::fprintf(stderr, "ds4: Engram snapshot invalid, starting cold\n");
            } else {
                size_t want = tab_.size();
                while (want * 7 < keys_.size() * 10) want <<= 1;
                if (want != tab_.size()) tab_.assign(want, 0u);
                ref_.resize(keys_.size(), 0);
                for (uint32_t s = 0; s < size(); ++s) tab_insert(keys_[s], s);
            }
            (void) ::ftruncate(fd, tail);   // release the on-file copy of the keys
        }
        return true;
    }
#endif
    /// The row's payload, or nullptr (a hit marks it recently used).
    const uint8_t* find(uint64_t key) {
        const uint32_t s = find_slot(key);
        if (s == kNone) return nullptr;
        ref_[s] = 1;
        return at(s);
    }
    /// Room for key's payload (the caller fills it): a new slot while below capacity, else the clock's victim.
    uint8_t* put(uint64_t key) {
        if (cap_ == 0 || bytes_ == 0) return nullptr;
        const uint32_t existing = find_slot(key);
        if (existing != kNone) return at(existing);
        uint32_t s;
        if (keys_.size() < cap_) {
            if ((keys_.size() + 1) * 10 > tab_.size() * 7) grow();
            s = (uint32_t) keys_.size();
            if (mapped_) {
                if (reserved_ == SIZE_MAX || (s >= reserved_ && !reserve_rows((size_t) s + 1))) return nullptr;
            } else if (s % kBlock == 0) blocks_.emplace_back(new uint8_t[(size_t) kBlock * bytes_]);
            keys_.push_back(key);
            ref_.push_back(0);
        } else {
            while (ref_[hand_]) {   // (a second chance for rows used since the hand last passed)
                ref_[hand_] = 0;
                hand_ = (hand_ + 1) % (uint32_t) cap_;
            }
            s = hand_;
            hand_ = (hand_ + 1) % (uint32_t) cap_;
            tab_erase(keys_[s]);
            keys_[s] = key;
            ref_[s] = 0;
        }
        tab_insert(key, s);
        return at(s);
    }

private:
    static constexpr uint32_t kBlock = 4096;
    static constexpr uint32_t kNone = ~uint32_t{0};
    static uint64_t hash_key(uint64_t x) {
        x += 0x9e3779b97f4a7c15ull;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
        return x ^ (x >> 31);
    }
    uint32_t find_slot(uint64_t key) const {
        if (tab_.empty()) return kNone;
        const size_t mask = tab_.size() - 1;
        size_t p = (size_t) hash_key(key) & mask;
        for (;;) {
            const uint32_t v = tab_[p];
            if (v == 0) return kNone;
            const uint32_t s = v - 1;
            if (keys_[s] == key) return s;
            p = (p + 1) & mask;
        }
    }
    void tab_insert(uint64_t key, uint32_t s) {
        const size_t mask = tab_.size() - 1;
        size_t p = (size_t) hash_key(key) & mask;
        while (tab_[p] != 0) p = (p + 1) & mask;
        tab_[p] = s + 1;
    }
    void tab_erase(uint64_t key) {
        const size_t mask = tab_.size() - 1;
        size_t hole = (size_t) hash_key(key) & mask;
        while (tab_[hole] != 0 && keys_[tab_[hole] - 1] != key) hole = (hole + 1) & mask;
        if (tab_[hole] == 0) return;
        for (size_t cur = (hole + 1) & mask; tab_[cur] != 0; cur = (cur + 1) & mask) {
            const uint32_t s = tab_[cur] - 1;
            const size_t home = (size_t) hash_key(keys_[s]) & mask;
            if (((cur - home) & mask) >= ((cur - hole) & mask)) {
                tab_[hole] = tab_[cur];
                hole = cur;
            }
        }
        tab_[hole] = 0;
    }
    void grow() {
        size_t next = tab_.empty() ? 1024 : tab_.size() * 2;
        while ((keys_.size() + 1) * 10 > next * 7) next *= 2;
        tab_.assign(next, 0u);
        for (uint32_t s = 0; s < (uint32_t) keys_.size(); ++s) tab_insert(keys_[s], s);
    }
    uint8_t* at(uint32_t s) {
        if (mapped_) return mapped_ + (size_t) s * bytes_;
        return blocks_[s / kBlock].get() + (size_t) (s % kBlock) * bytes_;
    }
    uint8_t* mapped_ = nullptr;
    size_t reserved_ = 0;
#if defined(__linux__)
    struct Snapshot { uint64_t magic, model, row, cap, count, sum; };
    static constexpr uint64_t kMagic = 0x4547524f57530001ull;
    static constexpr size_t kPage = 4096;
    int file_ = -1;
    uint64_t model_ = 0;
    uint64_t checksum() const {
        uint64_t sum = hash_key(model_ ^ size());
        const auto fold = [&](const uint8_t* p, size_t n) {
            while (n >= 8) {
                uint64_t x;
                std::memcpy(&x, p, 8);
                sum = (sum ^ hash_key(x)) * 1099511628211ull;
                p += 8;
                n -= 8;
            }
            while (n--) sum = (sum ^ *p++) * 1099511628211ull;
        };
        fold((const uint8_t*) keys_.data(), size() * sizeof(uint64_t));
        fold(mapped_, size() * bytes_);
        return sum;
    }
#endif
    // An unreserved tmpfs page can SIGBUS on a write. Stop growing on ENOSPC.
    bool reserve_rows(size_t n) {
#if defined(__linux__)
        if (reserved_ == SIZE_MAX) return false;
        const size_t end = std::min(cap_, ((n + kBlock - 1) / kBlock) * kBlock);
        if (::posix_fallocate(file_, (off_t) (kPage + reserved_ * bytes_), (off_t) ((end - reserved_) * bytes_))) {
            std::fprintf(stderr, "ds4: Engram tmpfs allocation failed at %zu rows\n", reserved_);
            reserved_ = SIZE_MAX;
            return false;
        }
        reserved_ = end;
        return true;
#else
        (void) n;
        return false;
#endif
    }
    void close_store() {
#if defined(__linux__)
        if (!mapped_) return;
        const off_t tail = (off_t) (kPage + cap_ * bytes_);
        const size_t n = size() * sizeof(uint64_t);
        const Snapshot h{kMagic, model_, bytes_, cap_, size(), checksum()};
        if (::pwrite(file_, keys_.data(), n, tail) != (ssize_t) n ||
            ::pwrite(file_, &h, sizeof h, 0) != sizeof h)
            std::fprintf(stderr, "ds4: Engram snapshot not saved\n");
        ::munmap(mapped_, cap_ * bytes_);
        ::close(file_);
        mapped_ = nullptr;
        reserved_ = 0;
#endif
    }
    size_t cap_ = 0, bytes_ = 0;
    uint32_t hand_ = 0;
    std::vector<uint32_t> tab_;
    std::vector<uint64_t> keys_;
    std::vector<uint8_t> ref_;
    std::vector<std::unique_ptr<uint8_t[]>> blocks_;
};

/// One row to fetch: its codes to dst, its scales to scales.  mx8: n bytes at off of a file, [scale, 32 codes] blocks
/// (a GGUF's MXFP8 row); else n code bytes at off and n2 scale bytes at off2 of file2 (two reads; n2 0: none - a
/// GGUF's Q6_K row, its scales inside its n bytes).
struct EgRead {
    int file = -1;
    uint64_t off = 0;
    uint32_t n = 0;
    uint8_t* dst = nullptr;
    uint8_t* scales = nullptr;
    bool mx8 = false;
    int file2 = -1;
    uint64_t off2 = 0;
    uint32_t n2 = 0;
    uint64_t key = 0;
};

/// A batch of rows (one Engram layer of a window): reads, the other places a row read once goes, and its state.
struct EgBatch {
    /// (TLLX_LIVE_eg_early=4) a row another batch is reading already: read `read` of src, wanted here too
    struct Share {
        EgBatch* src;
        int read;
        uint8_t *dst, *scales;
    };
    std::vector<Share> shared;   // (each src outlives this batch's EgReader::take_shared: EgFlight::harvest's rule)
    std::vector<EgRead> reads;
    std::vector<std::pair<int, std::pair<uint8_t*, uint8_t*>>> dups;   // read i -> another (codes, scales)
    std::vector<uint8_t> ok;                                            // 0 pending/failed, 1 read, 2 sorted duplicate
    std::atomic<int> left{0};                                           // reads not yet done
    // Flights only. A window may need just a prefix, even when the tail stalls.
    std::unique_ptr<std::atomic<int>[]> ready;
    size_t ready_cap = 0;
    bool by_row = false;
    std::atomic<int> post{0};                                           // 0 pending, 1 finishing, 2 finished
    int64_t t0 = 0;                                                     // submitted (now_ns())
    std::atomic<int64_t> t1{0};                                         // the last read done
    bool live = false;                                                  // submitted and not yet finished
    bool time_wait = false;                                             // time the decode consumer, including shares
    int64_t lookups = 0;                                                // logical lookups before sorted dedup
    int io_reads = 0;                                                   // canonical read attempts submitted (after dedup)
    void clear() {
        shared.clear();
        reads.clear();
        dups.clear();
        ok.clear();
        left.store(0);
        post.store(0);
        live = false;
        time_wait = false;
        by_row = false;
        lookups = 0;
        io_reads = 0;
    }
    int64_t io_ns(int64_t start, int64_t end) const {
        return time_wait ? (reads.empty() && shared.empty() ? 0 : end - start) : t1.load() - t0;
    }
};

/// The order a batch's reads are taken in: every kEgNow one before any kEgNext one, those before any kEgLow one.
/// kEgLow (read ahead of need: a prompt's next part) is 1: submit(b, true).  kEgNext (TLLX_LIVE_eg_early=4): a decode
/// window's rows of a later Engram layer - 13 layers from their use, where the first one's are waited for at once
enum EgPrio { kEgNow = 0, kEgLow = 1, kEgNext = 2 };

/// The reader's threads: each read on whichever is free, in submission order, with that thread's own file handles.
/// A batch submitted `low` (kEgLow) waits behind every other one - its reads only where no other is queued.
class EgReader {
public:
    ~EgReader() {
        stop();
#if !defined(_WIN32)
        for (auto& r : ram_) { ::munlock(r.base, r.mapped); os::unmap(r.base, r.mapped); }
#endif
    }
    // A successful preload is fully resident and locked. In RAM mode a missing range is an error.
    bool pin_range(const std::string& path, int file, uint64_t off, uint64_t n, std::string& err) {
#if defined(_WIN32)
        err = "Engram RAM mode requires Linux"; return false;
#else
        const long page_size = ::sysconf(_SC_PAGESIZE);
        if (file < 0 || n == 0 || page_size <= 0) { err = "Engram RAM: invalid file or range"; return false; }
        const uint64_t page = (uint64_t) page_size, begin = off - off % page;
        if (n > std::numeric_limits<size_t>::max() - (off - begin) ||
            begin > (uint64_t) std::numeric_limits<off_t>::max()) {
            err = "Engram RAM: range is too large"; return false;
        }
        const size_t length = (size_t) (off - begin + n);
        const os::fd_t fd = os::open_ro(path);
        if (fd == os::kBadFd) { err = "Engram RAM: cannot open " + path; return false; }
        const uint64_t bytes = os::file_size(fd);
        if (off > bytes || n > bytes - off) {
            os::close_fd(fd); err = "Engram RAM: range exceeds the file"; return false;
        }
        void* raw = ::mmap(nullptr, length, PROT_READ, MAP_SHARED, (int) fd, (off_t) begin);
        os::close_fd(fd);
        if (raw == MAP_FAILED) { err = "Engram RAM: mmap failed"; return false; }
        uint8_t* base = (uint8_t*) raw;
        const size_t chunk = 256ull << 20;
        for (size_t pos = 0; pos < length; pos += chunk) {
            if (::mlock(base + pos, std::min(chunk, length - pos)) != 0) {
                // (#836: the distro default of 8 MB fails at the first chunk; say what the limit is and the durable fix)
                std::string lim = "unknown";
                struct rlimit rl{};
                if (getrlimit(RLIMIT_MEMLOCK, &rl) == 0)
                    lim = rl.rlim_cur == RLIM_INFINITY ? "unlimited" : std::to_string((unsigned long long) rl.rlim_cur >> 10) + " KiB";
                err = "Engram RAM: mlock failed: " + std::string(std::strerror(errno)) +
                      "; check available RAM and RLIMIT_MEMLOCK (ulimit -l is " + lim + "; to raise it for good add "
                      "'<user> soft memlock unlimited' and '<user> hard memlock unlimited' to a file in "
                      "/etc/security/limits.d/ and log in again)";
                ::munlock(base, length); ::munmap(base, length); return false;
            }
            if ((pos / chunk) % 32 == 0 || pos + chunk >= length)
                std::fprintf(stderr, "ds4: Engram RAM file %d locked %.2f / %.2f GB\n", file,
                             (double) std::min(pos + chunk, length) / 1e9, (double) length / 1e9);
        }
        ram_.push_back({file, off, n, base, length, (size_t) (off - begin)});
        return true;
#endif
    }
    void require_ram() { ram_only_ = true; }
    /// direct[i]: file i read unbuffered (Windows, a file nothing maps: os::open_unbuffered), else buffered
    void start(const std::vector<std::string>& paths, int threads, std::vector<char> direct = {}) {
        paths_ = paths;
        direct_ = std::move(direct);
        for (int i = 0; i < threads; ++i) th_.emplace_back([this] { loop(); });
    }
    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        for (auto& t : th_) t.join();
        th_.clear();
        if (check_n_.load() > 0)
            std::fprintf(stderr, "ds4 Engram check (DS4_EG_CHECK): %lld rows read unbuffered, %lld differed from a buffered read\n",
                         (long long) check_n_.load(), (long long) check_bad_.load());
    }
    int threads() const { return (int) th_.size(); }
    bool ram_only() const { return ram_only_; }
    void submit(EgBatch& b, int prio = kEgNow, bool by_row = false) {
        b.by_row = by_row;
        if (by_row) {
            if (b.ready_cap < b.reads.size()) {
                b.ready.reset(new std::atomic<int>[b.reads.size()]);
                b.ready_cap = b.reads.size();
            }
            for (size_t i = 0; i < b.reads.size(); ++i) b.ready[i].store(0, std::memory_order_relaxed);
        }
        b.io_reads = (int) b.reads.size();
        b.ok.assign(b.reads.size(), 0);
        b.post.store(0);
        b.t0 = now_ns();
        b.t1.store(b.t0);
        b.live = true;
        b.left.store((int) b.reads.size(), std::memory_order_release);
        const int n = (int) b.reads.size();
        if (n == 0) return;
        // a token's rows one job each; a prompt chunk's in runs (fewer trips through the queue's lock)
        const int step = std::max(1, std::min(32, n / (int) (th_.size() * 4)));
        int jobs = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            std::deque<Job>& q = prio == kEgLow ? qlo_ : prio == kEgNext ? qnext_ : q_;
            for (int i = 0; i < n; i += step, ++jobs) {
                Job j;
                j.b = &b;
                j.i0 = i;
                j.i1 = std::min(n, i + step);
                q.push_back(std::move(j));
            }
        }
        if (jobs >= (int) th_.size()) cv_.notify_all();
        else
            for (int i = 0; i < jobs; ++i) cv_.notify_one();
    }
    void submit_zones(EgBatch& b, size_t zone) {
        constexpr uint64_t align = 512, max_zone = 64ull << 20;
        zone = std::min<size_t>(zone, (size_t) max_zone);
        if (ram_only_ || zone == 0 || b.reads.size() < 4096) {
            submit(b);
            return;
        }
        for (const EgRead& r : b.reads) {
            if (r.mx8 || r.n2 != 0 || r.off > UINT64_MAX - r.n || r.off + r.n > UINT64_MAX - (align - 1)) {
                submit(b);
                return;
            }
        }
        b.ok.assign(b.reads.size(), 0);
        b.post.store(0);
        b.t0 = now_ns();
        b.t1.store(b.t0);
        b.live = true;
        b.left.store((int) b.reads.size(), std::memory_order_release);
        const int64_t plan0 = now_ns();
        const size_t n = b.reads.size();
        std::vector<int> ids(n);
        for (size_t i = 0; i < n; ++i) ids[i] = (int) i;
        static const bool force_std = [] {
            const char* s = std::getenv("DS4_EG_SORT_MODE");
            return s && std::strcmp(s, "std") == 0;
        }();
        static const bool force64 = [] {
            const char* s = std::getenv("DS4_EG_SORT_MODE");
            return s && std::strcmp(s, "radix64") == 0;
        }();
        static const bool profile = std::getenv("DS4_EG_PROFILE") != nullptr;
        static const bool dedup = [] {
            const char* s = std::getenv("DS4_EG_DEDUP");
            return !s || std::strcmp(s, "0") != 0;
        }();
        const char* sorted_by = "std";
        bool one_file = true;
        for (const EgRead& r : b.reads) one_file = one_file && r.file == b.reads.front().file;
        auto radix = [](auto& a, auto& tmp, int passes, auto key) {
            std::vector<uint32_t> count(65536);
            for (int pass = 0; pass < passes; ++pass) {
                std::fill(count.begin(), count.end(), 0);
                const int shift = pass * 16;
                for (const auto& x : a) ++count[(key(x) >> shift) & 65535];
                uint32_t sum = 0;
                for (uint32_t& c : count) {
                    const uint32_t v = c;
                    c = sum;
                    sum += v;
                }
                for (const auto& x : a) tmp[count[(key(x) >> shift) & 65535]++] = x;
                a.swap(tmp);
            }
        };
        if (one_file && !force_std) {
            const EgRead& first = b.reads.front();
            const uint64_t id0 = first.key >> 3, row_bytes = first.n;
            bool id32 = !force64 && row_bytes != 0 && id0 <= UINT32_MAX && first.off >= id0 * row_bytes;
            const uint64_t origin = id32 ? first.off - id0 * row_bytes : 0;
            if (id32) {
                for (const EgRead& r : b.reads) {
                    const uint64_t id = r.key >> 3;
                    if (id > UINT32_MAX || r.n != row_bytes || id > (UINT64_MAX - origin) / row_bytes ||
                        r.off != origin + id * row_bytes) {
                        id32 = false;
                        break;
                    }
                }
            }
            if (id32) {
                struct Item { uint32_t key, id; };
                std::vector<Item> a(n), tmp(n);
                for (size_t i = 0; i < n; ++i) a[i] = {(uint32_t) (b.reads[i].key >> 3), (uint32_t) i};
                radix(a, tmp, 2, [](const Item& x) { return x.key; });
                for (size_t i = 0; i < n; ++i) ids[i] = (int) a[i].id;
                sorted_by = "radix32";
            } else {
                struct Item { uint64_t key; uint32_t id, pad; };
                std::vector<Item> a(n), tmp(n);
                for (size_t i = 0; i < n; ++i) a[i] = {b.reads[i].off, (uint32_t) i, 0};
                int passes = 3;   // the model files are below 2^48 bytes; use the fourth pass if that ever changes
                for (const EgRead& r : b.reads)
                    if ((r.off >> 48) != 0) {
                        passes = 4;
                        break;
                    }
                radix(a, tmp, passes, [](const Item& x) { return x.key; });
                for (size_t i = 0; i < n; ++i) ids[i] = (int) a[i].id;
                sorted_by = "radix64";
            }
        } else {
            std::sort(ids.begin(), ids.end(), [&](int a, int c) {
                const EgRead& x = b.reads[(size_t) a];
                const EgRead& y = b.reads[(size_t) c];
                return x.file != y.file ? x.file < y.file : x.off < y.off;
            });
        }
        const int64_t plan1 = now_ns();
        if (dedup) {
            // Equal rows are adjacent after the offset/row-id sort. Keep the first original read as the canonical
            // destination, turn later destinations into the ordinary post-read copies, and submit only canonical rows.
            // State 2 keeps duplicates out of the cache-insertion loop; their destinations are filled from the canonical.
            std::vector<int> unique;
            unique.reserve(ids.size());
            for (int ri : ids) {
                const EgRead& r = b.reads[(size_t) ri];
                if (!unique.empty()) {
                    const int first = unique.back();
                    const EgRead& canonical = b.reads[(size_t) first];
                    if (canonical.key == r.key && canonical.file == r.file && canonical.off == r.off &&
                        canonical.n == r.n) {
                        b.dups.push_back({first, {r.dst, r.scales}});
                        b.ok[(size_t) ri] = 2;
                        continue;
                    }
                }
                unique.push_back(ri);
            }
            ids.swap(unique);
        }
        b.io_reads = (int) ids.size();
        b.left.store((int) ids.size(), std::memory_order_release);
        const int64_t plan2 = now_ns();
        int jobs = 0;
        uint64_t planned_bytes = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (size_t i = 0; i < ids.size();) {
                const EgRead& first = b.reads[(size_t) ids[i]];
                const uint64_t base = first.off - first.off % align;
                uint64_t end = (first.off + first.n + align - 1) / align * align;
                uint64_t payload_end = first.off + first.n;
                size_t j = i + 1;
                while (j < ids.size()) {
                    const EgRead& next = b.reads[(size_t) ids[j]];
                    if (next.file != first.file) break;
                    const uint64_t next_end = (next.off + next.n + align - 1) / align * align;
                    if (std::max(end, next_end) - base > zone) break;
                    end = std::max(end, next_end);
                    payload_end = std::max(payload_end, next.off + next.n);
                    ++j;
                }
                Job job;
                job.b = &b;
                job.zone = true;
                job.off = base;
                job.n = (uint32_t) (end - base);
                job.need = (uint32_t) (payload_end - base);
                job.rows.assign(ids.begin() + i, ids.begin() + j);
                planned_bytes += job.n;
                q_.push_back(std::move(job));
                ++jobs;
                i = j;
            }
        }
        if (profile)
            std::fprintf(stderr,
                         "ds4: Engram plan: %zu lookups, %zu rows, %s %.1f ms, dedup %.1f ms, zones %.1f ms: "
                         "%d reads, %.3f GB\n",
                         n, ids.size(), sorted_by, (plan1 - plan0) / 1e6, (plan2 - plan1) / 1e6,
                         (now_ns() - plan2) / 1e6, jobs, planned_bytes / 1e9);
        if (jobs >= (int) th_.size()) cv_.notify_all();
        else
            for (int i = 0; i < jobs; ++i) cv_.notify_one();
    }
    /// Until every read of b is done.
    void wait(EgBatch& b) {
        if (b.left.load(std::memory_order_acquire) == 0) return;
        std::unique_lock<std::mutex> lk(done_mu_);
        done_cv_.wait(lk, [&] { return b.left.load(std::memory_order_acquire) == 0; });
    }
    void wait_all(const std::vector<std::unique_ptr<EgBatch>>& batches) {
        const auto done = [&] {
            for (const auto& b : batches)
                if (b->left.load(std::memory_order_acquire)) return false;
            return true;
        };
        if (done()) return;
        std::unique_lock<std::mutex> lk(done_mu_);
        done_cv_.wait(lk, done);
    }
    /// b's shared rows (EgBatch::Share), each waited for and copied: code bytes to dst, scale bytes to scales (ns 0:
    /// none).  One whose read failed is read again here, for b alone, as b's own read would have been; failed again:
    /// zeros, as a window's failed read.
    void take_shared(EgBatch& b, size_t nd, size_t ns) {
        EgBatch again;
        for (const EgBatch::Share& h : b.shared) {
            if (h.src->by_row) h.src->ready[(size_t) h.read].wait(0, std::memory_order_acquire);
            else wait(*h.src);
            const EgRead& r = h.src->reads[(size_t) h.read];
            if (h.src->ok[(size_t) h.read] == 1) {
                std::memcpy(h.dst, r.dst, nd);
                if (ns != 0) std::memcpy(h.scales, r.scales, ns);
                continue;
            }
            EgRead q = r;
            q.dst = h.dst;
            q.scales = h.scales;
            again.reads.push_back(q);
        }
        if (again.reads.empty()) return;
        submit(again);
        wait(again);
        for (size_t i = 0; i < again.reads.size(); ++i)
            if (again.ok[i] != 1) {
                std::memset(again.reads[i].dst, 0, nd);
                if (ns != 0) std::memset(again.reads[i].scales, 0, ns);
            }
    }

private:
    struct RamRange { int file; uint64_t off, n; uint8_t* base; size_t mapped, delta; };
    std::vector<RamRange> ram_;
    bool ram_only_ = false;
    bool copy_ram(int file, uint64_t off, uint64_t n, void* dst) const {
        for (const auto& r : ram_) if (r.file == file && off >= r.off && n <= r.n && off - r.off <= r.n - n) {
            std::memcpy(dst, r.base + r.delta + (size_t) (off - r.off), (size_t) n); return true;
        }
        return false;
    }
    void loop() {
        std::vector<os::fd_t> fds(paths_.size(), os::kBadFd);   // this thread's own handles, opened on first use
        std::vector<os::fd_t> ufds(paths_.size(), os::kBadFd);  // (and its unbuffered ones)
        std::vector<uint8_t> buf, abuf(3 * os::kDirectAlign);
        uint8_t* al = abuf.data() + (os::kDirectAlign - (uintptr_t) abuf.data() % os::kDirectAlign) % os::kDirectAlign;
        for (;;) {
            Job job;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return quit_ || !q_.empty() || !qnext_.empty() || !qlo_.empty(); });
                if (quit_ && q_.empty() && qnext_.empty() && qlo_.empty()) break;
                std::deque<Job>& q = !q_.empty() ? q_ : !qnext_.empty() ? qnext_ : qlo_;   // (read ahead: after the rest)
                job = q.front();
                q.pop_front();
            }
            EgBatch& b = *job.b;
            int done = 0;
            if (job.zone) {
                read_zone(fds, ufds, buf, b, job);
                done = (int) job.rows.size();
            } else if (b.by_row) {
                for (int i = job.i0; i < job.i1; ++i) {
                    b.ok[(size_t) i] = read(fds, ufds, al, b.reads[(size_t) i], buf) ? 1 : 0;
                    // Publish failures too. Harvest still waits for left, including this notification.
                    b.ready[(size_t) i].store(1, std::memory_order_release);
                    b.ready[(size_t) i].notify_all();
                }
                done = job.i1 - job.i0;
            } else {
                for (int i = job.i0; i < job.i1; ++i) b.ok[(size_t) i] = read(fds, ufds, al, b.reads[(size_t) i], buf) ? 1 : 0;
                done = job.i1 - job.i0;
            }
            const int64_t t = now_ns();
            for (int64_t prev = b.t1.load(); t > prev && !b.t1.compare_exchange_weak(prev, t);) {
            }
            if (b.left.fetch_sub(done, std::memory_order_acq_rel) == done) {   // (b is the waiter's again)
                std::lock_guard<std::mutex> lk(done_mu_);
                done_cv_.notify_all();
            }
        }
        for (os::fd_t f : fds) os::close_fd(f);
        for (os::fd_t f : ufds) os::close_fd(f);
    }
    bool read(std::vector<os::fd_t>& fds, std::vector<os::fd_t>& ufds, uint8_t* al, const EgRead& r,
              std::vector<uint8_t>& buf) {
        if (ram_only_) {
            if (!r.mx8) {
                return copy_ram(r.file, r.off, r.n, r.dst) &&
                       (r.n2 == 0 || copy_ram(r.file2, r.off2, r.n2, r.scales));
            }
            buf.resize(r.n);
            if (!copy_ram(r.file, r.off, r.n, buf.data())) return false;
            for (uint32_t k = 0; k < r.n / 33; ++k) {
                r.scales[k] = buf[(size_t) k * 33];
                std::memcpy(r.dst + (size_t) k * 32, buf.data() + (size_t) k * 33 + 1, 32);
            }
            return true;
        }
        if (r.mx8 && r.file >= 0 && (size_t) r.file < direct_.size() && direct_[(size_t) r.file] &&
            os::direct_span(r.off, r.n) <= 2 * os::kDirectAlign) {
            os::fd_t& u = ufds[(size_t) r.file];
            if (u == os::kBadFd) u = os::open_unbuffered(paths_[(size_t) r.file]);
            if (u != os::kBadFd && os::pread_unbuffered(u, al, r.n, r.off)) {
                const uint8_t* src = al + r.off % os::kDirectAlign;
                static const bool check = std::getenv("DS4_EG_CHECK") != nullptr;   // (each row read buffered too)
                if (check) {
                    std::vector<uint8_t> ref(r.n);
                    os::fd_t& f2 = fds[(size_t) r.file];
                    if (f2 == os::kBadFd) f2 = os::open_ro(paths_[(size_t) r.file]);
                    const bool ok = f2 != os::kBadFd && os::pread_full(f2, ref.data(), r.n, r.off);
                    if (!ok || std::memcmp(ref.data(), src, r.n) != 0) ++check_bad_;
                    ++check_n_;
                }
                for (uint32_t k = 0; k < r.n / 33; ++k) {   // [scale, 32 codes] -> codes | scales
                    r.scales[k] = src[(size_t) k * 33];
                    std::memcpy(r.dst + (size_t) k * 32, src + (size_t) k * 33 + 1, 32);
                }
                return true;
            }   // (else buffered, below)
        }
        auto fd = [&](int file) {
            if (file < 0 || file >= (int) fds.size()) return os::kBadFd;
            if (fds[(size_t) file] == os::kBadFd) {
                fds[(size_t) file] = os::open_ro(paths_[(size_t) file]);
#if !defined(_WIN32)
                // MAYA_DS4_EG_RANDOM=1 (opt-in, DS4_EG_RANDOM too): no readahead on this
                // reader's descriptors.  A row is ~1-2 KB at a hashed offset, so a buffered read's readahead window is
                // mostly waste that can push the CPU lane's experts out of the page cache (a 2x MI50 box with 62 GiB,
                // #505); on a V100 with 61 GB it made 2K-8K prompts 3-4% slower, so it stays off unless asked for
                static const bool eg_random = [] {
                    const char* v = std::getenv("MAYA_DS4_EG_RANDOM");
                    if (v == nullptr) v = std::getenv("DS4_EG_RANDOM");
                    return v != nullptr && std::atoi(v) != 0;
                }();
                if (eg_random && fds[(size_t) file] != os::kBadFd) (void) posix_fadvise(fds[(size_t) file], 0, 0, POSIX_FADV_RANDOM);
#endif
            }
            return fds[(size_t) file];
        };
        const os::fd_t f = fd(r.file);
        if (f == os::kBadFd) return false;
        if (!r.mx8) {
            if (!os::pread_full(f, r.dst, r.n, r.off)) return false;
            if (r.n2 == 0) return true;
            const os::fd_t f2 = fd(r.file2);
            return f2 != os::kBadFd && os::pread_full(f2, r.scales, r.n2, r.off2);
        }
        buf.resize(r.n);
        if (!os::pread_full(f, buf.data(), r.n, r.off)) return false;
        for (uint32_t k = 0; k < r.n / 33; ++k) {   // [scale, 32 codes] -> codes | scales
            r.scales[k] = buf[(size_t) k * 33];
            std::memcpy(r.dst + (size_t) k * 32, buf.data() + (size_t) k * 33 + 1, 32);
        }
        return true;
    }

    std::vector<std::string> paths_;
    std::vector<char> direct_;

public:
    std::atomic<int64_t> check_n_{0}, check_bad_{0};   // (DS4_EG_CHECK: rows compared, rows that differed)
    std::vector<std::thread> th_;
    std::mutex mu_;
    std::condition_variable cv_;
    struct Job {
        EgBatch* b = nullptr;
        int i0 = 0, i1 = 0;   // reads [i0, i1)
        bool zone = false;
        uint64_t off = 0;
        uint32_t n = 0;       // aligned read span
        uint32_t need = 0;    // actual payload extent (may be shorter at the file's tail)
        std::vector<int> rows;
    };
    void read_zone(std::vector<os::fd_t>& fds, std::vector<os::fd_t>& ufds, std::vector<uint8_t>& buf,
                   EgBatch& b, const Job& job) {
        const int file = b.reads[(size_t) job.rows[0]].file;
        const bool direct = file >= 0 && (size_t) file < direct_.size() && direct_[(size_t) file];
        bool ok = false;
        if (direct) {
            os::fd_t& u = ufds[(size_t) file];
            if (u == os::kBadFd) u = os::open_unbuffered(paths_[(size_t) file]);
            if (u != os::kBadFd) {
                buf.resize((size_t) job.n + os::kDirectAlign);
                uint8_t* dst = buf.data() + (os::kDirectAlign - (uintptr_t) buf.data() % os::kDirectAlign) % os::kDirectAlign;
                ok = os::pread_unbuffered_aligned(u, dst, job.need, job.off, 512);
                if (ok) {
                    for (int i : job.rows) {
                        const EgRead& r = b.reads[(size_t) i];
                        std::memcpy(r.dst, dst + (r.off - job.off), r.n);
                        b.ok[(size_t) i] = 1;
                    }
                }
            }
        }
        if (!ok) {
            os::fd_t& f = fds[(size_t) file];
            if (f == os::kBadFd) f = os::open_ro(paths_[(size_t) file]);
            if (f != os::kBadFd) {
                buf.resize(job.need);
                ok = os::pread_full(f, buf.data(), job.need, job.off);
                if (ok) {
                    for (int i : job.rows) {
                        const EgRead& r = b.reads[(size_t) i];
                        std::memcpy(r.dst, buf.data() + (r.off - job.off), r.n);
                        b.ok[(size_t) i] = 1;
                    }
                }
            }
        }
    }
    std::deque<Job> q_, qnext_, qlo_;
    bool quit_ = false;
    std::mutex done_mu_;
    std::condition_variable done_cv_;
};

/// (TLLX_LIVE_eg_early=4) The rows read ahead of the decode's next window, one batch an Engram layer and call, and
/// which rows are on their way: a window that needs one takes it from there (EgBatch::Share) and neither reads it again
/// nor waits for the rest of its batch before its own reads go out.  Not thread-safe; a batch's buffer stays until
/// harvest(), which the caller runs only while no window's batch is open (its shares taken).
class EgFlight {
public:
    static constexpr int kBatches = 24;   // (a round issues two to six; more in flight: that round reads no further ahead)
    struct Fly {
        EgBatch b;
        std::vector<uint8_t> buf;
        bool open = false;
    };
    bool empty() const { return at_.empty(); }
    /// Row `key` on its way: its batch and read; nullptr: it is not.
    const std::pair<EgBatch*, int>* find(uint64_t key) const {
        const auto it = at_.find(key);
        return it == at_.end() ? nullptr : &it->second;
    }
    /// A free batch, cleared; nullptr: all in flight.
    Fly* take() {
        for (auto& f : fly_) {
            if (f == nullptr) f.reset(new Fly());
            if (f->open) continue;
            f->b.clear();
            return f.get();
        }
        return nullptr;
    }
    /// f's reads (key, file and offsets set) given their places, `row` bytes each with the scales `nd` in, and entered.
    void enter(Fly& f, size_t row, size_t nd) {
        f.buf.resize(f.b.reads.size() * row);
        for (size_t i = 0; i < f.b.reads.size(); ++i) {
            EgRead& r = f.b.reads[i];
            r.dst = f.buf.data() + i * row;
            r.scales = r.dst + nd;
            at_[r.key] = {&f.b, (int) i};
        }
        f.open = true;
    }
    /// Every batch whose reads are done (wait: every one) to done(batch) - which puts its rows into the cache - and free.
    template <class Done>
    void harvest(bool wait, Done&& done) {
        for (auto& f : fly_) {
            if (f == nullptr || !f->open || (!wait && f->b.left.load(std::memory_order_acquire) != 0)) continue;
            done(f->b);
            for (const EgRead& r : f->b.reads) at_.erase(r.key);
            f->open = false;
        }
    }

private:
    std::unique_ptr<Fly> fly_[kBatches];
    std::unordered_map<uint64_t, std::pair<EgBatch*, int>> at_;
};

}  // namespace maya::ds4
