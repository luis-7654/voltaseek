#pragma once
// Linux, private tmpfs held outside the engine container, one engine at a time.
// The cache stores raw NUMA parts only. A slot's contents, never its position
// in the previous routing profile, determine which expert it can supply.
#if defined(__linux__) && defined(__x86_64__)
#define MAYA_DS4_TMPFS_CACHE 1
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <linux/magic.h>
#include <string>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <unistd.h>
#include <vector>

namespace maya::ds4::copy_cache {

struct Fd {
    int fd = -1;
    Fd() = default;
    Fd(const Fd&) = delete;
    Fd& operator=(const Fd&) = delete;
    ~Fd() { if (fd >= 0) ::close(fd); }
};

inline bool fail(std::string& err, const std::string& why) {
    err = "expert tmpfs: " + why;
    return false;
}

struct Directory {
    Fd root;
    bool create = false;

    bool start(const char* path, const char* mode, std::string& err) {
        if (!path || *path != '/' || !mode || (std::strcmp(mode, "create") && std::strcmp(mode, "reuse")))
            return fail(err, "expected absolute DS4_COPY_DIR and DS4_COPY_MODE=create or reuse");
        create = std::strcmp(mode, "create") == 0;
        root.fd = ::open(path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        struct stat st{};
        struct statfs fs{};
        if (root.fd < 0 || fstat(root.fd, &st) || st.st_uid != geteuid() || (st.st_mode & 0077) ||
            fstatfs(root.fd, &fs) || fs.f_type != TMPFS_MAGIC)
            return fail(err, "need a private owner-only directory on tmpfs");
        if (::flock(root.fd, LOCK_EX | LOCK_NB)) return fail(err, "directory busy");
        if (!__builtin_cpu_supports("sse4.2")) return fail(err, "requires SSE4.2");
        return true;
    }

    bool file(Fd& f, const std::string& name, size_t bytes, bool resize, size_t& extra, std::string& err) const {
        f.fd = ::openat(root.fd, name.c_str(), O_RDWR | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK |
                        (create ? O_CREAT | O_EXCL : 0), 0600);
        struct stat st{};
        if (f.fd < 0 || fstat(f.fd, &st) || !S_ISREG(st.st_mode) || st.st_uid != geteuid() ||
            st.st_nlink != 1 || (st.st_mode & 0077))
            return fail(err, "missing, conflicting or unsafe file " + name);
        if (!create && !resize && (size_t)st.st_size != bytes) return fail(err, "wrong size " + name);
        // Keep the high-water mark, including old slots outside the current view.
        // ftruncate is sparse: NUMA placement must precede first touch.
        if ((size_t)st.st_size < bytes && ftruncate(f.fd, (off_t)bytes))
            return fail(err, "cannot extend " + name);
        const size_t page = (size_t)sysconf(_SC_PAGESIZE);
        const size_t need = ((bytes + page - 1) / page) * page;
        const size_t have = (size_t)st.st_blocks * 512;
        extra += need - std::min(need, have);
        return true;
    }

    bool room(size_t extra, uint64_t available, uint64_t reserve, std::string& err) const {
        struct statfs fs{};
        if (fstatfs(root.fd, &fs) || extra > fs.f_bavail * (uint64_t)fs.f_bsize ||
            available == UINT64_MAX || available < reserve || extra > available - reserve)
            return fail(err, "insufficient tmpfs or memory headroom");
        return true;
    }
};

// A rename, a changed inode or an in-place update must invalidate the layer.
// Source files must be mounted read-only and immutable throughout the run.
inline bool source(std::string& key, int fd) {
    struct stat s{};
    if (::fstat(fd, &s) || !S_ISREG(s.st_mode)) return false;
    for (uint64_t v : {uint64_t(s.st_dev), uint64_t(s.st_ino), uint64_t(s.st_size),
                       uint64_t(s.st_mtim.tv_sec), uint64_t(s.st_mtim.tv_nsec),
                       uint64_t(s.st_ctim.tv_sec), uint64_t(s.st_ctim.tv_nsec)})
        key += "/" + std::to_string(v);
    return true;
}

// CRC32C detects accidental corruption, not malicious writers. Include the
// expert ID and both NUMA parts, including alignment padding.
inline uint32_t checksum(int expert, uint8_t* const* parts, int nodes, size_t bytes) {
    uint64_t crc = (uint32_t)expert;
    for (int x = 0; x < nodes; ++x) {
        size_t i = 0;
        for (; i + 8 <= bytes; i += 8) {
            uint64_t word;
            std::memcpy(&word, parts[x] + i, sizeof word);
            asm("crc32q %1, %0" : "+r"(crc) : "r"(word));
        }
        for (; i < bytes; ++i) asm("crc32b %1, %0" : "+r"(crc) : "r"(parts[x][i]));
    }
    return (uint32_t)crc;
}

struct Layer {
    // Each aligned record is published with one store. Zero means incomplete.
    uint64_t* records = nullptr;
    size_t index_bytes = 0;
    int first = 0, count = 0, nodes = 0, experts = 0;
    size_t part = 0;
    Layer() = default;
    Layer(const Layer&) = delete;
    Layer& operator=(const Layer&) = delete;
    ~Layer() { if (records) munmap(records, index_bytes); }

    bool init(const Directory& dir, int il, int n_exp, int start, int slots, int nh, size_t bytes,
              const std::string& identity, size_t& extra, std::string& err) {
        if (slots <= 0 || slots > n_exp + 1 || !bytes || nh < 1)
            return fail(err, "invalid layer shape");
        first = start; count = slots; nodes = nh; experts = n_exp; part = bytes;
        const std::string key = "ds4-v1/" + std::to_string(il) + "/" + std::to_string(n_exp) + "/" +
                                std::to_string(nh) + "/" + std::to_string(bytes) + "/" + identity;
        const size_t tags = sizeof(uint64_t) * (n_exp + 1);
        index_bytes = tags + key.size();
        Fd f;
        if (!dir.file(f, std::to_string(il) + ".index", index_bytes, false, extra, err)) return false;
        if (dir.create && pwrite(f.fd, key.data(), key.size(), (off_t)tags) != (ssize_t)key.size())
            return fail(err, "cannot write identity");
        void* p = mmap(nullptr, index_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, f.fd, 0);
        if (p == MAP_FAILED) return fail(err, "index mmap failed");
        records = static_cast<uint64_t*>(p);
        if (std::memcmp((char*)p + tags, key.data(), key.size())) return fail(err, "source or layout changed");
        return true;
    }

    // Ownership of each mapping passes to the engine's existing ram_chunks.
    uint8_t* map(const Directory& dir, int il, int node, size_t& extra, std::string& err) const {
        Fd f;
        const size_t bytes = part * count;
        if (!dir.file(f, std::to_string(il) + "." + std::to_string(node), bytes, true, extra, err)) return nullptr;
        void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, f.fd, 0);
        if (p == MAP_FAILED) { fail(err, "data mmap failed"); return nullptr; }
        return static_cast<uint8_t*>(p);
    }

    void invalidate(int slot) const {
        __atomic_exchange_n(records + (slot - first), uint64_t(0), __ATOMIC_SEQ_CST);
    }
    void publish(int slot, int expert, uint8_t* const* parts) const {
        uint64_t tag = ((uint64_t)checksum(expert, parts, nodes, part) << 32) | (uint32_t)(expert + 1);
        __atomic_store_n(records + (slot - first), tag, __ATOMIC_RELEASE);
    }
    int identify(int slot, uint8_t* const* parts) const {
        const uint64_t tag = __atomic_load_n(records + (slot - first), __ATOMIC_ACQUIRE);
        const uint32_t one = (uint32_t)tag;
        if (!one || one > (uint32_t)experts) return -1;
        return checksum((int)one - 1, parts, nodes, part) == (tag >> 32) ? (int)one - 1 : -1;
    }

    // Claim all hits before assigning misses, including when a former spare is
    // now occupied. Any remaining slot becomes the new swap destination.
    template<class Parts>
    bool plan(const std::vector<int>& want, const Parts& parts, std::vector<int>& slots,
              std::vector<int>& misses, int& spare, std::string& err) const {
        if (want.size() > (size_t)count || want.size() + 1 < (size_t)count)
            return fail(err, "unexpected spare count");
        std::vector<int> by_id(experts, -1);
        for (int s = first; s < first + count; ++s) {
            const int e = identify(s, parts[s].data());
            if (e >= 0) by_id[e] = s;
        }
        std::vector<bool> used(count), seen(experts);
        slots.clear(); misses.clear(); spare = -1;
        for (int e : want) {
            if (e < 0 || e >= experts || seen[e]) return fail(err, "invalid expert list");
            seen[e] = true;
            const int s = by_id[e];
            if (s >= 0) used[s - first] = true;
            else misses.push_back((int)slots.size());
            slots.push_back(s);
        }
        int next = 0;
        for (int i = 0; i < count; ++i) if (!used[i]) {
            if ((size_t)next < misses.size()) slots[misses[next++]] = first + i;
            else spare = first + i;
        }
        return true;
    }
};

// Reclaim strictly interior OS pages of one tmpfs slot back to the kernel without touching neighboring slots.
inline size_t punch_slot_pages(void* base, size_t bytes) {
    if (!base || bytes == 0) return 0;
    const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    if (page == 0) return 0;
    const uintptr_t lo = (uintptr_t) base;
    const uintptr_t hi = lo + bytes;
    const uintptr_t p0 = (lo + page - 1) & ~(page - 1);
    const uintptr_t p1 = hi & ~(page - 1);
    if (p1 <= p0) return 0;
    return ::madvise((void*) p0, p1 - p0, MADV_REMOVE) == 0 ? (size_t) (p1 - p0) : 0;
}

} // namespace maya::ds4::copy_cache
#endif
