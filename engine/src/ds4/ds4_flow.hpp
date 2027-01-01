#pragma once
// Optional, count-only sampler. The serving thread owns all samples. No reader
// ever touches CUDA state or holds a lock on the request path.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <string>
#include <vector>
#if defined(__linux__)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cstdio>
#endif

namespace maya::ds4::flow {
struct Device {
    size_t page_bytes = 0;
    // One digit per physical page. 0 free, 1..8 sequence, 9 shared/unattributed.
    std::string owners;
};

struct Lane {
    enum Phase { idle, waiting, prefill, decode };
    Phase phase = idle;
    size_t prompt = 0, reused = 0, done = 0, generated = 0;
    int64_t rate_tenths = 0;
};

struct Rate {
    double start = 0;
    size_t base = 0;
    int64_t last = 0;
    int64_t sample(double now, size_t count) {
        const double elapsed = now - start;
        if (elapsed >= 800) {
            last = (int64_t) (10000.0 * (count - base) / elapsed + 0.5);
            start = now;
            base = count;
        }
        return last;
    }
};

struct Frame {
    std::vector<Device> devices;
    std::vector<Lane> slots;
    uint64_t disk_bytes = 0, budget = 0;
    int64_t cpu = 0, experts = 0, accepted = 0, offered = 0;
    std::string json() const {
        using std::to_string;
        std::string out = "{\"version\":1,\"cacheBytes\":" + to_string(disk_bytes) +
            ",\"budgetBytes\":" + to_string(budget) + ",\"cpuExperts\":" + to_string(cpu) +
            ",\"experts\":" + to_string(experts) + ",\"accepted\":" + to_string(accepted) +
            ",\"offered\":" + to_string(offered) + ",\"devices\":[";
        for (const auto& d : devices) {
            if (d.owners.size() > 8192 || d.owners.find_first_not_of("0123456789") != std::string::npos) return {};
            if (&d != &devices.front()) out += ',';
            out += "{\"pageBytes\":" + to_string(d.page_bytes) + ",\"owners\":\"" + d.owners + "\"}";
        }
        out += "],\"slots\":[";
        for (const auto& s : slots) {
            if (&s != &slots.front()) out += ',';
            out += "{\"phase\":" + to_string(s.phase) + ",\"prompt\":" + to_string(s.prompt) +
                ",\"reused\":" + to_string(s.reused) + ",\"done\":" + to_string(s.done) +
                ",\"generated\":" + to_string(s.generated) + ",\"rateTenths\":" + to_string(s.rate_tenths) + "}";
        }
        return out + "]}";
    }
};

// One private directory on tmpfs, mounted read-only by the sampler. Atomic
// replacement, never append. Do not follow an existing staging file.
inline bool publish(const std::string& dir, const Frame& frame) {
#if defined(__linux__)
    if (dir.empty() || dir.front() != '/') return false;
    const auto body = frame.json();
    if (body.empty() || body.size() > 32768) return false;
    const std::string tmp = dir + "/.flow.tmp", path = dir + "/flow.json";
    ::unlink(tmp.c_str());
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CLOEXEC | O_CREAT | O_EXCL, 0600);
    if (fd < 0) return false;
    bool ok = ::write(fd, body.data(), body.size()) == (ssize_t) body.size() && ::fchmod(fd, 0644) == 0;
    if (::close(fd) != 0) ok = false;
    if (ok && ::rename(tmp.c_str(), path.c_str()) == 0) return true;
    ::unlink(tmp.c_str());
#endif
    return false;
}
}  // namespace maya::ds4::flow
