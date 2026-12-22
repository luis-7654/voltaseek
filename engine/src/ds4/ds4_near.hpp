#pragma once

// MAYA_DS4_GPU_NEAR: which NUMA node the host memory lies on that a GPU reads for every launch.
//
// The driver puts a context's command buffers and semaphores on the node of the thread that creates the context.
// On a server with a GPU per socket one thread opens both, so one of the two GPUs fetches every command and polls every
// event across the socket link. Scope binds the calling thread to one node while something is made there.

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace ds4_near {

enum Bits {
    Context = 1,   // each GPU's context, its layer streams and events, and the thread that launches on it
    Mailbox = 2,   // the CPU lane's requests and answers, near the GPU that reads the answers
    Reduce = 4     // the decode all-reduce's rows and progress words, each member's near the member that reads them
};

// "0" .. "7"; anything else is off.
inline int bits(const char* v) {
    if (!v || v[0] < '0' || v[0] > '7' || (v[1] && v[1] != '\n' && v[1] != '\r' && v[1] != ' ')) return 0;
    return v[0] - '0';
}

// "0-3,8,10-11" as the kernel writes CPU lists. A malformed part ends the list.
inline std::vector<int> cpulist(const std::string& s) {
    std::vector<int> v;
    const char* p = s.c_str();
    while (*p >= '0' && *p <= '9') {
        char* e = nullptr;
        const long a = std::strtol(p, &e, 10);
        long b = a;
        if (*e == '-') {
            p = e + 1;
            if (*p < '0' || *p > '9') break;
            b = std::strtol(p, &e, 10);
        }
        if (b < a || b > 65535) break;
        for (long c = a; c <= b; ++c) v.push_back((int) c);
        if (*e != ',') break;
        p = e + 1;
    }
    return v;
}

#if defined(__linux__)
inline std::vector<int> node_cpus(int node) {
    if (node < 0) return {};
    std::ifstream f("/sys/devices/system/node/node" + std::to_string(node) + "/cpulist");
    std::string s;
    return std::getline(f, s) ? cpulist(s) : std::vector<int>{};
}

// The calling thread on `node`'s CPUs it may already use, for good. False: left as it was.
inline bool stay(int node) {
    cpu_set_t may, set;
    if (sched_getaffinity(0, sizeof may, &may) != 0) return false;
    CPU_ZERO(&set);
    int n = 0;
    for (int c : node_cpus(node))
        if (c < CPU_SETSIZE && CPU_ISSET(c, &may)) CPU_SET(c, &set), ++n;
    return n > 0 && sched_setaffinity(0, sizeof set, &set) == 0;
}

// While it lives, the calling thread runs on `node` and prefers its memory, and so does what the kernel allocates for
// the thread. Threads started meanwhile keep both. Everything goes back at the end. node < 0: nothing happens.
class Scope {
    static constexpr unsigned long kNodes = 1024;
    static constexpr int kWords = kNodes / (8 * sizeof(unsigned long));
    cpu_set_t cpus_;
    unsigned long mask_[kWords] = {};
    int mode_ = 0;
    bool moved_ = false, prefers_ = false;

public:
    explicit Scope(int node) {
        if (node < 0 || node >= (int) kNodes) return;
        moved_ = sched_getaffinity(0, sizeof cpus_, &cpus_) == 0 && stay(node);
        if (syscall(SYS_get_mempolicy, &mode_, mask_, kNodes, nullptr, 0) != 0) return;
        unsigned long want[kWords] = {};
        want[(unsigned) node / (8 * sizeof(unsigned long))] = 1ul << ((unsigned) node % (8 * sizeof(unsigned long)));
        prefers_ = syscall(SYS_set_mempolicy, 1 /* MPOL_PREFERRED */, want, kNodes) == 0;
    }
    ~Scope() {
        if (prefers_) {
            bool any = false;
            for (unsigned long w : mask_) any = any || w != 0;
            syscall(SYS_set_mempolicy, mode_, any ? mask_ : nullptr, any ? kNodes : 0ul);
        }
        if (moved_) sched_setaffinity(0, sizeof cpus_, &cpus_);
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    bool moved() const { return moved_; }
    bool prefers() const { return prefers_; }
};
#else
inline std::vector<int> node_cpus(int) { return {}; }
inline bool stay(int) { return false; }
class Scope {
public:
    explicit Scope(int) {}
    bool moved() const { return false; }
    bool prefers() const { return false; }
};
#endif

}  // namespace ds4_near
