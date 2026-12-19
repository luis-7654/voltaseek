// src/ds4/ds4_plugin.hpp - runtime kernel plugins for maya-ds4 (TLLX_LIVE_plugin=<path> in the DS4_LIVE_TUNE file).
//
// A plugin (ds4_plugin_abi.h) is a cubin / fatbin of extern "C" kernels that replace chosen built-in kernels at a few
// hot call sites, loaded while the engine runs: live_tune_reload (between requests, when no request is active) calls
// reload(), which reads the file, checks its descriptor (the ELF's ds4p_info, CPU only, before anything touches the
// GPU), loads it with cudaLibraryLoadData (context-independent: one handle serves every GPU; the kernels are forced
// into each active device's context right away, so no lazy load ever happens inside a launch or a graph capture),
// looks up every kernel the descriptor names and checks it on every active device (cudaFuncGetAttributes: block size,
// registers, local memory - logged), then publishes an immutable lookup table with one atomic store.  The hot paths
// read that pointer once (null: no plugin - the built-in kernels, as before; the cost is one relaxed atomic load a
// launch site) and launch the entry's kernel with the built-in kernel's own parameters.  Any failure - the file, the
// descriptor, a symbol, a device - publishes no table: the built-in kernels, and a log line saying why.
//
// MAYA_DS4_GRAPHS: a plugin kernel's handle (cudaKernel_t) is what cudaLaunchKernel, cudaGraphExecKernelNodeSetParams
// and the journal take as the kernel (ds4_pdl.cuh's graphs::hook), so captured windows journal, match and re-feed it as
// any built-in kernel; a switch bumps live_tune_gen, so every graph is captured again with the new kernels.  Loaded
// modules are never unloaded (a graph of an older generation may still hold their kernels): the log counts them.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstring>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "ds4_plugin_abi.h"

#if !defined(DS4_PLUGIN_CPU_ONLY)
#include <cuda_runtime.h>
#include "ds4_pdl.cuh"
#endif

namespace maya::ds4::plugin {

constexpr int kTypes = 40;      // ggml type ids below this
constexpr int kVariants = 17;   // variant values 0..16
constexpr int kPerKey = 4;      // entries a (slot, type, variant) at most (their row ranges must not overlap)

struct Entry {
    const void* fn = nullptr;   // the kernel (cudaKernel_t)
    uint32_t threads = 256, rows = 0, min_n = 0, max_n = 0;
    uint16_t slot = 0, type = 0, variant = 0;
    char name[ds4p::kNameLen] = {};
};

// one published plugin: never changed after publication, never freed (a captured graph may still name its kernels)
struct Table {
    std::vector<Entry> e;
    uint16_t first[ds4p::kSlotCount][kTypes][kVariants] = {};   // index into e of the key's first entry
    uint8_t count[ds4p::kSlotCount][kTypes][kVariants] = {};
    std::string name;
    uint64_t hash = 0;
    const Entry* find(int slot, int type, int variant, long long n) const {
        if ((unsigned) slot >= (unsigned) ds4p::kSlotCount || (unsigned) type >= (unsigned) kTypes ||
            (unsigned) variant >= (unsigned) kVariants)
            return nullptr;
        const int c = count[slot][type][variant];
        for (int i = 0; i < c; ++i) {
            const Entry& x = e[(size_t) first[slot][type][variant] + (size_t) i];
            if (n >= (long long) x.min_n && (x.max_n == 0 || n <= (long long) x.max_n)) return &x;
        }
        return nullptr;
    }
};

inline std::atomic<const Table*> g_table{nullptr};

/// The entry that takes this call (slot, ggml type, variant, the call's rows), or null: the built-in kernel.
inline const Entry* find(int slot, int type, int variant, long long n) {
    const Table* t = g_table.load(std::memory_order_acquire);
    return t != nullptr ? t->find(slot, type, variant, n) : nullptr;
}

// ---------------------------------------------------------------- the checks (pure host code: the CPU test runs them)
/// Whether the descriptor fits this engine: magic, ABI, sizes, layout, and every entry (slot, type, variant, block,
/// rows, ranges, no two entries of a key whose row ranges overlap).  why: the first reason it does not.
bool check_info(const ds4p::Info& in, std::string& why);
/// The bytes of symbol `sym` (st_size of them) in an ELF64 image (a cubin), or false (why: the reason).  funcs: the
/// names of the image's STT_FUNC symbols, when given.
bool elf_symbol(const unsigned char* img, size_t n, const char* sym, std::vector<unsigned char>& out, std::string& why,
                std::vector<std::string>* funcs = nullptr);
/// A cubin's descriptor, checked (check_info), and every kernel it names present as a function in the image.
bool check_cubin(const unsigned char* img, size_t n, ds4p::Info& in, std::string& why);
/// TLLX_LIVE_plugin_off's value: a comma list of slot names (mv, gu, dn, set_gu, set_dn, set) -> a mask of slots off.
uint32_t parse_off(const char* v);
/// The table of a checked descriptor with these kernel handles (fns[i]: kernel i's), minus the slots in off_mask.
void build_table(const ds4p::Info& in, const std::vector<const void*>& fns, uint32_t off_mask, Table& t);
/// The variant index of a window's entries an expert, as the built-in gu_ne / dn_ne pick their instance (ne56: their
/// 5- and 6-entry instances on, MAYA_IQ_NE56)
inline int ne_bucket(int ne, bool ne56) {
    return ne <= 1 ? 1 : ne <= 4 ? 4 : ne <= 5 && ne56 ? 5 : ne <= 6 && ne56 ? 6 : ne <= 8 ? 8 : 16;
}
inline uint64_t fnv64(const unsigned char* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

#if !defined(DS4_PLUGIN_CPU_ONLY)
/// live_tune_reload's call (the serve thread, between requests): path empty - no plugin; else load (or reuse) it and
/// publish its table minus the slots in off_mask.  Logs what it did, or why it keeps the built-in kernels.
void reload(const std::string& path, uint32_t off_mask);

/// MAYA_DS4_GRAPHS' graphs_match: a captured kernel node's parameters with a plugin kernel's handle as func (the
/// journal's kernel), read through the driver (cuGraphKernelNodeGetParams: its CUkernel, or its CUfunction on that
/// device, against every loaded plugin kernel's) - whatever the runtime's cudaGraphKernelNodeGetParams made of a node
/// of a library kernel (rt_ok: whether it answered at all).  true: p is the node's; false: not a plugin kernel's node
/// and the runtime did not answer either (the caller disarms, as it did).  Called only while a plugin table is up.
bool node_kernel(cudaGraphNode_t n, cudaKernelNodeParams& p, bool rt_ok);

/// A plugin kernel's launch with the built-in kernel's parameters P (by value): the graphs' hook in a capture / fill
/// (MAYA_DS4_GRAPHS), else a plain cudaLaunchKernel.  false: the launch was refused (eager only; the error cleared) -
/// the caller launches its built-in kernel instead, and the entry is left as is (the log says it once).
void launch_failed(const Entry& e, cudaError_t err);
template <typename... P, typename... A>
inline bool launch(const Entry& e, dim3 grid, size_t smem, cudaStream_t s, A&&... args) {
    using K = void (*)(P...);
    K k = reinterpret_cast<K>(const_cast<void*>(e.fn));
    const dim3 block(e.threads);
#if !defined(MAYA_DS4_IQ_ONLY)
    if (graphs::t_mode != graphs::Mode::kEager && graphs::hook(k, grid, block, smem, s, args...)) return true;
#endif
    std::tuple<std::decay_t<P>...> v{std::decay_t<P>(std::forward<A>(args))...};
    void* argv[sizeof...(P) > 0 ? sizeof...(P) : 1];
    std::apply([&](auto&... x) {
        int i = 0;
        ((argv[i++] = (void*) &x), ...);
    }, v);
    const cudaError_t err = cudaLaunchKernel(e.fn, grid, block, argv, smem, s);
    if (err == cudaSuccess) return true;
    (void) cudaGetLastError();
    launch_failed(e, err);
    return false;
}
#endif

}  // namespace maya::ds4::plugin
