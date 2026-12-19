// src/ds4/ds4_plugin.cu - the runtime kernel plugins' registry (ds4_plugin.hpp).  DS4_PLUGIN_CPU_ONLY: the checks
// alone, without CUDA (tests/ds4_plugin_cpu_test.cpp compiles this file with g++).
#include "ds4_plugin.hpp"

#include <algorithm>
#include <cinttypes>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>

namespace maya::ds4::plugin {

namespace {
const char* slot_name(int s) {
    switch (s) {
        case ds4p::kSlotMvQ6K: return "mv";
        case ds4p::kSlotGateUp: return "gu";
        case ds4p::kSlotDown: return "dn";
        case ds4p::kSlotSetGateUp: return "set_gu";
        case ds4p::kSlotSetDown: return "set_dn";
        default: return "?";
    }
}
// the ggml types the experts' kernels take (iq::expert_supported: the low-bit ones, Q6_K, Q8_0)
bool expert_type(int t) {
    switch (t) {
        case 8: case 10: case 11: case 12: case 13: case 14: case 16: case 17: case 18: case 19: case 20: case 21:
        case 22: case 23: case 29:
            return true;
        default:
            return false;
    }
}
bool variant_ok(int slot, int v) {
    switch (slot) {
        case ds4p::kSlotMvQ6K: return v >= 1 && v <= 8;
        case ds4p::kSlotGateUp:
        case ds4p::kSlotDown: return v == 1 || v == 4 || v == 5 || v == 6 || v == 8 || v == 16;
        case ds4p::kSlotSetGateUp:
        case ds4p::kSlotSetDown: return v == 1 || v == 2 || v == 4;
        default: return false;
    }
}
std::string fmt(const char* f, ...) __attribute__((format(printf, 1, 2)));
std::string fmt(const char* f, ...) {
    char b[512];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(b, sizeof b, f, ap);
    va_end(ap);
    return b;
}
}  // namespace

bool check_info(const ds4p::Info& in, std::string& why) {
    if (in.magic != ds4p::kMagic) return why = fmt("no ds4p descriptor (magic %08x)", in.magic), false;
    if (in.abi != ds4p::kAbi) return why = fmt("ABI %u, this engine's is %u", in.abi, ds4p::kAbi), false;
    if (in.info_size != sizeof(ds4p::Info) || in.kernel_size != sizeof(ds4p::Kernel))
        return why = fmt("descriptor sizes %u / %u, this engine's %zu / %zu", in.info_size, in.kernel_size,
                         sizeof(ds4p::Info), sizeof(ds4p::Kernel)), false;
    using maya::ds4::gguf::iq::Args;
    using maya::ds4::gguf::iq::MvJob;
    using maya::ds4::gguf::iq::SetArgs;
    if (in.mvjob_size != sizeof(MvJob) || in.max_jobs != (uint32_t) ds4p::kMaxJobs ||
        in.jobs_size != sizeof(MvJob) * ds4p::kMaxJobs || in.args_size != sizeof(Args) ||
        in.setargs_size != sizeof(SetArgs))
        return why = fmt("parameter sizes MvJob %u Jobs %u (%u) Args %u SetArgs %u, this engine's %zu %zu (%d) %zu %zu",
                         in.mvjob_size, in.jobs_size, in.max_jobs, in.args_size, in.setargs_size, sizeof(MvJob),
                         sizeof(MvJob) * ds4p::kMaxJobs, ds4p::kMaxJobs, sizeof(Args), sizeof(SetArgs)), false;
    if (in.layout_hash != ds4p::layout_hash())
        return why = fmt("parameter layout %08x, this engine's %08x (built against another ds4_iq.cuh)", in.layout_hash,
                         ds4p::layout_hash()), false;
    if (in.flags != 0) return why = fmt("flags %08x (none known)", in.flags), false;
    if (in.n_kernels < 1 || in.n_kernels > (uint32_t) ds4p::kMaxKernels)
        return why = fmt("%u kernels (1..%d)", in.n_kernels, ds4p::kMaxKernels), false;
    if (std::memchr(in.name, '\0', sizeof in.name) == nullptr) return why = "its name is not terminated", false;
    for (uint32_t i = 0; i < in.n_kernels; ++i) {
        const ds4p::Kernel& k = in.k[i];
        if (std::memchr(k.name, '\0', sizeof k.name) == nullptr || k.name[0] == '\0')
            return why = fmt("kernel %u: no name", i), false;
        const int s = k.slot;
        if (s <= ds4p::kSlotNone || s >= ds4p::kSlotCount) return why = fmt("%s: slot %d", k.name, s), false;
        if (s == ds4p::kSlotMvQ6K ? k.type != 14 : !expert_type(k.type))
            return why = fmt("%s: type %d for slot %s", k.name, k.type, slot_name(s)), false;
        if (!variant_ok(s, k.variant)) return why = fmt("%s: variant %d for slot %s", k.name, k.variant, slot_name(s)), false;
        if (k.threads != 0 && (k.threads < 32 || k.threads > 1024 || k.threads % 32 != 0))
            return why = fmt("%s: block of %d threads", k.name, k.threads), false;
        const bool set = s == ds4p::kSlotSetGateUp || s == ds4p::kSlotSetDown;
        if (set ? k.rows != 0 : k.rows > 4096)
            return why = fmt("%s: %u rows a block (%s)", k.name, k.rows, set ? "the sets take the built-in grid: 0" : "<= 4096"), false;
        if (k.max_n != 0 && k.max_n < k.min_n) return why = fmt("%s: rows %u..%u", k.name, k.min_n, k.max_n), false;
        int same = 0;
        for (uint32_t j = 0; j < i; ++j) {
            const ds4p::Kernel& o = in.k[j];
            if (o.slot != k.slot || o.type != k.type || o.variant != k.variant) continue;
            ++same;
            const uint64_t a0 = k.min_n, a1 = k.max_n ? k.max_n : UINT64_MAX;
            const uint64_t b0 = o.min_n, b1 = o.max_n ? o.max_n : UINT64_MAX;
            if (a0 <= b1 && b0 <= a1)
                return why = fmt("%s and %s: both take %s type %d variant %d rows %u..", o.name, k.name, slot_name(s),
                                 k.type, k.variant, std::max(k.min_n, o.min_n)), false;
        }
        if (same >= kPerKey) return why = fmt("%s: more than %d entries for one key", k.name, kPerKey), false;
    }
    return true;
}

bool elf_symbol(const unsigned char* img, size_t n, const char* sym, std::vector<unsigned char>& out, std::string& why,
                std::vector<std::string>* funcs) {
    auto rd = [&](size_t off, void* dst, size_t sz) {
        if (off > n || sz > n - off) return false;
        std::memcpy(dst, img + off, sz);
        return true;
    };
    unsigned char id[16];
    if (!rd(0, id, 16) || std::memcmp(id, "\x7f" "ELF", 4) != 0) return why = "not an ELF image (a cubin)", false;
    if (id[4] != 2 || id[5] != 1) return why = "not a 64-bit little-endian ELF", false;
    uint64_t shoff = 0;
    uint16_t shentsize = 0, shnum = 0;
    if (!rd(0x28, &shoff, 8) || !rd(0x3A, &shentsize, 2) || !rd(0x3C, &shnum, 2) || shentsize < 64 || shnum == 0)
        return why = "a broken ELF header", false;
    struct Sh {
        uint32_t name, type;
        uint64_t flags, addr, off, size;
        uint32_t link, info;
        uint64_t align, entsize;
    };
    static_assert(sizeof(Sh) == 64, "Elf64_Shdr");
    std::vector<Sh> sh(shnum);
    for (uint16_t i = 0; i < shnum; ++i)
        if (!rd(shoff + (uint64_t) i * shentsize, &sh[i], sizeof(Sh))) return why = "a section header past the end", false;
    bool found = false;
    for (const Sh& s : sh) {
        if (s.type != 2 /* SHT_SYMTAB */ || s.entsize < 24 || s.link >= shnum) continue;
        const Sh& str = sh[s.link];
        for (uint64_t at = 0; at + 24 <= s.size; at += s.entsize) {
            struct Sym {
                uint32_t name;
                unsigned char info, other;
                uint16_t shndx;
                uint64_t value, size;
            } y;
            static_assert(sizeof(Sym) == 24, "Elf64_Sym");
            if (!rd(s.off + at, &y, sizeof y)) return why = "a symbol past the end", false;
            if (y.name >= str.size) continue;
            const char* nm = (const char*) img + str.off + y.name;
            const size_t room = str.size - y.name;
            if (str.off + str.size > n || std::memchr(nm, '\0', room) == nullptr) continue;
            if (funcs != nullptr && (y.info & 15) == 2 /* STT_FUNC */) funcs->emplace_back(nm);
            if (found || std::strcmp(nm, sym) != 0) continue;
            if (y.shndx == 0 || y.shndx >= shnum) return why = fmt("%s: in no section", sym), false;
            const Sh& d = sh[y.shndx];
            if (d.type == 8 /* SHT_NOBITS */) return why = fmt("%s: not initialized", sym), false;
            if (y.value > d.size || y.size > d.size - y.value) return why = fmt("%s: past its section", sym), false;
            out.resize(y.size);
            if (!rd(d.off + y.value, out.data(), y.size)) return why = fmt("%s: past the image", sym), false;
            found = true;
        }
    }
    if (!found) return why = fmt("no symbol %s", sym), false;
    return true;
}

bool check_cubin(const unsigned char* img, size_t n, ds4p::Info& in, std::string& why) {
    std::vector<unsigned char> b;
    std::vector<std::string> funcs;
    if (!elf_symbol(img, n, "ds4p_info", b, why, &funcs)) return false;
    if (b.size() != sizeof(ds4p::Info)) {
        // (a smaller or larger descriptor: its first words say which ABI it is, when they are there)
        std::memset(&in, 0, sizeof in);
        std::memcpy(&in, b.data(), std::min(b.size(), sizeof in));
        if (!check_info(in, why)) return false;
        return why = fmt("ds4p_info of %zu bytes, this engine's %zu", b.size(), sizeof(ds4p::Info)), false;
    }
    std::memcpy(&in, b.data(), sizeof in);
    if (!check_info(in, why)) return false;
    for (uint32_t i = 0; i < in.n_kernels; ++i)
        if (std::find(funcs.begin(), funcs.end(), std::string(in.k[i].name)) == funcs.end())
            return why = fmt("%s: no such kernel in the image (extern \"C\" __global__?)", in.k[i].name), false;
    return true;
}

uint32_t parse_off(const char* v) {
    uint32_t m = 0;
    std::string s(v != nullptr ? v : "");
    size_t p = 0;
    while (p <= s.size()) {
        size_t q = s.find(',', p);
        if (q == std::string::npos) q = s.size();
        std::string w = s.substr(p, q - p);
        while (!w.empty() && (w.back() == ' ' || w.back() == '\t' || w.back() == '\r' || w.back() == '\n')) w.pop_back();
        while (!w.empty() && (w.front() == ' ' || w.front() == '\t')) w.erase(w.begin());
        if (w == "mv") m |= 1u << ds4p::kSlotMvQ6K;
        else if (w == "gu") m |= 1u << ds4p::kSlotGateUp;
        else if (w == "dn") m |= 1u << ds4p::kSlotDown;
        else if (w == "set_gu") m |= 1u << ds4p::kSlotSetGateUp;
        else if (w == "set_dn") m |= 1u << ds4p::kSlotSetDown;
        else if (w == "set") m |= 1u << ds4p::kSlotSetGateUp | 1u << ds4p::kSlotSetDown;
        else if (w == "all") m |= ~0u;
        p = q + 1;
    }
    return m;
}

void build_table(const ds4p::Info& in, const std::vector<const void*>& fns, uint32_t off_mask, Table& t) {
    t.e.clear();
    std::memset(t.first, 0, sizeof t.first);
    std::memset(t.count, 0, sizeof t.count);
    t.name = std::string(in.name);
    std::vector<uint32_t> order;
    for (uint32_t i = 0; i < in.n_kernels; ++i)
        if (!(off_mask >> in.k[i].slot & 1u)) order.push_back(i);
    // grouped by key, each key's entries in the descriptor's order (their ranges do not overlap: any order finds the
    // same one)
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        const ds4p::Kernel &x = in.k[a], &y = in.k[b];
        return std::make_tuple(x.slot, x.type, x.variant) < std::make_tuple(y.slot, y.type, y.variant);
    });
    for (uint32_t i : order) {
        const ds4p::Kernel& k = in.k[i];
        Entry e;
        e.fn = i < fns.size() ? fns[i] : nullptr;
        e.threads = k.threads ? k.threads : 256;
        e.rows = k.rows;
        e.min_n = k.min_n;
        e.max_n = k.max_n;
        e.slot = k.slot;
        e.type = k.type;
        e.variant = k.variant;
        std::memcpy(e.name, k.name, sizeof e.name);
        if (t.count[k.slot][k.type][k.variant] == 0) t.first[k.slot][k.type][k.variant] = (uint16_t) t.e.size();
        ++t.count[k.slot][k.type][k.variant];
        t.e.push_back(e);
    }
}

#if !defined(DS4_PLUGIN_CPU_ONLY)
}  // namespace maya::ds4::plugin
#include <cuda.h>   // (the driver's types only: its functions through cudaGetDriverEntryPoint, the engine's pattern)
namespace maya::ds4::plugin {
namespace {
struct Loaded {
    std::vector<unsigned char> image;   // (kept: the driver may read it again for a context it loads lazily)
    cudaLibrary_t lib = nullptr;
    ds4p::Info info{};
    std::vector<const void*> fns;       // kernel i's handle (cudaKernel_t: every device)
    std::vector<std::vector<CUfunction>> dev_fn;   // [kernel][device]: its function in that device's context (null: none)
    std::string path;
};
void* driver_fn(const char* name) {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q = cudaDriverEntryPointSymbolNotFound;
#if CUDART_VERSION >= 12050
    const cudaError_t e = cudaGetDriverEntryPointByVersion(name, &fn, 12000, cudaEnableDefault, &q);
#else
    const cudaError_t e = cudaGetDriverEntryPoint(name, &fn, cudaEnableDefault, &q);
#endif
    if (e != cudaSuccess || q != cudaDriverEntryPointSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    return fn;
}
std::mutex g_mu;
std::map<uint64_t, std::unique_ptr<Loaded>> g_loaded;   // by the image's hash; never unloaded
std::vector<std::unique_ptr<Table>> g_tables;           // every table published; never freed
std::string g_path;
uint64_t g_hash = 0;
uint32_t g_off = 0;

// the devices whose primary context is up (the engine's GPUs): a plugin loads into those, never creates one
std::vector<int> active_devices() {
    using StateFn = CUresult (*)(CUdevice, unsigned*, int*);
    static StateFn st = (StateFn) driver_fn("cuDevicePrimaryCtxGetState");
    std::vector<int> out;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) {
        (void) cudaGetLastError();
        return out;
    }
    for (int d = 0; d < n; ++d) {
        unsigned flags = 0;
        int active = 0;
        if (st == nullptr) {   // (no driver entry: the device the thread is on only)
            int cur = -1;
            if (cudaGetDevice(&cur) == cudaSuccess && cur == d) out.push_back(d);
            continue;
        }
        if (st((CUdevice) d, &flags, &active) == CUDA_SUCCESS && active) out.push_back(d);
    }
    return out;
}

bool read_file(const std::string& path, std::vector<unsigned char>& b, std::string& why) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return why = fmt("cannot open %s", path.c_str()), false;
    b.clear();
    unsigned char buf[65536];
    size_t r;
    while ((r = std::fread(buf, 1, sizeof buf, f)) > 0) {
        b.insert(b.end(), buf, buf + r);
        if (b.size() > ((size_t) 64 << 20)) {
            std::fclose(f);
            return why = "larger than 64 MB", false;
        }
    }
    std::fclose(f);
    if (b.empty()) return why = "empty", false;
    return true;
}

// load (or find) the image; null and why on any failure
Loaded* load(const std::string& path, std::string& why, bool& fresh) {
    fresh = false;
    std::vector<unsigned char> img;
    if (!read_file(path, img, why)) return nullptr;
    const uint64_t h = fnv64(img.data(), img.size());
    if (auto it = g_loaded.find(h); it != g_loaded.end()) return it->second.get();
    auto L = std::make_unique<Loaded>();
    const bool elf = img.size() >= 4 && std::memcmp(img.data(), "\x7f" "ELF", 4) == 0;
    if (elf && !check_cubin(img.data(), img.size(), L->info, why)) return nullptr;   // (refused before the GPU)
    L->image = std::move(img);
    L->path = path;
    if (cudaLibraryLoadData(&L->lib, L->image.data(), nullptr, nullptr, 0, nullptr, nullptr, 0) != cudaSuccess) {
        why = fmt("cudaLibraryLoadData: %s", cudaGetErrorString(cudaGetLastError()));
        return nullptr;
    }
    // from here on the library stays loaded whatever happens (never unloaded: simple, and a few hundred KB)
    if (!elf) {   // (a fatbin: the descriptor read from the loaded module, on this thread's device)
        void* dp = nullptr;
        size_t bytes = 0;
        if (cudaLibraryGetGlobal(&dp, &bytes, L->lib, "ds4p_info") != cudaSuccess || bytes != sizeof(ds4p::Info) ||
            cudaMemcpy(&L->info, dp, sizeof(ds4p::Info), cudaMemcpyDeviceToHost) != cudaSuccess) {
            why = fmt("no readable ds4p_info of %zu bytes (%zu): %s", sizeof(ds4p::Info), bytes,
                      cudaGetErrorString(cudaGetLastError()));
            return nullptr;
        }
        if (!check_info(L->info, why)) return nullptr;
    }
    for (uint32_t i = 0; i < L->info.n_kernels; ++i) {
        cudaKernel_t k = nullptr;
        if (cudaLibraryGetKernel(&k, L->lib, L->info.k[i].name) != cudaSuccess || k == nullptr) {
            why = fmt("%s: %s", L->info.k[i].name, cudaGetErrorString(cudaGetLastError()));
            return nullptr;
        }
        L->fns.push_back((const void*) k);
    }
    // every kernel into every active device's context now (a launch, a capture never loads one), checked there
    int cur = 0;
    (void) cudaGetDevice(&cur);
    const std::vector<int> devs = active_devices();
    if (devs.empty()) {
        why = "no active CUDA device";
        return nullptr;
    }
    using KfFn = CUresult (*)(CUfunction*, CUkernel);
    static KfFn kf = (KfFn) driver_fn("cuKernelGetFunction");
    int ndev = 0;
    (void) cudaGetDeviceCount(&ndev);
    L->dev_fn.assign(L->info.n_kernels, std::vector<CUfunction>((size_t) std::max(ndev, 1), nullptr));
    bool ok = true;
    for (int d : devs) {
        if (cudaSetDevice(d) != cudaSuccess) {
            why = fmt("cudaSetDevice(%d): %s", d, cudaGetErrorString(cudaGetLastError()));
            ok = false;
            break;
        }
        for (uint32_t i = 0; ok && i < L->info.n_kernels; ++i) {
            const ds4p::Kernel& k = L->info.k[i];
            cudaFuncAttributes fa{};
            if (cudaFuncGetAttributes(&fa, L->fns[i]) != cudaSuccess) {
                why = fmt("%s on CUDA%d: %s", k.name, d, cudaGetErrorString(cudaGetLastError()));
                ok = false;
                break;
            }
            CUfunction f = nullptr;   // (this device's function of it: graphs_match's driver-side view, node_kernel)
            if (kf != nullptr && kf(&f, (CUkernel) L->fns[i]) == CUDA_SUCCESS && d < ndev) L->dev_fn[i][(size_t) d] = f;
            const int th = k.threads ? k.threads : 256;
            if (fa.maxThreadsPerBlock < th) {
                why = fmt("%s on CUDA%d: at most %d threads a block (registers %d), the descriptor says %d", k.name, d,
                          fa.maxThreadsPerBlock, fa.numRegs, th);
                ok = false;
                break;
            }
            std::fprintf(stderr, "ds4: plugin %s: CUDA%d %s: %s type %d variant %d, %d threads, %u rows, n %u..%u - "
                         "%d registers, %zu B shared, %zu B local%s\n",
                         L->info.name, d, k.name, slot_name(k.slot), k.type, k.variant, th, k.rows, k.min_n, k.max_n,
                         fa.numRegs, fa.sharedSizeBytes, fa.localSizeBytes, fa.localSizeBytes ? " (spills)" : "");
        }
        if (!ok) break;
    }
    (void) cudaSetDevice(cur);
    if (!ok) return nullptr;
    fresh = true;
    Loaded* raw = L.get();
    g_loaded.emplace(h, std::move(L));
    return raw;
}
}  // namespace

void reload(const std::string& path, uint32_t off_mask) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (path.empty()) {
        if (g_table.load() != nullptr || !g_path.empty())
            std::fprintf(stderr, "ds4: plugin off: the built-in kernels (%zu modules stay loaded)\n", g_loaded.size());
        g_table.store(nullptr, std::memory_order_release);
        g_path.clear();
        g_hash = 0;
        return;
    }
    std::string why;
    bool fresh = false;
    Loaded* L = load(path, why, fresh);
    if (L == nullptr) {
        std::fprintf(stderr, "ds4: plugin %s refused: %s - the built-in kernels\n", path.c_str(), why.c_str());
        g_table.store(nullptr, std::memory_order_release);
        g_path.clear();
        g_hash = 0;
        return;
    }
    const uint64_t h = fnv64(L->image.data(), L->image.size());
    if (h == g_hash && off_mask == g_off && g_table.load() != nullptr) return;   // (the same plugin, the same slots)
    auto t = std::make_unique<Table>();
    build_table(L->info, L->fns, off_mask, *t);
    t->hash = h;
    std::string slots;
    for (int s = 1; s < ds4p::kSlotCount; ++s) {
        int c = 0;
        for (const Entry& e : t->e) c += e.slot == s;
        if (c) slots += fmt(" %s:%d", slot_name(s), c);
    }
    const Table* raw = t.get();
    g_tables.push_back(std::move(t));
    g_table.store(raw, std::memory_order_release);
    g_path = path;
    g_hash = h;
    g_off = off_mask;
    std::fprintf(stderr, "ds4: plugin %s (%s, %016" PRIx64 "%s) on:%s%s (%zu modules loaded, %zu tables)\n",
                 L->info.name, path.c_str(), h, fresh ? "" : ", loaded before", slots.empty() ? " nothing" : "",
                 slots.c_str(), g_loaded.size(), g_tables.size());
}

bool node_kernel(cudaGraphNode_t n, cudaKernelNodeParams& p, bool rt_ok) {
    using GetFn = CUresult (*)(CUgraphNode, CUDA_KERNEL_NODE_PARAMS_v2*);
    static GetFn get = (GetFn) driver_fn("cuGraphKernelNodeGetParams");
    if (get == nullptr) return rt_ok;
    CUDA_KERNEL_NODE_PARAMS_v2 q{};
    if (get((CUgraphNode) n, &q) != CUDA_SUCCESS) return rt_ok;
    const void* h = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        for (const auto& kv : g_loaded) {
            const Loaded& L = *kv.second;
            for (size_t i = 0; i < L.fns.size() && h == nullptr; ++i) {
                if (q.kern != nullptr && (const void*) q.kern == L.fns[i]) h = L.fns[i];
                for (CUfunction f : L.dev_fn[i])
                    if (q.func != nullptr && f == q.func) h = L.fns[i];
                if (rt_ok && p.func == L.fns[i]) h = L.fns[i];
            }
            if (h != nullptr) break;
        }
    }
    if (h == nullptr) return rt_ok;   // (a built-in kernel's node: the runtime's answer as it was)
    p.func = const_cast<void*>(h);
    p.gridDim = dim3(q.gridDimX, q.gridDimY, q.gridDimZ);
    p.blockDim = dim3(q.blockDimX, q.blockDimY, q.blockDimZ);
    p.sharedMemBytes = q.sharedMemBytes;
    p.kernelParams = q.kernelParams;
    p.extra = q.extra;
    return true;
}

void launch_failed(const Entry& e, cudaError_t err) {
    static std::mutex mu;
    static std::vector<const void*> said;
    std::lock_guard<std::mutex> lk(mu);
    if (std::find(said.begin(), said.end(), e.fn) != said.end()) return;
    said.push_back(e.fn);
    std::fprintf(stderr, "ds4: plugin kernel %s refused its launch (%s): the built-in kernel takes it\n", e.name,
                 cudaGetErrorString(err));
}
#endif

}  // namespace maya::ds4::plugin
