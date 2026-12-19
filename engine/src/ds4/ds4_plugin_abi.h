// src/ds4/ds4_plugin_abi.h - the ABI between maya-ds4 and a runtime kernel plugin (TLLX_LIVE_plugin, ds4_plugin.hpp).
//
// A plugin is a cubin (or fatbin) built from one .cu file against this header and ds4_iq.cuh (tools/ds4/plugin/).  It
// exports, as extern "C", its kernels and one descriptor:
//
//     extern "C" __constant__ ds4p::Info ds4p_info = ds4p::make_info("my-plugin-v1", kKernels);
//
// The descriptor names each kernel, the call site (slot) it replaces, the ggml type and variant it serves, its block
// size and rows a block, and the range of rows it takes.  The engine reads the descriptor before it loads the module
// (from the cubin's ELF, CPU only) and again from the loaded module, and refuses the whole plugin - built-in kernels,
// a log line saying why - when the magic, the ABI version, any struct's size or field layout (layout_hash) or any
// descriptor entry does not match what this engine was built with.
//
// Every kernel takes exactly the built-in kernel's parameters (by value):
//   kSlotMvQ6K      (const Jobs J)                   Jobs = { MvJob j[kMaxJobs]; }, grid (ceil(max_n / rows), jobs)
//   kSlotGateUp     (const Args a, int groups)       grid (ceil(n_ff / rows), groups)       (rows 0: the built-in's)
//   kSlotDown       (const Args a, int groups)       grid (ceil(n_embd / rows), groups)     (rows 0: the built-in's)
//   kSlotSetGateUp  (const SetArgs a)                the built-in set_tc_kernel<T, true, 0, RM>'s grid exactly
//   kSlotSetDown    (const SetArgs a)                the built-in set_tc_kernel<T, false, 0, RM>'s grid exactly
// and must give the built-in's results (bit for bit, unless the plugin says otherwise in its name and the integrator
// accepts it).  No PDL attribute is set on a plugin launch (compute capability 7.0 has none).
#pragma once

#include <cstddef>
#include <cstdint>

#include "ds4_iq.cuh"

namespace ds4p {

constexpr uint32_t kMagic = 0x50345344u;   // "DS4P"
constexpr uint32_t kAbi = 1;
constexpr int kMaxKernels = 64;
constexpr int kNameLen = 48;
constexpr int kMaxJobs = 8;   // ds4_iq.cu's Jobs (MvJob j[kMaxJobs])

enum Slot : uint16_t {
    kSlotNone = 0,
    kSlotMvQ6K = 1,       // iq::mv's Q6_K GEMVs (variant: the batch's most columns, 1..8)
    kSlotGateUp = 2,      // iq::gate_up's clamped-SwiGLU kernels, one type (variant: the NE bucket 1, 4, 5, 6, 8, 16)
    kSlotDown = 3,        // iq::down's kernels (variant: the NE bucket)
    kSlotSetGateUp = 4,   // the prompt sets' tensor-core gate / up (variant: RM 1, 2, 4)
    kSlotSetDown = 5,     // the prompt sets' tensor-core down (variant: RM)
    kSlotCount = 6
};

struct Kernel {
    char name[kNameLen];   // the extern "C" name in the module (NUL-terminated)
    uint16_t slot;         // Slot
    uint16_t type;         // ggml type id (14: Q6_K, 29: IQ1_M, 16: IQ2_XXS, ...)
    uint16_t variant;      // see Slot
    uint16_t threads;      // block size (0: 256, the built-in's)
    uint32_t rows;         // output rows a block (mv / gate_up / down; 0: the built-in's); the sets: 0
    uint32_t min_n;        // the calls it takes: n (mv: the batch's most rows, gate_up: n_ff, down: n_embd, the sets:
    uint32_t max_n;        //  max_rows) in [min_n, max_n] (max_n 0: no bound)
};
static_assert(sizeof(Kernel) == 68, "ds4p::Kernel: no padding");

struct Info {
    uint32_t magic, abi, info_size, kernel_size;
    uint32_t mvjob_size, jobs_size, max_jobs, args_size, setargs_size;
    uint32_t layout_hash;   // layout_hash(): every field's offset and size of MvJob, Args, SetArgs
    uint32_t n_kernels;
    uint32_t flags;         // 0 (reserved)
    char name[32];          // the plugin's name and version, for the log
    Kernel k[kMaxKernels];
};
static_assert(sizeof(Info) == 12 * 4 + 32 + kMaxKernels * 68, "ds4p::Info: no padding");

// ---------------------------------------------------------------- the layout fingerprint (both sides, compile time)
constexpr uint32_t fnv(uint32_t h, uint32_t v) {
    for (int i = 0; i < 4; ++i) h = (h ^ ((v >> (8 * i)) & 255u)) * 16777619u;
    return h;
}
#define DS4P_F(T, f) h = fnv(fnv(h, (uint32_t) offsetof(T, f)), (uint32_t) sizeof(((T*) nullptr)->f))
constexpr uint32_t layout_hash() {
    using maya::ds4::gguf::iq::Args;
    using maya::ds4::gguf::iq::MvJob;
    using maya::ds4::gguf::iq::SetArgs;
    uint32_t h = 2166136261u;
    h = fnv(h, (uint32_t) sizeof(MvJob));
    DS4P_F(MvJob, w); DS4P_F(MvJob, ld); DS4P_F(MvJob, type); DS4P_F(MvJob, k); DS4P_F(MvJob, n);
    DS4P_F(MvJob, ncol); DS4P_F(MvJob, xq); DS4P_F(MvJob, xd); DS4P_F(MvJob, y); DS4P_F(MvJob, ycs);
    DS4P_F(MvJob, bias); DS4P_F(MvJob, alpha); DS4P_F(MvJob, pad_);
    h = fnv(h, (uint32_t) sizeof(Args));
    DS4P_F(Args, n8_pair); DS4P_F(Args, n8_sign); DS4P_F(Args, plan_ptr); DS4P_F(Args, grp_ptr);
    DS4P_F(Args, grp_start); DS4P_F(Args, grp_ent); DS4P_F(Args, n_groups); DS4P_F(Args, tr); DS4P_F(Args, n_embd);
    DS4P_F(Args, n_ff); DS4P_F(Args, limit); DS4P_F(Args, pexp); DS4P_F(Args, xq); DS4P_F(Args, xd); DS4P_F(Args, hq);
    DS4P_F(Args, hd); DS4P_F(Args, h); DS4P_F(Args, part); DS4P_F(Args, tg); DS4P_F(Args, td); DS4P_F(Args, act);
    DS4P_F(Args, tu);
    h = fnv(h, (uint32_t) sizeof(SetArgs));
    DS4P_F(SetArgs, wbase); DS4P_F(SetArgs, stride); DS4P_F(SetArgs, tr); DS4P_F(SetArgs, bounds);
    DS4P_F(SetArgs, row0); DS4P_F(SetArgs, max_rows); DS4P_F(SetArgs, n_exp); DS4P_F(SetArgs, n_embd);
    DS4P_F(SetArgs, n_ff); DS4P_F(SetArgs, limit); DS4P_F(SetArgs, xf); DS4P_F(SetArgs, idx); DS4P_F(SetArgs, xh);
    DS4P_F(SetArgs, ldx); DS4P_F(SetArgs, h); DS4P_F(SetArgs, y); DS4P_F(SetArgs, ldo); DS4P_F(SetArgs, tg);
    DS4P_F(SetArgs, td); DS4P_F(SetArgs, skip_le); DS4P_F(SetArgs, xh_vec); DS4P_F(SetArgs, skip_ge);
    DS4P_F(SetArgs, act); DS4P_F(SetArgs, tu); DS4P_F(SetArgs, graw); DS4P_F(SetArgs, tiles); DS4P_F(SetArgs, n_tiles);
    return h;
}
#undef DS4P_F

// ---------------------------------------------------------------- the plugin side's helpers (constexpr)
constexpr Kernel kernel(const char* name, Slot slot, int type, int variant, int threads = 0, unsigned rows = 0,
                        unsigned min_n = 0, unsigned max_n = 0) {
    Kernel k{};
    int i = 0;
    for (; name[i] != '\0' && i < kNameLen - 1; ++i) k.name[i] = name[i];
    for (; i < kNameLen; ++i) k.name[i] = '\0';
    k.slot = (uint16_t) slot;
    k.type = (uint16_t) type;
    k.variant = (uint16_t) variant;
    k.threads = (uint16_t) threads;
    k.rows = rows;
    k.min_n = min_n;
    k.max_n = max_n;
    return k;
}
template <int N>
constexpr Info make_info(const char* name, const Kernel (&ks)[N]) {
    static_assert(N >= 1 && N <= kMaxKernels, "ds4p::make_info: 1..kMaxKernels kernels");
    Info in{};
    in.magic = kMagic;
    in.abi = kAbi;
    in.info_size = (uint32_t) sizeof(Info);
    in.kernel_size = (uint32_t) sizeof(Kernel);
    in.mvjob_size = (uint32_t) sizeof(maya::ds4::gguf::iq::MvJob);
    in.jobs_size = (uint32_t) (sizeof(maya::ds4::gguf::iq::MvJob) * kMaxJobs);
    in.max_jobs = (uint32_t) kMaxJobs;
    in.args_size = (uint32_t) sizeof(maya::ds4::gguf::iq::Args);
    in.setargs_size = (uint32_t) sizeof(maya::ds4::gguf::iq::SetArgs);
    in.layout_hash = layout_hash();
    in.n_kernels = (uint32_t) N;
    in.flags = 0;
    int i = 0;
    for (; name[i] != '\0' && i < 31; ++i) in.name[i] = name[i];
    for (; i < 32; ++i) in.name[i] = '\0';
    for (int j = 0; j < N; ++j) in.k[j] = ks[j];
    return in;
}

}  // namespace ds4p
