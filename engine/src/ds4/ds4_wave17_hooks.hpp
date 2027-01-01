// src/ds4/ds4_wave17_hooks.hpp - Shared Wave-17 cross-TU contracts (0-ULP L3 pre-decode ring, 3-bit q3x CPU hooks,
// and fused prefill HC mix hook). All switches default to 0 (off) so base Wave-17 stays 0-ULP bit-exact to Wave 14.
#pragma once

#include "ds4_gguf_cpu.hpp"
#include <cstddef>
#include <cstdint>
#include <string>

#if defined(__CUDACC__) || defined(MAYA_USE_HIP)
#include <cuda_runtime.h>
#endif

namespace maya::ds4 {

// ---------------------------------------------------------------------------
// 1. Report 6 P2: 1-pass fused hc_mix_scale for DS4_HC_FP16=1 prefill
//    Implemented in ds4_kernels.cu, called from ds4_model.cu when index_hc_chunk_fuse != 0.
// ---------------------------------------------------------------------------
#if defined(__CUDACC__) || defined(MAYA_USE_HIP)
void hc_mix_f16_fused(const uint16_t* fn_h, const float* h, int hcd, int n_mix, int T, float eps,
                      float* mixes, int mixes_ld, cudaStream_t s);
bool hc_mix_f16_fused_check(int dev, cudaStream_t s, std::string& err);
#endif

// ---------------------------------------------------------------------------
// 2. Report 7 N2: 3-bit split-plane q3x (106 B / 256 weights) for Broadwell AVX2
//    Implemented in ds4_iq_cpu.cpp (0-ULP bit-exact to ggml IQ2_XXS/IQ2_XS/IQ2_S).
// ---------------------------------------------------------------------------
namespace gguf {

bool iq_cpu_q3x_ok(int type);
size_t iq_cpu_q3x_row_bytes(int type, int n);
void iq_cpu_q3x_convert(int type, const uint8_t* src, size_t src_row, int rows, int n, uint8_t* dst);
void iq_cpu_q3x_gate_up(const IqCpu& f, const uint8_t* gate, const uint8_t* up, const void* const* act, int nt,
                        float* const* ff, int r0, int r1, float limit);
void iq_cpu_q3x_down(const IqCpu& f, const uint8_t* down, const void* const* hq, int nt, float* const* out,
                     int r0, int r1);

// ---------------------------------------------------------------------------
// 3. Report 8 #1: Idle-attn Half-Layer Speculative L3 Pre-Decode Ring (~28-30 MiB/socket)
//    Implemented in ds4_iq_cpu.cpp, orchestrated from ds4_model.cu when lane_l3_predec != 0.
//    Every hit executes 0-ULP bit-exact from L3-hot q4x/q4x16/iq1x/q3x buffers;
//    every miss returns false and falls back 0-ULP identically to normal CPU-lane execution.
// ---------------------------------------------------------------------------
struct L3PreDecEntry {
    int layer = -1;
    int expert = -1;
    int part = -1;      // NUMA socket / half index (0 or 1)
    int kind = 0;       // 0=none, 1=q4x, 2=q4x16, 3=iq1x, 4=q3x
    uint64_t gen = 0;
    const uint8_t* gate = nullptr;
    const uint8_t* up = nullptr;
    const uint8_t* down = nullptr;
};

bool l3_predec_init(int num_sockets, size_t bytes_per_socket, std::string& err);
void l3_predec_reset_gen(uint64_t gen, int layer);
bool l3_predec_fill(uint64_t gen, int layer, int expert, int part,
                    int tg, int td, int n_embd, int n_ff,
                    const uint8_t* gate_src, size_t gate_rb,
                    const uint8_t* up_src, size_t up_rb,
                    const uint8_t* down_src, size_t down_rb);
bool l3_predec_lookup(uint64_t gen, int layer, int expert, int part, L3PreDecEntry& out);
void l3_predec_gate_up(const IqCpu& f, const L3PreDecEntry& e, const void* const* act, int nt,
                       float* const* ff, int r0, int r1, float limit);
void l3_predec_down(const IqCpu& f, const L3PreDecEntry& e, const void* const* hq, int nt,
                    float* const* out, int r0, int r1);
void l3_predec_record_stat(bool hit);
void l3_predec_report();

}   // namespace gguf
}   // namespace maya::ds4
