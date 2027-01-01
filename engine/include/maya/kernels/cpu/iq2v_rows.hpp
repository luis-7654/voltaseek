// include/maya/kernels/cpu/iq2v_rows.hpp - the CPU lane's second-generation IQ2_XXS / IQ2_S rows (iq2v_rows.cpp):
// ggml-cpu's vec_dot to the bit, each form for the CPUs that run it (the caller checks: src/ds4/ds4_iq_cpu.cpp).
#pragma once

#include <cstddef>
#include <cstdint>

namespace maya::kernels::cpu::iq2v {

/// out[t][r - r0] = (row r of w) . act[t] for rows [r0, r1) and t < nt: w's rows hold n values (n % 256 == 0) in rb
/// bytes, act[t] n values as Q8_K.  v: 1 AVX2, 2 AVX2 + AVX-VNNI, 3 AVX-512 F BW VL DQ VBMI BITALG VNNI - for IQ2_XXS;
/// 11-13 the same for IQ2_S.
void rows(int v, const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1);
/// AVX2 + FMA + F16C. Weights start at the first requested row. Optional up shares the Q8 pack.
/// Down writes out[t][offset + r], gate and up use relative rows (offset = 0).
void broadwell_rows(int type, const uint8_t* w, const uint8_t* up, size_t rb, int n, const void* const* act,
                    int nt, float* const* out, float* const* uo, int rows, int offset = 0);
/// AVX2 down rows for IQ2_XXS, IQ2_XS and IQ2_S. Writes absolute out[t][r].
void fast_down(int type, const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out,
               int r0, int r1);
/// AVX2 IQ2_XXS down for one token, absolute output indices.
void xxs_one(const uint8_t* w, size_t rb, int n, const void* const* act, float* const* out, int r0, int r1);
/// The same rows by a second form (MAYA_DS4_IQ2_FAST2): up to 8 tokens a pass, balanced over nt = 1..16 tokens.
void fast_down2(int type, const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1);
/// whether this build has the AVX-VNNI forms (2, 12: the compiler's intrinsics)
bool vnni_form();

}  // namespace maya::kernels::cpu::iq2v
