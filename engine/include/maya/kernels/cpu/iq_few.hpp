// include/maya/kernels/cpu/iq_few.hpp - the CPU lane's IQ1_S / IQ2_XXS / IQ2_XS / IQ2_S rows for one to eight tokens
// (iq_few.cpp): ggml-cpu's vec_dot to the bit.  Most of a decode step's lane calls bring an expert one or two tokens.
#pragma once

#include <cstddef>
#include <cstdint>

namespace maya::kernels::cpu::iq_few {

constexpr int kMaxN = 5120, kMaxNt = 8;   // values a row, tokens a call at most
struct Options {
    bool packed = false, lines = false;
};
// The lane owns 4 * E bytes per row. Keep ggml's blocks intact for fallback kernels.
inline const int8_t* packed_qs(const void* act, int nb) {
    return reinterpret_cast<const int8_t*>((reinterpret_cast<uintptr_t>(act) + nb * 292 + 63) & ~uintptr_t(63));
}
/// whether `type` (a ggml type) has these rows; the caller checks the CPU: AVX2, FMA, F16C
bool has(int type);
/// out[t][r - r0] = (row r of w) . act[t] for rows [r0, r1), t < nt: w's rows hold n values (n % 256 == 0, at most
/// kMaxN) in rb bytes, act[t] n values as Q8_K.  fma: IQ1_S's last two float steps as ggml-cpu's build has them (bit 0:
/// the delta sum by FMA, bit 1: the final step)
void rows(int type, const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1, int fma, Options opt = {});
/// Fused gate+up pair: prepares activation scales and (when !opt.packed) aligned qs once for both matrices.
void rows_pair(int type, const uint8_t* gate, const uint8_t* up, size_t rb, int n, const void* const* act, int nt, float* const* go, float* const* uo, int r0, int r1, int fma, Options opt = {});

}  // namespace maya::kernels::cpu::iq_few
