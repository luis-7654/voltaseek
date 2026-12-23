// include/maya/kernels/cpu/iq_one.hpp - the CPU lane's IQ1_S / IQ2_XXS / IQ2_XS / IQ2_S rows for one token
// (iq_one.cpp): ggml-cpu's vec_dot to the bit.  Most of a decode step's lane calls bring an expert one token.
#pragma once

#include <cstddef>
#include <cstdint>

namespace maya::kernels::cpu::iq_one {

constexpr int kMaxN = 5120;   // values a row at most
/// whether `type` (a ggml type) has these rows; the caller checks the CPU: AVX2, FMA, F16C
bool has(int type);
/// out[r - r0] = (row r of w) . act for rows [r0, r1): w's rows hold n values (n % 256 == 0, at most kMaxN) in rb bytes,
/// act n values as Q8_K.  fma: IQ1_S's last two float steps as ggml-cpu's build has them (bit 0: the delta sum by FMA,
/// bit 1: the final step)
void rows(int type, const uint8_t* w, size_t rb, int n, const void* act, float* out, int r0, int r1, int fma);

}  // namespace maya::kernels::cpu::iq_one
