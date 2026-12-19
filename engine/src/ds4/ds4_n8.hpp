#pragma once
#include <cstdint>

namespace maya::ds4::n8 {
#if defined(__CUDACC__) || defined(__HIPCC__)
#define N8_HD __host__ __device__ __forceinline__
#else
#define N8_HD inline
#endif
// Eine Maske pro vier Gitterwerte. Nur im Prolog erzeugen.
N8_HD uint32_t mask(uint32_t bits) {
    return ((((bits & 15u) * 0x10204080u) & 0x80808080u) >> 7) * 255u;
}
N8_HD int apply(uint32_t grid, uint32_t signs) {
    // Alle Beträge liegen in [1,62]. Kein Übertrag zwischen Bytes.
    return (int) ((grid ^ signs) + (signs & 0x01010101u));
}
#undef N8_HD
}  // namespace maya::ds4::n8
