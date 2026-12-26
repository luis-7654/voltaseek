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
// (Wave 13, TLLX_LIVE_iq_lean) the masks without a table.  spread: 0xff in every byte of x whose top bit is set (one
// PRMT that replicates signs).  signs4: byte i of the mask is bit i of b.  b may hold 7 bits: b << 7, 14, 21, 28 share no
// place, so the sum carries nothing, and byte i's top bit is bit i.  signs3p: bits 4 .. 6 of a 7-bit code, then its
// parity `odd` (0 or 1 more than an even count), ggml's eighth sign.  signs4h: bits 4 .. 7 of b & 0xf0
N8_HD uint32_t spread(uint32_t x) {
#if defined(__CUDA_ARCH__) && !defined(DS4_CUDA_CPU)
    uint32_t r;
    asm("prmt.b32 %0, %1, 0, 47768;" : "=r"(r) : "r"(x));   // (0xba98: bytes 3 2 1 0, each its own sign)
    return r;
#else
    return ((x & 0x80808080u) >> 7) * 255u;
#endif
}
N8_HD uint32_t signs4(uint32_t b) { return spread(b * 0x10204080u); }
N8_HD uint32_t signs3p(uint32_t b, uint32_t ones) { return spread(b * 0x00020408u + (ones << 31)); }
N8_HD uint32_t signs4h(uint32_t b) { return spread(b * 0x01020408u); }
// apply's value in two operations: -g is ~(g - 1) in every byte (each at least 1: no borrow), taken where the mask is set
N8_HD int pick(uint32_t grid, uint32_t signs) {
    const uint32_t neg = 0x01010100u - grid;
#if defined(__CUDA_ARCH__) && !defined(DS4_CUDA_CPU)
    int r;
    asm("lop3.b32 %0, %1, %2, %3, 0xCA;" : "=r"(r) : "r"(signs), "r"(neg), "r"(grid));   // (signs ? neg : grid)
    return r;
#else
    return (int) ((signs & neg) | (~signs & grid));
#endif
}
#undef N8_HD
}  // namespace maya::ds4::n8
