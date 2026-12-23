// src/ds4/ds4_iq_repack.hpp - an IQ1_S or IQ2_XXS expert matrix as VRAM holds it with MAYA_DS4_IQ_REPACK=1: the GGUF's
// own bytes, none added, a block's parts taken apart into planes over 8 rows (IQ1_S_R, IQ2_XXS_R).
//
// A GGUF block is d (F16), then 48 or 64 bytes for its 8 sub-blocks of 32 values: 50 and 66 bytes, on 2-byte addresses.
// A warp that decodes 32 sub-blocks reads them in 4 (IQ1_S) or 5 (IQ2_XXS) loads of 16 bits a lane.  In planes the same
// bytes come in one 32-bit and two 16-bit loads, or in one 64-bit and one 16-bit load, side by side.  A group of 8 rows is
// the byte range the GGUF's rows had (8 x 50 nb bytes: a multiple of 16), so a matrix is repacked group by group in
// place, and rows r0 .. of a matrix with r0 a multiple of 8 are such a matrix again.  With o = the row's and the block's
// place (Place), a group holds:
//   IQ1_S_R    QS at o (32 bytes a block: qs), QH at 256 nb + o / 2 (16: qh), D at 384 nb + o / 16 (2: d)
//   IQ2_XXS_R  Q at 2 o (64 bytes a block: each sub-block's 4 index bytes, then its signs and scale), D at 512 nb + o / 16
// A row of 8 blocks or more (gate, up: 20) keeps its blocks together: a warp takes one or two whole rows.  A shorter one
// (a member's down: 4 or 5) has the 8 rows' blocks side by side, block after block: a warp takes a block of 4 rows.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define IQR_HD __host__ __device__ __forceinline__
#else
#define IQR_HD inline
#endif

namespace maya::ds4::iqr {

constexpr int kRows = 8;                         // rows a group
constexpr int kXxs = 16, kIq1s = 19;             // ggml's types
constexpr int kXxsR = 116, kIq1sR = 119;         // ... repacked: not ggml type ids, never in a file

IQR_HD constexpr bool packed(int type) { return type == kXxsR || type == kIq1sR; }
/// the type a matrix of `type` is held as in VRAM (0: as it is)
IQR_HD constexpr int packed_of(int type) { return type == kXxs ? kXxsR : type == kIq1s ? kIq1sR : 0; }
IQR_HD constexpr int block_bytes(int type) { return type == kXxsR || type == kXxs ? 66 : 50; }

/// where row i (0 .. 7) and block b of a group lie, as an offset among 32-byte blocks: o = i row + b block
struct Place {
    int row, block;
};
IQR_HD constexpr Place place(int nb) { return nb < kRows ? Place{32, 256} : Place{32 * nb, 32}; }
/// the planes' first bytes in a group of rows of nb blocks: QH's (IQ1_S_R alone) and D's
IQR_HD constexpr int qh_at(int nb) { return 256 * nb; }
IQR_HD constexpr int d_at(int type, int nb) { return (type == kXxsR ? 512 : 384) * nb; }

/// n rows of k values (k a multiple of 256, n of 8) at w from the GGUF's blocks to `type`'s planes, or back; false: a shape
/// it does not take, nothing written.  Through one group's copy: any thread, any rows' split alike
inline bool repack(int type, uint8_t* w, int n, int k, bool back = false) {
    if (!packed(type) || k <= 0 || k % 256 != 0 || n < 0 || n % kRows != 0) return false;
    const int nb = k / 256, B = block_bytes(type);
    const Place p = place(nb);
    const size_t rb = (size_t) nb * B, gb = kRows * rb;
    thread_local std::vector<uint8_t> tmp;
    tmp.resize(gb);
    for (uint8_t* g = w; g < w + (size_t) (n / kRows) * gb; g += gb) {
        std::memcpy(tmp.data(), g, gb);
        uint8_t* const planes = back ? tmp.data() : g;
        uint8_t* const blocks = back ? g : tmp.data();
        const auto move = [&](uint8_t* plane, uint8_t* block, size_t bytes) {
            back ? std::memcpy(block, plane, bytes) : std::memcpy(plane, block, bytes);
        };
        for (int i = 0; i < kRows; ++i)
            for (int b = 0; b < nb; ++b) {
                uint8_t* const x = blocks + (size_t) i * rb + (size_t) b * B;
                const size_t o = (size_t) (i * p.row + b * p.block);
                move(planes + d_at(type, nb) + o / 16, x, 2);
                if (type == kXxsR) move(planes + 2 * o, x + 2, 64);
                else move(planes + o, x + 2, 32), move(planes + qh_at(nb) + o / 2, x + 34, 16);
            }
    }
    return true;
}

}  // namespace maya::ds4::iqr
