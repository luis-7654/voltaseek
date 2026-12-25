// src/ds4/ds4_iq_repack.hpp - an IQ1_S or IQ2_XXS expert matrix as VRAM holds it with MAYA_DS4_IQ_REPACK=1: the GGUF's
// own bits, none added, a block's parts taken apart into planes over 8 rows (IQ1_S_R, IQ2_XXS_R).
//
// A GGUF block is d (F16), then 48 or 64 bytes for its 8 sub-blocks of 32 values: 50 and 66 bytes, on 2-byte addresses.
// A warp that decodes 32 sub-blocks reads them in 4 (IQ1_S) or 5 (IQ2_XXS) loads of 16 bits a lane.  In planes the same
// bits come in one 32-bit and two 16-bit loads, or in one 64-bit and one 16-bit load, side by side.  A group of 8 rows is
// the byte range the GGUF's rows had (8 x 50 nb bytes: a multiple of 16), so a matrix is repacked group by group in
// place, and rows r0 .. of a matrix with r0 a multiple of 8 are such a matrix again.  With o = the row's and the block's
// place (Place), a group holds:
//   IQ1_S_R    QS at o (32 bytes a block), QH at 256 nb + o / 2 (16), D at 384 nb + o / 16 (2: d)
//   IQ2_XXS_R  Q at 2 o (64 bytes a block: each sub-block's 4 index bytes, then its signs and scale), D at 512 nb + o / 16
// A row of 8 blocks or more (gate, up: 20) keeps its blocks together: a warp takes one or two whole rows.  A shorter one
// (a member's down: 3 to 6) has the 8 rows' blocks side by side, block after block: a warp takes a block of 4 rows.
//
// IQ1_S's sub-block is 48 bits: four 11-bit grid indices f0 .. f3, 3 bits k of its scale, its delta's sign b.  The GGUF
// keeps every index in two pieces, a byte in qs and 3 bits in qh.  Here (Iq1) an index lies whole at bit 2 - masked, it is
// the byte address of its 4-byte grid entry - or one shift from there, k on top, f3 in what is left:
//   QS   f3 bits 8, 9 | f0 << 2 | f1 << 13 | f3 bits 0 .. 7 << 24
//   QH   f3 bit 10 | b << 1 | f2 << 2 | k << 13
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

constexpr int kRows = 8;                                   // rows a group
constexpr int kXxs = 16, kXs = 17, kIq1s = 19, kS = 22;  // ggml's types
constexpr int kXxsR = 116, kXsR = 117, kIq1sR = 119, kSR = 122;   // ... repacked: not ggml type ids, never in a file

IQR_HD constexpr bool packed(int type) { return type == kXxsR || type == kXsR || type == kIq1sR || type == kSR; }
/// the type a matrix of `type` is held as in VRAM (0: as it is)
IQR_HD constexpr int packed_of(int type) {
    return type == kXxs ? kXxsR : type == kXs ? kXsR : type == kIq1s ? kIq1sR : type == kS ? kSR : 0;
}
IQR_HD constexpr int block_bytes(int type) {
    return type == kSR || type == kS ? 82 : type == kXsR || type == kXs ? 74 : type == kXxsR || type == kXxs ? 66 : 50;
}

/// where row i (0 .. 7) and block b of a group lie, as an offset among 32-byte blocks: o = i row + b block
struct Place {
    int row, block;
};
IQR_HD constexpr Place place(int nb) { return nb < kRows ? Place{32, 256} : Place{32 * nb, 32}; }
/// the planes' first bytes in a group of rows of nb blocks: QH's (IQ1_S_R), SC's (IQ2_XS_R) / HS's (IQ2_S_R) and D's
IQR_HD constexpr int qh_at(int nb) { return 256 * nb; }
IQR_HD constexpr int sc_at(int nb) { return 512 * nb; }
IQR_HD constexpr int d_at(int type, int nb) {
    return (type == kSR ? 640 : type == kXsR ? 576 : type == kXxsR ? 512 : 384) * nb;
}

/// what the window kernels (ds4_iq_planes.cuh) take: a gate and an up of n rows of k values, or a down
IQR_HD constexpr bool takes(bool gate_up, int n, int k) {
    return n > 0 && n % 16 == 0 && (gate_up ? k >= 2048 && k <= 8192 && k % 1024 == 0 : k > 0 && k < 2048 && k % 256 == 0);
}

/// a sub-block of IQ1_S: its words in QS and QH (qh: 16 bits)
struct Iq1 {
    uint32_t qs, qh;
};
/// ... from the GGUF's, q: the 4 index bytes, h: their 3 top bits each, k << 12, b << 15
IQR_HD constexpr Iq1 iq1_in(uint32_t q, uint32_t h) {
    const uint32_t f0 = (q & 255u) | (h & 7u) << 8, f1 = (q >> 8 & 255u) | (h >> 3 & 7u) << 8,
                   f2 = (q >> 16 & 255u) | (h >> 6 & 7u) << 8, f3 = q >> 24 | (h >> 9 & 7u) << 8;
    return Iq1{(f3 >> 8 & 3u) | f0 << 2 | f1 << 13 | f3 << 24, f3 >> 10 | (h >> 15 & 1u) << 1 | f2 << 2 | (h >> 12 & 7u) << 13};
}
/// index l of a sub-block held so; its delta's sign; its scale 2 k + 1
IQR_HD constexpr uint32_t iq1_index(uint32_t qs, uint32_t qh, int l) {
    return l == 3 ? qs >> 24 | (qs & 3u) << 8 | (qh & 1u) << 10 : (l == 2 ? qh >> 2 : l == 1 ? qs >> 13 : qs >> 2) & 2047u;
}
IQR_HD constexpr uint32_t iq1_neg(uint32_t qh) { return qh & 2u; }
IQR_HD constexpr uint32_t iq1_scale(uint32_t qh) { return qh >> 12 | 1u; }
/// ... and back: the GGUF's q (qs) and h (qh)
IQR_HD constexpr Iq1 iq1_out(uint32_t qs, uint32_t qh) {
    return Iq1{(qs >> 2 & 255u) | (qs >> 13 & 255u) << 8 | (qh >> 2 & 255u) << 16 | (qs >> 24) << 24,
               (qs >> 10 & 7u) | (qs >> 21 & 7u) << 3 | (qh >> 10 & 7u) << 6 | (qs & 3u) << 9 | (qh & 1u) << 11 |
                   (qh >> 13) << 12 | (qh >> 1 & 1u) << 15};
}
/// a block's 8 sub-blocks, qs and qh from one place to another, in or back (plain loops: vectors of them)
template <bool BACK>
inline void iq1_block(const uint8_t* qs, const uint8_t* qh, uint8_t* to_qs, uint8_t* to_qh) {
    uint32_t q[8], h[8];
    uint16_t w[8];
    std::memcpy(q, qs, sizeof q);
    std::memcpy(w, qh, sizeof w);
    for (int s = 0; s < 8; ++s) h[s] = w[s];
    for (int s = 0; s < 8; ++s) {
        const Iq1 to = BACK ? iq1_out(q[s], h[s]) : iq1_in(q[s], h[s]);
        q[s] = to.qs;
        h[s] = to.qh;
    }
    for (int s = 0; s < 8; ++s) w[s] = (uint16_t) h[s];
    std::memcpy(to_qs, q, sizeof q);
    std::memcpy(to_qh, w, sizeof w);
}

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
                else if (type == kXsR) {
                    move(planes + 2 * o, x + 2, 64);
                    move(planes + sc_at(nb) + o / 4, x + 66, 8);
                } else if (type == kSR) {
                    uint8_t* const qp = planes + 2 * o;
                    uint8_t* const hp = planes + sc_at(nb) + o / 2;
                    for (int s = 0; s < 8; ++s) {
                        move(qp + 8 * s, x + 2 + 4 * s, 4);
                        move(qp + 8 * s + 4, x + 34 + 4 * s, 4);
                        if (back) {
                            x[66 + s] = hp[2 * s];
                            x[74 + s] = hp[2 * s + 1];
                        } else {
                            hp[2 * s] = x[66 + s];
                            hp[2 * s + 1] = x[74 + s];
                        }
                    }
                } else if (back) iq1_block<true>(planes + o, planes + qh_at(nb) + o / 2, x + 2, x + 34);
                else iq1_block<false>(x + 2, x + 34, planes + o, planes + qh_at(nb) + o / 2);
            }
    }
    return true;
}

}  // namespace maya::ds4::iqr
