// src/ds4/ds4_q6k_repack.hpp - a ggml Q6_K matrix in a 16-byte-aligned, plane-split layout ("Q6_K_R", w3q6k), the
// same 210 bytes every 256 values, the same codes, scales and d bit for bit: DS4_Q6K_REPACK=1 converts the dense Q6_K
// matrices once at load (on the host, before their upload: no VRAM beyond the matrix itself) and ds4_iq's GEMV and FP16
// rows read this layout instead (iq::kQ6_KR).
//
// Rows go in groups of G = 8 / gcd(K / 256, 8) (K = 1280: 8, 5120: 2, 4096 / 6144: 1) so that a group is a whole number
// of 16-byte chunks: group g is the byte range [g G ld, (g + 1) G ld) of the original matrix (ld = K / 256 * 210) - a
// view of rows [c0, c0 + n) with c0 a multiple of G is again such a matrix, and the conversion works group by group in
// place.  Inside a group (nsb = K / 32 sub-blocks a row, nb = K / 256 blocks), row i of G:
//   QA  [G][nsb][16]  at 0              four code words of each sub-block (values 0..15 and the leftovers' a / b bits)
//   QB  [G][nsb][8]   at G nsb 16       two code words (values 16..23)
//   SC  [G][nsb][2]   at G nsb 24       the sub-block's two int8 scales (ggml's scales[2 ib], [2 ib + 1])
//   D   [G][nb][2]    at G nsb 26       the block's F16 d
// (G = 8, K = 1280: SC [nb][G][8][2] and D [nb][G][2] - block by block, the 8 rows of each side by side.  The eight-lane
// Q-B kernel takes one block of 4 rows a step: 64 contiguous bytes of scales and 8 of d, where 4 rows' 16 + 2 bytes 80
// apart pulled a 32-byte sector each.  RowOff::step, sc_step, d_step: every reader's one formula)
// A sub-block's 32 codes v (0..63, ggml's ql / qh) become u = v ^ 32 = (v - 32) & 63, the 6-bit two's complement of
// q = v - 32, kept in 6 words W0..W5: byte e of W_t (t < 6) is u[4 t + e] << 2 | f(t, e), and the 2-bit leftovers f
// hold the last 8 values: u[24 + e] = f(0, e) + 4 f(1, e) + 16 f(2, e), u[28 + e] = f(3, e) + 4 f(4, e) + 16 f(5, e).
// Decoded (q6r_words): eight dp4a words whose bytes are 4 q (W_t & 0xFCFCFCFC: one LOP each; the last two: 6 ops) - the
// dot of them is 4 times the dot of q, exactly, and d / 4 (exact) takes the 4 back out: d/4 * float(4 n) rounds the same
// real number d n as ggml's d * float(n) (|n| <= 2^24: both integers exact in F32), so every sum is the old kernels'.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define Q6R_HD __host__ __device__ __forceinline__
#else
#define Q6R_HD inline
#endif

namespace maya::ds4::q6r {

constexpr int kBlockBytes = 210;

// Host-side switches shared by the GGUF quantizer and the IQ dispatch. A live
// override lasts until the next reload. A missing key restores the environment.
struct Switch {
    std::atomic<int> live{-1};
    bool start;
    Switch(const char* primary, const char* alias) {
        const char* p = std::getenv(primary);
        if (!p) p = std::getenv(alias);
        start = p && std::strcmp(p, "1") == 0;
    }
    bool on() const {
        const int v = live.load(std::memory_order_relaxed);
        return v < 0 ? start : v == 1;
    }
};
inline Switch x_planes{"MAYA_DS4_Q6K_X_PLANES", "DS4_Q6K_X_PLANES"};
inline Switch f16_warp{"MAYA_DS4_Q6K_F16_WARP", "DS4_Q6K_F16_WARP"};
inline Switch qb8{"MAYA_DS4_Q6K_QB8", "DS4_Q6K_QB8"};
inline Switch triplet{"MAYA_DS4_Q6K_TRIPLET", "DS4_Q6K_TRIPLET"};
inline Switch stage_all{"MAYA_DS4_Q6K_STAGE", "DS4_Q6K_STAGE"};
// (TLLX_LIVE_q6r_v5) 1: two rows a warp for NC=2; 2: two rows a warp for NC=2..6 staged
inline std::atomic<int> v5{0};
// (Wave 9B, TLLX_LIVE_q6r_wide=0|1) widen Q6_K_R staging to NC=4..6 K=6144 (eg_wkv on 6+0), NC=7..12 K=5120, and QB8 NC=9..16
inline std::atomic<int> wide_stage{0};
// (Wave 16A, TLLX_LIVE_dense_q6r_cap=0|1) keep QB8/K=6144 wide staging, cap Q6PS_ at NC<=8 so NC=9..12 keep 2 blocks/SM
inline std::atomic<int> cap_stage{0};
// Wave 17. Decide the activation layout before any producer or reader runs.
inline std::atomic<int> occ_mode{0};      // 1: L1, 2: one 32-sub-block stripe shared by eight warps
inline std::atomic<int> allow_ncol12{0};
inline std::atomic<int> wmma_fast{0};
// (Wave 9C, #13, TLLX_LIVE_q6r_wmma=0|1|2|3) Volta FP16 Tensor Core WMMA for Q6_K_R (1: NC>=4, 2: NC>=3, 3: NC>=6)
inline std::atomic<int> wmma_mode{0};

template <typename Job>
inline bool can_wmma(int mode, const Job* jobs, int count, int repacked_type) {
    if (count < 1 || count > 8) return false;
    // The new switch works independently. An existing Wave 9 override
    // keeps its original path for a batch containing narrower jobs.
    if (mode <= 0 && !wmma_fast.load(std::memory_order_relaxed)) return false;
    const int min_c = mode <= 0 ? 8 : mode == 2 ? 3 : mode == 3 ? 6 : 4;
    for (int j = 0; j < count; ++j)
        if (jobs[j].type != repacked_type || jobs[j].ncol < min_c || jobs[j].ncol > 16 ||
            jobs[j].k < 256 || jobs[j].k % 256 != 0 || jobs[j].n < 16 || jobs[j].xf == nullptr)
            return false;
    return true;
}

constexpr int kTripletMaxK = 6144;
Q6R_HD constexpr int stage_entries(int nc) {
    return nc <= 3 ? 3 * (kTripletMaxK / 32) : nc <= 6 ? nc * (kTripletMaxK / 32) : nc <= 12 ? nc * 160 : nc * 128;
}
template <typename Job>
inline bool can_triplet(const Job* jobs, int count) {
    if (count < 1 || count > 8) return false;
    for (int j = 0; j < count; ++j)
        if (jobs[j].ncol != 3 || jobs[j].k <= 0 || jobs[j].k > kTripletMaxK || jobs[j].k % 256) return false;
    return true;
}
template <typename Job>
inline bool can_stage(const Job* jobs, int count, int nc, bool wide = false) {
    if (count < 1 || count > 8 || nc < 2 || nc > (wide ? 12 : 8)) return false;
    const int cap = (!wide && nc >= 7) ? nc * 128 : stage_entries(nc);
    for (int j = 0; j < count; ++j)
        if (jobs[j].ncol != nc || jobs[j].k <= 0 || jobs[j].k % 256 || nc * (jobs[j].k / 32) > cap) return false;
    return true;
}

// Each 8-lane group owns a full Q-B row. The original 32-lane chains
// have five groups of eight sub-blocks. Visit them in reduction order.
Q6R_HD int qb8_block(int step, int lane) {
    return (step == 0 ? 0 : step == 1 ? 32 : step == 2 ? 16 : step == 3 ? 8 : 24) + (lane & 7);
}
inline bool can_qb8(int jobs, int k, int rows, int cols) {
    return jobs == 1 && k == 1280 && rows > 0 && rows % 8 == 0 && cols >= 1 && cols <= 16;
}

// (v5) two rows a warp: rows of whole 32-lane steps (k a multiple of 1024) in groups of one or two,
// so that a warp's pair lies in one group or in two groups of a row.  wide=false (v5=1): NC==2;
// wide=true (v5=2, staged): NC in 2..6 (covers solo 3+3, 2-user 4+4, 3-user 6+6 without spilling)
template <typename Job>
inline bool can_pair(const Job* jobs, int count, int nc, bool wide = false) {
    if (count < 1 || count > 8) return false;
    if (wide ? (nc < 2 || nc > 6) : (nc != 2)) return false;
    for (int j = 0; j < count; ++j)
        if (jobs[j].ncol != nc || jobs[j].k < 1024 || jobs[j].k > kTripletMaxK || jobs[j].k % 1024) return false;
    return true;
}

// One column still takes k bytes. All low 16-byte halves come first, then all
// high halves. The activation scales and the DP4A word order are unchanged.
Q6R_HD int x_index(int k, int kb, int lane) {
    return kb * 16 + (lane & 15) + (lane >= 16 ? k / 2 : 0);
}

// All readers of a shared Q8 rounding must agree on its byte layout. Only
// choose planes when the entire batched rounding feeds repacked Q6_K jobs.
template <typename Job>
inline bool can_plane(bool batch, int q8_jobs, const Job* jobs, int count, int repacked_type) {
    if (!batch || q8_jobs || count < 1 || count > 8) return false;
    for (int j = 0; j < count; ++j) {
        if (jobs[j].type != repacked_type || jobs[j].ncol != jobs[0].ncol ||
            jobs[j].ncol < 1 || jobs[j].ncol > 16 || jobs[j].k <= 0 || jobs[j].k % 256) return false;
        // The 12/13-column kernels regressed on several long rows on V100.
        // Keep only Q-B at these widths. Decide before sharing or consuming xq.
        if ((jobs[j].ncol == 12 || jobs[j].ncol == 13) && jobs[j].k != 1280 &&
            !allow_ncol12.load(std::memory_order_relaxed)) return false;
    }
    return true;
}

/// rows a group: the fewest whose bytes are a multiple of 16 (k a multiple of 256)
Q6R_HD int group_rows(int k) {
    const int nb = k / 256;
    int g = 1;
    while (g < 8 && nb % (2 * g) == 0) g *= 2;   // g = gcd(nb, 8)
    return 8 / g;
}
Q6R_HD size_t row_bytes(int k) { return (size_t) (k / 256) * kBlockBytes; }

/// row i (of G) of a group: its planes' offsets from the group's first byte.  step: D's bytes from a block of the row to
/// its next, an eighth of SC's (16: the 8 rows' blocks side by side, SC and D by block, G = 8; 2: a row's own together)
struct RowOff {
    size_t qa, qb, sc, d;
    int step;
};
Q6R_HD constexpr int d_apart(int G) { return G == 8 ? 16 : 2; }
Q6R_HD RowOff row_off(int k, int G, int i, int step) {   // (step: d_apart(G), where the caller has it as a constant)
    const size_t nsb = (size_t) k / 32, nb = (size_t) k / 256;
    RowOff o;
    o.step = step;
    o.qa = (size_t) i * nsb * 16;
    o.qb = (size_t) G * nsb * 16 + (size_t) i * nsb * 8;
    o.sc = (size_t) G * nsb * 24 + (step == 16 ? (size_t) i * 16 : (size_t) i * nsb * 2);
    o.d = (size_t) G * nsb * 26 + (step == 16 ? (size_t) i * 2 : (size_t) i * nb * 2);
    return o;
}
Q6R_HD RowOff row_off(int k, int G, int i) { return row_off(k, G, i, d_apart(G)); }
/// sub-block kb's two scales, its block's d: bytes past the row's sc / d.  (kb step apart but for a part that kb & 7 alone
/// sets: a lane, whose sub-blocks lie 8 n apart, adds that once - sc_lane - and has one multiplication a load)
Q6R_HD int sc_lane(int kb, int step) { return (kb & 7) * (2 - step); }
Q6R_HD int sc_step(int kb, int step) { return kb * step + sc_lane(kb, step); }
Q6R_HD int d_step(int kb, int step) { return (kb >> 3) * step; }
/// row r of a repacked matrix at w (rows ld = row_bytes(k) apart in the original's terms): its planes' addresses
Q6R_HD RowOff row_at(int k, int r, size_t ld, int step) {
    const int G = group_rows(k);
    const int i = r % G;
    RowOff o = row_off(k, G, i, step);
    const size_t base = (size_t) (r - i) * ld;
    o.qa += base;
    o.qb += base;
    o.sc += base;
    o.d += base;
    return o;
}
Q6R_HD RowOff row_at(int k, int r, size_t ld) { return row_at(k, r, ld, d_apart(group_rows(k))); }

Q6R_HD uint32_t leftover(uint32_t a, uint32_t b, uint32_t c) {
    constexpr uint32_t M = 0x03030303u;
    return ((a & M) << 2) | ((b & M) << 4) | ((c & M) << 6);
}

// Two words for each lane's eight FP16 outputs. Lane 3 reads pair (w4,w5)
// too, and combines it with the words from lanes 0 and 1.
Q6R_HD void f16_words(int p, uint32_t a, uint32_t b, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
                      uint32_t& lo, uint32_t& hi) {
    lo = p == 3 ? leftover(w0, w1, w2) : a & 0xFCFCFCFCu;
    hi = p == 3 ? leftover(w3, a, b) : b & 0xFCFCFCFCu;
}

/// the 8 dp4a words (bytes 4 q, q = v - 32) of a sub-block from its 6 stored words
Q6R_HD void q6r_words(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4, uint32_t w5, uint32_t (&q)[8]) {
    const uint32_t H = 0xFCFCFCFCu;
    q[0] = w0 & H;
    q[1] = w1 & H;
    q[2] = w2 & H;
    q[3] = w3 & H;
    q[4] = w4 & H;
    q[5] = w5 & H;
    q[6] = leftover(w0, w1, w2);
    q[7] = leftover(w3, w4, w5);
}

// Four bytes of 4*q from q6r_words have zero low bits. Undo the sign
// flip and shift in parallel, then interleave each pair with 0x64.
// Half(1024 + q + 32) - Half(1056) gives q exactly.
Q6R_HD uint32_t biased_codes(uint32_t w) { return (w ^ 0x80808080u) >> 2; }
template <int Pair>
Q6R_HD uint32_t biased_halves(uint32_t bytes) {
    static_assert(Pair == 0 || Pair == 1);
#if defined(__CUDA_ARCH__) && !defined(MAYA_USE_HIP) && !defined(DS4_CUDA_CPU)
    return __byte_perm(bytes, 0x64646464u, Pair ? 0x4342 : 0x4140);
#else
    const uint32_t x = bytes >> (16 * Pair);
    return 0x64006400u | (x & 255u) | ((x & 0xff00u) << 8);
#endif
}

// ---------------------------------------------------------------- host: the conversion and its inverse
/// ggml's 6-bit code v (0..63) of value i (0..31) of sub-block ib (0..7) of a Q6_K block
inline int q6k_code(const uint8_t* blk, int ib, int i) {
    const int hf = ib >> 2, qt = ib & 3;
    const int l = (blk[64 * hf + 32 * (qt & 1) + i] >> (4 * (qt >> 1))) & 15;
    const int h = (blk[128 + 32 * hf + i] >> (2 * qt)) & 3;
    return l | (h << 4);
}
/// a sub-block's 32 codes as its 6 stored words (24 bytes, little-endian words)
inline void encode_sub(const int (&v)[32], uint8_t (&out)[24]) {
    int u[32];
    for (int i = 0; i < 32; ++i) u[i] = (v[i] ^ 32) & 63;
    for (int t = 0; t < 6; ++t)
        for (int e = 0; e < 4; ++e) {
            const int src = t < 3 ? 24 + e : 28 + e;    // (the leftover value whose 2-bit field this byte keeps)
            const int f = (u[src] >> (2 * (t % 3))) & 3;
            out[4 * t + e] = (uint8_t) ((u[4 * t + e] << 2) | f);
        }
}
inline void decode_sub(const uint8_t (&in)[24], int (&v)[32]) {
    for (int t = 0; t < 6; ++t)
        for (int e = 0; e < 4; ++e) v[4 * t + e] = ((in[4 * t + e] >> 2) & 63) ^ 32;
    for (int e = 0; e < 4; ++e) {
        const int a = (in[e] & 3) | (in[4 + e] & 3) << 2 | (in[8 + e] & 3) << 4;
        const int b = (in[12 + e] & 3) | (in[16 + e] & 3) << 2 | (in[20 + e] & 3) << 4;
        v[24 + e] = a ^ 32;
        v[28 + e] = b ^ 32;
    }
}
/// one group (G rows of k values) from the original bytes src to the repacked bytes dst (same size, not overlapping)
inline void repack_group(const uint8_t* src, uint8_t* dst, int k, int G) {
    const int nsb = k / 32, nb = k / 256;
    const size_t ld = row_bytes(k);
    for (int i = 0; i < G; ++i) {
        const uint8_t* row = src + (size_t) i * ld;
        const RowOff o = row_off(k, G, i);
        for (int kb = 0; kb < nsb; ++kb) {
            const uint8_t* blk = row + (size_t) (kb >> 3) * kBlockBytes;
            int v[32];
            for (int j = 0; j < 32; ++j) v[j] = q6k_code(blk, kb & 7, j);
            uint8_t w[24];
            encode_sub(v, w);
            std::memcpy(dst + o.qa + (size_t) kb * 16, w, 16);
            std::memcpy(dst + o.qb + (size_t) kb * 8, w + 16, 8);
            std::memcpy(dst + o.sc + sc_step(kb, o.step), blk + 192 + 2 * (kb & 7), 2);
        }
        for (int b = 0; b < nb; ++b)
            std::memcpy(dst + o.d + d_step(8 * b, o.step), row + (size_t) b * kBlockBytes + 208, 2);
    }
}
/// the inverse: the original Q6_K bytes of a group
inline void unpack_group(const uint8_t* src, uint8_t* dst, int k, int G) {
    const int nsb = k / 32, nb = k / 256;
    const size_t ld = row_bytes(k);
    for (int i = 0; i < G; ++i) {
        uint8_t* row = dst + (size_t) i * ld;
        std::memset(row, 0, ld);
        const RowOff o = row_off(k, G, i);
        for (int kb = 0; kb < nsb; ++kb) {
            uint8_t* blk = row + (size_t) (kb >> 3) * kBlockBytes;
            const int ib = kb & 7, hf = ib >> 2, qt = ib & 3;
            uint8_t w[24];
            std::memcpy(w, src + o.qa + (size_t) kb * 16, 16);
            std::memcpy(w + 16, src + o.qb + (size_t) kb * 8, 8);
            int v[32];
            decode_sub(w, v);
            for (int j = 0; j < 32; ++j) {
                blk[64 * hf + 32 * (qt & 1) + j] |= (uint8_t) ((v[j] & 15) << (4 * (qt >> 1)));
                blk[128 + 32 * hf + j] |= (uint8_t) (((v[j] >> 4) & 3) << (2 * qt));
            }
            std::memcpy(blk + 192 + 2 * ib, src + o.sc + sc_step(kb, o.step), 2);
        }
        for (int b = 0; b < nb; ++b)
            std::memcpy(row + (size_t) b * kBlockBytes + 208, src + o.d + d_step(8 * b, o.step), 2);
    }
}
/// a whole matrix of n rows (n a multiple of group_rows(k)) in place, through one group's scratch (<= 8 rows) a thread;
/// groups are independent, so a large matrix is split over up to DS4_Q6K_REPACK_THREADS (default 8) host threads - the
/// bytes are the same whatever the split
inline bool repack_matrix(uint8_t* w, int n, int k, bool back = false) {
    if (k <= 0 || k % 256 != 0 || n <= 0) return false;
    const int G = group_rows(k);
    if (n % G != 0) return false;
    const size_t gb = (size_t) G * row_bytes(k);
    const int ng = n / G;
    auto run = [=](int g0, int g1) {
        std::vector<uint8_t> tmp(gb);
        for (int g = g0; g < g1; ++g) {
            uint8_t* p = w + (size_t) g * gb;
            if (back) unpack_group(p, tmp.data(), k, G);
            else repack_group(p, tmp.data(), k, G);
            std::memcpy(p, tmp.data(), gb);
        }
    };
    static const int env_threads = [] {
        const char* v = std::getenv("DS4_Q6K_REPACK_THREADS");
        const int t = v != nullptr ? std::atoi(v) : 8;
        return t < 1 ? 1 : t > 64 ? 64 : t;
    }();
    int nt = (int) std::min<size_t>((size_t) env_threads, (size_t) n * row_bytes(k) / ((size_t) 4 << 20) + 1);
    nt = std::max(1, std::min(nt, ng));
    if (nt == 1) {
        run(0, ng);
        return true;
    }
    std::vector<std::thread> th;
    th.reserve((size_t) nt);
    for (int t = 0; t < nt; ++t) th.emplace_back(run, (int) ((long long) ng * t / nt), (int) ((long long) ng * (t + 1) / nt));
    for (auto& x : th) x.join();
    return true;
}

}  // namespace maya::ds4::q6r
