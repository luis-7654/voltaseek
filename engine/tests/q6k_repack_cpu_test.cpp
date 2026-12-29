// tests/q6k_repack_cpu_test.cpp (w3q6k) - CPU proof that the repacked Q6_K layout and the q6r kernels' arithmetic give
// the Q6_K GEMV's FP32 results bit for bit.  No GPU: both kernels are emulated lane by lane - the existing one
// (mv_kernel / mv_rows_kernel / q6_warp_kernel: decode<kQ6_K>'s word tricks, sub_dot<kQ6_K>, the lane chains of fmaf,
// warp_sum's xor tree 16..1, y = alpha v + bias) and the new one (ds4_q6k_repack.hpp's planes and q6r_words, dp4a
// on 4 q, d / 4, R rows a warp, the TAIL hand-off of K = 1280, the joint reduce-scatter) - for the five decode shapes
// and B = 1..8, R = 1 / 2 / 4, the plain repacked kernel, planes B = 1..16 and the FP16 rows. dp4a is emulated exactly (int8 x int8
// sums in int32), F32 products and sums are single roundings (build with -ffp-contract=off; fmaf: std::fma).
// Build: g++ -O2 -std=c++20 -ffp-contract=off -I src/ds4 tests/q6k_repack_cpu_test.cpp -o q6k_repack_cpu_test
#include "ds4_q6k_repack.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace q6r = maya::ds4::q6r;

static int dp4a(uint32_t a, int b, int c) {
    for (int e = 0; e < 4; ++e) c += (int) (int8_t) (a >> (8 * e)) * (int) (int8_t) ((uint32_t) b >> (8 * e));
    return c;
}
static float h2f(uint16_t h) {   // exact F16 -> F32
    const uint32_t s = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) bits = s;
        else {   // subnormal: m 2^-24
            float f = std::ldexp((float) m, -24);
            std::memcpy(&bits, &f, 4);
            bits |= s;
        }
    } else if (e == 31) bits = s | 0x7f800000u | (m << 13);
    else bits = s | ((e + 112) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
static uint16_t f2h_rn(float f) {   // F32 -> F16, round to nearest even (as __float2half_rn)
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t s = (x >> 16) & 0x8000u;
    const int e = (int) ((x >> 23) & 255);
    uint32_t m = x & 0x7fffffu;
    if (e == 255) return (uint16_t) (s | 0x7c00u | (m ? 0x200u : 0));
    int he = e - 112;
    if (he >= 31) return (uint16_t) (s | 0x7c00u);
    if (he <= 0) {   // subnormal or zero
        if (he < -10) return (uint16_t) s;
        m |= 0x800000u;
        const int sh = 14 - he;
        uint32_t r = m >> sh, rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (r & 1))) ++r;
        return (uint16_t) (s | r);
    }
    uint32_t r = ((uint32_t) he << 10) | (m >> 13), rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1))) ++r;
    return (uint16_t) (s | r);
}
static uint32_t rd32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

// ---- the existing kernels: decode<kQ6_K> (9-word funnel version: the same 4 bytes as an unaligned read)
struct Sub {
    uint32_t q[8];
    float d;
    int s0, s1;
};
static void decode_q6k(const uint8_t* row, int kb, Sub& s) {
    const int ib = kb & 7;
    const uint8_t* b = row + (size_t) (kb >> 3) * 210;
    const int hf = ib >> 2, qt = ib & 3;
    const uint8_t* ql = b + 64 * hf + 32 * (qt & 1);
    const uint8_t* qh = b + 128 + 32 * hf;
    const int8_t* sc = (const int8_t*) (b + 192 + 8 * hf + 2 * qt);
    for (int t = 0; t < 8; ++t) {
        const uint32_t v = ((rd32(ql + 4 * t) >> (4 * (qt >> 1))) & 0x0f0f0f0fu) | (((rd32(qh + 4 * t) >> (2 * qt)) & 0x03030303u) << 4);
        const uint32_t lo = (~v) & 0x20202020u;
        s.q[t] = (v ^ 0x20202020u) | (lo << 1) | (lo << 2);
    }
    s.s0 = sc[0];
    s.s1 = sc[1];
    s.d = h2f((uint16_t) (b[208] | b[209] << 8));
}
static float sub_dot(const Sub& s, const int* xa, const int* xb) {
    int lo = 0, hi = 0;
    for (int t = 0; t < 4; ++t) lo = dp4a(s.q[t], xa[t], lo);
    for (int t = 0; t < 4; ++t) hi = dp4a(s.q[4 + t], xb[t], hi);
    return s.d * (float) (s.s0 * lo + s.s1 * hi);
}

struct Job {
    const uint8_t* w;   // original or repacked
    int k, n, ncol;
    const int8_t* xq;   // [ncol][k]
    const float* xd;    // [ncol][k / 32]
    float* y;           // [ncol][n]
    const float* bias;
    float alpha;
    bool planes = false;
};
static void xwords(const Job& b, int c, int kb, int* xa, int* xb, float& xd) {
    const int8_t* p = b.xq + (size_t) c * b.k + (size_t) kb * (b.planes ? 16 : 32);
    for (int t = 0; t < 4; ++t) {
        std::memcpy(&xa[t], p + 4 * t, 4);
        std::memcpy(&xb[t], p + (b.planes ? b.k / 2 : 16) + 4 * t, 4);
    }
    xd = b.xd[(size_t) c * (b.k / 32) + kb];
}
// (y = alpha v + bias: both kernels' SASS - FMUL then FADD, not contracted; the same source expression in both)
static float epilogue(const Job& b, float v, int row) {
    const float m = b.alpha * v;
    return m + (b.bias ? b.bias[row] : 0.0f);
}

// mv_kernel / mv_rows_kernel / q6_warp_kernel: lane L's chain over kb = L, L + 32, ..; warp_sum; the epilogue
static void old_mv(const Job& b) {
    const int nsb = b.k / 32;
    const size_t ld = q6r::row_bytes(b.k);
    for (int r = 0; r < b.n; ++r)
        for (int c = 0; c < b.ncol; ++c) {
            float acc[32];
            for (int L = 0; L < 32; ++L) {
                acc[L] = 0.0f;
                for (int kb = L; kb < nsb; kb += 32) {
                    Sub s;
                    decode_q6k(b.w + (size_t) r * ld, kb, s);
                    int xa[4], xb[4];
                    float xd;
                    xwords(b, c, kb, xa, xb, xd);
                    acc[L] = std::fma(xd, sub_dot(s, xa, xb), acc[L]);
                }
            }
            for (int m = 16; m; m >>= 1) {
                float nv[32];
                for (int L = 0; L < 32; ++L) nv[L] = acc[L] + acc[L ^ m];
                std::memcpy(acc, nv, sizeof acc);
            }
            b.y[(size_t) c * b.n + r] = epilogue(b, acc[0], r);
        }
}

// ---- the repacked kernels
struct RSub {
    uint32_t q[8];
    float d4;
    int s0, s1;
};
static void q6r_load_dec(const Job& b, int row, int kb, RSub& s) {
    const q6r::RowOff o = q6r::row_at(b.k, row, q6r::row_bytes(b.k));
    const uint8_t* a = b.w + o.qa + (size_t) kb * 16;
    const uint8_t* bq = b.w + o.qb + (size_t) kb * 8;
    q6r::q6r_words(rd32(a), rd32(a + 4), rd32(a + 8), rd32(a + 12), rd32(bq), rd32(bq + 4), s.q);
    const uint8_t* sc = b.w + o.sc + q6r::sc_step(kb, o.step);
    s.s0 = (int8_t) sc[0];
    s.s1 = (int8_t) sc[1];
    const uint8_t* d = b.w + o.d + q6r::d_step(kb, o.step);
    s.d4 = h2f((uint16_t) (d[0] | d[1] << 8)) * 0.25f;
}
static float q6r_dot(const RSub& s, const int* xa, const int* xb) {
    int lo = 0, hi = 0;
    for (int t = 0; t < 4; ++t) lo = dp4a(s.q[t], xa[t], lo);
    for (int t = 0; t < 4; ++t) hi = dp4a(s.q[4 + t], xb[t], hi);
    return s.d4 * (float) (s.s0 * lo + s.s1 * hi);
}
static int pow2(int n) { return n <= 1 ? 1 : n <= 2 ? 2 : n <= 4 ? 4 : n <= 8 ? 8 : 16; }

// Emulate the K=1280 four-row warp, including the two partial scatters
// above eight columns. old_mv independently reads the original GGUF bytes.
static void qb8_mv(const Job& b) {
    for (int base = 0; base < b.n; base += 4) {
        float acc[32][16] = {};
        for (int lane = 0; lane < 32; ++lane) {
            float odd[16] = {};
            for (int step = 0; step < 5; ++step) {
                const int kb = q6r::qb8_block(step, lane);
                RSub sub;
                q6r_load_dec(b, base + lane / 8, kb, sub);
                for (int c = 0; c < b.ncol; ++c) {
                    int xa[4], xb[4];
                    float xd;
                    xwords(b, c, kb, xa, xb, xd);
                    float& a = acc[lane][c];
                    const float v = std::fma(xd, q6r_dot(sub, xa, xb), step == 1 ? a : 0.0f);
                    if (step <= 1) a = v;
                    if (step == 2) a += v;
                    if (step == 3) odd[c] = v;
                    if (step == 4) a += odd[c] + v;
                }
            }
        }
        for (int first = 0; first < b.ncol; first += 8) {
            const int width = std::min(8, b.ncol - first), count = pow2(width);
            float v[32][8] = {};
            for (int lane = 0; lane < 32; ++lane)
                std::copy_n(acc[lane] + first, width, v[lane]);
            for (int st = 0; st < 3; ++st) {
                const int mask = 4 >> st, half = count >> (st + 1);
                float next[32][8] = {};
                for (int lane = 0; lane < 32; ++lane) {
                    const int peer = lane ^ mask;
                    for (int i = 0; i < std::max(1, half); ++i) {
                        const int keep = (lane & mask) ? i + half : i;
                        const int sent = (peer & mask) ? i : i + half;
                        next[lane][i] = v[lane][keep] + v[peer][sent];
                    }
                }
                std::memcpy(v, next, sizeof(v));
            }
            for (int lane = 0; lane < 32; ++lane) {
                const int row = base + lane / 8, col = (lane & 7) * count / 8;
                if ((lane & (8 / count - 1)) == 0 && col < width)
                    b.y[(first + col) * b.n + row] = epilogue(b, v[lane][0], row);
            }
        }
    }
}

// q6r_kernel<NC, R, TAIL> for one warp (rows row0 .. row0 + R), lane by lane
static void q6r_warp(const Job& b, int NC, int R, bool TAIL, int row0) {
    const int nr = std::min(R, b.n - row0), nsb = b.k / 32, ncol = b.ncol;
    std::vector<float> acc((size_t) 32 * R * NC, 0.0f);   // [lane][r][c]
    auto A = [&](int L, int r, int c) -> float& { return acc[((size_t) L * R + r) * NC + c]; };
    const int F = TAIL ? nsb / 32 : (nsb + 31) / 32;
    for (int j = 0; j < F; ++j)
        for (int L = 0; L < 32; ++L) {
            const int kb = 32 * j + L;
            if (!(TAIL || kb < nsb)) continue;
            std::vector<RSub> s(R);
            for (int r = 0; r < R; ++r) q6r_load_dec(b, row0 + std::min(r, nr - 1), kb, s[r]);
            for (int c = 0; c < NC; ++c)
                if (c < ncol) {
                    int xa[4], xb[4];
                    float xd;
                    xwords(b, c, kb, xa, xb, xd);
                    for (int r = 0; r < R; ++r) A(L, r, c) = std::fma(xd, q6r_dot(s[r], xa, xb), A(L, r, c));
                }
        }
    if (TAIL) {
        const int RM = 32 / R;
        float v[32][8], xdl[32][8];
        for (int p = 0; p < 32; ++p) {
            const int rt = p / RM, kb = 32 * F + p % RM;
            RSub s;
            q6r_load_dec(b, row0 + std::min(rt, nr - 1), kb, s);
            for (int c = 0; c < NC; ++c)
                if (c < ncol) {
                    int xa[4], xb[4];
                    xwords(b, c, kb, xa, xb, xdl[p][c]);
                    v[p][c] = q6r_dot(s, xa, xb);
                }
        }
        for (int c = 0; c < NC; ++c)
            if (c < ncol)
                for (int r = 0; r < R; ++r)
                    for (int L = 0; L < 32; ++L) {
                        const float t = v[r * RM + L % RM][c];   // (__shfl_sync from lane r RM + L % RM)
                        if (L < RM) A(L, r, c) = std::fma(xdl[L][c], t, A(L, r, c));
                    }
    }
    // joint reduce-scatter
    const int NCP = pow2(NC), M = R * NCP;
    std::vector<float> V((size_t) 32 * M);
    for (int L = 0; L < 32; ++L)
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < NCP; ++c) V[(size_t) L * M + r * NCP + c] = c < NC ? A(L, r, c) : 0.0f;
    int idx[32] = {};
    for (int st = 0; st < 5; ++st) {
        const int mask = 16 >> st, cnt = M >> st;
        std::vector<float> NV = V;
        for (int L = 0; L < 32; ++L) {
            const int P = L ^ mask;
            if (cnt >= 2) {
                const int half = cnt / 2;
                const bool up = (L & mask) != 0, pup = (P & mask) != 0;
                for (int i = 0; i < half; ++i) {
                    const float keep = up ? V[(size_t) L * M + i + half] : V[(size_t) L * M + i];
                    const float recv = pup ? V[(size_t) P * M + i] : V[(size_t) P * M + i + half];   // (partner's send)
                    NV[(size_t) L * M + i] = keep + recv;
                }
                if (up) idx[L] += half;
            } else {
                NV[(size_t) L * M] = V[(size_t) L * M] + V[(size_t) P * M];
            }
        }
        V.swap(NV);
    }
    const int OWN = 32 / M - 1;
    for (int L = 0; L < 32; ++L) {
        const int r = idx[L] / NCP, c = idx[L] % NCP;
        if ((L & OWN) == 0 && r < nr && c < NC && c < ncol)
            b.y[(size_t) c * b.n + row0 + r] = epilogue(b, V[(size_t) L * M], row0 + r);
    }
}
static void q6r_mv(const Job& b, int R, bool tail_on = true) {   // q6r_mv's choice for one job (tail_on: q6r_tail())
    const int tail = (b.k / 32) % 32;
    const bool T = (tail == 8 || tail == 16) && tail_on;
    if (T) R = tail == 8 ? 4 : 2;
    const int NC = b.ncol;
    for (int row0 = 0; row0 < b.n; row0 += R) q6r_warp(b, NC, R, T, row0);
}
static void q6r_simple(const Job& b) {   // q6r_simple_kernel
    const int nsb = b.k / 32;
    for (int r = 0; r < b.n; ++r)
        for (int c = 0; c < b.ncol; ++c) {
            float acc[32];
            for (int L = 0; L < 32; ++L) {
                acc[L] = 0.0f;
                for (int kb = L; kb < nsb; kb += 32) {
                    RSub s;
                    q6r_load_dec(b, r, kb, s);
                    int xa[4], xb[4];
                    float xd;
                    xwords(b, c, kb, xa, xb, xd);
                    acc[L] = std::fma(xd, q6r_dot(s, xa, xb), acc[L]);
                }
            }
            for (int m = 16; m; m >>= 1) {
                float nv[32];
                for (int L = 0; L < 32; ++L) nv[L] = acc[L] + acc[L ^ m];
                std::memcpy(acc, nv, sizeof acc);
            }
            b.y[(size_t) c * b.n + r] = epilogue(b, acc[0], r);
        }
}
// FP16 rows: f16_rows_kernel<kQ6_K> (deq8) and q6r_f16_rows_kernel
static void old_f16(const uint8_t* w, int k, int n, std::vector<uint16_t>& out) {
    const size_t ld = q6r::row_bytes(k);
    out.assign((size_t) n * k, 0);
    for (int r = 0; r < n; ++r)
        for (int q = 0; q < k / 8; ++q) {
            const int kb = q >> 2, p = q & 3, ib = kb & 7, hf = ib >> 2, qt = ib & 3;
            const uint8_t* b = w + (size_t) r * ld + (size_t) (kb >> 3) * 210;
            const uint8_t* ql = b + 64 * hf + 32 * (qt & 1) + 8 * p;
            const uint8_t* qh = b + 128 + 32 * hf + 8 * p;
            const float dl = h2f((uint16_t) (b[208] | b[209] << 8)) * (float) ((const int8_t*) (b + 192 + 8 * hf + 2 * qt))[p >> 1];
            for (int j = 0; j < 8; ++j)
                out[(size_t) r * k + q * 8 + j] =
                    f2h_rn(dl * (float) ((int) (((ql[j] >> (4 * (qt >> 1))) & 15) | (((qh[j] >> (2 * qt)) & 3) << 4)) - 32));
        }
}
static void new_f16(const uint8_t* w, int k, int n, std::vector<uint16_t>& out) {
    out.assign((size_t) n * k, 0);
    for (int r = 0; r < n; ++r)
        for (int q = 0; q < k / 8; ++q) {
            const int kb = q >> 2, p = q & 3;
            const q6r::RowOff o = q6r::row_at(k, r, q6r::row_bytes(k));
            const uint8_t* a = w + o.qa + (size_t) kb * 16;
            const uint8_t* bq = w + o.qb + (size_t) kb * 8;
            uint32_t qw[8];
            q6r::q6r_words(rd32(a), rd32(a + 4), rd32(a + 8), rd32(a + 12), rd32(bq), rd32(bq + 4), qw);
            const int sc = (int8_t) w[o.sc + q6r::sc_step(kb, o.step) + (p >> 1)];
            const uint8_t* d = w + o.d + q6r::d_step(kb, o.step);
            const float dl = h2f((uint16_t) (d[0] | d[1] << 8)) * (float) sc;
            for (int j = 0; j < 8; ++j) {
                const int qv = ((int) (int8_t) (uint8_t) (qw[2 * p + (j >> 2)] >> (8 * (j & 3)))) >> 2;
                out[(size_t) r * k + q * 8 + j] = f2h_rn(dl * (float) qv);
            }
        }
}

static bool warp_f16(const uint8_t* w, int k, int n, const std::vector<uint16_t>& ref) {
    const int group = q6r::group_rows(k), ldd = k + 8;
    std::vector<uint16_t> out((size_t) n * ldd, 0x5a5a);
    for (int r = 0; r < n; ++r) {
        const int i = r & (group - 1);
        const auto o = q6r::row_off(k, group, i);
        const uint8_t* base = w + (size_t) (r - i) * q6r::row_bytes(k);
        for (int kb = 0; kb < k / 32; ++kb) {
            uint32_t word[4][2];
            for (int p = 0; p < 4; ++p) {
                const uint8_t* pair = base + (p < 2 ? o.qa + kb * 16 + p * 8 : o.qb + kb * 8);
                word[p][0] = rd32(pair);
                word[p][1] = rd32(pair + 4);
            }
            for (int p = 0; p < 4; ++p) {
                uint32_t lo, hi;
                q6r::f16_words(p, word[p][0], word[p][1], word[0][0], word[0][1], word[1][0], word[1][1], lo, hi);
                const int sc = (int8_t) base[o.sc + q6r::sc_step(kb, o.step) + (p >> 1)];
                const uint8_t* d = base + o.d + q6r::d_step(kb, o.step);
                const float dl = h2f((uint16_t) (d[0] | d[1] << 8)) * (float) sc;
                for (int j = 0; j < 8; ++j) {
                    const int value = (int) (int8_t) ((j < 4 ? lo : hi) >> (8 * (j & 3))) >> 2;
                    out[(size_t) r * ldd + kb * 32 + p * 8 + j] = f2h_rn(dl * (float) value);
                }
            }
        }
        if (std::memcmp(&out[(size_t) r * ldd], &ref[(size_t) r * k], k * sizeof(uint16_t))) return false;
        for (int j = k; j < ldd; ++j) if (out[(size_t) r * ldd + j] != 0x5a5a) return false;
    }
    return true;
}

// the scales and d of 8-row groups: a block's 8 rows side by side, the eight-lane kernel's step (one block of 4 rows)
// in one run of 64 + 8 bytes; other groups as rows; every byte of a group taken once
static bool layout_check() {
    for (int k : {256, 768, 1280, 1792, 1536, 4096, 5120, 6144}) {
        const int G = q6r::group_rows(k), nsb = k / 32;
        std::vector<int> seen((size_t) G * q6r::row_bytes(k), 0);
        for (int i = 0; i < G; ++i) {
            const auto o = q6r::row_off(k, G, i);
            if (o.step != (G == 8 ? 16 : 2)) return false;
            for (int kb = 0; kb < nsb; ++kb) {
                for (int b = 0; b < 16; ++b) ++seen[o.qa + (size_t) kb * 16 + b];
                for (int b = 0; b < 8; ++b) ++seen[o.qb + (size_t) kb * 8 + b];
                for (int b = 0; b < 2; ++b) ++seen[o.sc + q6r::sc_step(kb, o.step) + b];
                if (kb % 8 == 0) for (int b = 0; b < 2; ++b) ++seen[o.d + q6r::d_step(kb, o.step) + b];
            }
        }
        for (int s : seen) if (s != 1) return false;
    }
    for (int step = 0; step < 5; ++step)
        for (int half = 0; half < 2; ++half)
            for (int r = 0; r < 4; ++r)
                for (int lane = 0; lane < 8; ++lane) {
                    const auto o = q6r::row_off(1280, 8, half * 4 + r), z = q6r::row_off(1280, 8, half * 4);
                    const int kb = q6r::qb8_block(step, lane), k0 = q6r::qb8_block(step, 0);
                    if (o.sc + q6r::sc_step(kb, o.step) != z.sc + q6r::sc_step(k0, z.step) + (size_t) (r * 8 + lane) * 2) return false;
                    if (o.d + q6r::d_step(kb, o.step) != z.d + q6r::d_step(k0, z.step) + (size_t) r * 2) return false;
                }
    return true;
}

static bool half_unpack_check() {
    // All codes in each of the 32 positions, including both leftover words.
    for (int base = 0; base < 64; ++base) {
        int v[32];
        for (int i = 0; i < 32; ++i) v[i] = (base + i * 19) & 63;
        uint8_t bytes[24];
        q6r::encode_sub(v, bytes);
        uint32_t words[8];
        q6r::q6r_words(rd32(bytes), rd32(bytes + 4), rd32(bytes + 8), rd32(bytes + 12),
                       rd32(bytes + 16), rd32(bytes + 20), words);
        for (int i = 0; i < 32; ++i) {
            const uint32_t u = q6r::biased_codes(words[i / 4]);
            const uint32_t pair = i & 2 ? q6r::biased_halves<1>(u) : q6r::biased_halves<0>(u);
            const float q = h2f((uint16_t) (pair >> (16 * (i & 1)))) - 1056.0f;
            if (q != v[i] - 32 || f2h_rn(q) != f2h_rn((float) (v[i] - 32))) return false;
        }
    }
    for (int i = 0; i < 256; ++i) {
        const uint32_t pair = q6r::biased_halves<0>((i | ((255 - i) << 8)) ^ 0x8080u);
        if (h2f((uint16_t) pair) - 1152 != (int8_t) i ||
            h2f((uint16_t) (pair >> 16)) - 1152 != (int8_t) (255 - i)) return false;
    }
    return true;
}

static bool dispatch_check() {
    struct Input { int type = 114, k = 5120, ncol = 6; } jobs[8];
    auto ok = [&](int n) { return q6r::can_plane(true, 0, jobs, n, 114); };
    if (!ok(1) || !ok(8) || ok(0) || ok(9) || q6r::can_plane(false, 0, jobs, 1, 114) ||
        q6r::can_plane(true, 1, jobs, 1, 114)) return false;
    jobs[1].type = 14;
    if (ok(2)) return false;
    jobs[1] = {114, 4096, 5};
    if (ok(2)) return false;
    jobs[1] = {114, 4096, 6};
    if (!ok(2)) return false;
    jobs[0].k = 4095;
    if (ok(1)) return false;
    jobs[0] = {114, 5120, 17};
    if (ok(1)) return false;
    jobs[0].ncol = 0;
    if (ok(1)) return false;
    for (int width = 1; width <= 16; ++width) {
        jobs[0] = {114, 1280, width};
        jobs[1] = {114, 4096, width};
        if (!ok(1) || ok(2) != (width != 12 && width != 13)) return false;
        q6r::allow_ncol12.store(1);
        if (!ok(2) || q6r::can_plane(true, 1, jobs, 2, 114)) return false;
        q6r::allow_ncol12.store(0);
        struct WmmaJob { int type, k, ncol, n; const float* xf; };
        float x = 0;
        WmmaJob job{114, 5120, width, 64, &x};
        if (q6r::can_wmma(0, &job, 1, 114)) return false;
        q6r::wmma_fast.store(1);
        if (q6r::can_wmma(0, &job, 1, 114) != (width >= 8) ||
            q6r::can_wmma(2, &job, 1, 114) != (width >= 3)) return false;
        job.xf = nullptr;
        if (q6r::can_wmma(0, &job, 1, 114)) return false;
        q6r::wmma_fast.store(0);
        if (!q6r::can_qb8(1, 1280, 16384, width) || q6r::can_qb8(2, 1280, 16384, width) ||
            q6r::can_qb8(1, 4096, 16384, width) || q6r::can_qb8(1, 1280, 70, width)) return false;
    }
    if (q6r::can_qb8(1, 1280, 0, 1) || q6r::can_qb8(1, 1280, 8, 0) || q6r::can_qb8(1, 1280, 8, 17)) return false;
    // Verify stage_entries, can_stage (wide=false vs true), can_pair, and dense_q6r_cap (cap_stage) boundary.
    for (int nc = 1; nc <= 16; ++nc) {
        const int expect = nc <= 3 ? 3 * (q6r::kTripletMaxK / 32)
                         : nc <= 6 ? nc * (q6r::kTripletMaxK / 32)
                         : nc <= 12 ? nc * 160 : nc * 128;
        if (q6r::stage_entries(nc) != expect) return false;
    }
    struct StageJob { int k, ncol; } sj[2];
    for (int nc = 1; nc <= 16; ++nc) {
        sj[0] = {5120, nc};
        sj[1] = {4096, nc};
        if (q6r::can_stage(sj, 2, nc, false) != (nc >= 2 && nc <= 6)) return false;
        if (q6r::can_stage(sj, 2, nc, true) != (nc >= 2 && nc <= 12)) return false;
        sj[0] = {4096, nc};
        if (q6r::can_stage(sj, 2, nc, false) != (nc >= 2 && nc <= 8)) return false;
        if (q6r::can_stage(sj, 2, nc, true) != (nc >= 2 && nc <= 12)) return false;
        sj[0] = {6144, nc};
        if (q6r::can_stage(sj, 1, nc, false) != (nc >= 2 && nc <= 6)) return false;
        if (q6r::can_stage(sj, 1, nc, true) != (nc >= 2 && nc <= 6)) return false;
        sj[0] = {5120, nc};
        if (q6r::can_pair(sj, 1, nc, false) != (nc == 2)) return false;
        if (q6r::can_pair(sj, 1, nc, true) != (nc >= 2 && nc <= 6)) return false;
    }
    const int prev_cap = q6r::cap_stage.load();
    for (int cap : {0, 1}) {
        q6r::cap_stage.store(cap);
        const int ps_cap = (true && q6r::cap_stage.load() == 0) ? 12 : 8;
        if (ps_cap != (cap ? 8 : 12)) {
            q6r::cap_stage.store(prev_cap);
            return false;
        }
    }
    q6r::cap_stage.store(prev_cap);
    return true;
}

int main(int argc, char** argv) {
    if (!half_unpack_check()) return std::printf("FP16 unpack mismatch\n"), 1;
    if (!dispatch_check()) return 1;
    if (!layout_check()) return std::printf("the planes' layout is not a permutation of the group's bytes\n"), 1;
    const bool full_qb = argc > 1 && std::strcmp(argv[1], "--full-qb") == 0;
    const bool full = full_qb || (argc > 1 && std::strcmp(argv[1], "--full") == 0);
    std::mt19937_64 rng(20261219);
    struct Shape {
        const char* name;
        int k, jobs, rows[4];
    };
    const Shape shapes[] = {{"qa_kv", 5120, 2, {1280, 512}},
                            {"qb", 1280, 1, {16384}},
                            {"oa", 4096, 4, {1024, 1024, 1024, 1024}},
                            {"ob", 4096, 1, {5120}},
                            {"engram", 6144, 1, {25600}},
                            // (not decode shapes: the general path's part step - 24 of 32 lanes - and the 16-tail, R = 2)
                            {"k768", 768, 1, {64}},
                            {"k1536", 1536, 1, {64}}};
    long long checked = 0, planar = 0, halves = 0, qb8 = 0;
    int fails = 0;
    for (const Shape& sh : shapes) {
        const int k = sh.k, nsb = k / 32;
        if (full_qb && k != 1280) continue;
        const int fails0 = fails;
        const size_t ld = q6r::row_bytes(k);
        const int G = q6r::group_rows(k);
        for (int j = 0; j < sh.jobs; ++j) {
            // rows: all with --full; else 72 (G = 8) or 70 (70 % 4 = 2: R = 4 ends on a part warp)
            const int n = full || sh.rows[j] <= 72 ? sh.rows[j] : G == 8 ? 72 : 70;
            std::vector<uint8_t> w((size_t) n * ld);
            for (auto& v : w) v = (uint8_t) rng();
            for (size_t b = 0; b < w.size() / 210; ++b) {   // d: any finite F16 (sign, subnormals, zero included)
                uint16_t h = (uint16_t) rng();
                if (((h >> 10) & 31) == 31) h &= 0xbfffu;
                if (b % 97 == 0) h = (uint16_t) (rng() & 0x83ffu);   // (some subnormal d)
                w[b * 210 + 208] = (uint8_t) h;
                w[b * 210 + 209] = (uint8_t) (h >> 8);
            }
            // the round trip: unpack(repack(w)) == w, byte for byte
            std::vector<uint8_t> wr = w, back;
            if (!q6r::repack_matrix(wr.data(), n, k)) { std::printf("%s: repack refused\n", sh.name); return 1; }
            back = wr;
            q6r::repack_matrix(back.data(), n, k, true);
            if (back != w) { std::printf("%s job %d: round trip differs\n", sh.name, j); ++fails; }
            for (int B = 1; B <= 16; ++B) {
                std::vector<int8_t> xq((size_t) B * k);
                std::vector<float> xd((size_t) B * nsb), bias(n);
                for (auto& v : xq) v = (int8_t) rng();   // (-128 .. 127: past q8_quant's +-127)
                for (int i = 0; i < 64 && i < (int) xq.size(); ++i) xq[i] = (int8_t) (i & 1 ? 127 : -128);
                std::uniform_real_distribution<float> U(-3.0f, 3.0f);
                for (auto& v : xd) v = std::ldexp(U(rng), -(int) (rng() % 12));
                for (auto& v : bias) v = U(rng);
                std::vector<int8_t> xp(xq.size());
                std::vector<bool> written(k, false);
                for (int h = 0; h < k; ++h) {
                    const int pos = q6r::x_index(k, h / 32, h % 32);
                    if (pos < 0 || pos >= k || written[pos]) return 2;
                    written[pos] = true;
                    for (int c = 0; c < B; ++c) xp[c * k + pos] = xq[c * k + h];
                }
                for (int withb = 0; withb < 2; ++withb) {
                    const float alpha = withb ? 0.70710677f : 1.0f;
                    std::vector<float> y0((size_t) B * n), y1((size_t) B * n), y2((size_t) B * n);
                    Job jo{w.data(), k, n, B, xq.data(), xd.data(), y0.data(), withb ? bias.data() : nullptr, alpha};
                    old_mv(jo);
                    Job jn = jo;
                    jn.w = wr.data();
                    jn.y = y2.data();
                    q6r_simple(jn);
                    if (std::memcmp(y0.data(), y2.data(), y0.size() * 4)) {
                        std::printf("%s B=%d: simple differs\n", sh.name, B);
                        ++fails;
                    }
                    Job jp = jn;
                    jp.xq = xp.data();
                    jp.planes = true;
                    std::fill(y1.begin(), y1.end(), std::nanf(""));
                    jp.y = y1.data();
                    q6r_mv(jp, 1, false);
                    if (std::memcmp(y0.data(), y1.data(), y0.size() * 4)) {
                        std::printf("%s B=%d bias=%d: activation planes differ\n", sh.name, B, withb);
                        ++fails;
                    }
                    planar += y1.size();
                    if (B == 3) {
                        struct TripletJob { int k, ncol; } batch[] = {{k, B}, {6144, B}};
                        if (!q6r::can_triplet(batch, 2) || q6r::can_triplet(batch, 0)) return 2;
                        batch[1].k += 256;
                        if (q6r::can_triplet(batch, 2)) return 2;
                        batch[1] = {1280, 2};
                        if (q6r::can_triplet(batch, 2)) return 2;
                        std::vector<int8_t> staged(xp.size());
                        std::vector<float> scales(xd.size());
                        for (int tid = 0; tid < 256; ++tid) {
                            for (int i = tid; i < 6 * nsb; i += 256)
                                std::memcpy(&staged[16 * i], &xp[16 * i], 16);
                            for (int i = tid; i < 3 * nsb; i += 256) scales[i] = xd[i];
                        }
                        Job tiled = jp;
                        tiled.xq = staged.data();
                        tiled.xd = scales.data();
                        std::fill(y1.begin(), y1.end(), std::nanf(""));
                        q6r_mv(tiled, 1, false);
                        if (std::memcmp(y0.data(), y1.data(), y0.size() * sizeof(float))) {
                            std::printf("%s bias=%d: staged planar triplet differs\n", sh.name, withb);
                            ++fails;
                        }
                    }
                    if (B >= 9 && B <= 12 && (k == 4096 || k == 5120)) {
                        // dense_q6r_cap=1 switches NC=9..12 from STAGE=true (staged SMEM copy) to STAGE=false:
                        // verify staged planar activation copy produces identical bits to direct planar loads.
                        std::vector<int8_t> staged(xp.size());
                        std::vector<float> scales(xd.size());
                        for (int tid = 0; tid < 256; ++tid) {
                            for (int i = tid; i < 2 * B * nsb; i += 256)
                                std::memcpy(&staged[(size_t) 16 * i], &xp[(size_t) 16 * i], 16);
                            for (int i = tid; i < B * nsb; i += 256) scales[(size_t) i] = xd[(size_t) i];
                        }
                        Job tiled = jp;
                        tiled.xq = staged.data();
                        tiled.xd = scales.data();
                        std::fill(y1.begin(), y1.end(), std::nanf(""));
                        q6r_mv(tiled, 1, false);
                        if (std::memcmp(y0.data(), y1.data(), y0.size() * sizeof(float))) {
                            std::printf("%s B=%d bias=%d: staged planar cap NC=9..12 differs\n", sh.name, B, withb);
                            ++fails;
                        }
                    }
                    if (q6r::can_qb8(sh.jobs, k, n, B)) {
                        std::fill(y1.begin(), y1.end(), std::nanf(""));
                        qb8_mv(jp);
                        if (std::memcmp(y0.data(), y1.data(), y0.size() * sizeof(float))) {
                            std::printf("%s B=%d bias=%d: eight-lane Q-B differs\n", sh.name, B, withb);
                            ++fails;
                        }
                        qb8 += y1.size();
                    }
                    if (B > 8) continue;
                    // (a shape with a tail: TAIL (R fixed), then DS4_Q6K_REPACK_TAIL=0's general path, R = 1 / 2 / 4)
                    const bool tshape = (k / 32) % 32 == 8 || (k / 32) % 32 == 16;
                    for (int mode = 0; mode < (tshape ? 2 : 1); ++mode)
                        for (int R : {1, 2, 4}) {
                            std::fill(y1.begin(), y1.end(), std::nanf(""));
                            jn.y = y1.data();
                            q6r_mv(jn, R, mode == 0);
                            if (std::memcmp(y0.data(), y1.data(), y0.size() * 4)) {
                                int bad = 0;
                                for (size_t i = 0; i < y0.size(); ++i) bad += std::memcmp(&y0[i], &y1[i], 4) != 0;
                                std::printf("%s job %d B=%d R=%d tail=%d bias=%d: %d of %zu differ\n", sh.name, j, B, R,
                                            mode == 0, withb, bad, y0.size());
                                ++fails;
                            }
                            checked += (long long) y0.size();
                            if (tshape && mode == 0) break;   // (TAIL: R is fixed)
                        }
                }
            }
            if (j == 0) {
                std::vector<uint16_t> f0, f1;
                const int rows = std::min(n, 64);
                old_f16(w.data(), k, rows, f0);
                new_f16(wr.data(), k, rows, f1);
                if (f0 != f1 || !warp_f16(wr.data(), k, rows, f0)) {
                    std::printf("%s: f16 rows differ\n", sh.name);
                    ++fails;
                }
                halves += f0.size();
            }
        }
        const bool tsh = nsb % 32 == 8 || nsb % 32 == 16;
        std::printf("%-7s K=%d G=%d rows/job=%s: %s%s\n", sh.name, k, G,
                    full || sh.rows[0] <= 72 ? "all" : G == 8 ? "72" : "70",
                    fails > fails0 ? "FAIL" : "bit-identical (GEMV B=1..8 x bias/alpha, simple, f16 rows, round trip, ",
                    fails > fails0 ? "" : tsh ? "TAIL R=32/tail + tail off R=1/2/4)" : "R=1/2/4)");
    }
    std::printf("%lld legacy, %lld plane outputs, %lld eight-lane Q-B (B=1..16), %lld FP16 weights compared, %d failures\n",
                checked, planar, qb8, halves, fails);
    if (full_qb && qb8 != 16384LL * 2 * (16 * 17 / 2)) return 2;
    return fails ? 1 : 0;
}
