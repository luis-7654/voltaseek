// tests/ds4_kv_cpu_test.cpp - parts of src/ds4/ds4_kernels.cu and ds4_sparse_v2.cuh themselves, run on the CPU
// (tests/cuda_cpu), bit for bit against the kernels they replace.  No GPU, no model.
//   fp8     every E4M3 code at every scale: the ring rows' new decode (v2_fp8x4) against ring_row_to_ext's BF16 value
//   index   TLLX_LIVE_index_v7=3's register decode: all 65,536 codewords against E2M1's definition
//   finish  the kernels cut to a vector's length (fin_tier) against the general one, every rounding, rope, packed rows
//   comp    the compressor with its ratio known against the general one
//   ring    TLLX_LIVE_direct_ring: kv_rows without the window's unpacked rows, then sparse v2 (its three modes) out of
//           the ring, against kv_rows and the window buffer - one conversation, several, verify windows, a young ring
//   ar2     TLLX_LIVE_ar2_one: both members' sums and fused hc_post against ar2_kernel's, on two OS threads; the two
//           kernels in turns on the same words; small windows for 2^19 all-reduces, then a large one
//   route   route_pair's launch with the publish and the plan's grouping folded in (TLLX_LIVE_pub_fold=1 / 2) against
//           the launches they stand for: picks, weights, plan, the whole request, every group array
//   v7      TLLX_LIVE_v7_h2: every pair of FP4 codes at every scale unpacked in FP16 against the FP32 path, then the
//           prompt's tensor-core attention with it against without
//   q8k     TLLX_LIVE_hc_q8k: hc_msn's norm block with the Q8_K rows of its x (both grids): ggml's rounding in plain C++
//           on them, ties and an all-zero block among them, and every other output as without
//   check   the checks the engine itself makes on its GPUs before it uses these kernels, their host parts included;
//           check-v2-1 .. -5: those of sparse v2's modes (against FP32, and out of the rings), a full selection among them
// ds4_kernels_cpu.inc: tools/ds4/cpu_test_parts.py's extract of ds4_kernels.cu
#define DS4_CUDA_CPU 1
#include "../src/ds4/ds4_kernels.cuh"
#include "../src/ds4/ds4_numerics.cuh"
#include "../src/ds4/ds4_pdl.cuh"
#include "../src/ds4/ds4_twin_check.cuh"
#include "../src/ds4/ds4_q6k_repack.hpp"
#include <mma.h>

#include <atomic>
#include <chrono>
#include <random>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace maya::ds4 {
// PTX max.f32 orders -0 below +0. Host fmaxf may return either operand
// for a zero tie, depending on operand order and compiler optimization.
inline float fmaxf(float a, float b) {
    if (a == 0.f && b == 0.f) return std::signbit(a) && std::signbit(b) ? -0.f : 0.f;
    return std::fmax(a, b);
}
#if defined(DS4_KERNELS_CPU_INC)
#include DS4_KERNELS_CPU_INC
#else
#include "ds4_kernels_cpu.inc"
#endif
namespace {
int g_fail = 0;
void expect(bool ok, const std::string& what) {
    if (ok) return;
    if (++g_fail <= 20) std::printf("FAIL: %s\n", what.c_str());
}
template <class T>
bool same(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}
std::mt19937 rng(20261223);
template <class T>
struct Buf {   // (16-byte aligned, as the device's allocations)
    std::vector<uint4> v;
    size_t n;
    explicit Buf(size_t c = 0) : v((c * sizeof(T) + 15) / 16), n(c) {}
    T* p() { return reinterpret_cast<T*>(v.data()); }
    T& operator[](size_t i) { return p()[i]; }
};
template <class T>
bool same(Buf<T>& a, Buf<T>& b) { return a.n == b.n && std::memcmp(a.p(), b.p(), a.n * sizeof(T)) == 0; }
Buf<float> noise(size_t n, float amp) {
    Buf<float> b(n);
    std::normal_distribution<float> N(0.0f, amp);
    for (size_t i = 0; i < n; ++i) b[i] = i % 97 == 5 ? 0.0f : i % 89 == 3 ? -0.0f : i % 211 == 7 ? 40.0f * N(rng) : N(rng);
    return b;
}

void test_index_alignment() {
    constexpr float e2m1[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    int cases = 0;
    for (int top = 1; top <= 254; ++top)
        for (int e = std::max(0, top - 23); e <= top; ++e)
            for (int code = 0; code < 16; ++code) {
                const float m = (code & 8 ? -1.f : 1.f) * e2m1[code & 7];
                const float got = __half2float(__ushort_as_half(index_aligned_half(code, e, top)));
                const float ref = e ? std::ldexp(m, 10 + e - top) : m * 0.f;
                expect(got == ref && std::signbit(got) == std::signbit(ref), "E2M1 aligned FP16");
                expect(std::ldexp(got, top - 137) == m * ue8m0_val(e), "E2M1 restored UE8M0");
                ++cases;
            }
    std::printf("index: %d E2M1 x UE8M0 FP16 cases\n", cases);
}

void test_fp8() {
    int n = 0;
    // (a stored group's scale: 0 in a row never written, else 88 or more - finish_vec's smallest value is 2^-31, its
    //  group's exponent then 88 - and far below 247, where the scale times 256 leaves F32)
    for (int sc = 0; sc < 247; ++sc)
        for (int c = 0; c < 256 && (sc == 0 || sc >= 24); ++c) {
            if ((c & 127) == 127) continue;   // (NaN: never stored)
            const float want = bf16f(f2bf16(e4m3_value((uint8_t) c) * ue8m0_val((uint32_t) sc)));
            const uint32_t w = (uint32_t) c * 0x01010101u;
            const float4 f = v2_fp8x4(w, ue8m0_val((uint32_t) sc) * 256.0f);
            const float4 g = v2_fp8x4((uint32_t) c << 8 | 0x3cu << 16, ue8m0_val((uint32_t) sc) * 256.0f);   // (one lane alone)
            for (float x : {f.x, f.y, f.z, f.w, g.y})
                expect(__float_as_uint(x) == __float_as_uint(want), "fp8 code " + std::to_string(c) + " scale " + std::to_string(sc));
            ++n;
        }
    std::printf("fp8: %d codes and scales\n", n);
}

struct FinCase { int len, quant, rd, inverse, vpp, dst, q8; bool norm, pack; };
void test_finish() {
    const FinCase cases[] = {{512, 1, 64, 0, 1, 1, 0, true, false},  {512, 1, 128, 1, 32, 0, 0, false, false},
                             {512, 2, 64, 0, 1, 0, 0, false, true},  {128, 3, 32, 0, 1, 0, 0, true, true},
                             {128, 3, 32, 0, 32, 0, 0, false, false}, {1280, 0, 0, 0, 1, 0, 1, true, false},
                             {1280, 0, 0, 0, 1, 0, 0, true, false},  {512, 1, 64, 0, 1, 2, 0, true, false},
                             {512, 1, 0, 0, 1, 0, 0, true, true},    {1024, 3, 256, 0, 2, 0, 0, true, true},
                             {5120, 0, 0, 0, 1, 0, 1, true, false}};
    int runs = 0;
    for (const FinCase& c : cases) {
        const int nv = 5, ng = c.quant == 2 ? 16 : 32;
        Buf<float> x0 = noise((size_t) nv * c.len, 3.0f), w = noise((size_t) c.len, 1.0f), fr((size_t) std::max(1, c.rd / 2));
        for (size_t i = 0; i < fr.n; ++i) fr[i] = std::pow(10000.0f, -(float) i / (float) fr.n);
        struct Out { Buf<float> x; Buf<uint16_t> d; Buf<uint8_t> p; Buf<int8_t> q; Buf<float> qd; };
        auto run = [&](int tier) {
            Out o{x0, Buf<uint16_t>((size_t) nv * c.len), Buf<uint8_t>((size_t) nv * (c.len + c.len / 16)),
                  Buf<int8_t>((size_t) nv * c.len), Buf<float>((size_t) nv * c.len / 32)};
            Finish f;
            f.w = c.norm ? w.p() : nullptr;
            f.rd = c.rd, f.freqs = fr.p(), f.pos = 100003, f.pos_step = 7, f.inverse = c.inverse, f.vpp = c.vpp, f.quant = c.quant;
            if (c.dst) f.dst = o.d.p(), f.dst_stride = c.len, f.dst_f16 = c.dst == 2;
            if (c.pack) f.pdst = o.p.p(), f.pdst_stride = c.quant == 1 ? c.len + c.len / 32 : c.len / 2 + c.len / ng;
            if (c.q8) f.q8 = o.q.p(), f.q8d = o.qd.p(), f.q8_planes = c.len % 256 == 0;
            FinishRows r;
            for (int t = 0; t < nv; ++t) r.pos[t] = 77 * t + 5, r.dst[t] = nv - 1 - t;
            const auto go = [&](auto plain, auto pack, auto rows) {
                if (c.pack) pdl_launch(pack, nv, kThreads, 0, nullptr, o.x.p(), c.len, (long long) c.len, f);
                else if (c.vpp == 1 && !c.q8 && c.dst == 1) pdl_launch(rows, nv, kThreads, 0, nullptr, o.x.p(), c.len, (long long) c.len, f, r);
                else pdl_launch(plain, nv, kThreads, 0, nullptr, o.x.p(), c.len, (long long) c.len, f);
            };
            if (tier == 2) go(finish_kernel<false, 2>, finish_kernel<true, 2>, finish_rows_kernel<2>);
            else if (tier == 5) go(finish_kernel<false, 5>, finish_kernel<true, 5>, finish_rows_kernel<5>);
            else go(finish_kernel<false, kFinMax>, finish_kernel<true, kFinMax>, finish_rows_kernel<kFinMax>);
            ++runs;
            return o;
        };
        Out a = run(kFinMax), b = run(fin_tier(c.len));
        expect(same(a.x, b.x) && same(a.d, b.d) && same(a.p, b.p) && same(a.q, b.q) && same(a.qd, b.qd),
               "finish of " + std::to_string(c.len) + " values, rounding " + std::to_string(c.quant));
    }
    expect(fin_tier(128) == 2 && fin_tier(512) == 2 && fin_tier(513) == 5 && fin_tier(1280) == 5 && fin_tier(1281) == kFinMax,
           "fin_tier");
    std::printf("finish: %d launches\n", runs);
}

template <int R>
void comp_case(int T, int p0) {
    const int d = 512;
    Buf<float> kv = noise((size_t) T * d, 2.0f), sc = noise((size_t) T * d, 4.0f), w = noise((size_t) d, 1.0f);
    Buf<float> k0 = noise((size_t) R * d, 2.0f), s0 = noise((size_t) R * d, 4.0f), k1 = k0, s1 = s0;
    Buf<float> l0((size_t) T * d), l1((size_t) T * d);
    pdl_launch(compress_kernel<0>, 1, 512, 0, nullptr, kv.p(), sc.p(), k0.p(), s0.p(), R, p0, T, d, w.p(), 1e-20f, l0.p());
    pdl_launch(compress_kernel<R>, 1, 512, 0, nullptr, kv.p(), sc.p(), k1.p(), s1.p(), R, p0, T, d, w.p(), 1e-20f, l1.p());
    expect(same(k0, k1) && same(s0, s1) && same(l0, l1), "compressor, ratio " + std::to_string(R));
}
void test_comp() {
    for (int n : {2, 3, 8}) {
        RunCopies c{};
        Buf<unsigned> src(n * 4 * 1030), dst(src.n), ref(src.n);
        for (size_t j = 0; j < src.n; ++j) src[j] = (unsigned) j + 1;
        for (int i = 0; i < n; ++i) {
            auto& r = c.runs[i];
            r.n = 4;
            for (int k = 0; k < 4; ++k) {
                const size_t at = (4 * i + k) * 1030 + 1;
                r.src[k] = src.p() + at;
                r.dst[k] = dst.p() + at;
                r.bytes[k] = (1027 - 17 * i - k) * sizeof(unsigned);
                std::memcpy(ref.p() + at, r.src[k], r.bytes[k]);
            }
        }
        expect(copy_run_snapshots(c, n, nullptr) && same(dst, ref), "packed compressor backups and guard words");
    }
    for (int T : {1, 3, 6, 16})
        for (int p0 : {0, 5, 1022}) comp_case<2>(T, p0), comp_case<4>(T, p0), comp_case<8>(T, p0), comp_case<16>(T, p0);
    std::printf("comp: 96 launches\n");
}

// ---- the window's attention, one conversation's or several's
constexpr int kN = 128, kD = 512, kHeads = 32;
struct Conv {
    long long p0;
    int T;
    Buf<uint8_t> ring, bak;
};
// a conversation at position p0: the ring as p0 finished rows left it
Conv conv(long long p0, int T) {
    const size_t rb = kv_row_bytes(kKvFp8, kD);
    Conv c{p0, T, Buf<uint8_t>(kN * rb), Buf<uint8_t>((size_t) kWin * rb)};
    Buf<uint16_t> ext((size_t) (kN + kWin) * kD);
    Buf<float> fr(32);
    for (int i = 0; i < 32; ++i) fr[(size_t) i] = std::pow(10000.0f, -(float) i / 32.0f);
    for (long long p = std::max(0ll, p0 - kN); p < p0; p += 16) {   // (its last rows, 16 a launch)
        const int m = (int) std::min(16ll, p0 - p);
        Buf<float> x = noise((size_t) m * kD, 3.0f);
        Finish f;
        f.rd = 64, f.freqs = fr.p(), f.pos = (int) p, f.quant = 1, f.dst = ext.p() + (size_t) kN * kD, f.dst_stride = kD;
        pdl_launch(kv_rows_kernel<kFinMax, false>, kN, kThreads, 0, nullptr, c.ring.p(), ext.p(), p, kN, kD, x.p(), kD, (long long) kD, f, m,
                   (uint8_t*) nullptr, (float*) nullptr, 0ll, Finish());
    }
    return c;
}
int attn_case(std::vector<Conv> cs, int lo, int mode, bool backups) {
    const size_t rb = kv_row_bytes(kKvFp8, kD), cb = kv_row_bytes(kKvFp4, kD);
    int T = 0;
    for (const Conv& c : cs) T += c.T;
    const int nr = (int) cs.size(), S = 16, sel_n = 40, stride = 64;
    std::vector<Conv> cd = cs;   // (the direct path's own rings)
    Buf<float> x = noise((size_t) T * kD, 3.0f), xd = x, w = noise(kD, 1.0f), fr(32), q = noise((size_t) T * kHeads * kD, 0.6f), qd = q;
    for (int i = 0; i < 32; ++i) fr[(size_t) i] = std::pow(10000.0f, -(float) i / 32.0f);
    Buf<uint8_t> ckv((size_t) 200 * cb);
    for (size_t i = 0; i < ckv.n; ++i) ckv[i] = (uint8_t) rng();
    for (size_t r = 0; r < 200; ++r)
        for (size_t i = 256; i < cb; ++i) ckv[r * cb + i] = (uint8_t) (0x28 + rng() % 24);   // (finite scales)
    Buf<int> sel((size_t) T * stride);
    Buf<float> sink = noise(kHeads, 1.0f);
    AttnRows a{}, b{};
    AttnCkv ck;
    RingWin rw;
    rw.n = kN;
    Buf<uint16_t> ext((size_t) (nr * kN + T) * kD), exd((size_t) (nr * kN + T) * kD);
    RingRuns rr, rd;
    rr.runs = rd.runs = nr;
    int t = 0;
    for (int k = 0; k < nr; ++k) {
        Conv &c = cs[(size_t) k], &e = cd[(size_t) k];
        const int e0 = k * kN + t;
        rr.ring[k] = c.ring.p(), rr.bak[k] = backups ? c.bak.p() : nullptr, rr.p0[k] = c.p0, rr.e0[k] = e0, rr.T[k] = c.T;
        rd = rd, rd.ring[k] = e.ring.p(), rd.bak[k] = backups ? e.bak.p() : nullptr, rd.p0[k] = c.p0, rd.e0[k] = e0, rd.T[k] = c.T;
        for (int i = 0; i < c.T; ++i, ++t) {
            const int first = (int) std::max<long long>(kN - c.p0 + lo, i + 1);
            a.win0[t] = e0 + first, b.win0[t] = first;
            a.nwin[t] = b.nwin[t] = kN + i - first + 1;
            a.nsel[t] = b.nsel[t] = (t * 7 + 13) % (sel_n + 1);
            for (int s = 0; s < a.nsel[t]; ++s) sel[(size_t) t * stride + s] = (int) (rng() % 200);
            ck.ckv[t] = ckv.p();
            rw.ring[t] = e.ring.p(), rw.bak[t] = backups ? e.bak.p() : nullptr, rw.at[t] = (int) (c.p0 % kN), rw.rep[t] = c.T;
        }
    }
    Finish f, fq;
    f.w = w.p(), f.rd = 64, f.freqs = fr.p(), f.quant = 1, f.dst_stride = kD;
    fq.rd = 64, fq.freqs = fr.p(), fq.vpp = kHeads, fq.quant = 1;
    if (nr == 1) {   // (kv_rows: DS4_KV_ONE with q's rotation folded in)
        const Conv &c = cs[0], &e = cd[0];
        const int nq = T * kHeads;
        f.pos = (int) c.p0, fq.pos = (int) c.p0;
        Finish fd = f;
        f.dst = ext.p() + (size_t) kN * kD, fd.dst = exd.p() + (size_t) kN * kD;
        pdl_launch(kv_rows_kernel<2, false>, kN + nq, kThreads, 0, nullptr, rr.ring[0], ext.p(), c.p0, kN, kD, x.p(), kD, (long long) kD, f,
                   T, rr.bak[0], q.p(), (long long) kD, fq);
        pdl_launch(kv_rows_kernel<2, true>, T + nq, kThreads, 0, nullptr, rd.ring[0], exd.p(), e.p0, kN, kD, xd.p(), kD, (long long) kD, fd,
                   T, rd.bak[0], qd.p(), (long long) kD, fq);
        expect(same(q, qd), "kv_rows: q's rotation differs without the unpacked rows");
        // (Wave 9A) verify 8-head/CTA packed Q-RoPE fast path bit-for-bit against legacy 1-head/CTA
        {
            Finish fq_rope = fq;
            fq_rope.quant = 0;
            Buf<float> qp0 = q, qp1 = q, xp0 = x, xp1 = x;
            Buf<uint8_t> r0 = c.ring, r1 = c.ring, b0 = c.bak, b1 = c.bak;
            Buf<uint16_t> e0_b = ext, e1_b = ext;
            Finish f0 = f, f1 = f;
            f0.dst = e0_b.p() + (size_t) kN * kD;
            f1.dst = e1_b.p() + (size_t) kN * kD;
            kv_pack_set(false);
            expect(kv_rows(r0.p(), e0_b.p(), c.p0, kN, kD, xp0.p(), T, kD, (long long) kD, f0, b0.p(), nullptr, qp0.p(), nq, (long long) kD, &fq_rope, true), "kv_rows unpack");
            kv_pack_set(true);
            expect(kv_rows(r1.p(), e1_b.p(), c.p0, kN, kD, xp1.p(), T, kD, (long long) kD, f1, b1.p(), nullptr, qp1.p(), nq, (long long) kD, &fq_rope, true), "kv_rows pack");
            kv_pack_set(false);
            expect(same(qp0, qp1) && same(r0, r1) && same(b0, b1), "kv_rows: 8-head packed Q-RoPE differs");
        }
    } else {
        int most = 0;
        for (const Conv& c : cs) most = std::max(most, c.T);
        Finish fd = f;
        f.dst = ext.p(), fd.dst = exd.p();
        pdl_launch(kv_rows_runs_kernel<2, false>, dim3(kN, (unsigned) nr), kThreads, 0, nullptr, rr, kN, kD, x.p(), f);
        FinishRows pos;
        for (int k = 0, j = 0; k < nr; ++k)
            for (int r = 0; r < rr.T[k]; ++r) pos.pos[j++] = (int) rr.p0[k] + r;
        fq.quant = 0;
        Buf<float> ref = qd;
        pdl_launch(finish_rows_kernel<2>, T * kHeads, kThreads, 0, nullptr, ref.p(), kD, (long long) kD, fq, pos);
        RunQuery folded{fd, qd.p(), fq, most};
        pdl_launch(kv_rows_runs_kernel<2, true, RunQuery>, dim3(most * (1 + kHeads), nr), kThreads, 0, nullptr,
                   rd, kN, kD, xd.p(), folded);
        expect(same(ref, qd), "multi-run Q finish");
        qd = q;
    }
    for (int k = 0; k < nr; ++k)
        expect(same(cs[(size_t) k].ring, cd[(size_t) k].ring) && same(cs[(size_t) k].bak, cd[(size_t) k].bak),
               "kv_rows: a ring or its backups differ without the unpacked rows");
    Buf<float> p0((size_t) T * (kHeads / kV2Heads) * S * kV2Slot), p1(p0.n), o0((size_t) T * kHeads * kD), o1(o0.n);
    const float scale = 1.0f / std::sqrt((float) kD);
    const dim3 grid((unsigned) S, kHeads / kV2Heads, (unsigned) T);
    const auto go = [&](auto ext_k, auto ring_k, int threads) {
        pdl_launch(ext_k, grid, threads, 0, nullptr, q.p(), ext.p(), ck, sel.p(), stride, a, kHeads, S, scale, p0.p());
        pdl_launch(ring_k, grid, threads, 0, nullptr, q.p(), rw, ck, sel.p(), stride, b, kHeads, S, scale, p1.p());
    };
    if (mode == 1) go(sparse_v2_rows_kernel, sparse_v2_ring_kernel, kV2Threads);
    else if (mode == 2) go(sparse_v2_256_rows_kernel, sparse_v2_256_ring_kernel, kV2_256_Threads);
    else if (mode == 3) go(sparse_v7_splitk_rows_kernel, sparse_v7_splitk_ring_kernel, kV7SkThreads);
    else if (mode == 4) go(sparse_v7_fp16_rows_kernel, sparse_v7_fp16_ring_kernel, kV7Fp16Threads);
    else go(sparse_v8_fp16_rows_kernel, sparse_v8_fp16_ring_kernel, kV7Fp16Threads);
    pdl_launch(sparse_v2_combine_kernel<false>, dim3(kHeads, (unsigned) T), kThreads, 0, nullptr, (const float*) p0.p(), a, sink.p(), kHeads, S,
               o0.p(), Finish());
    pdl_launch(sparse_v2_combine_kernel<false>, dim3(kHeads, (unsigned) T), kThreads, 0, nullptr, (const float*) p1.p(), b, sink.p(), kHeads, S,
               o1.p(), Finish());
    if (nr > 1) {
        RunOutput fold;
        fold.rd = 64;
        fold.freqs = fr.p();
        fold.vpp = kHeads;
        fold.inverse = fold.quant = 1;
        FinishRows pos;
        for (int k = 0, j = 0; k < nr; ++k)
            for (int r = 0; r < rr.T[k]; ++r, ++j) fold.positions[j] = pos.pos[j] = (int) rr.p0[k] + r;
        Buf<float> ref = o0, got(o0.n);
        pdl_launch(finish_rows_kernel<2>, T * kHeads, kThreads, 0, nullptr, ref.p(), kD, (long long) kD, Finish(fold), pos);
        pdl_launch(sparse_v2_combine_kernel<true, RunOutput>, dim3(kHeads, T), kThreads, 0, nullptr,
                   (const float*) p0.p(), a, sink.p(), kHeads, S, got.p(), fold);
        expect(same(ref, got), "multi-run output finish");
    }
    bool finite = true;
    for (size_t i = 0; i < o0.n; ++i) finite = finite && std::isfinite(o0[i]);
    expect(finite, "the reference attention is not finite");
    expect(same(p0, p1) && same(o0, o1), "sparse v2 mode " + std::to_string(mode) + " out of the ring, " + std::to_string(nr) +
                                             " conversations, " + std::to_string(T) + " rows, first position " + std::to_string(cs[0].p0));
    if (mode != 1) {
        Buf<float> pref(p0.n), oref(o0.n);
        pdl_launch(sparse_v2_rows_kernel, grid, kV2Threads, 0, nullptr, q.p(), ext.p(), ck, sel.p(), stride, a, kHeads, S, scale, pref.p());
        pdl_launch(sparse_v2_combine_kernel<false>, dim3(kHeads, (unsigned) T), kThreads, 0, nullptr, (const float*) pref.p(), a, sink.p(),
                   kHeads, S, oref.p(), Finish());
        float max_abs = 0.0f, max_ref = 0.0f;
        bool ok_fin = true;
        for (size_t i = 0; i < o0.n; ++i) {
            if (!std::isfinite(o1[i]) || !std::isfinite(oref[i])) {
                ok_fin = false;
                break;
            }
            max_abs = std::max(max_abs, std::fabs(o1[i] - oref[i]));
            max_ref = std::max(max_ref, std::fabs(oref[i]));
        }
        const float rel_tol = mode == 2 ? 1e-4f : mode == 3 ? 2e-3f : 2.5e-2f;
        const float tol = rel_tol * std::max(1.0f, max_ref);
        expect(ok_fin && max_abs <= tol,
               "sparse v2 mode " + std::to_string(mode) + " vs FP32 ref (max_abs=" + std::to_string(max_abs) +
                   ", tol=" + std::to_string(tol) + ")");
    }
    (void) rb;
    return 1;
}
void test_ring() {
    int n = 0;
    for (int mode : {1, 2, 3, 4, 5}) {
        for (long long p0 : {1000ll, 4096ll, 4099ll, 127ll, 128ll, 3ll, 60ll})   // (young rings too: the window starts at 0)
            for (int T : {1, 3}) n += attn_case({conv(p0, T)}, 0, mode, T > 1);
        n += attn_case({conv(1021, 8)}, 0, mode, true);   // (new rows on both sides of the ring's end)
        n += attn_case({conv(777, 3)}, 700, mode, true);   // (a truncated prompt's consumer layer: rows from position 700 on)
        n += attn_case({conv(5000, 3), conv(131, 1), conv(90, 2)}, 0, mode, true);
        n += attn_case({conv(255, 1), conv(256, 1)}, 0, mode, false);
    }
    std::printf("ring: %d windows\n", n);
}

// ---- two members' all-reduce
struct Pair {
    static constexpr int kSlots = 4;
    int D, Tmax;
    Buf<float> data;
    Buf<unsigned> flags;
    size_t stride;
    Pair(int d, int t) : D(d), Tmax(t), data((size_t) 2 * kSlots * d * t), flags((size_t) 2 * kSlots * kAr2Blocks * 16), stride((size_t) d * t) {}
};
struct ArOut { Buf<float> x[2], out[2]; };
// one all-reduce of T rows; nx 0: ar2_kernel; late: member 1 starts later by that many ms
ArOut ar_run(Pair& P, const Buf<float> (&x)[2], Buf<float>& res, Buf<float>& post, Buf<float>& comb, int T, unsigned seq, int nx, bool fuse, int late = 0, bool indirect = false) {
    ArOut o{{x[0], x[1]}, {Buf<float>((size_t) T * 4 * P.D), Buf<float>((size_t) T * 4 * P.D)}};
    const int n4 = T * P.D / 4, slot = (int) (seq % Pair::kSlots);
    std::thread th[2];
    for (int m = 0; m < 2; ++m)
        th[m] = std::thread([&, m] {
            if (m == 1 && late) std::this_thread::sleep_for(std::chrono::milliseconds(late));
            HcPost hp;
            if (fuse) hp.res = res.p(), hp.post = post.p(), hp.comb = comb.p(), hp.dim = P.D, hp.hc = 4, hp.out = o.out[m].p();
            const int blocks = std::max(1, std::min(kAr2Blocks, (n4 + kThreads - 1) / kThreads));
            if (indirect) {
                graphs::GraphStepParams host{}, device{};
                graphs::StepWriter page{&host, &device};
                const unsigned* ptr = page.put(seq);
                std::memcpy(&device, &host, page.used);
                if (nx == 0) {
                    if (fuse) raw_launch(ar2_kernel<true, true, false, const unsigned*>, blocks, kThreads, 0, nullptr,
                                         o.x[m].p(), n4, P.data.p(), P.stride, P.flags.p(), m, 0, Pair::kSlots, ptr, hp);
                    else raw_launch(ar2_kernel<true, false, false, const unsigned*>, blocks, kThreads, 0, nullptr,
                                    o.x[m].p(), n4, P.data.p(), P.stride, P.flags.p(), m, 0, Pair::kSlots, ptr, hp);
                } else {
                    raw_launch(ar2_transport<true, const unsigned*>, nx, kAr2OneThreads, 0, nullptr, o.x[m].p(), n4,
                               P.data.p(), P.stride, P.flags.p(), m, 0, Pair::kSlots, ptr);
                    if (fuse) raw_launch(ar2_post, dim3((P.D / 4 + kThreads - 1) / kThreads, T), kThreads, 0,
                                         nullptr, (const float4*) o.x[m].p(), hp);
                }
            } else if (nx == 0) {
                if (fuse) raw_launch(ar2_kernel<true, true>, blocks, kThreads, 0, nullptr, o.x[m].p(), n4, P.data.p(), P.stride, P.flags.p(), m, slot, Pair::kSlots, seq, hp);
                else raw_launch(ar2_kernel<true, false>, blocks, kThreads, 0, nullptr, o.x[m].p(), n4, P.data.p(), P.stride, P.flags.p(), m, slot, Pair::kSlots, seq, hp);
            } else {
                raw_launch(ar2_transport<true>, nx, kAr2OneThreads, 0, nullptr, o.x[m].p(), n4, P.data.p(),
                           P.stride, P.flags.p(), m, slot, Pair::kSlots, seq);
                if (fuse) raw_launch(ar2_post, dim3((P.D / 4 + kThreads - 1) / kThreads, T), kThreads, 0,
                                     nullptr, (const float4*) o.x[m].p(), hp);
            }
        });
    for (auto& t : th) t.join();
    for (int m = 0; m < 2; ++m)
        for (int b = 0; b < kAr2Blocks; ++b)
            expect(P.flags[((m * Pair::kSlots + slot) * kAr2Blocks + b) * 16] == 0, "AR2 word retired");
    return o;
}
// what the sums are, apart from any kernel
Buf<float> ar_want(const Buf<float> (&x)[2], int n) {
    Buf<float> w((size_t) n);
    for (int i = 0; i < n; ++i) {
        float s = 0.0f;
        for (int m = 0; m < 2; ++m) {
            const float v = const_cast<Buf<float>&>(x[m])[(size_t) i];
            const float h = cuda_cpu::h2f(cuda_cpu::f2h(std::fmin(std::fmax(v, -65504.0f), 65504.0f)));
            s = m == 0 ? h : s + h;
        }
        w[(size_t) i] = s;
    }
    return w;
}
void test_xfer_one() {
    constexpr int rows = 3;
    for (size_t bytes : {8192u, 4100u, 1027u}) {
        const size_t sp = bytes + 32, dp = bytes + 48;
        const size_t offset = bytes % 4;
        std::vector<unsigned char> src(rows * sp), stage(rows * bytes), dst((rows + 1) * dp, 0xab), want = dst;
        for (size_t i = 0; i < src.size(); ++i) src[i] = (unsigned char) (i * 13 + i / 256);
        unsigned flag = 0, count = 0;
        for (int r = 0; r < rows; ++r)
            std::memcpy(want.data() + (r + 1) * dp + offset, src.data() + r * sp + offset, bytes);
        raw_launch(xfer_put_1_kernel, dim3(2, rows), kThreads, 0, nullptr, src.data() + offset, sp,
                   stage.data(), bytes, bytes, &flag, 1u, &count);
        expect(flag == 1 && count == 0, "pitched put published exactly once");
        raw_launch(xfer_get_1_kernel, dim3(2, rows), kThreads, 0, nullptr, stage.data(), bytes,
                   dst.data() + dp + offset, dp, bytes, &flag, 1u);
        expect(dst == want, "pitched gather with guard bytes");
    }
}

void test_ar2() {
    const int D = 1280;   // (a quarter of the model's: T up to 6 of 5120 is n4 7680)
    Pair P(D, 64);
    unsigned seq = 0;
    int runs = 0;
    for (int T : {1, 7, 4, 16, 12, 24, 1, 25, 4, 26, 1, 30, 32, 48, 64}) {   // (25: 8000 float4s <= kAr2OneMax; 32..64: multi-block ar2_one)
        Buf<float> x[2] = {noise((size_t) T * D, 30.0f), noise((size_t) T * D, 30.0f)};
        x[0][0] = 90000.f, x[1][1] = -90000.f;
        x[0][2] = 1.00048828125f, x[1][2] = -1.f;   // halfway to the next half
        x[0][3] = x[1][3] = -0.f;
        Buf<float> res = noise((size_t) T * 4 * D, 2.0f), post = noise((size_t) T * 8, 1.0f), comb = noise((size_t) T * 64, 1.0f);
        Buf<float> want = ar_want(x, T * D), ref = res;
        for (int t = 0; t < T; ++t)
            for (int k = 0; k < 4; ++k)
                for (int e = 0; e < D; ++e) {
                    float v = post[t * 8 + k] * want[t * D + e];
                    for (int j = 0; j < 4; ++j)
                        v = std::fma(comb[t * 64 + j * 4 + k], res[(t * 4 + j) * D + e], v);
                    ref[(t * 4 + k) * D + e] = v;
                }
        Buf<float> in_place = res;
        HcPost alias{in_place.p(), post.p(), comb.p(), D, 4, in_place.p()};
        raw_launch(ar2_post, dim3((D / 4 + kThreads - 1) / kThreads, T), kThreads, 0, nullptr,
                   (const float4*) want.p(), alias);
        expect(same(in_place, ref), "ar2_post in place vs scalar reference");
        ArGroup ag{};
        ag.ar2 = 2, ag.slots = Pair::kSlots;
        for (bool fuse : {false, true}) {
            ArOut r = ar_run(P, x, res, post, comb, T, ++seq, 0, fuse);
            expect(same(r.x[0], want) && (!fuse || same(r.out[0], ref)), "ar2_kernel vs scalar reference");
            // Reuse the two FP16 rows ar2_kernel just sent. Split inside a row and update HC in place.
            for (int m = 0; m < 2; ++m) {
                Buf<float> sum((size_t) T * D), h = res;
                HcPost hp;
                if (fuse) hp = {h.p(), post.p(), comb.p(), D, 4, h.p()};
                auto row = [&](int rank) {
                    return (const uint2*) (P.data.p() + (rank * Pair::kSlots + seq % Pair::kSlots) * P.stride);
                };
                const int n4 = T * D / 4;
                for (int q = 0; q < n4; q += 4097) {
                    const int end = std::min(n4, q + 4097);
                    auto kernel = fuse ? ar2dup_sum_kernel<true> : ar2dup_sum_kernel<false>;
                    raw_launch(kernel, 2, kThreads, 0, nullptr, (float4*) sum.p(), row(m), row(1 - m), q, end, m, hp);
                }
                expect(same(r.x[m], sum) && (!fuse || same(r.out[m], h)), "ar2dup's sums and in-place hc_post");
            }
            for (int nx : {1, 2, 4}) {
                ar2_one_set(nx);
                const int use = ar2_one_blocks(ag, T * D / 4);
                expect(use >= nx && use <= kAr2OneMaxBlocks, "ar2_one_blocks, " + std::to_string(T) + " rows, cfg " + std::to_string(nx));
                ArOut o = ar_run(P, x, res, post, comb, T, ++seq, use, fuse);
                expect(same(r.x[0], o.x[0]) && same(r.x[1], o.x[1]) && same(o.x[0], o.x[1]),
                       "ar2_one's sums, " + std::to_string(T) + " rows, blocks " + std::to_string(use));
                expect(!fuse || (same(r.out[0], o.out[0]) && same(r.out[1], o.out[1])),
                       "ar2_one's hc_post, " + std::to_string(T) + " rows, blocks " + std::to_string(use));
                ++runs;
            }
            for (int nx : {0, 4}) {
                ArOut g = ar_run(P, x, res, post, comb, T, ++seq, nx, fuse, 0, true);
                for (int m = 0; m < 2; ++m)
                    expect(same(g.x[m], r.x[m]) && (!fuse || same(g.out[m], r.out[m])), "indirect AR2 generation");
                ++runs;
            }
            ar2_one_set(0);
        }
    }
    // the words of blocks that stood still for more than 2^19 all-reduces: a window of all 64 blocks waits all the same
    // Include exact ABA: the first big window and the delayed one differ by 2^20.
    for (unsigned gap : {(1u << 20) - 2u * Pair::kSlots, (1u << 19) + 1u, (3u << 18), (1u << 20) - 300u, (1u << 20) - 20u, (1u << 20) + 4u, 700000u}) {
        Buf<float> none(16);
        const Buf<float> big[2] = {noise((size_t) 64 * D, 30.0f), noise((size_t) 64 * D, 30.0f)};
        for (int i = 0; i < Pair::kSlots; ++i) (void) ar_run(P, big, none, none, none, 64, ++seq, 0, false);   // (every word fresh)
        const Buf<float> small[2] = {noise((size_t) D, 30.0f), noise((size_t) D, 30.0f)}, next[2] = {noise((size_t) 64 * D, 30.0f), noise((size_t) 64 * D, 30.0f)};
        seq += gap;
        for (int i = 0; i < Pair::kSlots; ++i) (void) ar_run(P, small, none, none, none, 1, ++seq, 1, false);
        ArOut o = ar_run(P, next, none, none, none, 64, ++seq, 0, false, 30);
        const Buf<float> want = ar_want(next, 64 * D);
        expect(std::memcmp(o.x[0].p(), const_cast<Buf<float>&>(want).p(), (size_t) 64 * D * 4) == 0 && same(o.x[0], o.x[1]),
               "a large window after " + std::to_string(gap) + " all-reduces of small ones read rows that were not there yet");
        ++runs;
    }
    std::printf("ar2: %d windows\n", runs);
}

// A legal FP4p example where the DP4A group sums actually reverse a
// ranking. The middle 32 products are each half an ULP of the first one.
// Grouping them before adding preserves them; scalar accumulation loses all.
void test_index_wide() {
    std::string err;
    for (int mode : {1, 2}) {
        const bool ok = index_v7_wide_check(0, nullptr, err, mode);
        expect(ok, "index_v7_wide_check: " + err);
    }
    constexpr size_t kb = kv_row_bytes(kKvFp4p, 128);
    Buf<float> q(32 * 128), w(64), ref(2), dp(2);
    Buf<uint8_t> keys(2 * kb);
    std::fill_n(q.p(), 128, 1.0f);
    w[0] = 1.0f;
    keys[0] = 2, keys[32] = 10;  // +1 and -1
    std::fill_n(keys.p() + 16, 16, (uint8_t) 0x22);
    keys[64] = keys[66] = 139, keys[65] = 115;
    keys[kb] = 2, keys[kb + 64] = 119;
    Rows lim{};
    lim.n[0] = 2;
    index_score_ref(q.p(), w.p(), keys.p(), 32, 1, 2, nullptr, 0, 1, lim, ref.p(), 2, nullptr);
    index_score_wide(2, q.p(), w.p(), keys.p(), KeyRows{}, 1, 2, nullptr, 0, 1, lim, dp.p(), 2, nullptr);
    expect(ref[0] == 0.0f && ref[1] == 0x1p-8f && dp[0] == 0x1p-7f && dp[1] == ref[1],
           "FP32 and DP4A must retain their distinct reduction orders");
}

void test_prequant() {
    constexpr int T = 6, n = 259;
    auto q = noise(T * 4096, 1.5f), w = noise(T * 64, .1f);
    Buf<uint8_t> keys(n * 80);
    for (size_t i = 0; i < keys.n; ++i) keys[i] = i % 80 < 64 ? rng() : 120 + rng() % 14;
    Buf<IndexQ8> packed(T);
    Buf<float> ref(T * n), got(T * n);
    Rows r{};
    for (int t = 0; t < T; ++t) r.n[t] = n - T + t + 1;
    for (bool clamp : {false, true}) {
        auto kernel = clamp ? index_score_dp4a_v7_3_kernel : index_score_dp4a_v7_kernel;
        pdl_launch(index_prequant_kernel, T, 128, 0, nullptr, q.p(), packed.p(), clamp);
        for (int i = 0; i < 2; ++i)
            pdl_launch(kernel, dim3(3, T), 128, 0, nullptr, q.p(), w.p(), keys.p(), n, (const int*) nullptr, 0, 1,
                       r, i ? got.p() : ref.p(), n, i ? packed.p() : nullptr);
        expect(same(ref, got), "prequantized V7 scores");
        index_score_wide(2, q.p(), w.p(), keys.p(), KeyRows{}, T, n, nullptr, 0, 1, r, got.p(), n, nullptr, packed.p(), clamp);
        expect(same(ref, got), "solo wide scores");
    }
}

void test_block_max() {
    constexpr int n = 521;
    for (int blk : {1, 3, 32, 63, 64, 65, 128, 255}) {
        Rows r{};
        r.n[0] = n, r.n[1] = n - 7;
        auto scores = noise(2 * n, 3.f);
        Buf<float> result(2 * n);
        for (int j = 0; j < blk; ++j) scores[j] = j & 1 ? NAN : -INFINITY;
        if (blk == 3) {
            scores[3] = -0.f, scores[4] = -1.f, scores[5] = 0.f;
            scores[6] = -0.f, scores[7] = NAN, scores[8] = -0.f;
        }
        pdl_launch(block_max_kernel, dim3((n + 8 * blk - 1) / (8 * blk), 2), 256, 0, nullptr,
                   scores.p(), n, r, blk, result.p(), n);
        if (blk == 3)
            expect(!std::signbit(result[1]) && std::signbit(result[2]), "PTX signed zero maxima");
        for (int t = 0; t < 2; ++t)
            for (int b = 0; b * blk < r.n[t]; ++b) {
                float ref = -INFINITY;
                for (int j = b * blk; j < (b + 1) * blk && j < r.n[t]; ++j)
                    ref = fmaxf(ref, scores[t * n + j]);
                if (b == (r.n[t] - 1) / blk) ref = INFINITY;
                expect(!std::memcmp(&ref, &result[t * n + b], 4), "block_max " + std::to_string(blk));
            }
    }
}

void test_swa() {
    constexpr int heads = 16, rb = 528;
    auto q = noise(heads * 512, .1f), sink = noise(heads, .3f);
    Buf<float> old(heads * 512), now(heads * 512), part(16 * kV2Slot);
    Buf<uint8_t> ring(134 * rb);
    for (size_t i = 0; i < ring.n; ++i)
        ring[i] = i % rb < 512 ? (rng() & 0xbf) : 126 + rng() % 3;
    RingWin rw{};
    rw.n = 128, rw.at[0] = 125, rw.rep[0] = 6, rw.ring[0] = ring.p(), rw.bak[0] = ring.p() + 128 * rb;
    AttnRows a{};
    int sel = 0;
    for (int n : {1, 3, 7, 15, 16, 17, 63, 64, 65, 127, 128}) {
        a.nwin[0] = n, a.win0[0] = 129 - n;
        pdl_launch(sparse_v7_fp16_ring_kernel, dim3(16, 1, 1), 256, kV7Fp16Smem, nullptr, q.p(), rw,
                   AttnCkv{}, &sel, 1, a, heads, 16, .04f, part.p());
        pdl_launch(sparse_v2_combine_kernel<false>, heads, 256, 0, nullptr, part.p(), a, sink.p(), heads, 16, old.p(), Finish());
        pdl_launch(sparse_swa_kernel, 1, 256, kSwaSmem, nullptr, q.p(), rw, a, sink.p(), heads, .04f, now.p());
        expect(same(old, now), "SWA window " + std::to_string(n));
    }
}

void test_pair_schedule() {
    bool tile[16][16]{};
    for (int base = 0; base < 256; base += 8) {
        bool banks[32]{};
        for (int i = base; i < base + 8; ++i) {
            const int r = kv_tile_row(i), p = kv_tile_pack(i);
            expect(!tile[r][p], "duplicate KV pack");
            tile[r][p] = true;
            for (int j = 0; j < 4; ++j) {
                const int b = ((r * kV7Fp16LdQ + p * 32) / 2 + j) % 32;
                expect(!banks[b], "KV STS.128 bank conflict");
                banks[b] = true;
            }
        }
    }
    int different = 0;
    for (int total = 0; total <= 1024; ++total) {
        const int c = v2_chunk(total, 16);
        int covered[16] = {};
        for (int x = 0; x < 8; ++x)
            for (int s : {x, x + 8})
                if (s * c < total) ++covered[s];
        for (int s = 0; s < 16; ++s) expect(covered[s] == (s * c < total), "split assigned exactly once");
        different += c != v2_chunk(total, 10);
    }
    expect(different > 0 && v2_chunk(640, 16) == 40 && v2_chunk(640, 10) == 64, "fixed logical boundaries");
}

// TLLX_LIVE_index_v7=3's decode, the formula the device runs (its PRMT as PTX defines it): every codeword against E2M1
void test_index() {
    constexpr float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    int masked = 0;
    for (uint32_t hw = 0; hw < 65536u; ++hw) {
        uint32_t want = 0, signs = 0;
        for (int k = 0; k < 4; ++k) {
            const uint32_t c = hw >> (4 * k) & 15u;
            want |= (uint32_t) (uint8_t) (int8_t) ((c & 8u ? -2.0f : 2.0f) * mag[c & 7u]) << (8 * k);
            signs |= (c & 8u ? 255u : 0u) << (8 * k);
        }
        expect((uint32_t) e2m1_prmt_x4(hw) == want, "index codeword " + std::to_string(hw));
        expect(e2m1_sign_x4(hw) == signs, "index sign mask " + std::to_string(hw));
        masked += __byte_perm(hw, hw << 4, 0x9d8cu) != signs;   // (what __byte_perm gives in its place)
    }
    expect(masked > 60000, "__byte_perm replicated signs: the stub is no longer CUDA's");
    std::printf("index: 65536 codewords (%d of the sign masks wrong by __byte_perm)\n", masked);
}

struct LateNull {   // (the null stream's fills and uploads land as late as CUDA lets them: a check may not count on them)
    LateNull() { cuda_cpu::late_null() = true; }
    ~LateNull() { cuda_cpu::null_land(), cuda_cpu::late_null() = false; }
};
// the checks of sparse v2's modes, each a part of its own (check-v2-1 .. check-v2-5)
void test_check_v2(int mode) {
    std::string err;
    const LateNull late;
    const auto pass = [&](bool ok, const std::string& what) { expect(ok, what + ", mode " + std::to_string(mode) + ": " + err), err.clear(); };
    AttnScratch scr;   // (as the model allocates it: 7 queries' rows, and the partials of the fixed splits)
    constexpr int kSel = 512, kHd = 512, kNh = 32, kSplits = 16;   // (a full selection, over production's splits)
    sparse_v2_splits_set(kSplits);
    Buf<uint16_t> rows((size_t) kAttnScratchT * kSel * kHd);
    Buf<float> v2((size_t) kSplits * (kNh / kV2Heads) * kWin * kV2Slot);
    scr.rows = rows.p(), scr.max_t = kAttnScratchT, scr.cap = kSel, scr.v2 = v2.p(), scr.v2_floats = v2.n;
    sparse_v2_mode_set(mode);
    pass(sparse_v2_check(0, nullptr, kNh, kSel, scr, err), "sparse_v2_check");
    pass(direct_ring_check(0, nullptr, kNh, kSel, scr, err), "direct_ring_check");
    if (mode == 4) {
        test_pair_schedule();
        pass(sparse_v2_check(0, nullptr, kNh, kSel, scr, err, true), "paired splits");
        expect(!g_sparse_v2_pair.load() && v2_fixed_splits() == 16, "pair check changed live state");
    } else if (mode == 1 || mode == 5) {
        pass(sparse_v2_batch_check(0, nullptr, kNh, kSel, scr, err, mode), "single vs batched");
    }
    expect(g_sparse_v2_mode.load() == mode, "the checks left another sparse v2 mode on");
    sparse_v2_splits_set(0);
}

void groups_of(const unsigned long long* plan, int T, int k, unsigned long long* gp, int* gs, int* ge, int* ng);
void test_check() {
    std::string err;
    const LateNull late;
    const auto pass = [&](bool ok, const std::string& what) { expect(ok, what + ": " + err), err.clear(); };
    pass(tiers_check(0, nullptr, err), "tiers_check");
    pass(tiers_on(), "tiers_check left the general kernels on");
    pass(index_v7_check(0, nullptr, err), "index_v7_check");
    const int devs[2] = {0, 1};
    const cudaStream_t s[2] = {nullptr, nullptr};
    for (int nx : {1, 2, 4}) pass(ar2_one_check(devs, s, nx, err), "ar2_one_check, blocks " + std::to_string(nx));
    pass(g_ar2_one.load() == 0, "ar2_one_check left its switch on");
    unsigned count = 0;
    const auto group = [](const RoutePair& a, cudaStream_t) { groups_of(a.plan_ptr, a.T, a.k, a.grp_ptr, a.grp_start, a.grp_ent, a.n_groups); };
    for (int dim : {1024, 5120}) pass(route_group_check(0, nullptr, dim, 1.5f, &count, group, err), "route_group_check, " + std::to_string(dim) + " wide");
    pass(g_route_pub_fold.load() == 0, "route_group_check left its switch on");
    // (and it does look: a grouping that swaps two entries is found, and named)
    const auto wrong = [](const RoutePair& a, cudaStream_t) {
        groups_of(a.plan_ptr, a.T, a.k, a.grp_ptr, a.grp_start, a.grp_ent, a.n_groups);
        if (*a.n_groups > 1) std::swap(a.grp_ent[0], a.grp_ent[1]);
    };
    expect(!route_group_check(0, nullptr, 1024, 1.5f, &count, wrong, err) && err.find("the groups' entries") != std::string::npos,
           "route_group_check misses a wrong group: " + err);
    std::printf("check: the engine's own checks pass\n");
}
void test_v7() {
    long long pairs = 0;
    const __half one = __float2half_rn(1024.0f);
    for (unsigned sc = 0; sc < 256; ++sc) {
        if ((sc & 0x7fu) == 0x7fu) continue;   // (a NaN: the packer saturates, none is written)
        const float ks = e4m3_value((uint8_t) sc) * (16384.0f * kV7RowScale);
        const __half k = __half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) sc, __NV_E4M3));
        for (unsigned two = 0; two < 256; ++two, ++pairs) {
            const __half2 a = __floats2half2_rn(e2m1_val14(two) * ks, e2m1_val14(two >> 4) * ks);
            const __half2 b = v7_fp4_pair(two | (unsigned) (rng() << 8), __halves2half2(one, one), __halves2half2(k, k));
            expect(std::memcmp(&a, &b, sizeof a) == 0, "v7: codes " + std::to_string(two) + " at scale " + std::to_string(sc));
        }
    }
    const int d = 512, heads = 16, W = 128, stride = 512, rows = 900;
    const size_t crow = kv_row_bytes(kKvFp4, d);
    for (int run = 0; run < 4; ++run) {
        const int T = 3, kcap = run == 0 ? 512 : 100 + 137 * run;
        Buf<float> q = noise((size_t) T * heads * d, 1.0f), sink = noise(heads, 0.5f), w32 = noise((size_t) (W + T) * d, 3.0f);
        Buf<uint16_t> win((size_t) (W + T) * d);
        for (size_t i = 0; i < win.n; ++i) {
            uint32_t u;
            std::memcpy(&u, &w32[i], 4);
            win[i] = (uint16_t) (u >> 16);
        }
        Buf<uint8_t> ckv((size_t) rows * crow);
        for (size_t i = 0; i < ckv.n; ++i) {
            ckv[i] = (uint8_t) rng();
            if (i % crow >= 256) ckv[i] = (uint8_t) (rng() % 0x60u);   // (scales of any size, some subnormal)
        }
        Buf<int> sel((size_t) T * stride);
        for (size_t i = 0; i < sel.n; ++i) sel[i] = (int) (rng() % (unsigned) rows);
        AttnRows ar{};
        ar.gen = 1, ar.win = W, ar.R = 4, ar.kcap = kcap, ar.p0 = run == 3 ? 900 : 5000;
        std::vector<Buf<float>> out;
        for (int b = 0; b < 2; ++b) {
            out.emplace_back((size_t) T * heads * d);
            const dim3 grid(1, T);
            const auto go = [&](auto kern) {
                pdl_launch(kern, grid, dim3(kV7Threads), kV7Smem, 0, q.p(), win.p(), (const uint8_t*) ckv.p(), sel.p(), stride,
                           ar, sink.p(), heads, 0.044194173f, out.back().p());
            };
            if (b == 0) go(sparse_attn_v7_kernel<true, true>);
            else go(sparse_attn_v7_kernel<true, true, true>);
        }
        Buf<float> online(out[0].n);
        pdl_launch(sparse_online_prefill_kernel, dim3(1, 1, T), dim3(kV7Fp16Threads), kV7Fp16Smem, 0,
                   q.p(), win.p(), (const uint8_t*) ckv.p(), sel.p(), stride, ar, sink.p(), heads, 0.044194173f, online.p());
        double norm = 0, delta = 0;
        for (size_t i = 0; i < online.n; ++i) {
            const double diff = online[i] - out[0][i];
            delta += diff * diff;
            norm += double(out[0][i]) * out[0][i];
        }
        expect(delta < 1e-4 * norm, "online prefill relative L2 below 1%");
        bool finite = true, some = false;
        for (size_t i = 0; i < out[0].n; ++i) finite = finite && std::isfinite(out[0][i]), some = some || out[0][i] != 0.0f;
        expect(finite && some, "v7: finite, not all zero (run " + std::to_string(run) + ")");
        expect(same(out[0], out[1]), "v7: the attention's bits (run " + std::to_string(run) + ")");
    }
    std::printf("v7: %lld pairs of codes, 4 chunks\n", pairs);
}
// moe_win_group_kernel's groups (glm_fast.cu), on the host: by expert in order of first appearance, members in entry order
void groups_of(const unsigned long long* plan, int T, int k, unsigned long long* gp, int* gs, int* ge, int* ng) {
    std::vector<std::vector<int>> mem;
    *ng = 0;
    for (int e = 0; e < T * kPicks; ++e) {
        if (e % kPicks >= k || plan[e] == 0ull) continue;
        int g = 0;
        while (g < *ng && gp[g] != plan[e]) ++g;
        if (g == *ng) gp[(*ng)++] = plan[e], mem.emplace_back();
        mem[(size_t) g].push_back(e);
    }
    int at = 0;
    for (int g = 0; g < *ng; ++g) {
        gs[g] = at;
        for (int e : mem[(size_t) g]) ge[at++] = e;
    }
    gs[*ng] = at;
}
void test_route() {
    const int n = 256, D = 1024;
    struct Out {
        int idx[kWin * kPicks];
        float w[kWin * kPicks];
        unsigned long long plan[kWin * kPicks], gp[kWin * kPicks];
        int gs[kWin * kPicks + 1], ge[kWin * kPicks], ng;
        Req req;
    };
    int most = 0, shared = 0;
    for (int run = 0; run < 60; ++run) {
        const int T = run % 10 == 9 ? kWin : 1 + (int) (rng() % (unsigned) kWin), k = run % 7 == 6 ? 8 : 6;
        const bool pair = run % 3 == 0, warp = run % 2 == 0;
        Buf<float> lg = noise((size_t) kWin * 1024, 2.0f), la = noise((size_t) kWin * 1024, 2.0f), x = noise((size_t) kWin * D, 1.0f);
        Buf<float> bias = noise(1024, 0.02f);
        for (int t = 1; t < T; ++t)   // (rows that share picks)
            if (rng() % 3 != 0)
                for (int i = 0; i < n; ++i)
                    if (rng() % 64 != 0) lg[(size_t) t * 1024 + i] = lg[(size_t) (t - 1) * 1024 + i];
        std::vector<unsigned long long> vram((size_t) n);
        for (int i = 0; i < n; ++i) vram[(size_t) i] = run % 12 == 11 || rng() % 5 == 0 ? 0ull : 0x100000ull + (unsigned long long) i * 4096;
        std::vector<Out> o(4);
        std::memset(o.data(), 0xA5, sizeof(Out) * 4);
        unsigned cnt = 0;
        for (int b = 0; b < 4; ++b) {
            RoutePair a;
            a.logits = lg.p(), a.bias = bias.p(), a.n = n, a.k = k, a.route_scale = 1.5f, a.vram = vram.data();
            a.x = x.p(), a.dim = D, a.idx = o[b].idx, a.w = o[b].w, a.plan_ptr = o[b].plan, a.req = &o[b].req;
            a.seq = 900u + (unsigned) run, a.T = T, a.warp_topk = warp, a.na0 = pair ? 6 : 0;
            if (pair) a.a_logits = la.p(), a.a_bias = bias.p(), a.a_n = n, a.m = 6;
            const dim3 grid(pair ? 2 : 1, T);
            if (b > 0) a.pub_cnt = &cnt;
            if (b >= 2) a.grp_ptr = o[b].gp, a.grp_start = o[b].gs, a.grp_ent = o[b].ge, a.n_groups = &o[b].ng;
            if (b == 3) {
                graphs::GraphStepParams host{}, device{};
                graphs::StepWriter page{&host, &device};
                page.put(a.seq);
                auto ptr = page.put(a);
                expect(ptr && (uintptr_t) ptr % alignof(RoutePair) == 0, "aligned step record");
                std::memcpy(&device, &host, page.used);
                raw_launch(route_step_kernel<true>, grid, dim3(512), 0, 0, ptr);
                while (page.put(a)) {}
                expect(!page.put(a) && page.used <= sizeof(host), "full step page");
            } else if (b == 2) raw_launch(route_pair_group_kernel, grid, dim3(512), 0, 0, a);
            else raw_launch(route_pair_kernel, grid, dim3(512), 0, 0, a);
            if (b == 0) raw_launch(publish_kernel, dim3(1), dim3(1), 0, 0, a.req, T, a.seq, a.na0, 0, (Resp*) nullptr, (int*) nullptr,
                                   (const unsigned*) nullptr, 0);
            if (b < 2) groups_of(o[b].plan, T, k, o[b].gp, o[b].gs, o[b].ge, &o[b].ng);
            expect(cnt == 0, "route: the arrival count back at zero");
            expect(o[b].req.seq == a.seq && o[b].req.T == T, "route: the request published");
        }
        const std::string at = " (run " + std::to_string(run) + ", " + std::to_string(T) + " rows)";
        expect(std::memcmp(&o[0], &o[1], sizeof(Out)) == 0, "route: the publish folded in" + at);
        expect(std::memcmp(&o[0], &o[2], sizeof(Out)) == 0, "route: the publish and the groups folded in" + at);
        expect(std::memcmp(&o[0], &o[3], sizeof(Out)) == 0, "indirect route and grouping" + at);
        most = std::max(most, o[0].ng);
        shared += o[0].gs[o[0].ng] - o[0].ng;
    }
    expect(most > 40 && shared > 100, "route: windows with many groups and shared experts");
    std::printf("route: 60 windows, up to %d groups, %d shared entries\n", most, shared);
}
}  // namespace
}  // namespace maya::ds4

namespace maya::ds4 {
namespace {
// quantize_row_q8_K_ref on one row, the scale in each of a block's eight 32s, and IQ1_S's sums
void q8k_ref(const float* x, int dim, int8_t* q, float* d, int2* sums) {
    for (int b = 0; b < dim; b += 256) {
        float mx = 0.0f, am = 0.0f;
        for (int j = 0; j < 256; ++j)
            if (std::fabs(x[b + j]) > am) am = std::fabs(x[b + j]), mx = x[b + j];
        const float is = am > 0.0f ? -127.0f / mx : 0.0f;
        for (int k = 0; k < 8; ++k) {
            int sum = 0;
            for (int j = b + 32 * k; j < b + 32 * k + 32; ++j) {
                const volatile float p = is * x[j];
                q[j] = am > 0.0f ? (int8_t) std::min(127, (int) std::nearbyintf(p)) : (int8_t) 0;
                sum += q[j];
            }
            d[b / 32 + k] = am > 0.0f ? 1.0f / is : 0.0f;
            sums[b / 32 + k] = make_int2(-14 * sum, -18 * sum);
        }
    }
}
void test_q8k() {
    int runs = 0;
    for (const auto& [dim, T, mode] : {std::array{5120, 6, 2}, std::array{5120, 1, 2},
                                       std::array{2560, 3, 2}, std::array{5120, 2, 3}, std::array{1024, 6, 3}, std::array{1280, 2, 2}}) {
        const int H = 4, NM = 24, hd = H * dim;
        Buf<float> h = noise((size_t) T * hd, 2.0f), fn = noise((size_t) NM * hd, 0.01f), lag = noise((size_t) T * 8, 1.0f), w = noise((size_t) dim, 1.0f);
        for (int t = 0; t < T; ++t)
            for (int s = 0; s < H; ++s)
                for (int e = 0; e < 512; ++e) {   // block 0: +-2 at many places, the first one's sign the scale's; block 1: zeros
                    float& v = h[(size_t) (t * H + s) * dim + e];
                    v = e >= 256 || s > 0 ? 0.0f : e % 7 == 3 ? (e * 13 + t) % 5 < 2 ? -2.0f : 2.0f : 0.25f * v;
                }
        for (int e = 0; e < 512; ++e) w[(size_t) e] = 1.0f;
        const float scale[3] = {1.0f, 0.5f, 0.7f};
        Buf<float> base = noise(32, 0.5f);
        Buf<uint16_t> half_fn(fn.n);
        for (size_t i = 0; i < fn.n; ++i) half_fn[i] = __half_as_ushort(__float2half_rn(fn[i]));
        struct Out {
            Buf<float> mix, pre, post, comb, x, qd, kd;
            Buf<int8_t> q, kq;
            Buf<int2> ks;
            Buf<unsigned> cnt;
        } o[3];
        for (int k = 0; k < (mode == 2 ? 3 : 2); ++k) {
            Out& u = o[k];
            const size_t n = (size_t) T;
            u.mix = Buf<float>(n * 32), u.pre = Buf<float>(n * 8), u.post = Buf<float>(n * 8), u.comb = Buf<float>(n * 64);
            u.x = Buf<float>(n * dim), u.qd = Buf<float>(n * dim / 32), u.kd = Buf<float>(n * dim / 32);
            u.q = Buf<int8_t>(n * dim), u.kq = Buf<int8_t>(n * dim), u.ks = Buf<int2>(n * dim / 32), u.cnt = Buf<unsigned>(n);
            HcMsn a;
            a.fn = fn.p(), a.n_mix = NM, a.mix_eps = 1e-6f, a.cnt = u.cnt.p();
            a.f.mixes = u.mix.p(), a.f.scale = scale, a.f.base = base.p(), a.f.hc = H, a.f.iters = 3, a.f.hc_eps = 1e-6f;
            a.f.pre = u.pre.p(), a.f.post = u.post.p(), a.f.comb = u.comb.p(), a.f.h = h.p(), a.f.mix = lag.p(), a.f.w = w.p();
            a.f.dim = dim, a.f.eps = 1e-6f, a.f.x = u.x.p(), a.f.q = u.q.p(), a.f.qd = u.qd.p(), a.f.q8_planes = 1;
            a.kq = u.kq.p(), a.kd = u.kd.p(), a.ks = u.ks.p();
            const dim3 wide((unsigned) T, NM + 1);
            const unsigned one = (unsigned) (NM * ((T + 7) / 8) + T);
            if (mode == 2 && dim == 5120) {
                if (k == 2) pdl_launch(hc_msn_kernel<uint16_t>, dim3(7, T), 1024, 0, nullptr, a, half_fn.p());
                else if (k) pdl_launch(hc_msn_wide_kernel<uint16_t, true>, wide, kThreads, 0, nullptr, a, half_fn.p());
                else pdl_launch(hc_msn_wide_kernel<uint16_t>, wide, kThreads, 0, nullptr, a, half_fn.p());
            } else if (mode == 2 && k == 2) pdl_launch(hc_msn_kernel<float>, dim3(7, T), 1024, 0, nullptr, a, a.fn);
            else if (mode == 2 && k) pdl_launch(hc_msn_wide_kernel<float, true>, wide, kThreads, 0, nullptr, a, a.fn);
            else if (mode == 2) pdl_launch(hc_msn_wide_kernel<float>, wide, kThreads, 0, nullptr, a, a.fn);
            else if (k) pdl_launch(hc_msn_batch_kernel<float, 8, true>, one, kThreads, 0, nullptr, a, a.fn, T);
            else pdl_launch(hc_msn_batch_kernel<float, 8>, one, kThreads, 0, nullptr, a, a.fn, T);
            ++runs;
        }
        for (int t = 0; t < T; ++t)
            q8k_ref(o[0].x.p() + (size_t) t * dim, dim, o[0].kq.p() + (size_t) t * dim, o[0].kd.p() + (size_t) t * dim / 32,
                    o[0].ks.p() + (size_t) t * dim / 32);
        // Slot 31 is temporary storage for the shared inverse norm.
        if (mode == 2) {
            for (int t = 0; t < T; ++t) o[2].mix[t * 32 + 31] = o[0].mix[t * 32 + 31];
            expect(same(o[0].mix, o[2].mix) && same(o[0].pre, o[2].pre) && same(o[0].post, o[2].post) &&
                   same(o[0].comb, o[2].comb) && same(o[0].x, o[2].x) && same(o[0].q, o[2].q) &&
                   same(o[0].qd, o[2].qd) && same(o[0].cnt, o[2].cnt), "one norm vs legacy hc_msn");
        }
        const std::string at = "q8k: " + std::to_string(dim) + " wide, " + std::to_string(T) + " rows, grid " + std::to_string(mode);
        expect(same(o[0].mix, o[1].mix) && same(o[0].pre, o[1].pre) && same(o[0].post, o[1].post) && same(o[0].comb, o[1].comb) &&
                   same(o[0].x, o[1].x) && same(o[0].q, o[1].q) && same(o[0].qd, o[1].qd) && same(o[0].cnt, o[1].cnt),
               at + ": an old output");
        expect(same(o[0].kq, o[1].kq), at + ": the int8 rows");
        expect(same(o[0].kd, o[1].kd), at + ": the scales");
        expect(same(o[0].ks, o[1].ks), at + ": the sums");
        int used = 0;
        for (size_t i = 0; i < o[1].kq.n; ++i) used += o[1].kq[i] != 0;
        expect(used > (int) o[1].kq.n / 5, at + ": hardly any value");
    }
    std::printf("q8k: %d launches\n", runs);
}
}  // namespace
}  // namespace maya::ds4

int main(int argc, char** argv) {
    using namespace maya::ds4;
    setenv("DS4_SPARSE_V2_SPLITS", "8", 1);   // (several conversations' windows: a fixed split count, as in production)
    setenv("DS4_SPARSE_V2_BLOCKS", "96", 1);
    const std::string only = argc > 1 ? argv[1] : "";
    const auto want = [&](const char* n) { return only.empty() || only == n; };
    if (want("fp8")) test_fp8();
    if (want("index")) test_prequant(), test_block_max(), test_index_alignment(), test_index(), test_index_wide();
    for (unsigned seed : {1u, 2u}) {   // (two interleavings of a block's threads)
        cuda_cpu::seed() = seed;
        if (want("finish")) test_finish();
        if (want("comp")) test_comp();
        if (want("ring")) test_ring(), test_swa();
        if (want("wave22")) test_prequant(), test_block_max(), test_swa();
        if (want("ar2")) test_ar2(), test_xfer_one();
        if (want("route")) test_route();
        if (want("v7")) test_v7();
        if (want("q8k")) test_q8k();
        if (want("check")) test_check();
        for (int mode = 1; mode <= 5; ++mode)
            if (want(("check-v2-" + std::to_string(mode)).c_str())) test_check_v2(mode);
    }
    if (g_fail) return std::printf("%d failures\n", g_fail), 1;
    std::printf("bit for bit\n");
    return 0;
}
