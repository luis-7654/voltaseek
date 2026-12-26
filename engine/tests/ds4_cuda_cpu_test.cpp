// tests/ds4_cuda_cpu_test.cpp - the device kernels of src/ds4/ds4_iq.cu themselves, run on the CPU (tests/cuda_cpu),
// bit for bit against the kernels they replace.  No GPU, no model.
//   q6    the repacked Q6_K matrices (ds4_q6k_repack.*): every kernel q6r_mv picks, for every column count and switch,
//         against mv_kernel on the GGUF's own bytes; the FP16 rows
//   iq1, iq2       MAYA_DS4_IQ_REPACK: IQ1_S and IQ2_XXS experts in planes (ds4_iq_repack.hpp, ds4_iq_planes.cuh) against
//   set1, set2     the kernels on the GGUF's bytes - token and window experts; the light and the tile sets of a prompt
//   dec1, dec2     TLLX_LIVE_pp_dec: the prompt experts' FP16 values from three products, against deq8's
//   check1, check2 the check the engine makes of all of them on its GPUs before it loads one
// Build: g++ -O2 -std=c++20 -ffp-contract=off -I tests/cuda_cpu -I src/ds4 -I include -I third_party/ggml
#define DS4_CUDA_CPU 1
#define DS4_PLUGIN_SDK 1
#define MAYA_DS4_IQ_ONLY 1
#include "../src/ds4/ds4_iq.cu"

#include <random>
#include <string>
#include <vector>

namespace maya::ds4::gguf::iq {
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
// (16-byte aligned, as the device's allocations)
struct Bytes {
    std::vector<uint4> v;
    explicit Bytes(size_t n = 0) : v((n + 15) / 16) {}
    uint8_t* p() { return reinterpret_cast<uint8_t*>(v.data()); }
};

constexpr int block_bytes_of(int type) { return iqr::block_bytes(type); }

// ---------------------------------------------------------------- Q6_K
struct Q6Mat {
    int k, n;
    Bytes raw, rep;
};
Q6Mat q6_matrix(int k, int n, std::mt19937& rng) {
    Q6Mat m{k, n, Bytes((size_t) n * q6r::row_bytes(k)), Bytes((size_t) n * q6r::row_bytes(k))};
    const size_t bytes = (size_t) n * q6r::row_bytes(k);
    for (size_t i = 0; i < bytes; ++i) m.raw.p()[i] = (uint8_t) rng();
    for (size_t b = 0; b < bytes / 210; ++b) {   // (d finite)
        uint16_t h = (uint16_t) rng();
        if (((h >> 10) & 31) == 31) h &= 0xbfffu;
        std::memcpy(m.raw.p() + b * 210 + 208, &h, 2);
    }
    std::memcpy(m.rep.p(), m.raw.p(), bytes);
    expect(q6r::repack_matrix(m.rep.p(), n, k), "repack_matrix refused");
    Bytes back(bytes);
    std::memcpy(back.p(), m.rep.p(), bytes);
    q6r::repack_matrix(back.p(), n, k, true);
    expect(std::memcmp(back.p(), m.raw.p(), bytes) == 0, "Q6_K round trip k " + std::to_string(k));
    return m;
}
template <int NC>
void q6_ref(const Jobs& J, int nj, int max_n) {
    pdl_launch(mv_kernel<kQ6_K, NC>, dim3((unsigned) ((max_n + kWarps - 1) / kWarps), (unsigned) nj), kThreads, 0, nullptr, J);
}
struct Q6Job {   // a matrix of n rows of k values, the inputs of the call's columns at `at` values
    int k, n;
    size_t at = 0;
};
int q6_shape(const char* name, std::vector<Q6Job> jobs, int cols, std::mt19937& rng) {
    const int nj = (int) jobs.size();
    std::vector<Q6Mat> m;
    int total = 0, max_n = 0;
    size_t values = 0;
    bool pairs = cols == 2;
    for (Q6Job& q : jobs) {
        m.push_back(q6_matrix(q.k, q.n, rng));
        total += q.n, max_n = std::max(max_n, q.n), pairs = pairs && q.k % 1024 == 0;
        q.at = values, values += (size_t) cols * q.k;
    }
    Bytes xq(values), xp(values);
    std::vector<float> xd(values / 32), bias((size_t) max_n);
    for (size_t i = 0; i < values; ++i) xq.p()[i] = (uint8_t) rng();
    std::uniform_real_distribution<float> U(-3.0f, 3.0f);
    for (float& v : xd) v = std::ldexp(U(rng), -(int) (rng() % 12));
    for (float& v : bias) v = U(rng);
    for (const Q6Job& q : jobs)
        for (int c = 0; c < cols; ++c)
            for (int h = 0; h < q.k; ++h)
                xp.p()[q.at + (size_t) c * q.k + q6r::x_index(q.k, h / 32, h % 32)] = xq.p()[q.at + (size_t) c * q.k + h];
    Jobs J{};
    std::vector<float> y0((size_t) total * cols), y1(y0.size());
    const auto fill = [&](std::vector<float>& y, bool rep, bool planes) {
        std::fill(y.begin(), y.end(), std::nanf(""));
        int at = 0;
        for (int j = 0; j < nj; ++j) {
            MvJob& b = J.j[j];
            const auto [k, n, x] = jobs[(size_t) j];
            b = MvJob{};
            b.w = rep ? m[(size_t) j].rep.p() : m[(size_t) j].raw.p();
            b.ld = q6r::row_bytes(k);
            b.type = rep ? kQ6_KR : kQ6_K;
            b.k = k;
            b.n = n;
            b.ncol = cols;
            b.xq = (const int8_t*) (planes ? xp.p() : xq.p()) + x;
            b.xd = xd.data() + x / 32;
            b.y = y.data() + (size_t) at * cols;
            b.ycs = (size_t) b.n;
            if (j & 1) b.bias = bias.data(), b.alpha = 0.70710677f;
            at += b.n;
        }
    };
    fill(y0, false, false);
    switch (cols) {
#define R_(N) case N: q6_ref<N>(J, nj, max_n); break;
        R_(1) R_(2) R_(3) R_(4) R_(5) R_(6) R_(7) R_(8)
#undef R_
        default: q6_ref<16>(J, nj, max_n);
    }
    int runs = 0;
    struct Set { const char* what; bool planes, qb8, triplet, stage, wide; int v5; };
    const Set sets[] = {{"plain", false, false, false, false, false, 0}, {"planes", true, false, false, false, false, 0},
                        {"qb8", true, true, false, false, false, 0},     {"triplet", true, true, true, false, false, 0},
                        {"stage", true, true, false, true, false, 0},    {"stage alone", true, false, false, true, false, 0},
                        {"stage wide", true, true, false, true, true, 0},
                        {"v5", true, true, false, false, false, 1},      {"v5 staged", true, true, false, true, false, 1},
                        {"v5 wide", true, true, false, true, false, 2}};
    bool pairs_wide = cols >= 2 && cols <= 6;
    for (const Q6Job& q : jobs)
        pairs_wide = pairs_wide && q.k >= 1024 && q.k <= q6r::kTripletMaxK && q.k % 1024 == 0 &&
                     cols * (q.k / 32) <= q6r::stage_entries(cols);
    for (const Set& s : sets) {
        q6r::qb8.live.store(s.qb8);
        q6r::triplet.live.store(s.triplet);
        q6r::stage_all.live.store(s.stage);
        q6r::wide_stage.store(s.wide ? 1 : 0);
        q6r::v5.store(s.v5);
        fill(y1, true, s.planes);
        expect(q6r_mv(J, nj, max_n, cols, nullptr, s.planes), std::string(name) + ": refused, " + s.what);
        expect(same(y0, y1), std::string(name) + " columns " + std::to_string(cols) + ": " + s.what + " differs");
        // (a switch that fell back would compare a kernel with itself)
        const void* const ran = cuda_cpu::st().last;
        const bool pair = ran == (const void*) q6r_pair_kernel<2, true> || ran == (const void*) q6r_pair_kernel<2, false> ||
                          ran == (const void*) q6r_pair_kernel<3, true> || ran == (const void*) q6r_pair_kernel<4, true> ||
                          ran == (const void*) q6r_pair_kernel<5, true> || ran == (const void*) q6r_pair_kernel<6, true> ||
                          ran == (const void*) q6r_pair_kernel<2, true, 128> || ran == (const void*) q6r_pair_kernel<3, true, 128> ||
                          ran == (const void*) q6r_pair_kernel<4, true, 128> || ran == (const void*) q6r_pair_kernel<5, true, 128> ||
                          ran == (const void*) q6r_pair_kernel<6, true, 128>;
        const bool want_pair = s.v5 >= 2 ? pairs_wide : (s.v5 == 1 && pairs);
        expect(pair == want_pair,
               std::string(name) + " columns " + std::to_string(cols) + ": " + s.what + " ran another kernel");
        ++runs;
    }
    q6r::wide_stage.store(0);
    if (cols <= 2) {   // the FP16 rows (whole groups)
        const int k = jobs[0].k, n = jobs[0].n, nsb = k / 32, threads = k % 1280 == 0 ? 160 : 128;
        const bool by_block = q6r::group_rows(k) == 8;
        std::vector<uint4> f0((size_t) n * k / 8), f1(f0.size()), f2(f0.size());
        for (int r = 0; r < n; ++r)   // (deq8's values rounded: f16_rows_kernel's, which the SDK build leaves out)
            for (int kb = 0; kb < nsb; ++kb)
                for (int p = 0; p < 4; ++p) {
                    float w8[8];
                    deq8<kQ6_K>(m[0].raw.p() + (size_t) r * q6r::row_bytes(k), kb, p, nullptr, w8);
                    uint16_t* o = reinterpret_cast<uint16_t*>(f0.data()) + (size_t) r * k + kb * 32 + 8 * p;
                    for (int i = 0; i < 8; ++i) o[i] = __half_as_ushort(__float2half_rn(w8[i]));
                }
        pdl_launch(by_block ? q6r_f16_rows_kernel<16> : q6r_f16_rows_kernel<2>, dim3((unsigned) ((n * (k / 8) + 255) / 256)),
                   kThreads, 0, nullptr, m[0].rep.p(), k, n, reinterpret_cast<uint16_t*>(f1.data()), k);
        pdl_launch(by_block ? q6r_f16_warp_kernel<16> : q6r_f16_warp_kernel<2>,
                   dim3((unsigned) n, (unsigned) ((k / 8 + threads - 1) / threads)), threads, 0, nullptr, m[0].rep.p(), k,
                   q6r::group_rows(k), reinterpret_cast<uint16_t*>(f2.data()), k);
        expect(same(f0, f1), std::string(name) + ": FP16 rows differ");
        expect(same(f0, f2), std::string(name) + ": FP16 warp rows differ");
        runs += 2;
    }
    return runs;
}
void test_q6() {
    std::mt19937 rng(20261223);
    int runs = 0;
    for (int cols = 1; cols <= 12; ++cols) {
        runs += q6_shape("qa_kv", {{5120, 24}, {5120, 10}}, cols, rng);
        runs += q6_shape("qb", {{1280, 40}}, cols, rng);
        if (cols <= 8) {
            runs += q6_shape("oa", {{4096, 9}, {4096, 8}, {4096, 8}, {4096, 8}}, cols, rng);
            runs += q6_shape("engram", {{6144, 11}}, cols, rng);
            runs += q6_shape("k768", {{768, 24}}, cols, rng);
            runs += q6_shape("both kinds of rows", {{5120, 8}, {1280, 16}, {768, 8}}, cols, rng);
        }
    }
    runs += q6_shape("qb_16", {{1280, 40}}, 16, rng);
    // (Wave 9C, #13) Verify q6r_mv_wmma accuracy against Q6_K_R reference on K=1280, 4096, 5120, 6144 and NC=4, 6, 12
    for (int nc : {4, 6, 12}) {
        for (int k : {1280, 4096, 5120, 6144}) {
            const int n = k == 1280 ? 32 : 24;
            const size_t ld = q6r::row_bytes(k);
            Bytes raw((size_t) n * ld), rep((size_t) n * ld);
            for (size_t i = 0; i < (size_t) n * ld; ++i) raw.p()[i] = (uint8_t) rng();
            for (size_t b = 208; b < (size_t) n * ld; b += 210) {
                const uint16_t d = (uint16_t) ((rng() & 0x83ff) | 0x1c00 | (rng() & 3) << 10);
                std::memcpy(raw.p() + b, &d, 2);
            }
            std::memcpy(rep.p(), raw.p(), (size_t) n * ld);
            expect(q6r::repack_matrix(rep.p(), n, k), "wmma repack");
            std::vector<float> xf((size_t) nc * k), y_wmma((size_t) nc * n, 0.0f), y_ref((size_t) nc * n, 0.0f), bias((size_t) n);
            std::normal_distribution<float> Nd(0.0f, 0.5f);
            for (float& v : xf) v = Nd(rng);
            for (float& v : bias) v = Nd(rng);
            // Reference: FP16 weight (same as q6r_f16_rows_kernel) * FP16 activation accumulated in FP32
            std::vector<uint16_t> wf16((size_t) n * k);
            pdl_launch(q6r::group_rows(k) == 8 ? q6r_f16_rows_kernel<16> : q6r_f16_rows_kernel<2>,
                       dim3((unsigned) ((n * (k / 8) + 255) / 256)), kThreads, 0, nullptr, rep.p(), k, n, wf16.data(), k);
            double max_rel = 0.0;
            for (int c = 0; c < nc; ++c)
                for (int r = 0; r < n; ++r) {
                    double acc = 0.0, l1 = 0.0;
                    for (int j = 0; j < k; ++j) {
                        const float wv = __half2float(__ushort_as_half(wf16[(size_t) r * k + j]));
                        const float xv = __half2float(__float2half_rn(xf[(size_t) c * k + j]));
                        const double p = (double) wv * (double) xv;
                        acc += p;
                        l1 += std::fabs(p);
                    }
                    y_ref[(size_t) c * n + r] = 0.70710677f * (float) acc + bias[(size_t) r];
                    (void) l1;
                }
            Jobs J{};
            J.j[0].w = rep.p(); J.j[0].ld = ld; J.j[0].type = kQ6_KR; J.j[0].k = k; J.j[0].n = n; J.j[0].ncol = nc;
            J.j[0].xf = xf.data(); J.j[0].xf_cs = (size_t) k; J.j[0].y = y_wmma.data(); J.j[0].ycs = (size_t) n;
            J.j[0].bias = bias.data(); J.j[0].alpha = 0.70710677f;
            expect(q6r_mv_wmma(J, 1, n, nullptr), "q6r_mv_wmma refused");
            for (int c = 0; c < nc; ++c)
                for (int r = 0; r < n; ++r) {
                    double l1 = 1.0;
                    for (int j = 0; j < k; ++j)
                        l1 += std::fabs((double) __half2float(__ushort_as_half(wf16[(size_t) r * k + j])) *
                                        (double) __half2float(__float2half_rn(xf[(size_t) c * k + j])));
                    const size_t idx = (size_t) c * n + r;
                    max_rel = std::max(max_rel, std::fabs((double) y_wmma[idx] - (double) y_ref[idx]) / l1);
                }
            expect(max_rel < 1e-6, "q6r_mv_wmma K=" + std::to_string(k) + " NC=" + std::to_string(nc) + " rel=" + std::to_string(max_rel));
            ++runs;
        }
    }
    std::string err;   // (the engine's own check before it takes the switch)
    expect(q6r_v5_twins(0, nullptr, err), "q6r_v5_twins");
    expect(err.empty(), err);
    std::printf("q6: %d launches\n", runs);
}

// ---------------------------------------------------------------- experts in planes
struct Mat {   // n rows of k values: the GGUF's bytes, and the same in planes
    Bytes raw, planes;
};
Mat expert_matrix(int type, int k, int n, std::mt19937& rng) {
    const int B = block_bytes_of(type);
    const size_t bytes = (size_t) n * (k / 256) * B;
    Mat m{Bytes(bytes), Bytes(bytes)};
    for (size_t i = 0; i < bytes; ++i) m.raw.p()[i] = (uint8_t) rng();
    for (size_t b = 0; b < bytes; b += (size_t) B) {   // (a scale near an expert's, some negative, zero or subnormal)
        const uint16_t d = b / B % 53 == 7 ? 0 : b / B % 47 == 3 ? 0x0123 : (uint16_t) ((rng() & 0x83ff) | 0x1c00 | (rng() & 3) << 10);
        std::memcpy(m.raw.p() + b, &d, 2);
    }
    std::memcpy(m.planes.p(), m.raw.p(), bytes);
    expect(iqr::repack(iqr::packed_of(type), m.planes.p(), n, k), "repack refused");
    // (the places the header names, block by block)
    const int nb = k / 256, R = iqr::packed_of(type);
    for (int r = 0; r < n; ++r)
        for (int b = 0; b < nb; ++b) {
            const uint8_t *x = m.raw.p() + ((size_t) r * nb + b) * B, *g = m.planes.p() + (size_t) (r & ~7) * nb * B;
            const int o = nb < 8 ? (r & 7) * 32 + b * 256 : (r & 7) * nb * 32 + b * 32;
            bool ok = !std::memcmp(g + iqr::d_at(R, nb) + o / 16, x, 2);
            if (type == kIQ2_XXS || type == kIQ2_XS) {
                ok = ok && !std::memcmp(g + 2 * o, x + 2, 64);
                if (type == kIQ2_XS) ok = ok && !std::memcmp(g + iqr::sc_at(nb) + o / 4, x + 66, 8);
            } else if (type == kIQ2_S) {
                for (int i = 0; i < 8; ++i) {
                    ok = ok && !std::memcmp(g + 2 * o + 8 * i, x + 2 + 4 * i, 4);
                    ok = ok && !std::memcmp(g + 2 * o + 8 * i + 4, x + 34 + 4 * i, 4);
                    ok = ok && g[iqr::sc_at(nb) + o / 2 + 2 * i] == x[66 + i];
                    ok = ok && g[iqr::sc_at(nb) + o / 2 + 2 * i + 1] == x[74 + i];
                }
            }
            for (int i = 0; i < 8 && type == kIQ1_S; ++i) {   // (the four indices, the scale, the delta's sign)
                uint32_t q, qs;
                uint16_t h, qh;
                std::memcpy(&q, x + 2 + 4 * i, 4), std::memcpy(&h, x + 34 + 2 * i, 2);
                std::memcpy(&qs, g + o + 4 * i, 4), std::memcpy(&qh, g + 256 * nb + o / 2 + 2 * i, 2);
                const uint32_t f[4] = {qs >> 2 & 2047u, qs >> 13 & 2047u, qh >> 2 & 2047u, qs >> 24 | (qs & 3u) << 8 | (qh & 1u) << 10};
                for (int l = 0; l < 4; ++l) ok = ok && f[l] == ((q >> 8 * l & 255u) | (h >> 3 * l & 7u) << 8);
                ok = ok && qh >> 13 == (h >> 12 & 7) && (qh >> 1 & 1) == h >> 15;
            }
            expect(ok, "a block is not where the layout puts it");
        }
    Bytes back(bytes);
    std::memcpy(back.p(), m.planes.p(), bytes);
    expect(iqr::repack(R, back.p(), n, k, true) && !std::memcmp(back.p(), m.raw.p(), bytes), "the way back from the planes");
    return m;
}
template <int T, int R>
int window_case(int E, int FF, int groups, int most, bool plan, std::mt19937& rng) {
    // (experts one after another: gate, up, down each at a multiple of 256 bytes)
    const auto up256 = [](size_t v) { return (v + 255) / 256 * 256; };
    const size_t gb = up256(row_bytes_t<T>(E) * (size_t) FF), db = up256(row_bytes_t<T>(FF) * (size_t) E), blob = 2 * gb + db;
    Bytes raw((size_t) groups * blob), planes((size_t) groups * blob);
    std::vector<unsigned long long> pr((size_t) groups), pp((size_t) groups);
    std::vector<int> start{0}, ent;
    const int W = 10;   // (window rows)
    for (int g = 0; g < groups; ++g) {
        size_t at = (size_t) g * blob;
        for (int r = 0; r < 3; ++r) {
            const Mat m = expert_matrix(T, r < 2 ? E : FF, r < 2 ? FF : E, rng);
            const size_t n = r < 2 ? row_bytes_t<T>(E) * (size_t) FF : row_bytes_t<T>(FF) * (size_t) E;
            std::memcpy(raw.p() + at, const_cast<Mat&>(m).raw.p(), n), std::memcpy(planes.p() + at, const_cast<Mat&>(m).planes.p(), n);
            at += gb;
        }
        pr[(size_t) g] = (unsigned long long) (uintptr_t) (raw.p() + (size_t) g * blob);
        pp[(size_t) g] = (unsigned long long) (uintptr_t) (planes.p() + (size_t) g * blob);
        const int n = plan ? 1 : 1 + (g * 3 + 1) % most;
        for (int i = 0; i < n; ++i) ent.push_back(((g + i * 3) % W) * 8 + (g + i) % 8);   // (entry e: window row e >> 3)
        start.push_back((int) ent.size());
    }
    if (plan) pr.back() = pp.back() = 0ull;   // (an expert that is not here)
    const int entries = W * 8, n_groups = groups;
    Bytes xq((size_t) W * E), hq((size_t) entries * FF);
    std::vector<float> xd((size_t) W * E / 32), hd((size_t) entries * FF / 32);
    std::normal_distribution<float> N(0.0f, 1.0f);
    for (size_t i = 0; i < (size_t) W * E; ++i) xq.p()[i] = (uint8_t) rng();
    for (size_t i = 0; i < (size_t) entries * FF; ++i) hq.p()[i] = (uint8_t) rng();
    for (float& v : xd) v = 0.01f * N(rng);
    for (float& v : hd) v = 0.01f * N(rng);
    std::vector<float> h0((size_t) entries * FF, 7.0f), h1 = h0, y0((size_t) entries * E, 7.0f), y1 = y0;
    Args a;
    a.tr[0] = 0, a.tr[1] = gb, a.tr[2] = 2 * gb;
    a.n_embd = E, a.n_ff = FF, a.limit = 10.0f;
    a.xq = (const int8_t*) xq.p(), a.xd = xd.data(), a.hq = (const int8_t*) hq.p(), a.hd = hd.data();
    if (!plan) a.grp_start = start.data(), a.grp_ent = ent.data(), a.n_groups = &n_groups;
    Args b = a;
    (plan ? a.plan_ptr : a.grp_ptr) = pr.data(), (plan ? b.plan_ptr : b.grp_ptr) = pp.data();
    a.h = h0.data(), b.h = h1.data(), a.part = y0.data(), b.part = y1.data();
    a.tg = a.td = T, b.tg = b.td = R;
    pdl_launch(gate_up_kernel<T, 8>, dim3((unsigned) (FF / 8), (unsigned) groups), kThreads, 0, nullptr, a, groups);
    pdl_launch(down_kernel<T, 8>, dim3((unsigned) (E / 16), (unsigned) groups), kThreads, 0, nullptr, a, groups);
    const std::string what = std::string(T == kIQ1_S ? "IQ1_S" : T == kIQ2_XXS ? "IQ2_XXS" : T == kIQ2_XS ? "IQ2_XS" : "IQ2_S") + ", " +
                             std::to_string(FF) + " wide, up to " + std::to_string(most) +
                             (plan ? " (a token's plan)" : " entries");
    int runs = 0, real = 0;
    for (float v : h0) real += std::isfinite(v) && v != 7.0f && std::fabs(v) > 1e-6f;
    expect(real > (int) ent.size() * FF / 4, what + ": the reference is hardly a computation (" + std::to_string(real) + " values)");
    auto to_planar = [](const uint8_t* src, int rows, int k) {
        Bytes out((size_t) rows * k);
        for (int r = 0; r < rows; ++r)
            for (int at = 0; at < k; ++at) {
                const int sb = at >> 5, off = at & 31;
                const int dst = off < 16 ? (sb * 16 + off) : ((k >> 1) + sb * 16 + (off - 16));
                out.p()[(size_t) r * k + dst] = src[(size_t) r * k + at];
            }
        return out;
    };
    Bytes xq_p = to_planar(xq.p(), W, E), hq_p = to_planar(hq.p(), entries, FF);
    for (int pl : {0}) {   // planar layout removed after Opus R7 revert (0 BW gain)
        b.xq = (const int8_t*) (pl ? xq_p.p() : xq.p());
        b.hq = (const int8_t*) (pl ? hq_p.p() : hq.p());
        b.xq_planar = pl;
        b.hq_planar = pl;
        for (int cap2 : {0, 1, 2}) {   // (2: TLLX_LIVE_iq_lean's books, every group in passes of at most two)
            g_iq_ne2_cap.store(cap2 != 0, std::memory_order_relaxed);
            g_iq_lean.store(cap2 == 2, std::memory_order_relaxed);
            for (int gp : {0, 1, 2}) {
                g_iq_gu_pass.store(gp, std::memory_order_relaxed);
                g_iq_dn_pass.store(gp & 1, std::memory_order_relaxed);
                for (int ne : {1, 2, 4, 10}) {
                    std::fill(h1.begin(), h1.end(), 7.0f), std::fill(y1.begin(), y1.end(), 7.0f);
                    expect(launch_planes<true>(b, groups, ne, nullptr) && launch_planes<false>(b, groups, ne, nullptr), what + ": refused");
                    expect(same(h0, h1), what + ": gate / up in planes (pl=" + std::to_string(pl) + ", gp=" + std::to_string(gp) + ", cap2=" + std::to_string(cap2) + "), passes of " + std::to_string(std::min(ne, 4)));
                    expect(same(y0, y1), what + ": down in planes (pl=" + std::to_string(pl) + ", dn=" + std::to_string(gp & 1) + ", cap2=" + std::to_string(cap2) + "), passes of " + std::to_string(std::min(ne, 4)));
                    runs += 2;
                }
            }
        }
    }
    g_iq_ne2_cap.store(0, std::memory_order_relaxed);
    g_iq_lean.store(0, std::memory_order_relaxed);
    g_iq_gu_pass.store(0, std::memory_order_relaxed);
    g_iq_dn_pass.store(0, std::memory_order_relaxed);
    return runs;
}
// a prompt's sets: experts of 3, 9 and 70 rows through the light kernels, the FP32 and the tensor-core tiles
template <int T, int R>
int set_case(int E, int FF, std::mt19937& rng) {
    const auto up256 = [](size_t v) { return (v + 255) / 256 * 256; };
    const size_t gb = up256(row_bytes_t<T>(E) * (size_t) FF), db = up256(row_bytes_t<T>(FF) * (size_t) E), blob = 2 * gb + db;
    const std::vector<int> bounds{0, 3, 12, 82};
    const int ne = 3, rows = bounds.back();
    Bytes raw(ne * blob), planes(ne * blob);
    for (int e = 0; e < ne; ++e)
        for (int r = 0; r < 3; ++r) {
            Mat m = expert_matrix(T, r < 2 ? E : FF, r < 2 ? FF : E, rng);
            const size_t n = r < 2 ? row_bytes_t<T>(E) * (size_t) FF : row_bytes_t<T>(FF) * (size_t) E, at = (size_t) e * blob + r * gb;
            std::memcpy(raw.p() + at, m.raw.p(), n), std::memcpy(planes.p() + at, m.planes.p(), n);
        }
    std::vector<int> idx((size_t) rows);
    for (int& i : idx) i = (int) (rng() % 40);
    std::normal_distribution<float> N(0.0f, 1.0f);
    std::vector<uint4> xf4((size_t) 40 * E / 4), xh4((size_t) 40 * E / 8), hin4((size_t) rows * FF / 8);
    float* xf = reinterpret_cast<float*>(xf4.data());
    uint16_t *xh = reinterpret_cast<uint16_t*>(xh4.data()), *hin = reinterpret_cast<uint16_t*>(hin4.data());
    for (int i = 0; i < 40 * E; ++i) xf[i] = N(rng), xh[i] = cuda_cpu::f2h(xf[i]);
    for (int i = 0; i < rows * FF; ++i) hin[i] = cuda_cpu::f2h(0.1f * N(rng));
    const int KM = std::max(E, FF);
    std::vector<uint4> lq((size_t) ne * kLightRows * KM / 16);
    std::vector<float> ld((size_t) ne * kLightRows * KM / 32);
    std::vector<uint16_t> h[2];
    std::vector<float> y[2];
    int runs = 0;
    SetArgs s;
    s.stride = blob, s.tr[0] = 0, s.tr[1] = gb, s.tr[2] = 2 * gb;
    s.bounds = bounds.data(), s.n_exp = ne, s.n_embd = E, s.n_ff = FF, s.limit = 10.0f, s.idx = idx.data(), s.xh_vec = 1;
    const auto pair = [&](const char* what, bool gu, auto kr, auto kp, dim3 grid, auto... more) {
        for (int k = 0; k < 2; ++k) {
            h[k].assign((size_t) rows * FF, 7), y[k].assign((size_t) rows * E, 7.0f);
            SetArgs t = s;
            t.wbase = k ? planes.p() : raw.p(), t.tg = t.td = k ? R : T;
            t.xf = gu ? xf : nullptr, t.xh = gu ? xh : hin, t.ldx = gu ? E : FF, t.ldo = gu ? FF : E, t.h = h[k].data(), t.y = y[k].data();
            if constexpr (sizeof...(more) > 0) {   // (the light kernels: the rows' int8 first)
                pdl_launch(light_q8_kernel, dim3((unsigned) ((gu ? E : FF) / 256), (unsigned) (ne * kLightRows)), kThreads, 0, nullptr, t.xf,
                           gu ? nullptr : t.xh, t.idx, t.ldx, gu ? E : FF, t.bounds, 0, (int8_t*) lq.data(), ld.data());
                if (k) pdl_launch(kp, grid, kThreads, 0, nullptr, t, (const int8_t*) lq.data(), (const float*) ld.data());
                else pdl_launch(kr, grid, kThreads, 0, nullptr, t, (const int8_t*) lq.data(), (const float*) ld.data());
            } else if (k) pdl_launch(kp, grid, kThreads, 0, nullptr, t);
            else pdl_launch(kr, grid, kThreads, 0, nullptr, t);
        }
        expect(gu ? same(h[0], h[1]) : same(y[0], y[1]), std::string(what) + (gu ? ", gate / up" : ", down") + " out of planes");
        bool wrote = false;
        for (uint16_t v : h[0]) wrote = wrote || v != 7;
        for (float v : y[0]) wrote = wrote || v != 7.0f;
        expect(wrote, std::string(what) + " wrote nothing");
        ++runs;
    };
    const unsigned gx = (unsigned) (FF / 8), dx = (unsigned) (E / 8);
    pair("light set", true, light_kernel<T, 16, true>, light_kernel<R, 16, true>, dim3(gx, (unsigned) ne), 1);
    pair("light set", false, light_kernel<T, 16, false>, light_kernel<R, 16, false>, dim3(dx, (unsigned) ne), 1);
    pair("FP32 tiles", true, set_kernel<T, true>, set_kernel<R, true>, dim3(2, (unsigned) (FF / BN), (unsigned) ne));
    pair("FP32 tiles", false, set_kernel<T, false>, set_kernel<R, false>, dim3(2, (unsigned) (E / BN), (unsigned) ne));
    pair("tensor-core tiles", true, set_tc_kernel<T, true>, set_tc_kernel<R, true>, dim3(2, (unsigned) (FF / BN), (unsigned) ne));
    pair("tensor-core tiles", false, set_tc_kernel<T, false, 0, 2>, set_tc_kernel<R, false, 0, 2>, dim3(1, (unsigned) (E / BN), (unsigned) ne));
    return runs;
}
template <int T, int R>
void test_iq(const char* name) {
    std::mt19937 rng(20261223);
    int runs = 0;
    // (the trunk's rows are 5120 = 20 blocks, here 3072 and 2048 of 12 and 8 too; a member's down rows 3 to 6 blocks)
    runs += window_case<T, R>(3072, 1536, 2, 5, false, rng);
    runs += window_case<T, R>(5120, 768, 2, 3, false, rng);
    runs += window_case<T, R>(2048, 1280, 1, 2, false, rng);
    runs += window_case<T, R>(2048, 1024, 2, 1, true, rng);
    std::printf("%s: %d launches\n", name, runs);
}
template <int T, int R>
void test_sets(const char* name) {
    std::mt19937 rng(20261223);
    std::printf("%s: %d launches\n", name, set_case<T, R>(2048, 256, rng));
}
template <int T, int R>
void test_check(const char* name) {   // (the engine's own before it loads an expert in planes)
    const std::string err = planes_twins_t<T, R>(nullptr);
    expect(err.empty(), std::string(name) + ": " + err);
    std::printf("%s: the engine's own check\n", name);
}

template <int T, int R>
void test_pp_dec(const char* name) {   // (TLLX_LIVE_pp_dec's kernels: the engine's check before the switch goes on)
    const std::string err = pp_dec_twins_t<T, R, 2048, 256>(nullptr);
    expect(err.empty(), std::string(name) + ": " + err);
    std::printf("%s: the decoder of three products\n", name);
}

}  // namespace
}  // namespace maya::ds4::gguf::iq

int main(int argc, char** argv) {
    using namespace maya::ds4::gguf::iq;
    const std::string only = argc > 1 ? argv[1] : "";
    for (unsigned seed : {1u, 2u}) {   // (two interleavings of the threads)
        cuda_cpu::seed() = seed;
        if (only.empty() || only == "q6") test_q6();
        if (only.empty() || only == "iq1") test_iq<kIQ1_S, kIQ1_SR>("iq1");
        if (only.empty() || only == "iq2") test_iq<kIQ2_XXS, kIQ2_XXSR>("iq2");
        if (only.empty() || only == "iq2xs") test_iq<kIQ2_XS, kIQ2_XSR>("iq2xs");
        if (only.empty() || only == "iq2s") test_iq<kIQ2_S, kIQ2_SR>("iq2s");
        if (only.empty() || only == "set1") test_sets<kIQ1_S, kIQ1_SR>("set1");
        if (only.empty() || only == "set2") test_sets<kIQ2_XXS, kIQ2_XXSR>("set2");
        if (only.empty() || only == "set2xs") test_sets<kIQ2_XS, kIQ2_XSR>("set2xs");
        if (only.empty() || only == "set2s") test_sets<kIQ2_S, kIQ2_SR>("set2s");
        if (seed == 1 && (only.empty() || only == "dec1")) test_pp_dec<kIQ1_S, kIQ1_SR>("dec1");
        if (seed == 1 && (only.empty() || only == "dec2")) test_pp_dec<kIQ2_XXS, kIQ2_XXSR>("dec2");
        if (seed == 1 && (only.empty() || only == "dec2xs")) test_pp_dec<kIQ2_XS, kIQ2_XSR>("dec2xs");
        if (seed == 1 && (only.empty() || only == "dec2s")) test_pp_dec<kIQ2_S, kIQ2_SR>("dec2s");
        if (seed == 1 && (only.empty() || only == "check1")) test_check<kIQ1_S, kIQ1_SR>("check1");
        if (seed == 1 && (only.empty() || only == "check2")) test_check<kIQ2_XXS, kIQ2_XXSR>("check2");
        if (seed == 1 && (only.empty() || only == "check2xs")) test_check<kIQ2_XS, kIQ2_XSR>("check2xs");
        if (seed == 1 && (only.empty() || only == "check2s")) test_check<kIQ2_S, kIQ2_SR>("check2s");
    }
    if (g_fail) return std::printf("%d failures\n", g_fail), 1;
    std::printf("bit for bit\n");
    return 0;
}
