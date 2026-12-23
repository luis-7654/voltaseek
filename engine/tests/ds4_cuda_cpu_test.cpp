// tests/ds4_cuda_cpu_test.cpp - the device kernels of src/ds4/ds4_iq.cu themselves, run on the CPU (tests/cuda_cpu),
// bit for bit against the kernels they replace.  No GPU, no model.
//   q6    the repacked Q6_K matrices (ds4_q6k_repack.*): every kernel q6r_mv picks, for every column count and switch,
//         against mv_kernel on the GGUF's own bytes; the FP16 rows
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
int q6_shape(const char* name, int k, std::vector<int> rows, int cols, std::mt19937& rng) {
    const int nj = (int) rows.size(), nsb = k / 32;
    std::vector<Q6Mat> m;
    int total = 0, max_n = 0;
    for (int n : rows) m.push_back(q6_matrix(k, n, rng)), total += n, max_n = std::max(max_n, n);
    Bytes xq((size_t) nj * cols * k), xp((size_t) nj * cols * k);
    std::vector<float> xd((size_t) nj * cols * nsb), bias((size_t) max_n);
    for (size_t i = 0; i < (size_t) nj * cols * k; ++i) xq.p()[i] = (uint8_t) rng();
    std::uniform_real_distribution<float> U(-3.0f, 3.0f);
    for (float& v : xd) v = std::ldexp(U(rng), -(int) (rng() % 12));
    for (float& v : bias) v = U(rng);
    for (int c = 0; c < nj * cols; ++c)
        for (int h = 0; h < k; ++h) xp.p()[(size_t) c * k + q6r::x_index(k, h / 32, h % 32)] = xq.p()[(size_t) c * k + h];
    Jobs J{};
    std::vector<float> y0((size_t) total * cols), y1(y0.size());
    const auto fill = [&](std::vector<float>& y, bool rep, bool planes) {
        std::fill(y.begin(), y.end(), std::nanf(""));
        int at = 0;
        for (int j = 0; j < nj; ++j) {
            MvJob& b = J.j[j];
            b = MvJob{};
            b.w = rep ? m[(size_t) j].rep.p() : m[(size_t) j].raw.p();
            b.ld = q6r::row_bytes(k);
            b.type = rep ? kQ6_KR : kQ6_K;
            b.k = k;
            b.n = rows[(size_t) j];
            b.ncol = cols;
            b.xq = (const int8_t*) (planes ? xp.p() : xq.p()) + (size_t) j * cols * k;
            b.xd = xd.data() + (size_t) j * cols * nsb;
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
    struct Set { const char* what; bool planes, qb8, triplet, stage; int v5; };
    const Set sets[] = {{"plain", false, false, false, false, 0}, {"planes", true, false, false, false, 0},
                        {"qb8", true, true, false, false, 0},     {"triplet", true, true, true, false, 0},
                        {"stage", true, true, false, true, 0},    {"stage alone", true, false, false, true, 0},
                        {"v5=1", true, true, false, false, 1},    {"v5=1 staged", true, true, false, true, 1},
                        {"v5=2", true, true, false, false, 2},    {"v5=2 staged", true, true, false, true, 2}};
    for (const Set& s : sets) {
        q6r::qb8.live.store(s.qb8);
        q6r::triplet.live.store(s.triplet);
        q6r::stage_all.live.store(s.stage);
        q6r::v5.store(s.v5);
        fill(y1, true, s.planes);
        expect(q6r_mv(J, nj, max_n, cols, nullptr, s.planes), std::string(name) + ": refused, " + s.what);
        expect(same(y0, y1), std::string(name) + " columns " + std::to_string(cols) + ": " + s.what + " differs");
        // (a switch that fell back would compare a kernel with itself)
        const void* const ran = cuda_cpu::st().last;
        const void* want = ran;
        const bool qb = q6r::can_qb8(nj, k, max_n, cols);
#define K_(N) case N: want = !qb ? (const void*) q6r_kernel<N, 1, false, true> : s.v5 && s.stage && N > 1                \
                          ? (const void*) q6r_qb8_kernel<N, (N > 1), true> : (const void*) q6r_qb8_kernel<N, false, true>; break;
        if (s.v5 && qb && cols <= kQb8Ahead) switch (cols) { K_(1) K_(2) K_(3) K_(4) K_(5) K_(6) default: break; }
#undef K_
        if (s.v5 > 1 && !qb && k % 1024 == 0 && cols == 2)
            want = s.stage ? (const void*) q6r_pair_kernel<2, true> : (const void*) q6r_pair_kernel<2, false>;
        if (s.v5 > 1 && !qb && k % 1024 == 0 && cols == 3)
            want = s.stage ? (const void*) q6r_pair_kernel<3, true> : (const void*) q6r_pair_kernel<3, false>;
        expect(ran == want, std::string(name) + " columns " + std::to_string(cols) + ": " + s.what + " ran another kernel");
        ++runs;
    }
    if (cols <= 2) {   // the FP16 rows (whole groups)
        std::vector<uint4> f0((size_t) rows[0] * k / 8), f1(f0.size()), f2(f0.size());
        for (int r = 0; r < rows[0]; ++r)   // (deq8's values rounded: f16_rows_kernel's, which the SDK build leaves out)
            for (int kb = 0; kb < nsb; ++kb)
                for (int p = 0; p < 4; ++p) {
                    float w8[8];
                    deq8<kQ6_K>(m[0].raw.p() + (size_t) r * q6r::row_bytes(k), kb, p, nullptr, w8);
                    uint16_t* o = reinterpret_cast<uint16_t*>(f0.data()) + (size_t) r * k + kb * 32 + 8 * p;
                    for (int i = 0; i < 8; ++i) o[i] = __half_as_ushort(__float2half_rn(w8[i]));
                }
        const int n = rows[0], threads = k % 1280 == 0 ? 160 : 128;
        pdl_launch(q6r_f16_rows_kernel, dim3((unsigned) ((n * (k / 8) + 255) / 256)), kThreads, 0, nullptr, m[0].rep.p(), k, n,
                   reinterpret_cast<uint16_t*>(f1.data()), k);
        pdl_launch(q6r_f16_warp_kernel, dim3((unsigned) n, (unsigned) ((k / 8 + threads - 1) / threads)), threads, 0, nullptr,
                   m[0].rep.p(), k, q6r::group_rows(k), reinterpret_cast<uint16_t*>(f2.data()), k);
        expect(same(f0, f1), std::string(name) + ": FP16 rows differ");
        expect(same(f0, f2), std::string(name) + ": FP16 warp rows differ");
        runs += 2;
    }
    return runs;
}
void test_q6() {
    std::mt19937 rng(20261223);
    int runs = 0;
    for (int cols = 1; cols <= 8; ++cols) {
        runs += q6_shape("qa_kv", 5120, {24, 10}, cols, rng);
        runs += q6_shape("qb", 1280, {40}, cols, rng);
        runs += q6_shape("oa", 4096, {9, 8, 8, 8}, cols, rng);
        runs += q6_shape("engram", 6144, {11}, cols, rng);
        runs += q6_shape("k768", 768, {24}, cols, rng);
    }
    for (int mode : {1, 2}) {   // (the engine's own check before it takes the switch)
        std::string err;
        expect(q6r_v5_twins(0, nullptr, mode, err), "q6r_v5_twins " + std::to_string(mode));
        expect(err.empty(), err);
    }
    std::printf("q6: %d launches\n", runs);
}

}  // namespace
}  // namespace maya::ds4::gguf::iq

int main(int argc, char** argv) {
    using namespace maya::ds4::gguf::iq;
    const std::string only = argc > 1 ? argv[1] : "";
    for (unsigned seed : {1u, 2u}) {   // (two interleavings of the threads)
        cuda_cpu::seed() = seed;
        if (only.empty() || only == "q6") test_q6();
    }
    if (g_fail) return std::printf("%d failures\n", g_fail), 1;
    std::printf("bit for bit\n");
    return 0;
}
