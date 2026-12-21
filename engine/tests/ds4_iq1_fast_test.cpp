// IQ1_S's rows (DS4_IQ1_FAST off and on, the MAYA_DS4_IQ1_PF / IQ1X_PF / IQ1_FAST8 variants off and on) and
// recodes iq1x and iq1_lut against the original AVX2 rows and ggml-cpu's dot, bit for bit, 1-16 tokens, random and
// boundary weights and activations (q8 -128 / 127 runs, scales 0 / 7, all-minus signs, F16 scale edge values), row
// ranges off every tile, jobs cut on a pool, gate + up epilogues. Like ds4_iq1_bench, include the kernels to reach
// both paths in one process. --bench
// --threads N streams 32 gate/up matrices in the lane's 64-row jobs (--rows R: fewer rows keep them in cache; --k width,
// --nts 1,4, --kinds ggml,iq1_s,..., --fused: gate + up through the gate/up entry points, --reps N).
//   numactl -N0 -m0 ./ds4_iq1_fast_test --bench --threads 18
#include "../src/ds4/ds4_iq_cpu.cpp"
#include "../src/ds4/ds4_pool.hpp"
#include "../src/ds4/ds4_numa_quant.hpp"

#include <functional>
#include <random>

#if defined(IQ_X86) && defined(MAYA_NATIVE_EXPERTS)
namespace gg = maya::ds4::gguf;
namespace {

static bool check_quant_bands() {
    std::mt19937 rng(309);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
    for (int blocks : {1, 2, 3, 4, 8, 9, 20, 21, 33}) {
        std::vector<float> x(blocks * QK_K);
        for (auto& f : x) f = dist(rng);
        std::vector<block_q8_K> whole(blocks), split(blocks);
        gg::iq_cpu_quant(GGML_TYPE_Q8_K, x.data(), blocks * QK_K, whole.data());
        for (int nodes = 1; nodes <= 4 && nodes <= blocks; ++nodes) {
            std::memset(split.data(), 0x5a, split.size() * sizeof(block_q8_K));
            int cursor = blocks;
            for (int i = nodes - 1; i >= 0; --i) {
                const auto band = maya::ds4::quant_band(blocks, nodes, i);
                if (band.count < 1 || band.first + band.count != cursor) return false;
                gg::iq_cpu_quant(GGML_TYPE_Q8_K, x.data() + band.first * QK_K, band.count * QK_K,
                                 split.data() + band.first);
                cursor = band.first;
            }
            if (cursor || std::memcmp(whole.data(), split.data(), split.size() * sizeof(block_q8_K))) return false;
        }
    }
    return true;
}

struct Rows {
    int n, rows, mode;   // mode 1: boundary values
    size_t rb, xb;
    std::vector<uint8_t> raw, rec;
    std::vector<block_q8_K> q;
    const void* act[16];

    Rows(int n, int rows, int mode = 0) : n(n), rows(rows), mode(mode), rb(ggml_row_size(GGML_TYPE_IQ1_S, n)),
                                          xb(gg::iq1x_row_bytes(n)), raw(rb * rows), rec(xb * rows), q(16 * n / QK_K) {
        std::mt19937 rng(761 + n + 13 * mode);
        for (auto& b : raw) b = (uint8_t) rng();
        std::uniform_real_distribution<float> scale(0.0005f, 0.02f);
        for (size_t i = 0; i < raw.size(); i += sizeof(block_iq1_s)) {
            const auto d = ggml_fp32_to_fp16(scale(rng));
            std::memcpy(raw.data() + i, &d, sizeof d);
        }
        if (mode == 1) boundary_weights();
        gg::iq_cpu_iq1x_convert(raw.data(), rb, rows, n, rec.data());
        std::normal_distribution<float> normal;
        std::vector<float> x(n);
        if (mode == 1) {
            boundary_acts(rng);
            return;
        }
        for (int t = 0; t < 16; ++t) {
            for (float& v : x) v = normal(rng) * (rng() % 64 ? 1.f : 20.f);
            auto* p = q.data() + t * (n / QK_K);
            ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(x.data(), p, n);
            act[t] = p;
        }
    }

    // rows by r % 8: max scale with minus / plus signs, min scale with minus / plus signs, top grid index, grid index 0,
    // random; the blocks' F16 scales walk through subnormal, normal, max, negative and zero values
    void boundary_weights() {
        static const uint16_t edge[] = {0x0001, 0x03FF, 0x0400, 0x3C00, 0x7BFF, 0x8001, 0xBC00, 0x0000, 0x1400, 0x3555};
        for (int r = 0; r < rows; ++r)
            for (int i = 0; i < n / QK_K; ++i) {
                auto* b = (block_iq1_s*) (raw.data() + (size_t) r * rb) + i;
                b->d = edge[(r + i) % 10];
                switch (r % 8) {
                    case 0: for (auto& h : b->qh) h |= 0xF000; break;
                    case 1: for (auto& h : b->qh) h = (uint16_t) ((h | 0x7000) & 0x7FFF); break;
                    case 2: for (auto& h : b->qh) h = (uint16_t) ((h & 0x0FFF) | 0x8000); break;
                    case 3: for (auto& h : b->qh) h &= 0x0FFF; break;
                    case 4: std::memset(b->qs, 0xFF, sizeof b->qs); for (auto& h : b->qh) h |= 0x0FFF; break;
                    case 5: std::memset(b->qs, 0, sizeof b->qs); for (auto& h : b->qh) h &= 0xF000; break;
                    default: break;
                }
            }
    }
    // tokens by t % 5: all -128, all 127, alternating, random over the whole int8 range, -128 with 127 every 7th
    void boundary_acts(std::mt19937& rng) {
        for (int t = 0; t < 16; ++t) {
            auto* p = q.data() + t * (n / QK_K);
            act[t] = p;
            for (int i = 0; i < n / QK_K; ++i) {
                block_q8_K& b = p[i];
                b.d = 0.0123f * (float) (t + 1);
                for (int j = 0; j < QK_K; ++j) {
                    switch (t % 5) {
                        case 0: b.qs[j] = -128; break;
                        case 1: b.qs[j] = 127; break;
                        case 2: b.qs[j] = (int8_t) (j % 2 ? 127 : -128); break;
                        case 3: b.qs[j] = (int8_t) rng(); break;
                        default: b.qs[j] = (int8_t) (j % 7 ? -128 : 127); break;
                    }
                }
                for (int j = 0; j < QK_K / 16; ++j) {
                    int sum = 0;
                    for (int k = 0; k < 16; ++k) sum += b.qs[16 * j + k];
                    b.bsums[j] = (int16_t) sum;
                }
            }
        }
    }

    // one call of every row kernel (and its variants) on rows [r0, r1) of nt tokens: out[t][r - r0]
    struct Impl {
        const char* name;
        bool x;         // reads the iq1x recode
        int variant;    // the switch to force while it runs (gg::Iq1Variant), -1: none
        int value;
        std::function<void(const Rows&, int nt, float* const* out, int r0, int r1)> run;
    };
    static void force(const Impl& i) {
        if (i.variant >= 0) gg::iq_cpu_iq1_variant_set(i.variant, i.value);
    }
    static void unforce(const Impl& i) {
        if (i.variant >= 0) gg::iq_cpu_iq1_variant_set(i.variant, -1);
    }
    static std::vector<Impl> impls() {
        std::vector<Impl> v;
        v.push_back({"iq1_s short", false, -1, 0, [](const Rows& R, int nt, float* const* o, int r0, int r1) {
                         gg::iq1s_short_rows(R.raw.data(), R.rb, R.n, R.act, nt, o, r0, r1);
                     }});
        const auto plain = [](const Rows& R, int nt, float* const* o, int r0, int r1) {
            gg::iq1s_rows_n(R.raw.data(), R.rb, R.n, R.act, nt, o, r0, r1);
        };
        v.push_back({"iq1_s rows_n (switch off)", false, gg::kIq1Pf, 0, plain});
        v.push_back({"iq1_s rows_n (IQ1_PF)", false, gg::kIq1Pf, 1, plain});
        v.push_back({"iq1_s pf direct", false, -1, 0, [](const Rows& R, int nt, float* const* o, int r0, int r1) {
                         if (gg::iq_wide_enabled(nt, true))
                             return gg::iq_wide_passes<gg::iq1s_rows_avx2<7, 2>, gg::iq1s_rows_avx2<8, 2>, gg::iq1s_short_rows_t<2>>(
                                 R.raw.data(), R.rb, R.n, R.act, nt, o, r0, r1);
                         gg::iq1s_short_rows_t<2>(R.raw.data(), R.rb, R.n, R.act, nt, o, r0, r1);
                     }});
        v.push_back({"iq1_fast", false, -1, 0, [](const Rows& R, int nt, float* const* o, int r0, int r1) {
                         if (nt > 4 || R.n > 20 * QK_K) return gg::iq1s_short_rows(R.raw.data(), R.rb, R.n, R.act, nt, o, r0, r1);
                         const int nb = R.n / QK_K;
                         switch (nt) {
                             case 1: return gg::iq1_fast_rows<1>(R.raw.data(), R.rb, nb, R.act, o, r0, r1);
                             case 2: return gg::iq1_fast_rows<2>(R.raw.data(), R.rb, nb, R.act, o, r0, r1);
                             case 3: return gg::iq1_fast_rows<3>(R.raw.data(), R.rb, nb, R.act, o, r0, r1);
                             default: return gg::iq1_fast_rows<4>(R.raw.data(), R.rb, nb, R.act, o, r0, r1);
                         }
                     }});
        v.push_back({"iq1_fast8 direct", false, -1, 0, [](const Rows& R, int nt, float* const* o, int r0, int r1) {
                         if (nt < 5 || R.n > 20 * QK_K) return gg::iq1s_short_rows(R.raw.data(), R.rb, R.n, R.act, nt, o, r0, r1);
                         gg::iq1_fast8_rows(R.raw.data(), R.rb, R.n, R.act, nt, o, r0, r1);
                     }});
        v.push_back({"iq1_s rows_n (IQ1_FAST8)", false, gg::kIq1Fast8, 1, plain});
        v.push_back({"iq1x short", true, -1, 0, [](const Rows& R, int nt, float* const* o, int r0, int r1) {
                         gg::iq1x_short_rows(R.rec.data(), R.xb, R.n, R.act, nt, o, r0, r1);
                     }});
        const auto recode = [](const Rows& R, int nt, float* const* o, int r0, int r1) {
            gg::iq1x_rows_n(R.rec.data(), R.xb, R.n, R.act, nt, o, r0, r1);
        };
        v.push_back({"iq1x rows_n (switch off)", true, gg::kIq1xPf, 0, recode});
        v.push_back({"iq1x rows_n (IQ1X_PF)", true, gg::kIq1xPf, 1, recode});
        v.push_back({"iq1x direct", true, -1, 0, [](const Rows& R, int nt, float* const* o, int r0, int r1) {
                         gg::iq1x_short_rows_t<0, true>(R.rec.data(), R.xb, R.n, R.act, nt, o, r0, r1);
                     }});
        v.push_back({"iq1x direct PF", true, -1, 0, [](const Rows& R, int nt, float* const* o, int r0, int r1) {
                         gg::iq1x_short_rows_t<1, true>(R.rec.data(), R.xb, R.n, R.act, nt, o, r0, r1);
                     }});
        return v;
    }

    bool check() const {
        constexpr int r0 = 3;
        const int r1 = rows - 2;
        const auto dot = ggml_get_type_traits_cpu(GGML_TYPE_IQ1_S)->vec_dot;
        std::vector<uint8_t> lut(gg::iq_cpu_iq1_lut_row_bytes(n) * ((rows + 15) / 16 * 16));
        gg::iq_cpu_iq1_lut_convert(raw.data(), rb, rows, n, lut.data());
        for (int nt = 1; nt <= 16; ++nt) {
            std::vector<float> ref(rows * 16, -7.f), got = ref;
            float* gp[16];
            for (int t = 0; t < nt; ++t) {
                gp[t] = got.data() + t * rows + r0;
                for (int r = r0; r < r1; ++r)
                    dot(n, &ref[t * rows + r], 0, raw.data() + r * rb, 0, act[t], 0, 1);
            }
            gg::iq1_lut_rows(lut.data(), nullptr, n, act, nt, gp, nullptr, r0, r1);
            if (std::memcmp(ref.data(), got.data(), got.size() * sizeof(float))) {
                std::fprintf(stderr, "iq1_lut mismatch n=%d nt=%d\n", n, nt);
                return false;
            }
            if (nt == 1) {
                std::vector<float> base = got;
                for (int on : {0, 1}) {
                    std::fill(got.begin(), got.end(), -7.f);
                    gg::iq_cpu_live_set("iq1_fast", 0);
                    gg::iq_cpu_live_set("iq1_pf", 1);
                    gg::iq_cpu_live_set("iq1_one", on);
                    gg::iq1s_rows_n(raw.data(), rb, n, act, nt, gp, r0, r1);
                    gg::iq_cpu_live_set("iq1_one", -1);
                    gg::iq_cpu_live_set("iq1_pf", -1);
                    gg::iq_cpu_live_set("iq1_fast", -1);
                    if (!on) base = got;
                    else if (std::memcmp(base.data(), got.data(), got.size() * sizeof(float))) {
                        std::fprintf(stderr, "IQ1_ONE differs from IQ1_PF n=%d mode=%d\n", n, mode);
                        return false;
                    }
                }
            }
            for (const auto& impl : impls()) {
                std::fill(got.begin(), got.end(), -7.f);
                force(impl);
                impl.run(*this, nt, gp, r0, r1);
                unforce(impl);
                if (std::memcmp(ref.data(), got.data(), got.size() * sizeof(float))) {
                    std::fprintf(stderr, "%s mismatch n=%d nt=%d mode=%d\n", impl.name, n, nt, mode);
                    return false;
                }
            }
        }
        // The same rows cut in jobs of 13 on pools of 2, 3 and 5 threads (jobs end off every tile and block pair).
        for (int threads : {2, 3, 5}) {
            maya::ds4::Pool pool(threads - 1);
            for (int nt : {1, 2, 3, 4, 7, 16}) {
                std::vector<float> ref(rows * 16, -7.f);
                for (int t = 0; t < nt; ++t)
                    for (int r = r0; r < r1; ++r)
                        dot(n, &ref[t * rows + r], 0, raw.data() + r * rb, 0, act[t], 0, 1);
                for (const auto& impl : impls()) {
                    std::vector<float> got(rows * 16, -7.f);
                    const int jobs = (r1 - r0 + 12) / 13;
                    force(impl);
                    pool.run(jobs, [&](int j) {
                        float* o[16];
                        const int a0 = r0 + 13 * j, a1 = std::min(r1, a0 + 13);
                        for (int t = 0; t < nt; ++t) o[t] = got.data() + t * rows + a0;
                        impl.run(*this, nt, o, a0, a1);
                    });
                    unforce(impl);
                    if (std::memcmp(ref.data(), got.data(), got.size() * sizeof(float))) {
                        std::fprintf(stderr, "%s mismatch n=%d nt=%d mode=%d threads=%d\n", impl.name, n, nt, mode, threads);
                        return false;
                    }
                }
            }
        }
        // gate + up through the entry points (raw: the lane's own rows, as iq_cpu_gate_up dispatches them; iq1x, iq1_lut):
        // gate = rows [0, 32), up = rows [32, 64), a range off every tile, nt in the lane's usual and the odd widths, the
        // swiglu epilogue unclipped and clipped at 10 - bytes equal to ggml-cpu's two dots and the same epilogue
        constexpr int half = 32;
        gg::iq_cpu_iq1s_rows(true);
        gg::IqCpu f{};
        f.tg = GGML_TYPE_IQ1_S;
        f.n_embd = n;
        f.gu_row = rb;
        const int g1 = half - 2;
        for (float limit : {0.f, 10.f})
            for (int nt : {1, 2, 3, 4, 5, 6, 8, 13, 16}) {
                std::vector<float> ref(16 * half, -7.f);
                for (int t = 0; t < nt; ++t)
                    for (int r = r0; r < g1; ++r) {
                        float g, u;
                        dot(n, &g, 0, raw.data() + (size_t) r * rb, 0, act[t], 0, 1);
                        dot(n, &u, 0, raw.data() + (size_t) (half + r) * rb, 0, act[t], 0, 1);
                        if (limit > 0.0f) {
                            g = std::fmin(g, limit);
                            u = std::fmin(std::fmax(u, -limit), limit);
                        }
                        ref[t * half + r] = (g / (1.f + std::exp(-g))) * u;
                    }
                for (int path = 0; path < 9; ++path) {
                    std::vector<float> got(16 * half, -7.f);
                    float* fp[16];
                    for (int t = 0; t < 16; ++t) fp[t] = got.data() + t * half;
                    // 0 / 1: raw rows, IQ1_PF off / on; 2 / 3: iq1x, IQ1X_PF off / on; 4: iq1_lut; 5: iq1x with the raw
                    // switches on too; 6: raw rows with IQ1_PF and IQ1_FAST8 on
                    gg::iq_cpu_iq1_variant_set(gg::kIq1Pf, path == 1 || path >= 5 ? 1 : 0);
                    gg::iq_cpu_iq1_variant_set(gg::kIq1xPf, path == 3 || path == 5 || path == 8 ? 1 : 0);
                    gg::iq_cpu_iq1_variant_set(gg::kIq1Fast8, path >= 5 ? 1 : 0);
                    // 7/8 exercise both small-row switches without/with prefetch.
                    if (!gg::iq_cpu_live_set("iq1x_direct", path >= 7) ||
                        !gg::iq_cpu_live_set("iq1x_pair", path >= 7)) return false;
                    if (path < 2 || path == 6) gg::iq_cpu_gate_up(f, raw.data(), raw.data() + (size_t) half * rb, act, nt, fp, r0, g1, limit);
                    else if (path == 4)
                        gg::iq_cpu_iq1_lut_gate_up(f, lut.data(), lut.data() + (size_t) half * gg::iq_cpu_iq1_lut_row_bytes(n), act, nt,
                                                   fp, r0, g1, limit);
                    else gg::iq_cpu_iq1x_gate_up(f, rec.data(), rec.data() + (size_t) half * xb, act, nt, fp, r0, g1, limit);
                    gg::iq_cpu_live_set("iq1x_direct", -1);
                    gg::iq_cpu_live_set("iq1x_pair", -1);
                    for (int v = 0; v < gg::kIq1Variants; ++v) gg::iq_cpu_iq1_variant_set(v, -1);
                    if (std::memcmp(ref.data(), got.data(), got.size() * sizeof(float))) {
                        std::fprintf(stderr, "gate/up path %d mismatch n=%d nt=%d limit=%g mode=%d\n", path, n, nt, limit, mode);
                        return false;
                    }
                }
            }
        return true;
    }

    // --bench: ns per 256-weight block (min / median of reps passes) of every kernel, nt = 1..16, in the lane's 64-row jobs
    // on a pool; fused: the matrix is gate (first half) + up (second half) through the gate/up entry points and epilogue.
    struct BenchOpts {
        int threads = 1, reps = 7;
        bool fused = false;
        std::vector<int> nts;
        std::vector<std::string> kinds;
    };
    using Fn = std::function<void(int nt, float* const* out, int r0, int r1)>;
    struct Kind {
        std::string name;
        const std::vector<uint8_t>* w;
        Fn single, fused;
        int min_nt = 1, max_nt = 16;
    };

    void bench(const BenchOpts& o, const std::vector<int>& pin) const {
        using Clock = std::chrono::steady_clock;
        constexpr int job = 64;
        std::vector<float> y(16 * rows);
        maya::ds4::Pool pool(o.threads - 1, pin, 20000);
        std::vector<uint8_t> lut(gg::iq_cpu_iq1_lut_row_bytes(n) * rows);
        gg::iq_cpu_iq1_lut_convert(raw.data(), rb, rows, n, lut.data());
        const int nb = n / QK_K;
        gg::IqCpu f{};
        f.n_embd = n;
        const int half = rows / 2;   // (the up matrix's first row)
        const auto dot = ggml_get_type_traits_cpu(GGML_TYPE_IQ1_S)->vec_dot;
        const size_t lb = gg::iq_cpu_iq1_lut_row_bytes(n);
        // one matrix of rows [r0, r1): out[t][r - r0]; the epilogue pair below for the fused form
        auto plain = [&](int nt, const uint8_t* w, size_t rbytes, const void* const* a, float* const* out, int r0, int r1) {
            if (gg::iq_wide_enabled(nt, true))
                return gg::iq_wide_passes<gg::iq1s_rows_avx2<7>, gg::iq1s_rows_avx2<8>, gg::iq1s_short_rows>(w, rbytes, n, a, nt, out, r0, r1);
            gg::iq1s_short_rows(w, rbytes, n, a, nt, out, r0, r1);
        };
        auto plain_pf = [&](int nt, const uint8_t* w, size_t rbytes, const void* const* a, float* const* out, int r0, int r1) {
            if (gg::iq_wide_enabled(nt, true))
                return gg::iq_wide_passes<gg::iq1s_rows_avx2<7, 2>, gg::iq1s_rows_avx2<8, 2>, gg::iq1s_short_rows_t<2>>(w, rbytes, n, a, nt, out, r0, r1);
            gg::iq1s_short_rows_t<2>(w, rbytes, n, a, nt, out, r0, r1);
        };
        auto ggml_rows = [&](int nt, const uint8_t* w, size_t rbytes, const void* const* a, float* const* out, int r0, int r1) {
            for (int r = r0; r < r1; ++r)
                for (int t = 0; t < nt; ++t) dot(n, &out[t][r - r0], 0, w + r * rbytes, 0, a[t], 0, 1);
        };
        auto fast = [&](int nt, const uint8_t* w, size_t rbytes, const void* const* a, float* const* out, int r0, int r1) {
            switch (nt) {
                case 1: return gg::iq1_fast_rows<1>(w, rbytes, nb, a, out, r0, r1);
                case 2: return gg::iq1_fast_rows<2>(w, rbytes, nb, a, out, r0, r1);
                case 3: return gg::iq1_fast_rows<3>(w, rbytes, nb, a, out, r0, r1);
                default: return gg::iq1_fast_rows<4>(w, rbytes, nb, a, out, r0, r1);
            }
        };
        // two single-matrix calls then the shared epilogue (what iq_cpu_gate_up does for the own rows)
        auto fused_of = [&](auto rows_fn, const uint8_t* w, size_t rbytes) -> Fn {
            return [=, this](int nt, float* const* ff, int r0, int r1) {
                const int nr = r1 - r0;
                thread_local std::vector<float> buf;
                float *go[16], *uo[16];
                buf.resize((size_t) 2 * nt * nr);
                for (int t = 0; t < nt; ++t) {
                    go[t] = buf.data() + (size_t) t * nr;
                    uo[t] = buf.data() + (size_t) (nt + t) * nr;
                }
                rows_fn(nt, w, rbytes, act, go, r0, r1);
                rows_fn(nt, w + (size_t) half * rbytes, rbytes, act, uo, r0, r1);
                for (int t = 0; t < nt; ++t)
                    for (int r = 0; r < nr; ++r) {
                        float g = go[t][r], u = uo[t][r];
                        g = std::fmin(g, 10.f);
                        u = std::fmin(std::fmax(u, -10.f), 10.f);
                        ff[t][r0 + r] = (g / (1.f + std::exp(-g))) * u;
                    }
            };
        };
        std::vector<Kind> kinds;
        auto add = [&](const char* name, const std::vector<uint8_t>& w, size_t rbytes, auto rows_fn, int min_nt = 1,
                       int max_nt = 16) {
            Kind k;
            k.name = name;
            k.min_nt = min_nt;
            k.max_nt = (min_nt > 1 || max_nt < 16) && nb > 20 ? 0 : max_nt;   // (the packed rows hold one 20-block segment)
            k.w = &w;
            k.single = [&w, rbytes, rows_fn, this](int nt, float* const* out, int r0, int r1) {
                rows_fn(nt, w.data(), rbytes, act, out, r0, r1);
            };
            k.fused = fused_of(rows_fn, w.data(), rbytes);
            kinds.push_back(std::move(k));
        };
        add("ggml", raw, rb, ggml_rows);
        add("iq1_s", raw, rb, plain);
        add("iq1_s_pf", raw, rb, plain_pf);
        add("iq1_fast", raw, rb, fast, 1, 4);
        add("iq1_fast8", raw, rb, [&](int nt, const uint8_t* w, size_t rbytes, const void* const* a, float* const* out, int r0, int r1) {
            gg::iq1_fast8_rows(w, rbytes, n, a, nt, out, r0, r1);
        }, 5, 16);
        add("iq1x", rec, xb, [&](int nt, const uint8_t* w, size_t rbytes, const void* const* a, float* const* out, int r0, int r1) {
            gg::iq1x_rows_n(w, rbytes, n, a, nt, out, r0, r1);
        });
        if (o.fused) {
            Kind k;
            k.name = "iq1x_gate_up";
            k.w = &rec;
            k.fused = [&](int nt, float* const* out, int r0, int r1) {
                float* base[16];
                for (int t = 0; t < nt; ++t) base[t] = out[t] - r0;
                gg::iq_cpu_iq1x_gate_up(f, rec.data(), rec.data() + (size_t) half * xb, act, nt, base, r0, r1, 10.f);
            };
            kinds.push_back(std::move(k));
        }
        add("iq1x_direct", rec, xb, [&](int nt, const uint8_t* w, size_t rbytes, const void* const* a, float* const* out, int r0, int r1) {
            gg::iq1x_short_rows_t<0, true>(w, rbytes, n, a, nt, out, r0, r1);
        }, 1, 3);
        add("iq1x_pf", rec, xb, [&](int nt, const uint8_t* w, size_t rbytes, const void* const* a, float* const* out, int r0, int r1) {
            if (gg::iq_wide_enabled(nt))
                return gg::iq_wide_passes<gg::iq1x_rows_avx2<7, 1>, gg::iq1x_rows_avx2<8, 1>, gg::iq1x_short_rows_t<1>>(w, rbytes, n, a, nt, out, r0, r1);
            gg::iq1x_short_rows_t<1>(w, rbytes, n, a, nt, out, r0, r1);
        });
        {   // iq1_lut: tiles of 16 rows; its fused form is the production one (activation tables shared by gate and up)
            Kind k;
            k.name = "iq1_lut";
            k.w = &lut;
            k.single = [&](int nt, float* const* out, int r0, int r1) { gg::iq1_lut_rows(lut.data(), nullptr, n, act, nt, out, nullptr, r0, r1); };
            k.fused = [&](int nt, float* const* ff, int r0, int r1) {
                gg::iq_cpu_iq1_lut_gate_up(f, lut.data(), lut.data() + (size_t) half * lb, act, nt, ff, r0, r1, 10.f);
            };
            kinds.push_back(std::move(k));
        }
        for (int nt : o.nts) {
            for (const auto& k : kinds) {
                if (!o.kinds.empty() && std::find(o.kinds.begin(), o.kinds.end(), k.name) == o.kinds.end()) continue;
                if (nt < k.min_nt || nt > k.max_nt) continue;
                const int jobs = (o.fused ? rows / 2 : rows) / job;
                auto pass = [&] {
                    pool.run(jobs, [&](int j) {
                        float* out[16];
                        for (int t = 0; t < nt; ++t) out[t] = y.data() + t * rows + (o.fused ? 0 : j * job);
                        if (o.fused) k.fused(nt, out, j * job, (j + 1) * job);
                        else k.single(nt, out, j * job, (j + 1) * job);
                    });
                };
                pass();
                std::vector<double> times(o.reps);
                for (double& s : times) {
                    const auto start = Clock::now();
                    pass();
                    s = std::chrono::duration<double>(Clock::now() - start).count();
                }
                std::sort(times.begin(), times.end());
                const double blocks = (double) rows * nb;
                std::printf("%s%s k=%d nt=%d threads=%d min/median %.3f/%.3f ns/block %.3f/%.3f GB/s (weight bytes)\n", k.name.c_str(),
                            o.fused ? "+gu" : "", n, nt, o.threads, 1e9 * times[0] / blocks, 1e9 * times[o.reps / 2] / blocks,
                            k.w->size() * 1e-9 / times[0], k.w->size() * 1e-9 / times[o.reps / 2]);
            }
        }
    }
};

}  // namespace

int main(int argc, char** argv) {
    if (!gg::isa().f16c) return 77;
    ggml_cpu_init();
    const bool lut = gg::iq_cpu_iq1_lut_enabled(), fast = gg::iq_cpu_iq2_fast_enabled();
    gg::iq_cpu_switches(1, 0);
    if (!gg::iq_cpu_iq1_lut_enabled() || gg::iq_cpu_iq2_fast_enabled()) return 1;
    gg::iq_cpu_switches(0, 1);
    if (gg::iq_cpu_iq1_lut_enabled() || !gg::iq_cpu_iq2_fast_enabled()) return 1;
    gg::iq_cpu_switches(-1, -1);
    if (lut != gg::iq_cpu_iq1_lut_enabled() || fast != gg::iq_cpu_iq2_fast_enabled()) return 1;
    for (int m : {3, 0, 1, 2}) {
        gg::g_iq1_fma = m;
        if (gg::own_check(GGML_TYPE_IQ1_S)) break;
        gg::g_iq1_fma = -1;
    }
    if (gg::g_iq1_fma < 0 || !gg::iq_cpu_iq1_lut_ok(GGML_TYPE_IQ1_S)) return 1;
    // the prefetch variants' switches: the environment's value (-1), forced on and off, back
    for (int v = 0; v < gg::kIq1Variants; ++v) {
        const char* names[] = {"MAYA_DS4_IQ1_PF", "MAYA_DS4_IQ1X_PF", "MAYA_DS4_IQ1_FAST8"};
        const char* aliases[] = {"DS4_IQ1_PF", "DS4_IQ1X_PF", "DS4_IQ1_FAST8"};
        const char* e = std::getenv(names[v]);
        if (!e) e = std::getenv(aliases[v]);
        const bool env = e && std::atoi(e) == 1;
        gg::iq_cpu_iq1_variant_set(v, 1);
        if (!gg::iq_cpu_iq1_variant(v)) return 1;
        gg::iq_cpu_iq1_variant_set(v, 0);
        if (gg::iq_cpu_iq1_variant(v)) return 1;
        gg::iq_cpu_iq1_variant_set(v, -1);
        if (gg::iq_cpu_iq1_variant(v) != env) return 1;
    }
    if (!check_quant_bands()) {
        std::fprintf(stderr, "NUMA quantization differs from the original Q8_K row\n");
        return 1;
    }
    for (int mode : {0, 1})
        for (int n : {256, 2304, 5120, 5376})
            if (!Rows(n, 72, mode).check()) return 1;
    std::puts("IQ1_S, iq1x and iq1_lut: bit-exact (1-16 tokens)");
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        Rows::BenchOpts o;
        int rows = 32 * 2304, width = 5120;
        auto list = [](const char* v) {
            std::vector<std::string> out;
            for (const char* p = v; *p;) {
                const char* q = std::strchr(p, ',');
                out.emplace_back(p, q ? (size_t) (q - p) : std::strlen(p));
                p = q ? q + 1 : p + std::strlen(p);
            }
            return out;
        };
        for (int i = 2; i < argc; ++i) {
            const auto arg = std::string(argv[i]);
            if (arg == "--fused") o.fused = true;
            else if (i + 1 >= argc) return 2;
            else if (arg == "--threads") o.threads = std::atoi(argv[++i]);
            else if (arg == "--reps") o.reps = std::atoi(argv[++i]);
            else if (arg == "--rows") rows = std::atoi(argv[++i]);      // (multiple of 128: a small value keeps the weights in cache)
            else if (arg == "--k") width = std::atoi(argv[++i]);
            else if (arg == "--kinds") o.kinds = list(argv[++i]);
            else if (arg == "--nts") for (const auto& v : list(argv[++i])) o.nts.push_back(std::atoi(v.c_str()));
            else return 2;
        }
        if (o.threads < 1 || o.reps < 1 || rows < 128 || rows % 128 || width % QK_K) return 2;
        if (o.nts.empty())
            for (int nt = 1; nt <= 16; ++nt) o.nts.push_back(nt);
        std::vector<int> pin;
#if defined(__linux__)
        cpu_set_t allowed;
        if (sched_getaffinity(0, sizeof allowed, &allowed) == 0) {
            for (int c = 0; c < CPU_SETSIZE; ++c)
                if (CPU_ISSET(c, &allowed)) pin.push_back(c);
            if ((int) pin.size() < o.threads) return 2;
            maya::ds4::os::pin_self(pin.front());
            pin.erase(pin.begin());
        }
#endif
        Rows(width, rows).bench(o, pin);
    }
}
#else
int main() { return 77; }
#endif
