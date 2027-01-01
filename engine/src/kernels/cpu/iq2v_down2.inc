// AVX2 down pass, second form (MAYA_DS4_IQ2_FAST2, fast_down2): iq2v_down.inc's per-chunk decode (sign mask by one vpshufb
// of the block's grouped sign bytes, grid by tab4), changed in what the compiler made of it and in how a call is cut:
//  - up to 8 tokens a pass (kMax; fast_down2 balances nt over passes: 9 = 5 + 4, no 4 + 1), so a block's decode (~3 / 4
//    of its cost for one token) is shared by more tokens; the 8 int32 sums stay in registers (a barrier keeps the
//    compiler from re-associating the 8 chunk sums into a tree of spilled partials: the first form spilled all 32
//    (chunk, token) partials a block at 4 tokens), the float accumulators spill;
//  - a block's operands (signs, scales, XS / S indices) one block ahead (the next block's decode is independent of
//    this block's chunks: they never wait on it), and the XXS scales read as a broadcast load from memory (no vpshufb /
//    vpbroadcastd on port 5) - rows2's way;
//  - the F16 scale by vcvtph2ps (ggml-cpu's own conversion; the h2f of the other forms is ~12 uops);
// Exactness as ggml's dot: per block the same 8 int32 lanes (lane l: every chunk's values 4 l .. 4 l + 3, |grid| x
// sign(q8), times the chunk's 2 s + 1 - an int sum, any order), then fma(d_x d_y, lanes, acc) block by block and
// hsum_float_8 x 1/8. The vpmaddubsw pair sums are at most 2 x 43 x 128 = 11008: nowhere near saturation.
#if defined(__GNUC__) || defined(__clang__)
#define IQ2V_KEEP(x) __asm__("" : "+x"(x))
#else
#define IQ2V_KEEP(x) ((void) 0)
#endif
namespace down2 {
// a block's operands: the sign bytes grouped for the chunks' shuffles, the scales (IQ2_XS / IQ2_S: int16 pairs; XXS:
// sc, the 8 chunks' 2 s + 1 as int32 in kPos order), the 32 grid indices in ix (XS / S)
struct Prep { __m256i signs, scales; };
template <int Type>
IQ_AVX2F inline Prep prep(const a2::K2& k, const a2::K2s& ks, const uint8_t* b, uint16_t* ix, uint32_t* sc) {
    Prep p;
    if constexpr (Type == 16) {
        p.signs = a2::prep2<1>(k, b + 2, sc).T;
        p.scales = p.signs;
    } else if constexpr (Type == 17) {
        const auto* x = (const block_iq2_xs*) b;
        const auto s0 = down::xs_signs(k, x->qs, ix);
        const auto s1 = down::xs_signs(k, x->qs + 16, ix + 16);
        const auto packed = _mm256_packus_epi16(s0, s1);
        p.signs = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(packed, k.tsh), 0xD8);
        const auto s = _mm_loadl_epi64((const __m128i*) x->scales);
        const auto both = _mm_unpacklo_epi64(_mm_and_si128(s, ks.k0f), _mm_and_si128(_mm_srli_epi16(s, 4), ks.k0f));
        p.scales = _mm256_cvtepu8_epi16(_mm_or_si128(_mm_add_epi8(both, both), ks.one8));
    } else {
        p.scales = a2::prep2s(ks, b, ix);
        const auto packed = _mm256_loadu_si256((const __m256i*) (b + 2 + QK_K / 8));
        p.signs = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(packed, k.tsh), 0xD8);
    }
    return p;
}
inline std::vector<down::Chunk>& scratch() {   // (one a thread for every Type / NT: the packed q8 of a pass)
    thread_local std::vector<down::Chunk> buf;
    return buf;
}
template <int NT>
IQ_AVX2F inline const down::Chunk* pack(const void* const* act, int nb) {
    auto& buf = scratch();
    buf.resize((size_t) nb * 8 * NT);
    for (int t = 0; t < NT; ++t) {
        const auto* y = (const block_q8_K*) act[t];
        for (int i = 0; i < nb; ++i)
            for (int c = 0; c < 8; ++c)
                buf[(8 * i + c) * NT + t].q = _mm256_loadu_si256((const __m256i*) (y[i].qs + 32 * c));
    }
    return buf.data();
}

// Broadwell shares one pack across gate and up. Keep the two prefetched
// endpoints and the intervening cache line inside the requested row range.
template <int Type, int NT, bool Broadwell = false>
IQ_AVX2F void pass(const uint8_t* w, size_t rb, int nb, const void* const* act, float* const* out, int r0, int r1,
                   const down::Chunk* packed = nullptr) {
    constexpr bool xxs = Type == 16, xs = Type == 17;
    constexpr size_t stride = xxs ? sizeof(block_iq2_xxs) : xs ? sizeof(block_iq2_xs) : sizeof(block_iq2_s);
    if (r1 <= r0 || nb <= 0) return;
    const a2::K2 k;
    const a2::K2s ks;
    const auto* buf = Broadwell ? packed : pack<NT>(act, nb);
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    alignas(32) uint16_t ix2[2][32];
    alignas(32) uint32_t sc2[2][8];
    const uint8_t* b = w + (size_t) r0 * rb;
    Prep nx;
    if constexpr (!Broadwell) nx = prep<Type>(k, ks, b, ix2[0], sc2[0]);
    __m256 acc[NT] = {};
    int i = 0, r = r0;
    for (long long n = (long long) (r1 - r0) * nb, j = 0; j < n; ++j) {
        if constexpr (Broadwell) {
            if (r + 2 < r1) {
                const auto* pf = (const char*) (b + 2 * rb);
                _mm_prefetch(pf, _MM_HINT_T0);
                _mm_prefetch(pf + 64, _MM_HINT_T0);
                _mm_prefetch(pf + stride - 1, _MM_HINT_T0);
            }
        }
        const uint8_t* nbk = i + 1 < nb ? b + stride : w + (size_t) (r + 1) * rb;
        // Don't keep next block's signs and scales live through the dot on Broadwell.
        uint16_t* ix = ix2[Broadwell ? 0 : j & 1];
        uint32_t* sc = sc2[Broadwell ? 0 : j & 1];
        const Prep cu = Broadwell ? prep<Type>(k, ks, b, ix, sc) : nx;
        if constexpr (!Broadwell) {
            if (j + 1 < n) nx = prep<Type>(k, ks, nbk, ix2[(j + 1) & 1], sc2[(j + 1) & 1]);
        }
        std::atomic_signal_fence(std::memory_order_seq_cst);   // (sc / ix read from memory)
        __m256i sum[NT] = {};
#pragma GCC unroll 8
        for (int c = 0; c < 8; ++c) {
            __m256i grid, scale;
            if constexpr (xxs) {
                const auto* p = b + 2 + 8 * c;
                grid = tab4(iq2xxs_grid, p[0], p[1], p[2], p[3]);
                scale = _mm256_castps_si256(_mm256_broadcast_ss((const float*) &sc[kPos[c]]));
            } else {
                const auto* p = ix + 4 * (xs ? c : kPos[c]);
                grid = tab4(xs ? iq2xs_grid : iq2s_grid, p[0], p[1], p[2], p[3]);
                scale = _mm256_shuffle_epi8(cu.scales, _mm256_load_si256((const __m256i*) kT.wctl[c]));
            }
            const int slot = xxs || xs ? c : kPos[c];
            const auto sign = _mm256_shuffle_epi8(cu.signs, _mm256_load_si256((const __m256i*) kT.ctrl[slot]));
            const auto mask = _mm256_add_epi8(_mm256_and_si256(sign, k.bitsel), k.k7f);
#pragma GCC unroll 8
            for (int t = 0; t < NT; ++t) {
                const auto q = _mm256_sign_epi8(buf[(8 * i + c) * NT + t].q, mask);
                const auto prod = _mm256_maddubs_epi16(grid, q);
                sum[t] = _mm256_add_epi32(sum[t], _mm256_madd_epi16(prod, scale));
                IQ2V_KEEP(sum[t]);   // (the chain in order: no re-associated tree of spilled partial sums)
            }
        }
        const int h = b[0] | (b[1] << 8);
        const float dx = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
#pragma GCC unroll 8
        for (int t = 0; t < NT; ++t)
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(sum[t]), acc[t]);
        b = nbk;
        if (++i == nb) {
#pragma GCC unroll 8
            for (int t = 0; t < NT; ++t) {
                out[t][r] = 0.125f * hsum_ggml(acc[t]);
                acc[t] = _mm256_setzero_ps();
            }
            i = 0;
            ++r;
        }
    }
}
constexpr int kMax = 8;
template <int NT>
void run(int type, const uint8_t* w, size_t rb, int nb, const void* const* act, float* const* out, int r0, int r1) {
    if (type == 16) return pass<16, NT>(w, rb, nb, act, out, r0, r1);
    if (type == 17) return pass<17, NT>(w, rb, nb, act, out, r0, r1);
    return pass<22, NT>(w, rb, nb, act, out, r0, r1);
}
}  // namespace down2
#undef IQ2V_KEEP
