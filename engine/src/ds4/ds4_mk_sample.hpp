// src/ds4/ds4_mk_sample.hpp - distributed top-k merge and exact speculative-draft sampling (TLLX_LIVE_mk_sample).
//
// In sampler.cu, sample_draft (MODE == 1, no penalties / logit_bias) always truncates logits to at most KMAX = 64
// candidates ordered strictly descending by the composite key (ordered(logit) << 32) | ~vocab_id, then runs
// top_p -> min_p -> temperature -> Philox draw on those <= 64 candidates in double precision.
// Because TopK over a total order is associative across vocabulary shards (TopK(S_0 U S_1) == TopK(TopK(S_0) U TopK(S_1))),
// each TP member can compute the Markov bias and Top-64 on its own half of the vocabulary (~65K floats) and publish
// only 512 bytes (64 float/id pairs) to host-mapped memory, avoiding the 1.3-3.9 MB PCIe logit gather while staying
// bit-identical to single-GPU sample_draft.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define DS4_MK_HD __host__ __device__ __forceinline__
#else
#define DS4_MK_HD inline
#endif

namespace maya::ds4 {

constexpr int kMkTopkMax = 64;
constexpr uint64_t kMkSpecDraftKey = 0x5bd1e9955bd1e995ull;

struct alignas(64) MkTopkSlot {
    unsigned seq;
    int count;
    int pad[2];
    float val[kMkTopkMax];
    int id[kMkTopkMax];
};

struct MarkSampleParams {
    int top_k = 20;
    float top_p = 0.95f;
    float min_p = 0.0f;
    float temperature = 1.0f;
    int min_keep = 1;
    uint64_t seed = 0;
    uint64_t counter = 0;
};

// One position, one block per independent conversation. The packed logit row,
// logical token and proposal list can all have different strides.
struct MkDrawBatch {
    MarkSampleParams params[8];
    int row[8], token[8], embed[8], list[8];
};

// Per-round dynamic parameters read indirectly by cached draft_preconf conditional graphs (Wave 19/20).
struct DraftPreconfDyn {
    unsigned seq = 0;
    unsigned pad = 0;
    MarkSampleParams mp[8][5];
};

DS4_MK_HD unsigned int mk_ordered(float x) {
    unsigned int b = 0u;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    b = __float_as_uint(x);
#else
    std::memcpy(&b, &x, sizeof(b));
#endif
    if ((b & 0x7fffffffu) > 0x7f800000u) return 0u;
    if (b == 0x80000000u) b = 0u;   // -0 ties with +0, matching sampler.cu
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

DS4_MK_HD uint32_t mk_umulhi(uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __umulhi(a, b);
#else
    return (uint32_t) (((uint64_t) a * (uint64_t) b) >> 32);
#endif
}

DS4_MK_HD void mk_philox4x32_round(uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3,
                                   uint32_t k0, uint32_t k1) {
    const uint32_t hi0 = mk_umulhi(0x9E3779B9u, c0);
    const uint32_t hi1 = mk_umulhi(0xBB67AE85u, c2);
    const uint32_t lo0 = 0x9E3779B9u * c0;
    const uint32_t lo1 = 0xBB67AE85u * c2;
    const uint32_t n0 = hi1 ^ c1 ^ k0;
    const uint32_t n1 = lo1;
    const uint32_t n2 = hi0 ^ c3 ^ k1;
    const uint32_t n3 = lo0;
    c0 = n0;
    c1 = n1;
    c2 = n2;
    c3 = n3;
}

DS4_MK_HD float mk_philox_uniform(uint64_t seed, uint64_t counter) {
    uint32_t c0 = (uint32_t) counter, c1 = (uint32_t) (counter >> 32);
    uint32_t c2 = (uint32_t) seed, c3 = (uint32_t) (seed >> 32);
    for (int i = 0; i < 10; ++i) {
        mk_philox4x32_round(c0, c1, c2, c3, (uint32_t) i, 0u);
    }
    return (float) (c0 >> 8) * (1.0f / 16777216.0f);
}

DS4_MK_HD int mk_effective_k(int top_k, int n_vocab) {
    int k = (top_k > 0 && top_k < kMkTopkMax) ? top_k : kMkTopkMax;
    if (k > n_vocab) k = n_vocab;
    return k;
}

// Exact instruction-for-instruction match with sampler.cu MODE == 1 (lines 411-469).
DS4_MK_HD int mk_sample_epilogue(const int* sel_ids, const float* sel_logit, int k, const MarkSampleParams& p,
                                 int* out_n, int* out_ids, double* out_p, double* w) {
    const float inv_t = p.temperature > 0.0f ? 1.0f / p.temperature : 0.0f;
    int n_keep = k;
    float mx = sel_logit[0];
    for (int i = 1; i < k; ++i) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        mx = fmaxf(mx, sel_logit[i]);
#else
        mx = std::fmax(mx, sel_logit[i]);
#endif
    }
    if (p.top_p < 1.0f) {
        double sum = 0.0;
        for (int i = 0; i < k; ++i) sum += exp((double) sel_logit[i] - (double) mx);
        double cum = 0.0;
        int cut = k;
        for (int i = 0; i < k; ++i) {
            cum += exp((double) sel_logit[i] - (double) mx) / sum;
            if (cum >= (double) p.top_p) { cut = i + 1; break; }
        }
        if (cut < p.min_keep) cut = p.min_keep < k ? p.min_keep : k;
        n_keep = cut;
    }
    if (p.min_p > 0.0f) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        const float thresh = sel_logit[0] + logf(p.min_p);
#else
        const float thresh = sel_logit[0] + std::log(p.min_p);
#endif
        for (int i = 0; i < n_keep; ++i)
            if (sel_logit[i] < thresh) { n_keep = i; break; }
    }
    if (n_keep < 1) n_keep = 1;
    auto scaled = [&](int i) { return sel_logit[i] * inv_t; };
    float smx = scaled(0);
    for (int i = 1; i < n_keep; ++i) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        smx = fmaxf(smx, scaled(i));
#else
        smx = std::fmax(smx, scaled(i));
#endif
    }
    double sum = 0.0;
    for (int i = 0; i < n_keep; ++i) sum += exp((double) scaled(i) - (double) smx);
    for (int i = 0; i < n_keep; ++i) w[i] = exp((double) scaled(i) - (double) smx) / sum;
    *out_n = n_keep;
    for (int i = 0; i < n_keep; ++i) {
        out_ids[i] = sel_ids[i];
        out_p[i] = w[i];
    }
    const float u = mk_philox_uniform(p.seed ^ kMkSpecDraftKey, p.counter);
    double cum = 0.0;
    int pick = sel_ids[n_keep - 1];
    for (int i = 0; i < n_keep; ++i) {
        cum += w[i];
        if ((double) u < cum) { pick = sel_ids[i]; break; }
    }
    return pick;
}

DS4_MK_HD int mk_sample_epilogue(const int* sel_ids, const float* sel_logit, int k, const MarkSampleParams& p,
                                 int* out_n, int* out_ids, double* out_p) {
    double weights[kMkTopkMax];
    return mk_sample_epilogue(sel_ids, sel_logit, k, p, out_n, out_ids, out_p, weights);
}

// Host helper: rank-select top-k from a shard or merged candidate list using exact composite order.
inline int mk_select_topk_host(const float* vals, const int* ids, int n, int k, float* out_val, int* out_id) {
    const int eff = n < k ? n : k;
    for (int i = 0; i < n; ++i) {
        const unsigned int ui = mk_ordered(vals[i]);
        const int ii = ids ? ids[i] : i;
        int r = 0;
        for (int j = 0; j < n && r < eff; ++j) {
            const unsigned int uj = mk_ordered(vals[j]);
            const int ij = ids ? ids[j] : j;
            r += uj > ui || (uj == ui && ij < ii);
        }
        if (r < eff) {
            out_val[r] = vals[i];
            out_id[r] = ii;
        }
    }
    return eff;
}

}  // namespace maya::ds4
