// tests/ds4_mk_sample_test.cpp - verify distributed shard top-k merge matches full-vocab sample_draft bit for bit.
#include "ds4_mk_sample.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace {

using namespace maya::ds4;

struct RefOut {
    int n = 0;
    int ids[kMkTopkMax] = {};
    double p[kMkTopkMax] = {};
    int pick = -1;
};

RefOut full_ref(const std::vector<float>& logits, const MarkSampleParams& p) {
    const int V = (int) logits.size();
    const int k = mk_effective_k(p.top_k, V);
    std::vector<int> idx(V);
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
        const unsigned ua = mk_ordered(logits[a]);
        const unsigned ub = mk_ordered(logits[b]);
        return ua != ub ? ua > ub : a < b;
    });
    int sel_ids[kMkTopkMax] = {};
    float sel_val[kMkTopkMax] = {};
    for (int i = 0; i < k; ++i) {
        sel_ids[i] = idx[i];
        sel_val[i] = logits[idx[i]];
    }
    RefOut out;
    out.pick = mk_sample_epilogue(sel_ids, sel_val, k, p, &out.n, out.ids, out.p);
    return out;
}

RefOut sharded_run(const std::vector<float>& logits, int nm, const MarkSampleParams& p) {
    const int V = (int) logits.size();
    const int k = mk_effective_k(p.top_k, V);
    std::vector<float> merged_val;
    std::vector<int> merged_id;
    int v0 = 0;
    for (int m = 0; m < nm; ++m) {
        const int vn = (V - v0) / (nm - m);
        std::vector<int> sids(vn);
        for (int i = 0; i < vn; ++i) sids[i] = v0 + i;
        float sv[kMkTopkMax];
        int si[kMkTopkMax];
        const int cnt = mk_select_topk_host(logits.data() + v0, sids.data(), vn, k, sv, si);
        for (int i = 0; i < cnt; ++i) {
            merged_val.push_back(sv[i]);
            merged_id.push_back(si[i]);
        }
        v0 += vn;
    }
    float sel_val[kMkTopkMax];
    int sel_ids[kMkTopkMax];
    const int eff = mk_select_topk_host(merged_val.data(), merged_id.data(), (int) merged_val.size(), k, sel_val, sel_ids);
    RefOut out;
    out.pick = mk_sample_epilogue(sel_ids, sel_val, eff, p, &out.n, out.ids, out.p);
    return out;
}

void check_case(const char* name, const std::vector<float>& logits, const MarkSampleParams& p) {
    const RefOut ref = full_ref(logits, p);
    for (int nm : {2, 3, 4}) {
        const RefOut got = sharded_run(logits, nm, p);
        if (got.n != ref.n || got.pick != ref.pick) {
            std::fprintf(stderr, "FAIL %s (nm=%d): n %d vs %d, pick %d vs %d\n", name, nm, got.n, ref.n, got.pick, ref.pick);
            std::exit(1);
        }
        for (int i = 0; i < ref.n; ++i) {
            if (got.ids[i] != ref.ids[i] || std::memcmp(&got.p[i], &ref.p[i], sizeof(double)) != 0) {
                std::fprintf(stderr, "FAIL %s (nm=%d) idx %d: id %d vs %d, p %.17g vs %.17g\n",
                             name, nm, i, got.ids[i], ref.ids[i], got.p[i], ref.p[i]);
                std::exit(1);
            }
        }
    }
}

}  // namespace

int main() {
    std::mt19937 rng(20261223);
    std::normal_distribution<float> norm(0.0f, 3.0f);

    // 1. Typical peaked & flat normal distributions across parameter grid
    for (int trial = 0; trial < 12; ++trial) {
        std::vector<float> logits(512);
        for (float& x : logits) x = norm(rng);
        MarkSampleParams p;
        p.top_k = (trial % 4 == 0) ? 0 : (trial % 4 == 1) ? 1 : (trial % 4 == 2) ? 20 : 64;
        p.top_p = (trial % 3 == 0) ? 1.0f : (trial % 3 == 1) ? 0.95f : 0.4f;
        p.min_p = (trial % 2 == 0) ? 0.0f : 0.05f;
        p.temperature = 0.25f + 0.3f * (float) (trial % 5);
        p.min_keep = (trial % 3 == 2) ? 3 : 1;
        p.seed = 4242ull + (uint64_t) trial * 17ull;
        p.counter = (uint64_t) trial * 13ull;
        check_case("random_normal", logits, p);
    }

    // 2. Heavy ties straddling shard boundaries (including +0.0f and -0.0f)
    {
        std::vector<float> logits(300, 1.5f);
        for (int i = 0; i < 300; i += 7) logits[i] = 2.0f;
        for (int i = 5; i < 300; i += 19) logits[i] = 2.5f;
        MarkSampleParams p;
        p.top_k = 64; p.top_p = 0.95f; p.min_p = 0.0f; p.temperature = 1.0f; p.seed = 99; p.counter = 7;
        check_case("heavy_ties", logits, p);
    }

    // 3. -0.0f vs +0.0f tie rule
    {
        std::vector<float> logits(200, -1.0f);
        for (int i = 10; i < 190; i += 2) logits[i] = (i % 4 == 0) ? -0.0f : +0.0f;
        MarkSampleParams p;
        p.top_k = 64; p.top_p = 1.0f; p.min_p = 0.0f; p.temperature = 0.8f; p.seed = 7; p.counter = 1;
        check_case("signed_zero_ties", logits, p);
    }

    // 4. NaNs and -inf mixed with finite logits
    {
        std::vector<float> logits(256, -std::numeric_limits<float>::infinity());
        for (int i = 0; i < 256; i += 5) logits[i] = std::numeric_limits<float>::quiet_NaN();
        for (int i = 3; i < 256; i += 9) logits[i] = -10.0f + 0.1f * (float) i;
        MarkSampleParams p;
        p.top_k = 40; p.top_p = 0.9f; p.min_p = 0.01f; p.temperature = 1.0f; p.seed = 123; p.counter = 45;
        check_case("nan_and_inf", logits, p);
    }

    // 5. Tiny vocab smaller than top_k
    {
        std::vector<float> logits = {0.1f, 2.3f, -0.5f, 2.3f, 1.0f, 0.0f, -0.0f};
        MarkSampleParams p;
        p.top_k = 64; p.top_p = 0.95f; p.min_p = 0.02f; p.temperature = 0.7f; p.seed = 1; p.counter = 2;
        check_case("tiny_vocab", logits, p);
    }

    std::printf("ds4_mk_sample_test: PASS\n");
    return 0;
}
