// Model-free TP2 equivalence. Link with src/kernels/cuda/sampler.cu.
#include "maya/kernels/sampler.hpp"
#include "ds4_twin_check.cuh"
#include "ds4_w15.hpp"
#include "ds4_kernels.cuh"
#include <cstdio>

using namespace maya::kernels;
using namespace maya::ds4;

static bool compare(bool compact) {
    constexpr int vocab = 4099, split = 1920, rows = 7;
    check::Twins twin(nullptr);
    int ix = 0;
    const int lg = twin.add<float>(rows * vocab, false, [&] {
        const int t = ix / vocab, id = ix++ % vocab;
        if (id == vocab - 1) return -100.f; // guard outside either local top 64
        if (t == 0) return id % 2 ? -0.f : 0.f;
        if (t == 1) return id % 29 == 0 ? 2.f : -1.f;
        return twin.noise(2.f);
    });
    const int lists = twin.add<HeadList>(2 * rows, false, [] { return HeadList{}; });
    const int pick = twin.add<int>(rows, true, [] { return -1; });
    const int target = twin.add<SpecList>(rows, true, [] { return SpecList{}; });
    const int proposal = twin.add<SpecList>(rows, false, [] {
        SpecList q{};
        q.n = 1;
        q.ids[0] = vocab - 1;
        q.p[0] = 1.;
        return q;
    });
    const int drafts = twin.add<int>(rows, false, [] { return vocab - 1; });
    if (!twin.ok()) return false;
    auto* test = twin.at<float>(lg, 1);
    auto* left = twin.at<HeadList>(lists, 1);
    auto* right = left + rows;
    HeadDrafts ids{};
    std::fill_n(ids.id, rows, vocab - 1);
    w15::g_val[w15::index_sampler_fast] = compact;
    int window = 0;
    bool gpu = true;
    SparseHeadPolicy policy;
    if (compact) policy.bind(test, window, gpu);
    if (!head_shortlist(test, rows, vocab, 0, split, ids, left, nullptr) ||
        !head_shortlist(test + split, rows, vocab, split, vocab - split, ids, right, nullptr) ||
        !head_restore(test, rows, vocab, left, right, nullptr)) return false;
    HeadList guard{};
    if (cudaMemcpy(&guard, right, sizeof guard, cudaMemcpyDeviceToHost) != cudaSuccess ||
        guard.id[64] != vocab - 1 || guard.score[64] != -100.f) return false;

    VerifyBatch batch{};
    for (int i = 0; i < 2; ++i) {
        auto& r = batch.run[i];
        r.base = i ? 4 : 0;
        r.drafts = i ? 2 : 3;
        r.q_rows = i ? 1 : 3;
        const int off = i ? 0 : 2; // proposals in reverse request order
        r.q = twin.at<SpecList>(proposal, 1) + off;
        r.target = twin.at<SpecList>(target, 1) + r.base;
        r.p.greedy = false;
        r.p.temperature = .8f;
        r.p.top_k = i ? 17 : 64;
        r.p.top_p = .95f;
        r.p.min_p = .01f;
        r.p.seed = 123 + i;
        r.p.counter = (1ull << 37) + i;
        std::fill_n(batch.owner + r.base, r.drafts + 1, i);
        std::fill_n(batch.draft + r.base, r.drafts, vocab - 1);
        sample_verify_window(twin.at<float>(lg, 0) + r.base * vocab, r.drafts, vocab, r.p,
                             twin.at<SpecList>(proposal, 0) + off, r.q_rows, twin.at<int>(drafts, 0) + r.base,
                             twin.at<int>(pick, 0) + r.base, nullptr, nullptr, 0, twin.at<SpecList>(target, 0) + r.base);
    }
    return sample_verify_multi(test, rows, vocab, batch, twin.at<int>(pick, 1), nullptr) && twin.same();
}

int main() {
    if (!compare(false) || !compare(true)) return 1;
    std::puts("TP2 shortlist and QCAL picks and lists match byte for byte");
}
