// MAYA_DS4_DSPARK_QCAL: counterfactual overlaps of rescaled proposals. No GPU.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../src/ds4/ds4_qcal.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace maya::ds4;
using maya::kernels::SpecList;

// A kept list as the sampler stores it: ids in descending logit order, the
// probabilities of temperature T over the kept logits (double, as the kernel).
static SpecList list_at(const std::vector<int>& ids, const std::vector<float>& logit, double temp) {
    SpecList q{};
    q.n = (int) ids.size();
    double mx = -1e300, z = 0;
    for (float l : logit) mx = std::max(mx, (double) l / temp);
    for (size_t i = 0; i < ids.size(); ++i) z += std::exp((double) logit[i] / temp - mx);
    for (size_t i = 0; i < ids.size(); ++i) {
        q.ids[i] = ids[i];
        q.p[i] = std::exp((double) logit[i] / temp - mx) / z;
    }
    return q;
}

static void make_case(std::mt19937& rng, int V, int n, std::vector<int>& ids, std::vector<float>& logit) {
    std::vector<int> perm(V);
    for (int i = 0; i < V; ++i) perm[i] = i;
    std::shuffle(perm.begin(), perm.end(), rng);
    std::normal_distribution<float> g(0.f, 2.5f);
    std::vector<float> l(n);
    for (auto& x : l) x = g(rng);
    std::sort(l.rbegin(), l.rend());
    ids.assign(perm.begin(), perm.begin() + n);
    logit = l;
}

static void check_rescale() {
    std::mt19937 rng(11);
    for (int c = 0; c < 200; ++c) {
        std::vector<int> ids;
        std::vector<float> lg;
        make_case(rng, 1000, 1 + c % 64, ids, lg);
        const double T = 0.6 + 0.01 * (c % 50), s0 = 0.8 + 0.01 * (c % 40);
        const SpecList q = list_at(ids, lg, T * s0);
        for (int k = 0; k < kQcalK; ++k) {
            double out[64];
            assert(qcal_rescale(q, s0, kQcalScales[k], out) == q.n);
            const SpecList ref = list_at(ids, lg, T * kQcalScales[k]);
            for (int i = 0; i < q.n; ++i) assert(std::abs(out[i] - ref.p[i]) < 1e-9);
        }
    }
}

// Dense reference: sum over the vocabulary of min(p, q_s).
static void check_alpha() {
    std::mt19937 rng(23);
    const int V = 300;
    for (int c = 0; c < 300; ++c) {
        std::vector<int> pid, qid;
        std::vector<float> pl, ql;
        make_case(rng, V, 1 + c % 64, pid, pl);
        // Correlate the proposal with the target: share a prefix of the ids.
        make_case(rng, V, 1 + (c * 7) % 64, qid, ql);
        for (int i = 0; i < (int) std::min(pid.size(), qid.size()) / 2; ++i) {
            const auto it = std::find(qid.begin(), qid.end(), pid[i]);
            if (it == qid.end()) qid[i] = pid[i];
        }
        {   // no duplicate ids in q
            std::vector<int> seen(V, 0);
            bool dup = false;
            for (int x : qid) dup = dup || seen[x]++;
            if (dup) continue;
        }
        const double s0 = c % 3 ? 1.0 : 1.25;
        const SpecList p = list_at(pid, pl, 0.9), q = list_at(qid, ql, 0.9 * s0);
        double a[kQcalK];
        assert(qcal_alpha(p, q, s0, a));
        for (int k = 0; k < kQcalK; ++k) {
            std::vector<double> dp(V, 0), dq(V, 0);
            for (int i = 0; i < p.n; ++i) dp[p.ids[i]] = p.p[i];
            const SpecList qs = list_at(qid, ql, 0.9 * kQcalScales[k]);
            for (int i = 0; i < qs.n; ++i) dq[qs.ids[i]] = qs.p[i];
            double ref = 0;
            for (int v = 0; v < V; ++v) ref += std::min(dp[v], dq[v]);
            assert(std::abs(a[k] - ref) < 1e-9);
        }
    }
    // Identical lists overlap completely at the scale they were stored at.
    std::vector<int> ids;
    std::vector<float> lg;
    make_case(rng, V, 40, ids, lg);
    const SpecList p = list_at(ids, lg, 1.0);
    double a[kQcalK];
    assert(qcal_alpha(p, p, 1.0, a) && std::abs(a[4] - 1.0) < 1e-12);
    for (int k = 0; k < kQcalK; ++k) assert(a[k] <= a[4] + 1e-12);
    SpecList empty{};
    assert(!qcal_alpha(empty, p, 1.0, a) && !qcal_alpha(p, empty, 1.0, a) && !qcal_alpha(p, p, 0.0, a));
}

// The verifier's rule on the host (sampler MODE 2): keep d with probability
// min(1, p(d)/q(d)), else draw from max(0, p - q). Any q gives tokens
// distributed as p, and the keep rate equals the overlap.
static void check_rule() {
    std::mt19937 rng(5);
    const int V = 40;
    std::vector<int> pid, qid;
    std::vector<float> pl, ql;
    make_case(rng, V, 12, pid, pl);
    qid = pid;
    std::rotate(qid.begin(), qid.begin() + 1, qid.begin() + 4);   // a related but different proposal
    ql = pl;
    for (auto& x : ql) x *= 1.7f;                                  // an overconfident drafter
    const SpecList p = list_at(pid, pl, 1.0), q1 = list_at(qid, ql, 1.0);
    double alpha[kQcalK];
    assert(qcal_alpha(p, q1, 1.0, alpha));
    int best = 0;
    for (int k = 0; k < kQcalK; ++k) if (alpha[k] > alpha[best]) best = k;
    assert(kQcalScales[best] > 1.0f);   // a flatter proposal overlaps more with this target
    std::uniform_real_distribution<double> u(0, 1);
    for (int k : {0, 4, best}) {
        const SpecList q = list_at(qid, ql, kQcalScales[k]);
        std::vector<double> dp(V, 0), dq(V, 0), hist(V, 0);
        for (int i = 0; i < p.n; ++i) dp[p.ids[i]] = p.p[i];
        for (int i = 0; i < q.n; ++i) dq[q.ids[i]] = q.p[i];
        const int N = 400000;
        long kept = 0;
        for (int it = 0; it < N; ++it) {
            double r = u(rng), cum = 0;
            int d = q.ids[q.n - 1];
            for (int i = 0; i < q.n; ++i) if ((cum += q.p[i]) > r) { d = q.ids[i]; break; }
            int tok;
            if (u(rng) * dq[d] < dp[d]) tok = d, ++kept;
            else {
                double z = 0;
                for (int v = 0; v < V; ++v) z += std::max(0.0, dp[v] - dq[v]);
                double rr = u(rng) * z, c2 = 0;
                tok = 0;
                for (int v = 0; v < V; ++v) {
                    c2 += std::max(0.0, dp[v] - dq[v]);
                    if (c2 > rr) { tok = v; break; }
                }
            }
            hist[tok] += 1;
        }
        for (int v = 0; v < V; ++v) {
            const double sd = std::sqrt(dp[v] * (1 - dp[v]) / N) + 1e-12;
            assert(std::abs(hist[v] / N - dp[v]) < 5 * sd + 1e-6);   // still the target's distribution
        }
        assert(std::abs((double) kept / N - alpha[k]) < 0.005);    // the counterfactual is the keep rate
    }
}

static void check_estimator() {
    assert(qcal_rows(0, 5) == 1 && qcal_rows(2, 5) == 3 && qcal_rows(5, 5) == 5 && qcal_rows(3, 0) == 0);
    QCal c;
    QcalRow r;
    r.pos = 1;
    for (int k = 0; k < kQcalK; ++k) r.alpha[k] = 0.5 - 0.01 * std::abs(kQcalScales[k] - 1.25f);
    for (int i = 0; i < 63; ++i) c.observe(r);
    assert(c.choose(1, 64) == 0.0f && c.choose(0, 1) == 0.0f);
    c.observe(r);
    assert(c.choose(1, 64) == 1.25f);
    QCal flat;
    QcalRow f;
    for (int k = 0; k < kQcalK; ++k) f.alpha[k] = 0.4;
    for (int i = 0; i < 10; ++i) flat.observe(f);
    assert(flat.choose(0, 1) == 1.0f);   // ties keep the request's own temperature
    QcalRow far;
    far.pos = 99;
    flat.observe(far);
    assert(flat.n[kQcalPos - 1] == 1);
    QcalBook b;
    QCal& x = b.at(1.f, .95f, 20, 0.f, true);
    x.observe(r);
    assert(&b.at(1.f, .95f, 20, 0.f, true) == &x && b.at(1.f, .95f, 20, 0.f, false).rows == 0);
    for (int i = 0; i < 70; ++i) b.at(1.f + i, 1.f, 0, 0.f, true);
    assert(b.book.size() <= 64);
}

int main() {
    check_rescale();
    check_alpha();
    check_rule();
    check_estimator();
    std::puts("ds4_qcal_test: ok");
}
