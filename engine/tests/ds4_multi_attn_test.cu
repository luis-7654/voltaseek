// tests/ds4_multi_attn_test.cu - DS4_MULTI_ATTN (maya-ds4 --parallel): a multi step's attention for all its rows in one
// launch a step (attn_multi's launches) against attn_core's, a conversation's run of rows at a time, bit for bit on
// random rings, compressed caches and selections - q's rotation, the rings' new rows and their backups, the attention's
// output rotated back.  Decode rows (one a conversation, up to 16), verify windows (a few rows a conversation, and one
// too long for the shared launch), drafter blocks (their BF16 rows as the selection), positions near 0 (window rows
// before position 0), a layer without compressed rows.  --time: both ways' launches timed at a decode step's shapes.
// Needs a GPU, no model (built by name: ds4_multi_attn_test)
#include "../src/ds4/ds4_kernels.cuh"
#include "../src/ds4/ds4_multi_attn.hpp"
#include "../src/ds4/ds4_q6k_repack.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace maya::ds4;

#define CK(x)                                                                                                   \
    do {                                                                                                        \
        cudaError_t e_ = (x);                                                                                   \
        if (e_ != cudaSuccess) {                                                                                \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));                    \
            std::exit(2);                                                                                       \
        }                                                                                                       \
    } while (0)

namespace {

constexpr int H = 64, HD = 512, kWinRows = 128, RD = 64, TS = 512, NCK = 2048;

template <class T>
T* dev(size_t n) {
    T* p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T)));
    CK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}
template <class T>
std::vector<T> host(const T* p, size_t n) {
    std::vector<T> v(n);
    CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}
void put(float* p, std::mt19937& rng, size_t n, float lo, float hi) {
    std::uniform_real_distribution<float> u(lo, hi);
    std::vector<float> v(n);
    for (float& x : v) x = u(rng);
    CK(cudaMemcpy(p, v.data(), n * 4, cudaMemcpyHostToDevice));
}

struct Case {
    std::string name;
    std::vector<int> lens;          // each conversation's rows
    std::vector<long long> p0;      // ... its first position
    bool mtp = false;               // drafter blocks
    bool comp = true;               // compressed rows selected (else a window-only layer)
    bool spec = false;              // verify windows: the rings' backups
};

// the shared inputs and both ways' outputs
struct Bufs {
    float *q0, *kvr, *kvw, *freqs, *sink, *xs;
    int* sel0;
    float *qa, *qb, *oa, *ob;
    int *sela, *selb;
    uint16_t *ext, *mext;
    AttnScratch scr7, scr16;
    std::vector<uint8_t*> ring0, ringa, ringb, ckv;
    uint8_t *baka, *bakb;
};

size_t ring_bytes() { return (size_t) kWinRows * kv_row_bytes(kKvFp8, HD); }

// attn_core's launches: q rotated a row at a time (layer()'s per-row finish), then each run alone through one window
// buffer (ext), the few-queries scratch of kAttnScratchT queries
void per_run(const Case& c, const MaPlan& p, const int* nsel, Bufs& b, const int64_t* rpos, cudaStream_t s) {
    const int T = p.T;
    CK(cudaMemcpyAsync(b.qa, b.q0, (size_t) T * H * HD * 4, cudaMemcpyDeviceToDevice, s));
    CK(cudaMemcpyAsync(b.sela, b.sel0, (size_t) T * TS * 4, cudaMemcpyDeviceToDevice, s));
    Finish fr;
    fr.rd = RD;
    fr.vpp = H;
    fr.freqs = b.freqs;
    for (int t = 0; t < T; ++t) {
        fr.pos = (int) rpos[t];
        finish(b.qa + (size_t) t * H * HD, H, HD, HD, fr, s);
    }
    for (int k = 0; k < p.nrun; ++k) {
        const MaRun& u = p.run[k];
        ring_to_ext(b.ringa[(size_t) k], b.ext, c.mtp ? (int64_t) kWinRows : u.p0, kWinRows, HD, s);
        Finish fk;
        fk.w = b.kvw;
        fk.eps = 1e-6f;
        fk.rd = RD;
        fk.pos = (int) u.p0;
        fk.freqs = b.freqs;
        fk.quant = 1;
        fk.dst = b.ext + (size_t) kWinRows * HD;
        fk.dst_stride = HD;
        finish(b.kvr + (size_t) u.r0 * HD, u.n, HD, HD, fk, s);
        if (!c.mtp)
            ext_to_ring(b.ext, b.ringa[(size_t) k], u.p0, kWinRows, u.n, HD, s,
                        c.spec ? b.baka + (size_t) u.r0 * kv_row_bytes(kKvFp8, HD) : nullptr);
        AttnRows ar;
        for (int t = 0; t < u.n; ++t) {
            if (c.mtp) {
                ar.win0[t] = 0;
                ar.nwin[t] = (int) std::min<int64_t>(kWinRows, u.p0);
                ar.nsel[t] = u.n;
                continue;
            }
            const int first = (int) std::max<int64_t>(kWinRows - u.p0, t + 1);
            ar.win0[t] = first;
            ar.nwin[t] = kWinRows + t - first + 1;
            ar.nsel[t] = nsel[u.r0 + t];
        }
        int* sel = b.sela + (size_t) u.r0 * TS;
        const void* ckv = c.comp ? b.ckv[(size_t) k] : nullptr;
        int fmt = kKvFp4;
        if (c.mtp) {
            ckv = b.ext + (size_t) kWinRows * HD;
            fmt = kKvBf16;
            iota_rows(sel, u.n, u.n, TS, s);
        }
        sparse_attn(b.qa + (size_t) u.r0 * H * HD, b.ext, ckv, sel, TS, ar, b.sink, H, HD, u.n, 1.0f / std::sqrt((float) HD),
                    b.oa + (size_t) u.r0 * H * HD, s, fmt, 0, &b.scr7);
        Finish fo;
        fo.rd = RD;
        fo.pos = (int) u.p0;
        fo.vpp = H;
        fo.freqs = b.freqs;
        fo.inverse = 1;
        fo.quant = 1;
        finish(b.oa + (size_t) u.r0 * H * HD, u.n * H, HD, HD, fo, s);
    }
}

// attn_multi's launches (layer()'s q rotation with it)
bool shared(const Case& c, const MaPlan& p, const int* nsel, Bufs& b, const int64_t* rpos, cudaStream_t s,
            int* spans_out = nullptr, bool fused = false) {
    const int T = p.T;
    CK(cudaMemcpyAsync(b.qb, b.q0, (size_t) T * H * HD * 4, cudaMemcpyDeviceToDevice, s));
    CK(cudaMemcpyAsync(b.selb, b.sel0, (size_t) T * TS * 4, cudaMemcpyDeviceToDevice, s));
    Finish fr;
    fr.rd = RD;
    fr.vpp = H;
    fr.freqs = b.freqs;
    FinishRows fq;
    for (int t = 0; t < T; ++t) fq.pos[t] = (int) rpos[t];
    if (!finish_rows(b.qb, T * H, HD, HD, fr, fq, s)) return false;
    RingRuns rr;
    rr.runs = p.nrun;
    for (int k = 0; k < p.nrun; ++k) {
        const MaRun& u = p.run[k];
        rr.ring[k] = b.ringb[(size_t) k];
        rr.bak[k] = c.spec ? b.bakb + (size_t) u.r0 * kv_row_bytes(kKvFp8, HD) : nullptr;
        rr.p0[k] = c.mtp ? (long long) kWinRows : (long long) u.p0;
        rr.e0[k] = u.e0;
        rr.T[k] = u.n;
    }
    Finish fk;
    fk.w = b.kvw;
    fk.eps = 1e-6f;
    fk.rd = RD;
    fk.freqs = b.freqs;
    fk.quant = 1;
    fk.dst = b.mext;
    fk.dst_stride = HD;
    FinishRows fr2;
    for (int t = 0; t < T; ++t) {
        fr2.pos[t] = p.pos[t];
        fr2.dst[t] = p.dst[t];
    }
    if (fused && !c.mtp) {
        if (!kv_rows_runs(rr, kWinRows, HD, b.kvr, fk, s)) return false;
    } else {
        ring_to_ext_runs(rr, b.mext, kWinRows, HD, s);
        if (!finish_rows(b.kvr, T, HD, HD, fk, fr2, s)) return false;
        if (!c.mtp) ext_to_ring_runs(rr, b.mext, kWinRows, HD, s);
    }
    AttnRows ar;
    AttnCkv ck;
    for (int t = 0; t < T; ++t) {
        const MaRun& u = p.run[p.row_run[t]];
        ar.win0[t] = p.win0[t];
        ar.nwin[t] = p.nwin[t];
        ar.nsel[t] = c.mtp ? u.n : nsel[t];
        ck.ckv[t] = c.comp ? b.ckv[(size_t) p.row_run[t]] : nullptr;
    }
    const float scale = 1.0f / std::sqrt((float) HD);
    int nspans = 1;
    if (c.mtp) {
        IotaRows io;
        for (int t = 0; t < T; ++t) {
            const MaRun& u = p.run[p.row_run[t]];
            io.base[t] = u.e0 + kWinRows;
            io.n[t] = u.n;
        }
        iota_rows_at(b.selb, T, io, TS, s);
        sparse_attn(b.qb, b.mext, b.mext, b.selb, TS, ar, b.sink, H, HD, T, scale, b.ob, s, kKvBf16, 0, &b.scr7);
    } else {
        int cls[kMaRows];
        for (int k = 0; k < p.nrun; ++k) cls[k] = attn_few(p.run[k].n, TS, &b.scr7) ? (p.run[k].n == 1 ? 1 : 2) : 0;
        MaSpan sp[kMaRows];
        nspans = ma_spans(p, cls, b.scr16.max_t, sp);
        for (int i = 0; i < nspans; ++i) {
            const MaSpan& m = sp[i];
            AttnRows a;
            AttnCkv cc;
            for (int t = 0; t < m.n; ++t) {
                a.win0[t] = ar.win0[m.r0 + t];
                a.nwin[t] = ar.nwin[m.r0 + t];
                a.nsel[t] = ar.nsel[m.r0 + t];
                cc.ckv[t] = ck.ckv[m.r0 + t];
            }
            float* qm = b.qb + (size_t) m.r0 * H * HD;
            float* om = b.ob + (size_t) m.r0 * H * HD;
            int* sel = b.selb + (size_t) m.r0 * TS;
            if (m.cls == 0) sparse_attn(qm, b.mext, cc.ckv[0], sel, TS, a, b.sink, H, HD, m.n, scale, om, s, kKvFp4, 0, &b.scr7);
            else if (!sparse_attn_rows(qm, b.mext, cc, sel, TS, a, b.sink, H, HD, m.n, scale, om, s, m.cls == 1, &b.scr16))
                return false;
        }
    }
    Finish fo;
    fo.rd = RD;
    fo.vpp = H;
    fo.freqs = b.freqs;
    fo.inverse = 1;
    fo.quant = 1;
    FinishRows fp;
    for (int t = 0; t < T; ++t) fp.pos[t] = p.pos[t];
    if (!finish_rows(b.ob, T * H, HD, HD, fo, fp, s)) return false;
    if (spans_out != nullptr) *spans_out = nspans;
    return true;
}

// a case's random state: each conversation's ring (FP8 rows, the window's own rounding) and compressed rows (FP4), the
// queries, the KV rows, each row's selection
void fill(const Case& c, Bufs& b, std::mt19937& rng, int T, std::vector<int>& nsel) {
    const size_t rb = kv_row_bytes(kKvFp8, HD), cb = kv_row_bytes(kKvFp4, HD);
    for (size_t k = 0; k < c.lens.size(); ++k) {
        put(b.xs, rng, (size_t) NCK * HD, -3.0f, 3.0f);
        Finish fp;
        fp.quant = 1;
        fp.pdst = b.ring0[k];
        fp.pdst_stride = (long long) rb;
        finish(b.xs, kWinRows, HD, HD, fp, nullptr);
        fp.quant = 2;
        fp.pdst = b.ckv[k];
        fp.pdst_stride = (long long) cb;
        finish(b.xs, NCK, HD, HD, fp, nullptr);
        CK(cudaMemcpy(b.ringa[k], b.ring0[k], ring_bytes(), cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(b.ringb[k], b.ring0[k], ring_bytes(), cudaMemcpyDeviceToDevice));
    }
    put(b.q0, rng, (size_t) T * H * HD, -1.0f, 1.0f);
    put(b.kvr, rng, (size_t) T * HD, -2.0f, 2.0f);
    std::vector<int> sel((size_t) T * TS);
    nsel.assign((size_t) T, 0);
    for (int t = 0; t < T; ++t) {
        const int pick = (int) (rng() % 4);
        nsel[(size_t) t] = !c.comp ? 0 : pick == 0 ? 0 : pick == 1 ? TS : 1 + (int) (rng() % TS);
        for (int i = 0; i < TS; ++i) sel[(size_t) t * TS + i] = (int) (rng() % NCK);
    }
    CK(cudaMemcpy(b.sel0, sel.data(), sel.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(b.oa, 0, (size_t) kWin * H * HD * 4));
    CK(cudaMemset(b.ob, 0xff, (size_t) kWin * H * HD * 4));   // (any row the shared way leaves unwritten shows)
    CK(cudaMemset(b.baka, 0, (size_t) kWin * rb));
    CK(cudaMemset(b.bakb, 0, (size_t) kWin * rb));
    CK(cudaDeviceSynchronize());
}

int same(const char* what, const void* a, const void* b, size_t n) {
    if (std::memcmp(a, b, n) == 0) return 0;
    const uint8_t *x = (const uint8_t*) a, *y = (const uint8_t*) b;
    size_t i = 0;
    while (x[i] == y[i]) ++i;
    std::printf("    %s differs from byte %zu\n", what, i);
    return 1;
}

// Exercise the exact AR2 kernels on one GPU with a pre-published peer
// contribution. This tests the arithmetic, not cross-device progress.
int check_moe_post(cudaStream_t s) {
    constexpr int D = 5120, hc = 4, max_n = kWin * D;
    std::mt19937 rng(20261221);
    ArGroup ag;
    ag.nm = 2;
    ag.slots = 1;
    ag.stride = max_n;
    ag.data = dev<float>(2 * max_n);
    ag.pflags = dev<unsigned>(2 * kAr2Blocks * 16);
    auto* a = dev<float>(max_n);
    auto* b = dev<float>(max_n);
    auto* ra = dev<float>(max_n * hc);
    auto* rb = dev<float>(max_n * hc);
    auto* res = dev<float>(max_n * hc);
    auto* post = dev<float>(kWin * 8);
    auto* comb = dev<float>(kWin * 64);
    put(res, rng, max_n * hc, -3, 3);
    put(post, rng, kWin * 8, -1, 1);
    put(comb, rng, kWin * 64, -1, 1);
    // the other member's last possible piece of all-reduce 1 and of all-reduce 2, in every word
    const std::vector<unsigned> ready[2] = {std::vector<unsigned>(2 * kAr2Blocks * 16, (1u << 12) + 4095u),
                                            std::vector<unsigned>(2 * kAr2Blocks * 16, (2u << 12) + 4095u)};
    const auto arrived = [&](int seq) {
        return cudaMemcpyAsync(ag.pflags, ready[seq - 1].data(), ready[seq - 1].size() * sizeof(unsigned),
                               cudaMemcpyHostToDevice, s);
    };
    for (int wire : {1, 2}) for (int rank : {0, 1}) for (int rows = 1; rows <= kWin; ++rows) {
        const int n = rows * D;
        ag.ar2 = wire;
        float* peer = ag.data + (1 - rank) * ag.stride;
        if (wire == 1) put(peer, rng, n, -1, 1);
        else {
            std::vector<uint16_t> halfs(n);
            for (auto& h : halfs) h = (uint16_t) ((rng() & 0x83ff) | 0x3800);
            CK(cudaMemcpy(peer, halfs.data(), n * sizeof(uint16_t), cudaMemcpyHostToDevice));
        }
        put(a, rng, n, -2, 2);
        CK(cudaMemcpyAsync(b, a, n * sizeof(float), cudaMemcpyDeviceToDevice, s));
        CK(cudaMemsetAsync(rb, 0xa5, n * hc * sizeof(float), s));
        CK(arrived(1));
        allreduce(a, n, ag, rank, 1, nullptr, s);
        hc_post(a, res, post, comb, D, hc, rows, ra, s);
        HcPost hp{res, post, comb, D, hc, rb};
        CK(arrived(2));
        if (!allreduce_post(b, n, ag, rank, 2, nullptr, s, hp)) return 1;
        CK(cudaStreamSynchronize(s));
        if (same("AR2 sum", host(a, n).data(), host(b, n).data(), n * sizeof(float)) ||
            same("MoE residual", host(ra, n * hc).data(), host(rb, n * hc).data(), n * hc * sizeof(float))) {
            std::printf("wire=%d rank=%d rows=%d\n", wire, rank, rows);
            return 1;
        }
    }
    for (float* p : {ag.data, a, b, ra, rb, res, post, comb}) CK(cudaFree(p));
    CK(cudaFree(ag.pflags));
    std::puts("ok  AR2 and MoE residual, FP16/FP32, both ranks");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const bool time = argc > 1 && std::strcmp(argv[1], "--time") == 0;
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("device %s sm_%d%d\n", prop.name, prop.major, prop.minor);
    cudaStream_t s;
    CK(cudaStreamCreate(&s));   // (a blocking stream: after fill's work on the default one)
    if (check_moe_post(s)) return 1;
    const size_t rb = kv_row_bytes(kKvFp8, HD), cb = kv_row_bytes(kKvFp4, HD);
    Bufs b;
    b.q0 = dev<float>((size_t) kWin * H * HD);
    b.qa = dev<float>((size_t) kWin * H * HD);
    b.qb = dev<float>((size_t) kWin * H * HD);
    b.oa = dev<float>((size_t) kWin * H * HD);
    b.ob = dev<float>((size_t) kWin * H * HD);
    b.kvr = dev<float>((size_t) kWin * HD);
    b.kvw = dev<float>(HD);
    b.freqs = dev<float>(RD / 2);
    b.sink = dev<float>(H);
    b.xs = dev<float>((size_t) NCK * HD);
    b.sel0 = dev<int>((size_t) kWin * TS);
    b.sela = dev<int>((size_t) kWin * TS);
    b.selb = dev<int>((size_t) kWin * TS);
    b.ext = dev<uint16_t>((size_t) (kWinRows + kWin) * HD);
    b.mext = dev<uint16_t>((size_t) ma_rows_max(kWinRows) * HD);
    b.scr7.rows = dev<uint16_t>((size_t) kAttnScratchT * TS * HD);
    b.scr7.max_t = kAttnScratchT;
    b.scr7.cap = TS;
    b.scr16.rows = dev<uint16_t>((size_t) kWin * TS * HD);
    b.scr16.max_t = kWin;
    b.scr16.cap = TS;
    b.baka = dev<uint8_t>((size_t) kWin * rb);
    b.bakb = dev<uint8_t>((size_t) kWin * rb);
    for (int k = 0; k < kMaRows; ++k) {
        b.ring0.push_back(dev<uint8_t>(ring_bytes()));
        b.ringa.push_back(dev<uint8_t>(ring_bytes()));
        b.ringb.push_back(dev<uint8_t>(ring_bytes()));
        b.ckv.push_back(dev<uint8_t>((size_t) NCK * cb));
    }
    std::mt19937 rng(20261028);
    put(b.kvw, rng, HD, 0.5f, 1.5f);
    put(b.sink, rng, H, -1.0f, 1.0f);
    // Compare the one-CTA ring path with mode 4's original buffer and 16-way combine.
    sparse_v2_mode_set(4);
    sparse_v2_splits_set(16);
    put(b.q0, rng, H * HD, -1.0f, 1.0f);
    put(b.xs, rng, kWinRows * HD, -3.0f, 3.0f);
    Finish fp;
    fp.quant = 1, fp.pdst = b.ring0[0], fp.pdst_stride = rb;
    finish(b.xs, kWinRows, HD, HD, fp, s);
    for (long long pos : {1LL, 7LL, 15LL, 64LL, 65LL, 128LL, 524413LL, 524417LL}) {
        RingWin rw{};
        rw.ring[0] = b.ring0[0], rw.at[0] = pos % kWinRows, rw.n = kWinRows;
        ring_to_ext(rw.ring[0], b.ext, pos, kWinRows, HD, s);
        AttnRows ar{};
        ar.nwin[0] = pos < kWinRows ? (int) pos : kWinRows;
        ar.win0[0] = kWinRows - ar.nwin[0];
        for (int direct : {0, 1})
            sparse_attn(b.q0, b.ext, b.ckv[0], b.sel0, TS, ar, b.sink, H, HD, 1, .04f, direct ? b.ob : b.oa,
                        s, kKvFp4, 0, &b.scr7, nullptr, nullptr, true, direct ? &rw : nullptr);
        CK(cudaStreamSynchronize(s));
        if (same("SWA", host(b.oa, H * HD).data(), host(b.ob, H * HD).data(), H * HD * sizeof(float))) return 1;
    }
    sparse_v2_splits_set(0);
    sparse_v2_mode_set(0);
    {
        std::vector<float> f(RD / 2);
        for (int i = 0; i < RD / 2; ++i) f[(size_t) i] = std::pow(10000.0f, -2.0f * (float) i / (float) RD);
        CK(cudaMemcpy(b.freqs, f.data(), f.size() * 4, cudaMemcpyHostToDevice));
    }

    // Both producers start from identical FP32 input. Check every packed
    // byte and scale as well as the normalized rows used by the indexer.
    {
        constexpr int K = 1280;
        float* w = dev<float>(K);
        put(w, rng, K, .5f, 1.5f);
        int8_t* q = dev<int8_t>(2 * K * kWin);
        float* scales = dev<float>(2 * K * kWin / 32);
        for (int rows = 1; rows <= kWin; ++rows) {
            const int size = rows * K;
            put(b.qa, rng, size, -2, 2);
            CK(cudaMemset(b.qa, 0, 32 * sizeof(float)));
            CK(cudaMemcpy(b.qb, b.qa, size * sizeof(float), cudaMemcpyDeviceToDevice));
            for (int packed = 0; packed <= 1; ++packed) {
                Finish f;
                f.w = w;
                f.eps = 1e-6f;
                f.q8 = q + packed * size;
                f.q8d = scales + packed * size / 32;
                f.q8_planes = packed;
                finish(packed ? b.qb : b.qa, rows, K, K, f, s);
            }
            CK(cudaStreamSynchronize(s));
            const auto bytes = host(q, 2 * size);
            const auto ds = host(scales, 2 * size / 32);
            if (same("Q-B scales", ds.data(), ds.data() + size / 32, size / 32 * sizeof(float)) ||
                same("Q-B normalized", host(b.qa, size).data(), host(b.qb, size).data(), size * sizeof(float))) return 1;
            for (int r = 0; r < rows; ++r)
                for (int j = 0; j < K; ++j)
                    if (bytes[r * K + j] != bytes[size + r * K + q6r::x_index(K, j / 32, j % 32)]) {
                        std::fprintf(stderr, "Q-B packed byte mismatch at %d/%d\n", r, j);
                        return 1;
                    }
        }
        CK(cudaFree(w));
        CK(cudaFree(q));
        CK(cudaFree(scales));
    }
    std::vector<Case> cases = {
        {"decode 2", {1, 1}, {0, 300}},
        {"decode 4", {1, 1, 1, 1}, {5, 127, 128, 70000}},
        {"decode 8", std::vector<int>(8, 1), {1, 2, 64, 127, 129, 1000, 4096, 100000}},
        {"decode 16", std::vector<int>(16, 1), std::vector<long long>(16, 5000)},
        {"decode 4, no compressed rows", {1, 1, 1, 1}, {3, 130, 900, 20000}, false, false},
        {"verify 4 x 4", {4, 4, 4, 4}, {0, 125, 2000, 60000}, false, true, true},
        {"verify 6 + 5 + 5", {6, 5, 5}, {126, 128, 65535}, false, true, true},
        {"verify 3 + 6", {3, 6}, {0, 127}, false, true, true},
        {"verify 2 + 5 + 3", {2, 5, 3}, {126, 9, 777}, false, true, true},
        {"verify 9 + 1 (a long window alone)", {9, 1}, {120, 40}, false, true, true},
        {"verify 8 + 8 (both alone)", {8, 8}, {3000, 4}, false, true, true},
        {"verify 1 + 3 + 1 + 3", {1, 3, 1, 3}, {50, 51, 52, 53}, false, true, true},
        {"drafter 4 x 4", {4, 4, 4, 4}, {0, 60, 128, 9000}, true},
        {"drafter 3 + 3 + 3", {3, 3, 3}, {127, 2, 500}, true},
        {"drafter 2 x 8", std::vector<int>(8, 2), {1, 10, 100, 126, 127, 128, 129, 50000}, true},
    };
    int bad = 0;
    for (int rep = 0; rep < 2; ++rep)
        for (const Case& c : cases) {
            int T = 0;
            int rseq[kMaRows];
            int64_t rpos[kMaRows];
            for (size_t k = 0; k < c.lens.size(); ++k)
                for (int i = 0; i < c.lens[k]; ++i, ++T) {
                    rseq[T] = 7 + (int) k;
                    rpos[T] = c.p0[k] + i;
                }
            MaPlan p;
            if (!ma_plan(rseq, rpos, T, kWinRows, c.mtp, p)) {
                std::printf("FAIL %s: no plan\n", c.name.c_str());
                ++bad;
                continue;
            }
            std::vector<int> nsel;
            fill(c, b, rng, T, nsel);
            per_run(c, p, nsel.data(), b, rpos, s);
            int spans = 0;
            if (!shared(c, p, nsel.data(), b, rpos, s, &spans, rep == 1)) {
                std::printf("FAIL %s: a launch refused\n", c.name.c_str());
                ++bad;
                continue;
            }
            CK(cudaStreamSynchronize(s));
            CK(cudaGetLastError());
            int e = 0;
            const size_t nq = (size_t) T * H * HD;
            e += same("q (rotated)", host(b.qa, nq).data(), host(b.qb, nq).data(), nq * 4);
            e += same("the attention's output", host(b.oa, nq).data(), host(b.ob, nq).data(), nq * 4);
            for (int k = 0; k < p.nrun; ++k)
                e += same(("ring " + std::to_string(k)).c_str(), host(b.ringa[(size_t) k], ring_bytes()).data(),
                          host(b.ringb[(size_t) k], ring_bytes()).data(), ring_bytes());
            if (c.spec) e += same("the rings' backups", host(b.baka, (size_t) T * rb).data(), host(b.bakb, (size_t) T * rb).data(), (size_t) T * rb);
            std::printf("%s %s: %d rows, %d runs, %d attention launch%s\n", e ? "FAIL" : "ok  ", c.name.c_str(), T, p.nrun,
                        c.mtp ? 1 : spans, (c.mtp || spans == 1) ? "" : "es");
            bad += e != 0;
        }
    if (time) {   // a decode step's attention launches (q's rotation to the output's finish), N conversations
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        for (int N : {2, 4, 8, 16}) {
            Case c{"time", std::vector<int>((size_t) N, 1), std::vector<long long>((size_t) N, 20000)};
            int rseq[kMaRows];
            int64_t rpos[kMaRows];
            for (int t = 0; t < N; ++t) {
                rseq[t] = t;
                rpos[t] = 20000;
            }
            MaPlan p;
            ma_plan(rseq, rpos, N, kWinRows, false, p);
            std::vector<int> nsel;
            fill(c, b, rng, N, nsel);
            for (int t = 0; t < N; ++t) nsel[(size_t) t] = TS;
            float ms[3] = {};
            for (int way = 0; way < 3; ++way) {
                auto run = [&] {
                    if (!way) per_run(c, p, nsel.data(), b, rpos, s);
                    else if (!shared(c, p, nsel.data(), b, rpos, s, nullptr, way == 2)) std::exit(2);
                };
                for (int w = 0; w < 20; ++w) run();
                CK(cudaEventRecord(e0, s));
                const int it = 200;
                for (int w = 0; w < it; ++w) run();
                CK(cudaEventRecord(e1, s));
                CK(cudaEventSynchronize(e1));
                CK(cudaEventElapsedTime(&ms[way], e0, e1));
                ms[way] = ms[way] * 1000.0f / it;
            }
            std::printf("decode %2d conversations, separate %.1f us, shared %.1f us, shared with fused KV %.1f us\n",
                        N, ms[0], ms[1], ms[2]);
        }
    }
    std::printf(bad ? "ds4_multi_attn_test: %d cases FAILED\n" : "ds4_multi_attn_test: ok\n", bad);
    return bad ? 1 : 0;
}
