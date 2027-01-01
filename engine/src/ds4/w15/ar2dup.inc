// A prompt TP2 pair has no allreduce_dma. Reserve its two idle auxiliary
// streams and events for D2H and H2D, ar_s for the sums. No decode state.
struct Ar2Dup {
    static constexpr int rows = 128;
    static constexpr size_t piece = rows * 5120 * 2;
    static_assert(kArPieces >= 4);
    struct Rank {
        Chunk* c = nullptr;
        uint64_t next = 0, start = 0, sums = 0, slabs = 0;
        // Published with sent[j], protected from reuse by received[j].
        int begin[kArPieces]{}, end[kArPieces]{}, next_row = 0;
        std::atomic<uint64_t> sent[kArPieces]{}, received[kArPieces]{};
    } rank[2];
    uint8_t* host = nullptr;   // [sender][kArPieces][piece], each half on its reader's node
    int mode = 0, slots = 3;
    int timeout_ms = 30000;
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<bool> failed{false};

    void abort() {
        std::lock_guard<std::mutex> lock(mu);
        failed.store(true, std::memory_order_release);
        cv.notify_all();
    }
    void publish(std::atomic<uint64_t>& word, uint64_t k) {
        std::lock_guard<std::mutex> lock(mu);
        word.store(k, std::memory_order_release);
        cv.notify_one();
    }
    // A CUDA wait binds the most recent record, even if that's none. Wait
    // on the host for submission only. The copy engines wait for the data.
    bool queued(std::atomic<uint64_t>& word, uint64_t k, std::string& err) {
        auto ready = [&] { return word.load(std::memory_order_acquire) >= k || failed.load(std::memory_order_acquire); };
        for (int i = 0; i < 32 && !ready(); ++i) std::this_thread::yield();
        if (!ready()) {
            std::unique_lock<std::mutex> lock(mu);
            if (!cv.wait_for(lock, std::chrono::milliseconds(timeout_ms), ready)) {
                err = "ar2dup: timed out waiting for the peer to queue its event";
                return false;
            }
        }
        if (failed.load(std::memory_order_acquire)) return err = "ar2dup: peer failed", false;
        return true;
    }

    bool exchange(int m, cudaStream_t main, float* x, float* scratch, int T, int first, int count,
                  const HcPost& hp, std::string& err) {
#if defined(MAYA_USE_HIP)
        return err = "ar2dup requires CUDA", false;
#else
        Rank &a = rank[m], &b = rank[1 - m];
        if (first != a.next_row || count <= 0 || first < 0 || first > T || count > T - first)
            return err = "ar2dup: non-contiguous or invalid slab", false;
        a.next_row = first + count == T ? 0 : first + count;
        Chunk &c = *a.c, &peer = *b.c;
        const cudaStream_t out = c.ar_aux.s2, in = c.ar_aux2.s2;
        constexpr int width = 5120 / 4;
        auto* tx = (uint2*) scratch;
        auto* rx = tx + T * width;
        CK(ar2dup_pack(x + first * 4 * width, tx + first * width, count * width, main));
        CK(cudaEventRecord(c.ar_go, main));
        CK(cudaStreamWaitEvent(out, c.ar_go, 0));
        CK(cudaStreamWaitEvent(in, c.ar_go, 0));   // scratch may still hold the lane's rows
        for (int t = first; t < first + count; t += rows) {
            const uint64_t k = ++a.next;
            const int j = (int) ((k - 1) % slots);
            const int q0 = t * width, q1 = std::min(first + count, t + rows) * width;
            const size_t bytes = (size_t) (q1 - q0) * sizeof(uint2);
            // Reuse is also the acknowledgement of the previous wait on sent[j].
            // Conversely the peer cannot re-record received[j] before this wait.
            if (k > (uint64_t) slots) {
                if (!queued(b.received[j], k - slots, err)) return false;
                CK(cudaStreamWaitEvent(out, peer.ar_aux2.ev[j], 0));
            }
            CK(cudaMemcpyAsync(host + (m * kArPieces + j) * piece, tx + q0, bytes, cudaMemcpyDeviceToHost, out));
            CK(cudaEventRecord(c.ar_aux.ev[j], out));
            a.begin[j] = q0;
            a.end[j] = q1;
            publish(a.sent[j], k);
            if (!queued(b.sent[j], k, err)) return false;
            if (b.begin[j] != q0 || b.end[j] != q1) return err = "ar2dup: peer slab mismatch", false;
            CK(cudaStreamWaitEvent(in, peer.ar_aux.ev[j], 0));
            CK(cudaMemcpyAsync(rx + q0, host + ((1 - m) * kArPieces + j) * piece, bytes, cudaMemcpyHostToDevice, in));
            CK(cudaEventRecord(c.ar_aux2.ev[j], in));
            publish(a.received[j], k);
            CK(cudaStreamWaitEvent(c.ar_s, c.ar_aux2.ev[j], 0));
            CK(ar2dup_sum(x, tx, rx, q0, q1, m, hp, c.ar_s));
        }
        if (first + count == T) {
            CK(cudaEventRecord(c.ar_done, c.ar_s));
            CK(cudaStreamWaitEvent(main, c.ar_done, 0));
            CK(cudaStreamWaitEvent(main, c.ar_aux.ev[(a.next - 1) % slots], 0));
            ++a.sums;
        }
        return true;
#endif
    }

    void drain() {
        for (auto& side : rank) {
            Chunk& c = *side.c;
            for (auto s : {c.ar_aux.s2, c.ar_aux2.s2, c.ar_s}) (void) cudaStreamSynchronize(s);
        }
    }
};
std::vector<std::unique_ptr<Ar2Dup>> ar2dup;
bool ar2dup_broken = false;

bool ar2dup_pair(const Group& G) const {
    if (G.mem.size() != 2 || G.arb.nm != 2 || !G.arb.pflags || !G.arb.data || G.hred ||
        g.dim != 5120 || ar_p2p_requested()) return false;
#if defined(MAYA_USE_HIP) || defined(DS4_CUDA_PEER_AR)
    if (G.peer_arb_on) return false;
#endif
    for (int di : G.mem) {
        if ((size_t) di >= chunks.size() || !chunks[di]) return false;
        const Chunk& c = *chunks[di];
        if (!devs[di].st || !c.ar_go || !c.ar_done || !c.ar_s || !c.ar_aux.s2 || !c.ar_aux2.s2) return false;
        for (int j = 0; j < kArPieces; ++j)
            if (!c.ar_aux.ev[j] || !c.ar_aux2.ev[j]) return false;
    }
    return true;
}

#if !defined(MAYA_USE_HIP)
// One side of the check. Preload the reference's peer row and mark all its
// pieces ready. Even a failed peer launch cannot strand a polling CTA here.
bool ar2dup_trial(Ar2Dup& test, int m, int di, float* buf, int mode, std::string& err) {
    constexpr int D = 5120, words = 2 * kAr2Blocks * 16;
    const check::OnDevice on(devs[di].id);
    if (!on.ok) return err = "ar2dup check: no device", false;
    cudaStream_t s = devs[di].st;
    unsigned* flags = (unsigned*) buf;
    float* x = buf + words;
    // The short slabs stress every slot more than 100 times, with alternating skew.
    auto sample = [&](int T, int kind, int slab) -> bool {
        const int n = T * D;
        const size_t bytes = (size_t) n * 4;
        float* y = x + n;
        std::vector<float> input(n), ref(kind ? 5 * n : n), got(ref.size());
        auto seed = [&](int rank) {
            const float edge[][2] = {{0.f, -0.f}, {-0.f, -0.f}, {1.f, 0x1p-11f}, {65504.f, 65504.f},
                {-65504.f, 65504.f}, {0x1p-24f, -0x1p-25f}, {70000.f, -80000.f}, {1.00048828125f, -1.f},
                {INFINITY, -INFINITY}, {NAN, 1.f}, {-65504.f, -65504.f}};
            for (int i = 0; i < n; ++i)
                input[i] = (float) (int32_t) ((unsigned) i * 2654435761u + 123456789u * (rank + T)) * 0x1p-25f;
            for (size_t i = 0; i < sizeof(edge) / sizeof(edge[0]); ++i) input[i] = edge[i][rank];
        };
        ArGroup old;
        old.nm = 2, old.ar2 = 2, old.slots = 1, old.stride = n / 2, old.data = y, old.pflags = flags;
        seed(1 - m);
        CK(cudaMemcpyAsync(x, input.data(), bytes, cudaMemcpyHostToDevice, s));
        CK(ar2dup_pack(x, (uint2*) y + (1 - m) * (n / 4), n / 4, s));
        CK(cudaMemsetAsync(flags, 0xff, words * sizeof(unsigned), s));
        CK(cudaStreamSynchronize(s));
        seed(m);
        HcPost hp;
        std::vector<float> residual;
        if (kind) {
            float* h = y + n;
            hp = {h, h + 4 * n, h + 4 * n + T * 8, D, 4, kind == 1 ? h : h + 4 * n + T * 72};
            residual.resize(4 * n + T * 72);
            for (size_t i = 0; i < residual.size(); ++i) residual[i] = ((int) (i % 79) - 39) * 0.013f;
        }
        for (int side = 0; side < 2; ++side) {
            CK(cudaMemcpyAsync(x, input.data(), bytes, cudaMemcpyHostToDevice, s));
            if (kind) CK(cudaMemcpyAsync((void*) hp.res, residual.data(), residual.size() * 4, cudaMemcpyHostToDevice, s));
            if (!side) {
                // One slot suppresses ar2_one. 0xffffffff is this sequence's last possible piece.
                constexpr unsigned seq = 0xfffff;
                if (kind) {
                    if (!allreduce_post(x, n, old, m, seq, nullptr, s, hp)) return err = "ar2dup reference HC", false;
                } else allreduce(x, n, old, m, seq, nullptr, s);
                CK(cudaGetLastError());
            } else {
                CK(cudaMemsetAsync(y, 0xa5, bytes, s));
                if (kind == 2) CK(cudaMemsetAsync(hp.out, 0xa5, 4 * bytes, s));
                if ((T + kind) % 2 == m) std::this_thread::sleep_for(std::chrono::microseconds(19 + T % 47));
                for (int i = 0; i < T; i += slab)
                    if (!test.exchange(m, s, x, y, T, i, std::min(T - i, slab), hp, err)) return false;
            }
            float* dst = side ? got.data() : ref.data();
            CK(cudaMemcpyAsync(dst, x, bytes, cudaMemcpyDeviceToHost, s));
            if (kind) CK(cudaMemcpyAsync(dst + n, hp.out, 4 * bytes, cudaMemcpyDeviceToHost, s));
            CK(cudaStreamSynchronize(s));
        }
        if (std::memcmp(ref.data(), got.data(), ref.size() * 4)) {
            err = "ar2dup mismatch on rank " + std::to_string(m) + ", rows " + std::to_string(T) +
                  ", HC " + std::to_string(kind) + ", slots " + std::to_string(test.slots);
            return false;
        }
        return true;
    };
    if (!sample(405, 0, 1)) return false;
    // Boundaries around both the DMA piece and the attention slab, with
    // both HC destinations and a one-row tail after multiple ring wraps.
    if (mode == 2) {
        for (int kind : {0, 1, 2})
            for (int slab : {64, 127, 128, 129})
                if (!sample(2 * slab + 1, kind, slab)) return false;
    }
    if (test.slots != 3) return sample(257, 1, 257);
    for (int T : {1, 3, 6, 7, 12, 16, 37, 127, 128, 129, 255, 256, 257, 385, 1024, 2048})
        if (!sample(T, T > 385 ? 0 : T % 3, mode == 2 ? 193 : T)) return false;
    return sample(385, 1, mode == 2 ? 256 : 385) && sample(385, 2, 385);
}

bool ar2dup_check_pair(const Group& G, Ar2Dup& pair, int mode, std::string& err) {
    struct Buffers {
        int id[2]{};
        float* ptr[2]{};
        ~Buffers() {
            for (int i = 0; i < 2; ++i) if (ptr[i]) {
                const check::OnDevice on(id[i]);
                (void) cudaFree(ptr[i]);
            }
        }
    } mem;
    for (int m = 0; m < 2; ++m) {
        mem.id[m] = devs[G.mem[m]].id;
        const check::OnDevice on(mem.id[m]);
        if (!on.ok) return err = "ar2dup check: no device", false;
        CK(cudaMalloc(&mem.ptr[m], (2 * 2048 * 5120 + 2 * kAr2Blocks * 16) * sizeof(float)));
    }
    for (int slots : {2, 3, 4}) {
        Ar2Dup test;
        test.slots = slots;
        test.timeout_ms = 1000;
        test.host = pair.host;
        for (int m = 0; m < 2; ++m) test.rank[m].c = pair.rank[m].c;
        std::string errors[2];
        auto worker = [&](int m) {
            if (!ar2dup_trial(test, m, G.mem[m], mem.ptr[m], mode, errors[m])) test.abort();
        };
        std::thread other(worker, 1);
        worker(0);
        other.join();
        if (test.failed.load()) {
            test.drain();
            err = errors[0] + " " + errors[1];
            return false;
        }
    }
    return true;
}
#endif

bool w15_check_ar2dup(w15::Id id, int value, std::string& why) {
    if (id != w15::ar2dup_duplex) return true;
#if defined(MAYA_USE_HIP)
    return why = "ar2dup requires CUDA", false;
#else
    const double start = now_ms();
    ar2dup.resize(groups.size());
    int pairs = 0;
    for (size_t i = 0; i < groups.size(); ++i) {
        const Group& G = groups[i];
        if (!ar2dup_pair(G)) continue;
        auto& p = ar2dup[i];
        if (!p) {
            p = std::make_unique<Ar2Dup>();
            for (int m = 0; m < 2; ++m) p->rank[m].c = chunks[G.mem[m]].get();
        }
        if (!p->host) {
            const size_t half = kArPieces * Ar2Dup::piece;
            const bool near = near_map(G, p->host, half);
            if (!near && !hmap(p->host, 2 * half, why)) return false;
            std::fprintf(stderr, "ds4: ar2dup host ring near_map=%d\n", (int) near);
        }
        if (!ar2dup_check_pair(G, *p, value, why)) return false;
        ++pairs;
    }
    if (!pairs) return why = "no host-mapped CUDA TP2 prompt pair with AR2", false;
    std::fprintf(stderr, "ds4: ar2dup mode %d verified on %d pair(s) against ar2_kernel in %.1f ms\n",
                 value, pairs, now_ms() - start);
    return true;
#endif
}
void w15_applied_ar2dup(w15::Id, int) {}

// Both ranks decide before either worker starts, after any borrowing. XW
// restores the Tp-row layout before each subchunk's post.
void ar2dup_plan(int max_rows, int xw_rows) {
    const int mode = w15::get(w15::ar2dup_duplex);
    for (size_t i = 0; i < ar2dup.size(); ++i) {
        if (!ar2dup[i]) continue;
        Ar2Dup& p = *ar2dup[i];
        p.mode = 0;
        const Group& G = groups[i];
        if (!mode || w4.ar_slab || !ar2dup_pair(G) || (w4.pp_ar2 ? w4.pp_ar2 : G.arb.ar2) != 2) continue;
        bool room = true;
        for (int m = 0; m < 2; ++m) {
            auto& r = p.rank[m];
            room = room && r.c == chunks[G.mem[m]].get() && r.c->y && max_rows <= (xw_rows ? xw_rows : r.c->C);
            r.start = r.next;
            r.sums = r.slabs = 0;
        }
        if (room) p.mode = mode;
        else std::fprintf(stderr, "ds4: ar2dup group %zu: insufficient scratch, using AR2\n", i);
    }
}
void ar2dup_end() {
    for (auto& p : ar2dup) {
        if (!p || !p->mode) continue;
        auto& a = p->rank[0];
        auto& b = p->rank[1];
        if (p->failed.load() || a.next != b.next || a.next_row || b.next_row || a.sums != b.sums || a.slabs != b.slabs) {
            p->drain();
            ar2dup_broken = true;
        }
        if (pp_prof)
            std::fprintf(stderr, "ds4 pp_prof ar2dup mode=%d sums=%llu pieces=%llu attention_slabs=%llu\n",
                         p->mode, (unsigned long long) a.sums, (unsigned long long) (a.next - a.start),
                         (unsigned long long) a.slabs);
    }
}
