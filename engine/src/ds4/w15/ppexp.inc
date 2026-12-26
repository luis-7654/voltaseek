// Wave 15, the prompt's experts, their stream and its readers: members of Model::Impl (included in its body, ds4_model.cu).
static int ppexp_short_mode(int rows, int mode) { return rows >= 256 && rows < 768 ? mode : 0; }
static float ppexp_observe(float old, int rows, bool lane) {
    const float gpu = rows > 0 && !lane ? 1.f : 0.f;
    return old < 0 ? gpu : 0.5f * (old + gpu);
}
static double ppexp_score(double rows, float gpu) {
    return gpu < 0 ? rows : rows * (0.25 + 0.75 * gpu);
}
// Check the cache detour (including successive slot reuse) against direct H2D.
bool ppexp_cache_check(std::string& why) {
    if (devs.empty()) return why = "no prompt devices", false;
    for (Dev& d : devs) {
        const check::OnDevice on(d.id);
        if (!on.ok) return why = "no device", false;
        check::Twins t(d.st);
        constexpr size_t n = 65539;
        int slot = t.add<uint8_t>(n, false, [] { return (uint8_t) 0; });
        int dst = t.add<uint8_t>(2 * n, true, [] { return (uint8_t) 0; });
        if (!t.ok()) return why = "no PF test buffers", false;
        std::vector<uint8_t> data(2 * n);
        for (auto& x : data) x = (uint8_t) t.bits();
        for (int i = 0; i < 2; ++i) {
            const size_t bytes = n - i * 3, at = (size_t) i * n;
            if (cudaMemcpyAsync(t.at<uint8_t>(dst, 0) + at, data.data() + at, bytes, cudaMemcpyHostToDevice, d.st) != cudaSuccess ||
                cudaMemcpyAsync(t.at<uint8_t>(slot, 1), data.data() + at, bytes, cudaMemcpyHostToDevice, d.st) != cudaSuccess ||
                cudaMemcpyAsync(t.at<uint8_t>(dst, 1) + at, t.at<uint8_t>(slot, 1), bytes, cudaMemcpyDeviceToDevice, d.st) != cudaSuccess)
                return why = "PF transfer failed", false;
        }
        if (!t.same()) return why = "PF copy differs or CUDA error", false;
    }
    return true;
}
bool ppexp_lane_check(std::string& why) {
    if (devs.empty()) return why = "no prompt devices", false;
    for (Dev& d : devs) {
        const check::OnDevice on(d.id);
        if (!on.ok) return why = "no device", false;
        constexpr int D = 256, n = (kXRows + 1) * D, head = kXRows * D;
        std::vector<float> src(n);
        check::Twins t(d.st);
        for (float& x : src) x = t.noise(1);
        int x = t.floats(n, 0), acc = t.floats(n, 1, true);
        struct Side {
            cudaStream_t s = nullptr;
            cudaEvent_t ev = nullptr;
            ~Side() {
                if (s) cudaStreamSynchronize(s);
                if (ev) cudaEventDestroy(ev);
                if (s) cudaStreamDestroy(s);
            }
        } side;
        if (!t.ok() || cudaStreamCreateWithFlags(&side.s, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&side.ev, cudaEventDisableTiming) != cudaSuccess ||
            cudaStreamSynchronize(d.st) != cudaSuccess ||
            cudaMemcpyAsync(t.at<float>(x, 0), src.data(), n * 4, cudaMemcpyHostToDevice, d.st) != cudaSuccess ||
            cudaMemcpyAsync(t.at<float>(x, 1), src.data(), head * 4, cudaMemcpyHostToDevice, side.s) != cudaSuccess ||
            cudaEventRecord(side.ev, side.s) != cudaSuccess || cudaStreamWaitEvent(d.st, side.ev, 0) != cudaSuccess ||
            cudaMemcpyAsync(t.at<float>(x, 1) + head, src.data() + head, D * 4, cudaMemcpyHostToDevice, d.st) != cudaSuccess)
            return why = "lane upload test failed", false;
        add_rows_into(t.at<float>(acc, 0), nullptr, t.at<float>(x, 0), n, d.st);
        add_rows_into(t.at<float>(acc, 1), nullptr, t.at<float>(x, 1), head, d.st);
        add_rows_into(t.at<float>(acc, 1) + head, nullptr, t.at<float>(x, 1) + head, D, d.st);
        if (!t.same()) return why = "early lane add differs or CUDA error", false;
    }
    return true;
}
// Before a value's first use, no window running: false (and why) keeps the switch off.
bool w15_check_ppexp(w15::Id id, int value, std::string& why) {
    if (id == w15::ppexp_lane) return ppexp_lane_check(why);
    if (id == w15::ppexp_numa) {
        if (!copy_mode || NH < 2) return why = "no split RAM copies", false;
        bool tested = false;
        for (auto& c : chunks) if (c && c->io) {
            if (!c->io->reader_nodes(core_threads, NH)) return why = "reader affinity unavailable", false;
            uint8_t src[2][261], dst[2][261] = {};
            std::atomic<int> left{2};
            IoQueue::Job j[2];
            for (int k = 0; k < 2; ++k) {
                for (size_t i = 0; i < sizeof src[k]; ++i) src[k][i] = (uint8_t) (i + 17 * k);
                j[k].source_node = k, j[k].mem = src[k], j[k].dst = dst[k], j[k].len = sizeof src[k], j[k].left = &left;
            }
            c->io->push(j, 2);
            c->io->wait_left(left, true, 500);
            if (!c->io->reader_nodes(core_threads, 0) || std::memcmp(src, dst, sizeof src))
                return why = "reader affinity restore or copy", false;
            tested = true;
        }
        if (!tested) return why = "no prompt readers", false;
    }
    if (id == w15::ppexp_epoch) {
        uint8_t src[257], dst[257] = {};
        for (size_t i = 0; i < sizeof src; ++i) src[i] = (uint8_t) (i * 13 + 19);
        std::atomic<int> left{1};
        IoQueue q(2);
        IoQueue::Job j;
        j.mem = src, j.dst = dst, j.len = sizeof src, j.left = &left;
        const uint64_t seen = q.completion_epoch();
        q.push(&j, 1);
        q.wait_left(left, true, 500);
        q.wait_since(seen, 500);   // completion between the pump and the wait
        if (q.completion_epoch() == seen || std::memcmp(src, dst, sizeof src))
            return why = "reader completion or bytes", false;
    }
    if (id == w15::ppexp_short) {
        if (ppexp_short_mode(255, value) || ppexp_short_mode(768, value) ||
            ppexp_short_mode(256, value) != value || ppexp_short_mode(767, value) != value)
            return why = "short PF range", false;
        return ppexp_cache_check(why);
    }
    if (id == w15::ppexp_gpu) {
        const float h = ppexp_observe(-1, 8, false);
        if (ppexp_score(32, h) != 32 || ppexp_score(32, -1) != 32 ||
            ppexp_score(32, ppexp_observe(h, 8, true)) != 20 || ppexp_observe(-1, 0, false) != 0)
            return why = "GPU assignment history", false;
        return ppexp_cache_check(why);
    }
    if (id == w15::ppexp_native || id == w15::ppexp_x32 || id == w15::ppexp_early) {
        if (devs.empty()) return why = "no prompt devices", false;
        for (Dev& d : devs) {
            const bool ok = id == w15::ppexp_x32 ? gg::iq::ppexp_x32_check(d.id, d.st, why)
                                                : gg::iq::ppexp_check(d.id, d.st, why, id == w15::ppexp_early);
            if (!ok) return false;
        }
    }
    return true;
}
// The switch has its new value (another file's setter, a cache to drop); no window running.
void w15_applied_ppexp(w15::Id id, int value) {
    if (id == w15::ppexp_numa) {
        for (auto& c : chunks) if (c && c->io && !c->io->reader_nodes(core_threads, value ? NH : 0)) {
            for (auto& other : chunks) if (other && other->io) other->io->reader_nodes(core_threads, 0);
            w15::g_val[id].store(0, std::memory_order_relaxed);
            std::fprintf(stderr, "ds4 ppexp: reader affinity failed, using inherited masks\n");
            break;
        }
    }
    if (id == w15::ppexp_gpu || id == w15::ppexp_short)
        for (auto& c : chunks) if (c) {
            c->pf_gpu.clear();
            c->pf_short_hist.clear();
        }
}
