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
// Before a value's first use, no window running: false (and why) keeps the switch off.
bool w15_check_ppexp(w15::Id id, int value, std::string& why) {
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
    if (id == w15::ppexp_native) {
        if (devs.empty()) return why = "no prompt devices", false;
        for (Dev& d : devs)
            if (!gg::iq::ppexp_check(d.id, d.st, why)) return false;
    }
    return true;
}
// The switch has its new value (another file's setter, a cache to drop); no window running.
void w15_applied_ppexp(w15::Id id, int value) {
    (void) value;
    if (id == w15::ppexp_gpu || id == w15::ppexp_short)
        for (auto& c : chunks) if (c) {
            c->pf_gpu.clear();
            c->pf_short_hist.clear();
        }
}
