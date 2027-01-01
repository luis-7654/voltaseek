// Wave 15, the CPU lane's bands, packing and epilogue: members of Model::Impl (included in its body, ds4_model.cu).
static double lane_elapsed_us(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
}
// Before a value's first use, no window running: false (and why) keeps the switch off.
bool w15_check_lane(w15::Id id, int value, std::string& why) {
    if (value && id == w15::lane_q3x && !gg::lane_q3x_check()) {
        why = "q3x rows differ from ggml or AVX2/FMA unavailable";
        return false;
    }
    if (value && id == w15::lane_swiglu_avx2 && !gg::lane_swiglu_check()) {
        why = "AVX2/FMA unavailable or SwiGLU outside tolerance";
        return false;
    }
    if (value && id == w15::lane_l3_predec && !gg::l3_predec_init(NH, size_t(30) << 20, why)) return false;
    if (id == w15::lane_cost && !lane_cost_check()) {
        why = "IQ cost bands changed rows or completion counts";
        return false;
    }
    if (id == w15::lane_pack && !gg::lane_rows_check({true})) {
        why = "packed IQ rows differ or AVX2/FMA/F16C unavailable";
        return false;
    }
    if (id == w15::lane_single && !gg::lane_single_check()) {
        why = "single-pick Down differs from SUM";
        return false;
    }
    if (id == w15::lane_smt) {
        Pool pool(2);
        pool.set_shared({-1, 0}, true);
        int ref[37], got[37];
        for (int sum : {0, 10, 36}) {
            std::function<void(int)> job = [&](int j) { got[j] = j * j; };
            for (int i = 0; i < 37; ++i) ref[i] = i * i, got[i] = -1;
            pool.start(37, job, sum);
            pool.help();
            pool.wait();
            if (std::memcmp(ref, got, sizeof got)) {
                why = "SMT tail lost a ticket";
                return false;
            }
        }
    }
    if (id == w15::lane_stats) {
        ds4_iq_stats::Sample s{};
        ds4_iq_stats::Totals t;
        for (int n : {1, 2, 8, 8}) s.width(n);
        t.add({1, 4, 9, ds4_iq_stats::SUM});
        t.add({2, 3, 5, ds4_iq_stats::SUM});
        if (s.hist[1] != 1 || s.hist[2] != 1 || s.hist[8] != 2 || t.wait[ds4_iq_stats::SUM] != 4 ||
            t.work[ds4_iq_stats::SUM] != 7) {
            why = "IQ histogram or SUM accounting";
            return false;
        }
    }
    if (id == w15::lane_took) {
        const auto start = std::chrono::steady_clock::now();
        if (lane_elapsed_us(start, start + std::chrono::microseconds(123)) != 123.0) {
            why = "publication clock scale";
            return false;
        }
    }
    if (id == w15::lane_size && !gg::lane_size_check()) {
        why = "AVX2 unavailable or skip_size norms differ";
        return false;
    }
    if (id == w15::lane_lines && !gg::lane_rows_check({false, true})) {
        why = "IQ2 prefetch changed rows or AVX2/FMA/F16C unavailable";
        return false;
    }
    if (id == w15::lane_cold && !gg::lane_warm_rows()) {
        why = "IQ2 row checks failed or CPU unsupported";
        return false;
    }
    return true;
}
// The switch has its new value (another file's setter, a cache to drop); no window running.
void w15_applied_lane(w15::Id id, int value) {
    // The epilogue reads lane_swiglu_avx2 directly. Invalidate borrowed recodes
    // on mode changes, including re-enabling a previously checked value.
    if (id == w15::lane_l3_predec || (id == w15::lane_q3x && w15::get(w15::lane_l3_predec))) {
        if (id == w15::lane_l3_predec && !value) gg::l3_predec_report();
        gg::l3_predec_reset_gen(0, -1);
    }
    if (id == w15::lane_cold) gg::lane_poll_mode(value != 0);
    if (id == w15::lane_steal_fix) Pool::lane_steal_fix().store(value != 0 ? 1 : 0, std::memory_order_relaxed);
}
