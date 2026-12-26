// src/ds4/ds4_iq_planes_check.cuh - MAYA_DS4_IQ_REPACK's check on a GPU before the first expert goes in: every kernel that
// reads planes (ds4_iq_planes.cuh's, the light and the tile sets') against the one for the GGUF's blocks, on random
// experts of a member's shapes, bit for bit.  Included inside ds4_iq.cu's anonymous namespace, after the kernels
// (ds4_cuda_cpu_test runs it on the CPU).

// kExp random experts, gate, up and down each at a multiple of 256 bytes: the GGUF's blocks, and the same in planes
template <int T, int R>
bool twin_experts(check::Twins& t, int E, int FF, size_t exps, size_t gb, size_t blob, std::vector<uint8_t>& raw,
                  std::vector<uint8_t>& planes) {
    const size_t gn = row_bytes_t<T>(E) * (size_t) FF, dn = row_bytes_t<T>(FF) * (size_t) E;
    raw.resize(exps * blob);
    for (uint8_t& b : raw) b = (uint8_t) t.bits();
    for (size_t e = 0; e < exps; ++e)   // (each block's d of an expert's size: 2^-11 to 2^-7)
        for (const auto& [at, n] : {std::pair{e * blob, gn}, std::pair{e * blob + gb, gn}, std::pair{e * blob + 2 * gb, dn}})
            for (size_t i = at; i < at + n; i += Ty<T>::B) raw[i + 1] = (uint8_t) ((raw[i + 1] & 0x8f) | 0x10);
    planes = raw;
    for (size_t e = 0; e < exps; ++e)
        if (!iqr::repack(R, planes.data() + e * blob, FF, E) || !iqr::repack(R, planes.data() + e * blob + gb, FF, E) ||
            !iqr::repack(R, planes.data() + e * blob + 2 * gb, E, FF))
            return false;
    return true;
}

template <int T, int R>
std::string planes_twins_t(cudaStream_t s, int FF) {
    constexpr int E = 5120, kExp = 2, W = 6, kEnt = 8 * W;   // (experts; window rows, 8 entries each)
    check::Twins t(s);
    const auto up256 = [](size_t v) { return (v + 255) / 256 * 256; };
    const size_t gb = up256(row_bytes_t<T>(E) * (size_t) FF), blob = 2 * gb + up256(row_bytes_t<T>(FF) * (size_t) E);
    std::vector<uint8_t> raw, planes;
    if (!twin_experts<T, R>(t, E, FF, kExp, gb, blob, raw, planes)) return "the layout refused";
    const auto bytes = [&](const std::vector<uint8_t>& v) {
        size_t i = 0;
        return t.add<uint8_t>(v.size(), false, [&] { return v[i++]; });
    };
    const int w[2] = {bytes(raw), bytes(planes)};
    const auto rnd8 = [&] { return (uint8_t) t.bits(); };
    const int xq = t.add<uint8_t>((size_t) W * E, false, rnd8), hq = t.add<uint8_t>((size_t) kEnt * FF, false, rnd8);
    const int xd = t.floats((size_t) W * E / 32, 0.01f), hd = t.floats((size_t) kEnt * FF / 32, 0.01f);
    // six gate/up slots (passes of 1, 2, 4 entries x kPass=1 and kPass=2) and three down slots
    const int h = t.floats((size_t) 6 * kEnt * FF, 0.0f, true), part = t.floats((size_t) 3 * kEnt * E, 0.0f, true);
    // (the ids below are no constants: cudafe++ 12.9 aborts where it copies a const int's initialiser with a lambda in it)
    int i = 0;
    int start = t.add<int>(kExp + 1, false, [&] { return std::array{0, 5, 7}[(size_t) i++]; });
    int ent = t.add<int>(7, false, [&] { return i++ * 7 % kEnt; }), count = t.add<int>(1, false, [&] { return (int) kExp; });
    if (!t.ok()) return "no memory for the check, or a call failed";
    int ptr[2];
    for (int k = 0; k < 2; ++k) {
        size_t e = 0;
        ptr[k] = t.add<unsigned long long>(kExp, false, [&] { return (unsigned long long) (uintptr_t) (t.at<uint8_t>(w[k], k) + e++ * blob); });
    }
    // a prompt's sets: an expert of 5 rows (light), one of 70 (tiles)
    constexpr int rows = 75;
    int bounds = t.add<int>(kExp + 1, false, [n = 0]() mutable { return std::array{0, 5, 75}[(size_t) n++]; });
    int idx = t.add<int>(rows, false, [&] { return (int) (t.bits() % 40u); }), xf = t.floats((size_t) 40 * E, 1.0f);
    const auto half = [&] { return (uint16_t) ((t.bits() & 0x87ffu) | 0x3000u); };
    const int xh = t.add<uint16_t>((size_t) 40 * E, false, half), hin = t.add<uint16_t>((size_t) rows * FF, false, half);
    int h16 = t.add<uint16_t>((size_t) 2 * rows * FF, true, [] { return (uint16_t) 0; }), y = t.floats((size_t) 2 * rows * E, 0.0f, true);
    int lq = t.add<uint8_t>((size_t) kExp * kLightRows * E, false, [] { return (uint8_t) 0; }), ld = t.floats((size_t) kExp * kLightRows * E / 32, 0.0f);
    if (!t.ok()) return "no memory for the check, or a call failed";
    for (int k = 0; k < 2; ++k) {
        Args a;
        a.tr[1] = gb, a.tr[2] = 2 * gb, a.n_embd = E, a.n_ff = FF, a.limit = 10.0f;
        a.xq = t.at<int8_t>(xq, k), a.xd = t.at<float>(xd, k), a.hq = t.at<int8_t>(hq, k), a.hd = t.at<float>(hd, k);
        a.grp_ptr = t.at<unsigned long long>(ptr[k], k), a.grp_start = t.at<int>(start, k), a.grp_ent = t.at<int>(ent, k);
        a.n_groups = t.at<int>(count, k), a.tg = a.td = k ? R : T;
        const int saved_gu_pass = g_iq_gu_pass.load(std::memory_order_relaxed);
        for (int j = 0; j < 3; ++j) {
            a.h = t.at<float>(h, k) + (size_t) j * kEnt * FF, a.part = t.at<float>(part, k) + (size_t) j * kEnt * E;
            if (k) {
                g_iq_gu_pass.store(0, std::memory_order_relaxed);
                const bool ok1 = launch_planes<true>(a, kExp, 1 << j, s) && launch_planes<false>(a, kExp, 1 << j, s);
                a.h = t.at<float>(h, k) + (size_t) (j + 3) * kEnt * FF;
                g_iq_gu_pass.store(1, std::memory_order_relaxed);
                const bool ok2 = launch_planes<true>(a, kExp, 1 << j, s);
                g_iq_gu_pass.store(saved_gu_pass, std::memory_order_relaxed);
                if (!ok1 || !ok2) return "a launch was refused";
                continue;
            }
            pdl_launch(gate_up_kernel<T, 4>, dim3(FF / 8, kExp), kThreads, 0, s, a, kExp);
            pdl_launch(down_kernel<T, 4>, dim3(E / 16, kExp), kThreads, 0, s, a, kExp);
            a.h = t.at<float>(h, k) + (size_t) (j + 3) * kEnt * FF;
            pdl_launch(gate_up_kernel<T, 4>, dim3(FF / 8, kExp), kThreads, 0, s, a, kExp);
        }
        SetArgs q;
        q.wbase = t.at<uint8_t>(w[k], k), q.stride = blob, q.tr[1] = gb, q.tr[2] = 2 * gb;
        q.bounds = t.at<int>(bounds, k), q.n_exp = kExp, q.n_embd = E, q.n_ff = FF, q.limit = 10.0f, q.xh_vec = 1;
        q.tg = q.td = k ? R : T, q.idx = t.at<int>(idx, k);
        const auto light = [&](auto raw_kernel, auto planes_kernel, int K, int N) {
            pdl_launch(light_q8_kernel, dim3((unsigned) (K / 256), (unsigned) (kExp * kLightRows)), kThreads, 0, s, q.xf, q.xf ? nullptr : q.xh,
                       q.idx, q.ldx, K, q.bounds, 0, t.at<int8_t>(lq, k), t.at<float>(ld, k));
            const dim3 grid((unsigned) (N / 8), kExp);
            const auto* lx = t.at<const int8_t>(lq, k);
            const auto* lxd = t.at<const float>(ld, k);
            if (k) pdl_launch(planes_kernel, grid, kThreads, 0, s, q, lx, lxd);
            else pdl_launch(raw_kernel, grid, kThreads, 0, s, q, lx, lxd);
        };
        const auto tiles = [&](auto raw_kernel, auto planes_kernel, int N) {
            const dim3 grid(2, (unsigned) (N / BN), kExp);
            if (k) pdl_launch(planes_kernel, grid, kThreads, 0, s, q);
            else pdl_launch(raw_kernel, grid, kThreads, 0, s, q);
        };
        // gate / up: F32 rows in, FP16 out; the tiles once in blocks of 64 rows and once of 128
        q.xf = t.at<float>(xf, k), q.xh = t.at<uint16_t>(xh, k), q.ldx = E, q.h = t.at<uint16_t>(h16, k), q.ldo = FF;
        light(light_kernel<T, 8, true>, light_kernel<R, 8, true>, E, FF);
        q.skip_le = kLightRows;
        tiles(set_tc_kernel<T, true>, set_tc_kernel<R, true>, FF);
        q.h += (size_t) rows * FF;
        tiles(set_tc_kernel<T, true, 0, 2>, set_tc_kernel<R, true, 0, 2>, FF);
        q.xf = nullptr, q.xh = t.at<uint16_t>(hin, k), q.ldx = FF, q.y = t.at<float>(y, k), q.ldo = E, q.skip_le = 0;
        light(light_kernel<T, 8, false>, light_kernel<R, 8, false>, FF, E);
        q.skip_le = kLightRows;
        tiles(set_tc_kernel<T, false>, set_tc_kernel<R, false>, E);
        q.y += (size_t) rows * E;
        tiles(set_tc_kernel<T, false, 0, 2>, set_tc_kernel<R, false, 0, 2>, E);
    }
    if (!t.same()) return t.ok() ? "other bits" : "a call failed";
    return {};
}
[[maybe_unused]] static bool planes_twins(int dev, cudaStream_t s, std::string& err) {
    const check::OnDevice on(dev);
    if (!on.ok) return err = "no device", false;
    const std::pair<const char*, std::string (*)(cudaStream_t, int)> all[] = {{"IQ1_S", planes_twins_t<kIQ1_S, kIQ1_SR>},
                                                                              {"IQ2_XXS", planes_twins_t<kIQ2_XXS, kIQ2_XXSR>},
                                                                              {"IQ2_XS", planes_twins_t<kIQ2_XS, kIQ2_XSR>},
                                                                              {"IQ2_S", planes_twins_t<kIQ2_S, kIQ2_SR>}};
    for (const auto& [name, run] : all)
        for (int ff : {768, 1024, 1280}) {   // (a member's shares of an expert's FFN: a third to a half and a bit)
            err = run(s, ff);
            if (!err.empty()) return err = "CUDA" + std::to_string(dev) + ", " + name + " of " + std::to_string(ff) + ": " + err, false;
        }
    return true;
}
// a switch's value for a scope
struct SwitchFor {
    std::atomic<int>& g;
    const int was;
    SwitchFor(std::atomic<int>& s, int v) : g(s), was(s.exchange(v, std::memory_order_relaxed)) {}
    ~SwitchFor() { g.store(was, std::memory_order_relaxed); }
};
// TLLX_LIVE_iq_lean's kernels: planes_twins with the switch on (against the kernels for the GGUF's blocks)
[[maybe_unused]] static bool planes_lean_twins(int dev, cudaStream_t s, std::string& err) {
    const SwitchFor lean(g_iq_lean, 1);
    return planes_twins(dev, s, err);
}
// TLLX_LIVE_pp_dec's: every one against what it replaces, on the same planes - the FP16 rows of a gate and an up and of a
// down, the tiles in blocks of 64 and of 128 rows, the busy experts' gather and SwiGLU.  A quarter of the blocks take a d
// whose products round among FP16's subnormals, some a d that overflows it
template <int T, int R, int E = 5120, int FF = 256>   // (some 35 MB on the GPU, freed at once)
std::string pp_dec_twins_t(cudaStream_t s) {
    constexpr int rows = 75;
    constexpr size_t kExp = 2;
    check::Twins t(s);
    const auto up256 = [](size_t v) { return (v + 255) / 256 * 256; };
    const size_t gb = up256(row_bytes_t<T>(E) * (size_t) FF), blob = 2 * gb + up256(row_bytes_t<T>(FF) * (size_t) E);
    std::vector<uint8_t> raw, planes;
    if (!twin_experts<T, R>(t, E, FF, kExp, gb, blob, raw, planes)) return "the layout refused";
    const auto odd_scales = [&](size_t from, size_t n) {   // (expert 1's, in the planes: D's halves alone)
        const int nb = E / 256;
        for (size_t g = from; g + (size_t) 8 * nb * Ty<T>::B <= from + n; g += (size_t) 8 * nb * Ty<T>::B)
            for (int i = 0; i < 8 * nb; ++i) {
                const size_t at = g + (size_t) iqr::d_at(R, nb) + 2 * (size_t) i;
                const uint32_t r = t.bits();
                if (r % 4 == 0) planes[at + 1] = (uint8_t) (r >> 8 & 0x83u);
                else if (r % 61 == 1) planes[at + 1] = (uint8_t) (0x78u | (r >> 8 & 0x83u));
            }
    };
    odd_scales(blob, row_bytes_t<T>(E) * (size_t) FF);
    size_t at = 0;
    // (no constants: planes_twins_t's note on cudafe++)
    int w = t.add<uint8_t>(planes.size(), false, [&] { return planes[at++]; });
    int gu16 = t.add<uint16_t>((size_t) 2 * kExp * FF * E, true, [] { return (uint16_t) 0; }),
        dn16 = t.add<uint16_t>((size_t) E * FF, true, [] { return (uint16_t) 0; });
    int n = 0;
    int bounds = t.add<int>(kExp + 1, false, [&] { return std::array{0, 70, rows}[(size_t) n++]; });
    int idx = t.add<int>(rows, false, [&] { return (int) (t.bits() % 40u); });
    const auto half = [&] { return (uint16_t) ((t.bits() & 0x87ffu) | 0x3000u); };
    const int xh = t.add<uint16_t>((size_t) 40 * E, false, half), hin = t.add<uint16_t>((size_t) rows * FF, false, half);
    int h16 = t.add<uint16_t>((size_t) 3 * rows * FF, true, [] { return (uint16_t) 0; }), y = t.floats((size_t) 2 * rows * E, 0.0f, true);
    int gat = t.add<uint16_t>((size_t) rows * E, true, [] { return (uint16_t) 0; }), gu = t.floats((size_t) rows * 2 * FF, 6.0f);
    if (!t.ok()) return "no memory for the check, or a call failed";
    for (int k = 0; k < 2; ++k) {
        const uint8_t* const b = t.at<uint8_t>(w, k);
        const auto rows_of = [&](const uint8_t* m, int K, int N, uint16_t* to) {
            pdl_launch(f16_rows_kernel<R>, grid_for((long long) N * (K / 8)), kThreads, 0, s, m, K, N, to, K);
        };
        uint16_t* const hs = t.at<uint16_t>(h16, k) + (size_t) 2 * rows * FF;
        for (size_t e = 0; e < kExp; ++e) {
            uint16_t* const to = t.at<uint16_t>(gu16, k) + 2 * e * FF * E;
            if (k) launch_rows_lean<R>(b + e * blob, b + e * blob + gb, E, FF, to, E, s);
            else rows_of(b + e * blob, E, FF, to), rows_of(b + e * blob + gb, E, FF, to + (size_t) FF * E);
        }
        if (k) {
            launch_rows_lean<R>(b + 2 * gb, nullptr, FF, E, t.at<uint16_t>(dn16, k), FF, s);
            launch_gather_rows(t.at<uint16_t>(xh, k), E, t.at<int>(idx, k), rows, E, t.at<uint16_t>(gat, k), s);
            launch_swiglu_rows(t.at<float>(gu, k), 2 * FF, rows, FF, 10.0f, hs, FF, s);
        } else {
            rows_of(b + 2 * gb, FF, E, t.at<uint16_t>(dn16, k));
            pdl_launch(gather_f16_kernel, grid_for((long long) rows * (E / 8)), kThreads, 0, s, t.at<uint16_t>(xh, k), E,
                       t.at<int>(idx, k), rows, E, t.at<uint16_t>(gat, k));
            pdl_launch(swiglu_f16_kernel, grid_for((long long) rows * FF), kThreads, 0, s, t.at<float>(gu, k), 2 * FF, rows, FF, 10.0f,
                       hs, FF);
        }
        SetArgs q;
        q.wbase = b, q.stride = blob, q.tr[1] = gb, q.tr[2] = 2 * gb;
        q.bounds = t.at<int>(bounds, k), q.n_exp = (int) kExp, q.n_embd = E, q.n_ff = FF, q.limit = 10.0f, q.xh_vec = 1;
        q.tg = q.td = R, q.idx = t.at<int>(idx, k);
        const auto tiles = [&](auto was, auto lean, unsigned gx, int N) {
            const dim3 grid(gx, (unsigned) (N / BN), (unsigned) kExp);
            if (k) pdl_launch(lean, grid, kThreads, 0, s, q);
            else pdl_launch(was, grid, kThreads, 0, s, q);
        };
        q.xh = t.at<uint16_t>(xh, k), q.ldx = E, q.h = t.at<uint16_t>(h16, k), q.ldo = FF;
        tiles(set_tc_kernel<R, true>, set_tc_kernel<R, true, 0, 1, true>, 2, FF);
        q.h += (size_t) rows * FF;
        tiles(set_tc_kernel<R, true, 0, 2>, set_tc_kernel<R, true, 0, 2, true>, 1, FF);
        q.xh = t.at<uint16_t>(hin, k), q.ldx = FF, q.y = t.at<float>(y, k), q.ldo = E;
        tiles(set_tc_kernel<R, false>, set_tc_kernel<R, false, 0, 1, true>, 2, E);
        q.y += (size_t) rows * E;
        tiles(set_tc_kernel<R, false, 0, 2>, set_tc_kernel<R, false, 0, 2, true>, 1, E);
    }
    if (!t.same()) return t.ok() ? "other bits" : "a call failed";
    return {};
}
[[maybe_unused]] static bool pp_dec_twins(int dev, cudaStream_t s, std::string& err) {
    const check::OnDevice on(dev);
    if (!on.ok) return err = "no device", false;
    const std::pair<const char*, std::string (*)(cudaStream_t)> all[] = {{"IQ1_S", pp_dec_twins_t<kIQ1_S, kIQ1_SR>},
                                                                         {"IQ2_XXS", pp_dec_twins_t<kIQ2_XXS, kIQ2_XXSR>},
                                                                         {"IQ2_XS", pp_dec_twins_t<kIQ2_XS, kIQ2_XSR>},
                                                                         {"IQ2_S", pp_dec_twins_t<kIQ2_S, kIQ2_SR>}};
    for (const auto& [name, run] : all) {
        err = run(s);
        if (!err.empty()) return err = "CUDA" + std::to_string(dev) + ", " + name + ": " + err, false;
    }
    return true;
}

// Just one output column tile per projection, with the full reduction dimension.
template <int T, bool X32 = false>
bool ppexp_tiles(cudaStream_t s, int ff, bool split = false) {
    constexpr int E = 5120, rows = 131;
    check::Twins t(s);
    const size_t gb = row_bytes_t<T>(E) * BN, db = row_bytes_t<T>(ff) * BN;
    size_t i = 0;
    int w = t.add<uint8_t>((split ? 2 : 1) * (2 * gb + db), false, [&] {
        const size_t at = i++;
        const uint32_t r = t.bits();
        if constexpr (iqr::packed(T)) return (uint8_t) ((r & 0x8fu) | 0x10u);
        if (at % Ty<T>::B != 1) return (uint8_t) r;
        // First rows cover subnormals and overflow. Other rows have small finite scales.
        return (uint8_t) (at < gb / 8 ? (r & 0x83u) | (r & 4 ? 0x78u : 0u) : (r & 0x8fu) | 0x10u);
    });
    int bounds = t.add<int>(3, false, [split, j = 0]() mutable { return std::array{0, split ? 70 : rows, rows}[j++]; });
    int idx = t.add<int>(rows, false, [&] { return (int) (t.bits() % 17); });
    int x = t.add<uint16_t>(std::max(17 * E, rows * ff), false, [&] { return (uint16_t) ((t.bits() & 0x87ffu) | 0x3000u); });
    const auto zero = [] { return (uint16_t) 0; };
    int weights = t.add<uint16_t>(BN * E, true, zero), h = t.add<uint16_t>(2 * rows * BN, true, zero);
    int y = t.floats(2 * rows * BN, 0, true);
    if (!t.ok()) return false;
    for (int k = 0; k < 2; ++k) {
        SetArgs q;
        q.wbase = t.at<uint8_t>(w, k), q.tr[1] = gb, q.tr[2] = 2 * gb;
        q.bounds = t.at<int>(bounds, k), q.idx = t.at<int>(idx, k), q.n_exp = 1;
        q.n_embd = E, q.n_ff = ff, q.limit = 10.0f, q.xh_vec = 1, q.ldo = BN;
        q.xh = t.at<uint16_t>(x, k), q.ldx = E, q.h = t.at<uint16_t>(h, k);
        if (split) {
            q.stride = 2 * gb + db;
            q.n_exp = k ? 1 : 2;
            q.y = t.at<float>(y, k);
            for (int first = 0; first < 2; first += q.n_exp) {
                q.wbase = t.at<uint8_t>(w, k) + first * q.stride;
                q.bounds = t.at<int>(bounds, k) + first;
                q.ldx = E;
                pdl_launch(set_tc_kernel<T, true, 0, 2>, dim3(1, 1, q.n_exp), kThreads, 0, s, q);
                q.ldx = ff;
                pdl_launch(set_tc_kernel<T, false, 0, 2>, dim3(1, 1, q.n_exp), kThreads, 0, s, q);
            }
            continue;
        }
        if (k) launch_rows_lean<T>(q.wbase, nullptr, E, BN, t.at<uint16_t>(weights, k), E, s);
        else pdl_launch(f16_rows_kernel<T>, grid_for(BN * (E / 8)), kThreads, 0, s, q.wbase, E, BN, t.at<uint16_t>(weights, k), E);
        const auto run = [&](auto old, auto next, int gx) {
            if (k) pdl_launch(next, dim3(gx), kThreads, 0, s, q);
            else pdl_launch(old, dim3(gx), kThreads, 0, s, q);
        };
        if constexpr (X32) {
            run(set_tc_kernel<T, true, 0, 2>, set_tc_kernel<T, true, 0, 2, false, 32>, 2);
            q.h += rows * BN;
            run(set_tc_kernel<T, true, 0, 2, true>, set_tc_kernel<T, true, 0, 2, true, 32>, 2);
            continue;
        }
        run(set_tc_kernel<T, true>, set_tc_kernel<T, true, 0, 1, true>, 3);
        q.h += rows * BN;
        run(set_tc_kernel<T, true, 0, 2>, set_tc_kernel<T, true, 0, 2, true>, 2);
        q.ldx = ff, q.y = t.at<float>(y, k);
        run(set_tc_kernel<T, false>, set_tc_kernel<T, false, 0, 1, true>, 3);
        q.y += rows * BN;
        run(set_tc_kernel<T, false, 0, 2>, set_tc_kernel<T, false, 0, 2, true>, 2);
    }
    return t.same();
}
