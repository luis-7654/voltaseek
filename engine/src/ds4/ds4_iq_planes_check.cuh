// src/ds4/ds4_iq_planes_check.cuh - MAYA_DS4_IQ_REPACK's check on a GPU before the first expert goes in: every kernel that
// reads planes (ds4_iq_planes.cuh's, the light and the tile sets') against the one for the GGUF's blocks, on random
// experts of a member's shapes, bit for bit.  Included inside ds4_iq.cu's anonymous namespace, after the kernels
// (ds4_cuda_cpu_test runs it on the CPU).

template <int T, int R>
std::string planes_twins_t(cudaStream_t s) {
    constexpr int E = 5120, FF = 768, kExp = 2, W = 6, kEnt = 8 * W;   // (experts; window rows, 8 entries each)
    check::Twins t(s);
    const auto up256 = [](size_t v) { return (v + 255) / 256 * 256; };
    const size_t gn = row_bytes_t<T>(E) * (size_t) FF, dn = row_bytes_t<T>(FF) * (size_t) E, gb = up256(gn), blob = 2 * gb + up256(dn);
    std::vector<uint8_t> raw(kExp * blob), planes;
    for (uint8_t& b : raw) b = (uint8_t) t.bits();
    for (size_t e = 0; e < kExp; ++e)   // (each block's d of an expert's size: 2^-11 to 2^-7)
        for (const auto& [at, n] : {std::pair{e * blob, gn}, std::pair{e * blob + gb, gn}, std::pair{e * blob + 2 * gb, dn}})
            for (size_t i = at; i < at + n; i += Ty<T>::B) raw[i + 1] = (uint8_t) ((raw[i + 1] & 0x8f) | 0x10);
    planes = raw;
    for (size_t e = 0; e < kExp; ++e)
        if (!iqr::repack(R, planes.data() + e * blob, FF, E) || !iqr::repack(R, planes.data() + e * blob + gb, FF, E) ||
            !iqr::repack(R, planes.data() + e * blob + 2 * gb, E, FF))
            return "the layout refused";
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
    err = on.ok ? planes_twins_t<kIQ1_S, kIQ1_SR>(s) : "no device";
    if (!err.empty()) return err = "CUDA" + std::to_string(dev) + ", IQ1_S: " + err, false;
    err = planes_twins_t<kIQ2_XXS, kIQ2_XXSR>(s);
    if (!err.empty()) return err = "CUDA" + std::to_string(dev) + ", IQ2_XXS: " + err, false;
    err = planes_twins_t<kIQ2_XS, kIQ2_XSR>(s);
    if (!err.empty()) return err = "CUDA" + std::to_string(dev) + ", IQ2_XS: " + err, false;
    err = planes_twins_t<kIQ2_S, kIQ2_SR>(s);
    if (!err.empty()) return err = "CUDA" + std::to_string(dev) + ", IQ2_S: " + err, false;
    return true;
}
