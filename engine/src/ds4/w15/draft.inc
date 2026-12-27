// Wave 15, the DSpark drafter: members of Model::Impl.
uint64_t draft_vram_steps = 0;

// Decide before reserving any sequence. A helper or a split expert can have a different table.
bool draft_resident_ok() const {
    if (!host_free_on || helper_n || rh_lead || g.n_mtp < 1) return false;
    bool partial = false;
    for (int i = 0; i < g.n_mtp; ++i) {
        const Layer& l = L[(size_t) (g.nl + i)];
        if (!l.mtp || l.nm != 1 || l.rh_tab || !l.vram_tab || l.n_exp > 1024 ||
            l.k_exp < 1 || l.k_exp > kPicks || l.n_vram < l.k_exp)
            return false;
        partial |= l.n_vram < l.n_exp;
    }
    return partial;
}

// Compare against the ordinary router with a host-masked bias, including ties and exactly k slots.
bool draft_mask_check(Dev& d, std::string& why) {
    check::OnDevice on(d.id);
    if (!on.ok) return why = "DSpark check device", false;
    using Ptr = unsigned long long;
    for (int T : {1, 5, 15, kWin}) {
        check::Twins t(d.st);
        const int n = T == kWin ? 1024 : 128, k = T == 1 ? 1 : T == 15 ? 3 : 6;
        auto hot = [&](int i) { return T == 5 ? i >= n - k : i % 3 == 2; };
        auto bias = [&](int i) { return hot(i) ? 0.0f : 1000.0f; };
        int j = 0;
        int tab = t.add<Ptr>(n, false, [&] { int i = j++; return hot(i) ? 1ull + i : 0ull; });
        j = 0;
        int src = t.add<float>(n, false, [&] { return bias(j++); });
        j = 0;
        int ref = t.add<float>(n, true, [&] { int i = j++; return hot(i) ? bias(i) : -INFINITY; });
        int logits = t.add<float>(T * 1024, false, [&] { return T == 5 ? 0.0f : t.noise(3.0f); });
        int ids = t.add<int>(T * kPicks, true, [] { return -1; });
        int w = t.floats(T * kPicks, 1.0f, true);
        int plan = t.add<Ptr>(T * kPicks, true, [] { return 0ull; });
        if (!t.ok()) return why = "DSpark route buffers", false;
        // Poison the checked side first so that a missing mask cannot pass.
        if (cudaMemcpyAsync(t.at<float>(ref, 1), t.at<float>(src, 1), n * sizeof(float),
                            cudaMemcpyDeviceToDevice, d.st) != cudaSuccess)
            return why = "DSpark bias copy", false;
        draft_mask_bias<<<1, 256, 0, d.st>>>(t.at<float>(src, 1), t.at<Ptr>(tab, 1), t.at<float>(ref, 1), n);
        for (int a = 0; a < 2; ++a)
            route_publish(t.at<float>(logits, a), t.at<float>(ref, a), n, k, T, 1.5f,
                          t.at<Ptr>(tab, a), nullptr, 0, t.at<int>(ids, a), t.at<float>(w, a), t.at<Ptr>(plan, a),
                          nullptr, 0, d.st);
        if (cudaGetLastError() != cudaSuccess || !t.same())
            return why = "DSpark resident picks, weights or plan on GPU " + std::to_string(d.id), false;
    }
    return true;
}

uint64_t draft_multi_positions = 0;

// Both shards on this device for the comparison. Check the slots before launching any waiting reader.
bool draft_multi_check(Dev& d, std::string& why) {
    check::OnDevice on(d.id);
    if (!on.ok) return why = "DSpark draw device", false;
    using List = maya::kernels::SpecList;
    constexpr int nm = 2, rows = 8, vn = 2049, stride = vn + 7, R = 256;
    constexpr unsigned seq = 19;
    for (int n : {2, 3}) {
        check::Twins t(d.st);
        MkDrawBatch a{};
        for (int u = 0; u < n; ++u) {
            a.row[u] = 1 + u * 3;
            a.token[u] = rows - 1 - u;
            a.embed[u] = (u + 2) % 3;
            a.list[u] = 2 * u;
            auto& p = a.params[u];
            p.seed = 123 + u;
            p.counter = (1ull << 34) + u;
            p.top_k = u == 0 ? 1 : u == 1 ? 64 : 20;
            p.temperature = 0.33f + u;
            p.min_p = u == 1 ? 0.01f : 0.0f;
        }
        int j = 0;
        int logits = t.add<float>(nm * rows * stride, false, [&] {
            return (j++ / stride) % rows == 4 ? -0.0f : t.noise(1.0f);
        });
        int slots = t.add<MkTopkSlot>(nm * rows, true, [] { return MkTopkSlot{}; });
        int bc = t.add<unsigned>(nm * rows * 4, true, [] { return 0u; });
        int lists = t.add<List>(rows, true, [] { return List{}; });
        int embed = t.add<uint16_t>(nm * vn * R, false, [&] { return (uint16_t) t.bits(); });
        int out = t.add<uint16_t>(nm * 3 * R, true, [] { return uint16_t{}; });
        int tok = t.add<int>(nm * rows, true, [] { return -1; });
        if (!t.ok()) return why = "DSpark draw buffers", false;
        for (int m = 0; m < nm; ++m) {
            const size_t base = (size_t) m * rows * stride;
            for (int u = 0; u < n; ++u)
                topk_share(t.at<float>(logits, 0) + base + a.row[u] * stride, vn, m * vn, a.params[u].top_k,
                           t.at<MkTopkSlot>(slots, 0) + a.row[u] * nm + m, seq, d.st);
            draft_topk_batch(a, n, t.at<float>(logits, 1) + base, stride, vn, m * vn,
                             t.at<MkTopkSlot>(slots, 1) + m, nm, seq, d.st);
        }
        if (cudaGetLastError() != cudaSuccess || !t.same()) return why = "DSpark top-k slots", false;
        for (int m = 0; m < nm; ++m) {
            for (int u = 0; u < n; ++u) {
                unsigned* b = t.at<unsigned>(bc, 0) + a.row[u] * nm * 4;
                int* id = t.at<int>(tok, 0) + m * rows + a.token[u];
                auto* er = t.at<uint16_t>(out, 0) + (m * 3 + a.embed[u]) * R;
                if (m == 0)
                    markov_sample_pick(t.at<MkTopkSlot>(slots, 0) + a.row[u] * nm, nm, seq, a.params[u],
                                       t.at<List>(lists, 0) + a.list[u], id, b, t.at<uint16_t>(embed, 0), er, R, d.st);
                else
                    markov_follow(b, seq, id, t.at<uint16_t>(embed, 0), er, R, d.st);
            }
            draft_draw_batch(a, n, m ? nullptr : t.at<MkTopkSlot>(slots, 1), nm, seq, t.at<List>(lists, 1),
                             t.at<int>(tok, 1) + m * rows, t.at<unsigned>(bc, 1), t.at<uint16_t>(embed, 1),
                             t.at<uint16_t>(out, 1) + m * 3 * R, R, d.st);
            if (cudaGetLastError() != cudaSuccess || !t.same())
                return why = "DSpark sample, proposal list, broadcast or embedding on GPU " + std::to_string(d.id), false;
        }
    }
    return true;
}

bool w15_check_draft(w15::Id id, int value, std::string& why) {
    if (id != w15::draft_vram && id != w15::draft_multi) return true;
    if (devs.empty()) return why = "no GPU", false;
    if (id == w15::draft_vram && !draft_resident_ok()) return why = "need partial single-GPU blocks with k resident experts", false;
    for (Dev& d : devs)
        if (!(id == w15::draft_multi ? draft_multi_check(d, why) : draft_mask_check(d, why))) return false;
    std::fprintf(stderr, "ds4: %s=%d verified on every GPU\n", w15::kDefs[id].key, value);
    return true;
}
void w15_applied_draft(w15::Id id, int value) {
    if (id == w15::draft_multi && !value) {
        std::fprintf(stderr, "ds4: draft_multi_positions=%llu\n", (unsigned long long) draft_multi_positions);
        draft_multi_positions = 0;
    }
    if (id == w15::draft_vram && !value) {
        std::fprintf(stderr, "ds4: draft_vram_steps=%llu\n", (unsigned long long) draft_vram_steps);
        draft_vram_steps = 0;
    }
}
