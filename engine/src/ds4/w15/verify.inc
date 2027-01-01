// Wave 15, verify lengths, copied suffixes, the sampler and the head: members of Model::Impl (included in its body, ds4_model.cu).
bool verify_short = false;
long long verify_lists = 0;
maya::kernels::HeadDrafts verify_ids{};

bool shortlist_ok() {
    if (!par || head_nm() != 2 || part_srv || part_link() || (graphs_env() && !trunk_graphs) ||
        dump_l || dump_h || dump_d || acc_dump || DS4_OPT15(CHECK) ||
        (fly_cfg().window && fly_cfg().topk > 64)) return false;
    int first, width;
    head_cols(2, 1, first, width);
    return first >= 256 && width >= 256 && first + width == g.vocab &&
           (size_t) g.dim * sizeof(float) >= sizeof(maya::kernels::HeadList);
}

void shortlist_ids(const int* tokens, int rows, const int* seq = nullptr) {
    for (int i = 0; i < rows; ++i)
        verify_ids.id[i] = i + 1 < rows && (!seq || seq[i] == seq[i + 1]) ? tokens[i + 1] : -1;
}

bool check_verify_head(cudaStream_t stream) {
    using namespace maya::kernels;
    constexpr int rows = 8, V = 8192, split = 3968;
    check::Twins twin(stream);
    int ix = 0;
    const int lg = twin.add<float>(rows * V, false, [&] {
        const int row = ix / V, v = ix++ % V;
        if (row == 0) return v % 2 ? -0.f : 0.f;
        if (row == 1) return v % 67 ? -1.f : 2.f;
        if (row == 2) return v == split ? 1.f : v % 2 ? -INFINITY : NAN;
        if (row == 3) return v == V - 1 ? INFINITY : float(v % 137);
        if (row == 4) return v % 3 ? 0x1p-140f : -0x1p-140f;
        return twin.noise(1.f);
    });
    const int lists = twin.add<HeadList>(2 * rows, false, [] { return HeadList{}; });
    const int picks = twin.add<int>(rows * 3, true, [] { return -1; });
    const int q = twin.add<SpecList>(rows, true, [] { return SpecList{}; });
    if (!twin.ok()) return false;
    HeadDrafts ids{};
    for (int t = 0; t < rows; ++t) ids.id[t] = t % 2 ? split : V - 1;
    auto* test = twin.at<float>(lg, 1);
    auto* left = twin.at<HeadList>(lists, 1);
    auto* right = left + rows;
    if (!head_shortlist(test, rows, V, 0, split, ids, left, stream) ||
        !head_shortlist(test + split, rows, V, split, V - split, ids, right, stream) ||
        !head_restore(test, rows, V, left, right, stream)) return false;
    for (int side : {0, 1}) {
        auto* l = twin.at<float>(lg, side);
        auto* y = twin.at<int>(picks, side);
        SamplerParams p;
        p.greedy = true;
        sample_tokens(l, rows, V, nullptr, 0, p, y, stream);
        p.greedy = false;
        p.top_k = 64;
        p.temperature = .85f;
        p.top_p = .91f;
        p.min_p = .01f;
        sample_draft(l, rows, V, p, twin.at<SpecList>(q, side), y + rows, stream);
        for (int t = 0; t < rows; ++t)
            fly_guard_gpu(l + t * V, V, ids.id[t], .85f, 8, .02f, y + 2 * rows + t, stream);
    }
    return twin.same();
}

maya::kernels::VerifyBatch verify_batch{};
long long verify_grids = 0;

bool check_verify_grid(cudaStream_t stream) {
    using namespace maya::kernels;
    constexpr int V = 4099, rows = 16;
    check::Twins twin(stream);
    int ix = 0;
    const int lg = twin.add<float>(rows * V, false, [&] {
        const int row = ix++ / V;
        return row == 1 ? 0.f : twin.noise(1.f);
    });
    const int hist = twin.add<int>(rows * 3, false, [&] { return int(twin.bits() % V); });
    const int draws = twin.add<int>(rows, false, [] { return 7; });
    const int q = twin.add<SpecList>(rows, false, [] {
        SpecList x{};
        x.n = 2; x.ids[0] = 7; x.ids[1] = 2;
        x.p[0] = .125; x.p[1] = .875;
        return x;
    });
    const int targets = twin.add<SpecList>(rows, true, [] { return SpecList{}; });
    const int out = twin.add<int>(rows, true, [] { return -1; });
    if (!twin.ok()) return false;
    for (int users : {2, 3}) {
        VerifyBatch b{};
        int base = 0;
        for (int i = 0; i < users; ++i) {
            const int n = i == 0 ? 8 : i == 1 ? 5 : 3;
            auto& r = b.run[i];
            r.base = base;
            r.drafts = i == 1 ? n : n - 1;
            r.q_rows = i < 2 ? 5 : 0;
            r.q = twin.at<SpecList>(q, 1) + (1 - i % 2) * 5;
            r.history_len = 3;
            r.history = twin.at<int>(hist, 1) + base * 3;
            r.p.penalty_last_n = 3;
            r.p.penalty_present = .2f;
            r.p.greedy = i == 2;
            r.p.seed = 71 + i;
            r.p.counter = (1ull << 37) + 99 * i;
            r.p.temperature = .8f + .2f * i;
            r.p.top_k = i ? 17 : 64;
            r.p.min_p = .015f;
            std::fill_n(b.owner + base, n, i);
            std::fill_n(b.draft + base, n, 7);
            auto* l = twin.at<float>(lg, 0) + base * V;
            auto* h = twin.at<int>(hist, 0) + base * 3;
            auto* d = twin.at<int>(draws, 0) + base;
            auto* y = twin.at<int>(out, 0) + base;
            auto* dist = twin.at<SpecList>(q, 0) + (1 - i % 2) * 5;
            // Compare whole QCAL lists including untouched bonus and greedy rows.
            const bool cal = users == 3 && !r.p.greedy;
            auto* target = cal ? twin.at<SpecList>(targets, 0) + base : nullptr;
            r.target = cal ? twin.at<SpecList>(targets, 1) + base : nullptr;
            if (r.p.greedy) sample_tokens(l, n, V, h, 3, r.p, y, stream);
            else if (r.drafts == n) sample_verify(l, n, V, r.p, dist, d, y, stream, h, 3, target);
            else sample_verify_window(l, n - 1, V, r.p, dist, r.q_rows, d, y, stream, h, 3, target);
            base += n;
        }
        if (!sample_verify_multi(twin.at<float>(lg, 1), base, V, b, twin.at<int>(out, 1), stream) ||
            !twin.same()) return false;
    }
    return true;
}

// Before a value's first use, no window running: false (and why) keeps the switch off.
bool w15_check_verify(w15::Id id, int value, std::string& why) {
    (void) value;
    if (id == w15::verify_multi || id == w15::verify_head) {
        for (auto& d : devs) {
            check::OnDevice on(d.id);
            const bool head = id == w15::verify_head;
            if (!on.ok || !(head ? check_verify_head(d.st) : check_verify_grid(d.st))) {
                why = std::string(head ? "sharded head or FLy guard" : "group sampler") +
                      " differs from reference on GPU " + std::to_string(d.id);
                return false;
            }
        }
    }
    if (id == w15::verify_adapt && !VerifyHistory::check_prefix()) {
        why = "per-request prefix, probe or censored acceptance mismatch";
        return false;
    }
    if (id == w15::verify_suffix && !check_group_suffix()) {
        why = "group continuation differs from solo lookup";
        return false;
    }
    if (id == w15::verify_conf && !LiveVerify::check()) {
        why = "confidence prefix or delayed row cost mismatch";
        return false;
    }
    return true;
}
// The switch has its new value (another file's setter, a cache to drop); no window running.
void w15_applied_verify(w15::Id id, int value) { (void) id, (void) value; }
