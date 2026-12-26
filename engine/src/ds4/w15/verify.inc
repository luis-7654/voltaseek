// Wave 15, verify lengths, copied suffixes, the sampler and the head: members of Model::Impl (included in its body, ds4_model.cu).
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
            if (r.p.greedy) sample_tokens(l, n, V, h, 3, r.p, y, stream);
            else if (r.drafts == n) sample_verify(l, n, V, r.p, dist, d, y, stream, h, 3);
            else sample_verify_window(l, n - 1, V, r.p, dist, r.q_rows, d, y, stream, h, 3);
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
    if (id == w15::verify_multi) {
        for (auto& d : devs) {
            check::OnDevice on(d.id);
            if (!on.ok || !check_verify_grid(d.st)) {
                why = "group sampler differs from single-run picks on GPU " + std::to_string(d.id);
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
