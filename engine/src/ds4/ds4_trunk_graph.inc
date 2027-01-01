// Included in Model::Impl, CUDA only. The head and copy-idle records
// stay outside the graph. The lane plan has already reserved its mailboxes.
int trunk_failures = 0;

bool trunk_want(int64_t p0, int T) {
    if (!trunk_graphs || !graphs_armed || trunk_failures >= 3 || (!graphs_step && !wplan.nrow) ||
        wplan.lane_cut || !wplan.async || wplan.vl || wplan.tp2_stream || wplan.draft_vram ||
        T < 1 || T > kWin || gpu_trace.active || trace_experts.active || trace_place.pending ||
        (graphs_max_win() && graphs_win_n >= (unsigned) graphs_max_win())) return false;
    if (wplan.nrow) {
        for (int t = 0; t < T; ++t) if (wplan.rpos[t] < kGraphFirstPos) return false;
    } else if (p0 < kGraphFirstPos) return false;
    if (!par || devs.size() != 2 || groups.size() != 1 || back_grp >= 0 ||
        groups[0].ar.ar2 <= 0 || !groups[0].ar.pflags || part_srv || rh_lead || rh_mir() ||
        dump_d || disk_skip_auto || !graphs_gate(true)) return false;
    for (auto& d : devs)
        if (!d.step_device || !d.step_host || window_peer(d, T * g.dim)) return false;
    for (int il = 0; il < g.nl; ++il) {
        auto& l = L[il];
        if (l.nm != 2 || l.grp || l.mtp || away(il) || l.lay.fmt != gg::kFmtMXFP4) return false;
    }
    return true;
}

// The row count, run boundaries, tuning generation and compressor shapes
// choose a candidate. All KV and mailbox pointers travel through journaled
// kernels, including compressor backups, never through cached memcpy nodes.
std::vector<uint64_t> trunk_shape(int64_t p0, int T) {
    std::vector<uint64_t> key{(uint64_t) live_tune_gen, (uint64_t) T, (uint64_t) wplan.nrow,
        (uint64_t) spec_win, (uint64_t) taps_local_valid.load(std::memory_order_relaxed),
        (uintptr_t) h_emb, (uintptr_t) h_eg, (uintptr_t) h_taps};
    for (const Dev& d : devs)
        key.insert(key.end(), {(uintptr_t) d.emb_rows, (uintptr_t) d.eg_rows, (uintptr_t) d.tap,
                               (uintptr_t) d.pre, (uintptr_t) d.f_pre, (uintptr_t) d.ao});
    for (int t = 0; t < T;) {
        const int start = t++;
        while (t < T && (!wplan.nrow || wplan.rseq[t] == wplan.rseq[start])) ++t;
        const int64_t p = wplan.nrow ? wplan.rpos[start] : p0;
        key.push_back(t - start);
        for (int il = 0; il < g.nl; ++il) {
            const int r = L[il].ratio;
            if (r > 1) key.push_back((p + t - start) / r - p / r);
        }
    }
    return key;
}

bool trunk_member(GraphMem& m, bool hit, int di, int64_t p0, int T, std::string& err) {
    Dev& d = devs[di];
    CK(cudaSetDevice(d.id));
    m.dev = di;
    m.updates = 0;
    m.jr.clear();
    graphs::StepWriter page{d.step_host, d.step_device};
    if (!hit) CK(cudaStreamBeginCapture(d.st, cudaStreamCaptureModeThreadLocal));
    graphs::t_nodes = hit ? nullptr : &m.node;
    graphs::t_journal = &m.jr;
    graphs::t_mode = hit ? graphs::Mode::kFill : graphs::Mode::kCapture;
    graphs::step = &page;
    const bool ok = run_dev(di, p0, T, wplan, err);
    graphs::step = nullptr;
    graphs::t_mode = graphs::Mode::kEager;
    graphs::t_journal = nullptr;
    graphs::t_nodes = nullptr;
    if (!hit) CK(cudaStreamEndCapture(d.st, &m.g));
    if (!ok || m.jr.bad || m.jr.e.empty() || !page.used) return false;
    if (hit) {
        if (!graphs_refill(m, m.jr, false, true)) return false;
    } else {
        m.cap = std::move(m.jr.e);
        m.capa = std::move(m.jr.a);
        if (!m.g || m.node.empty() || !graphs_match(m)) return false;
        CK(cudaGraphInstantiateWithFlags(&m.x, m.g, 0));
        CK(cudaGraphUpload(m.x, d.st));
        CK(cudaStreamSynchronize(d.st));
    }
    CK(cudaMemcpyAsync(d.step_device, d.step_host, page.used, cudaMemcpyHostToDevice, d.st));
    return true;
}

bool trunk_run(int64_t p0, int T, std::string& err) {
    ++graphs_win_n;
    wplan.multi_finish = wplan.front_side = wplan.eg_joint = false;
    wplan.eg_rows = T;
    // Drain both ranks before staging, including previous multi-step seeds
    // and a prior asynchronous upload on a rank whose peer refused.
    for (Dev& d : devs) {
        CK(cudaSetDevice(d.id));
        CK(cudaStreamSynchronize(d.st));
        if (d.st2) CK(cudaStreamSynchronize(d.st2));
        if (d.ev_seed) CK(cudaEventSynchronize(d.ev_seed));
    }
    for (auto& b : eg_win) if (b->live) eg_finish(*b);
    const auto key = trunk_shape(p0, T);
    GraphWin* w = nullptr;
    for (auto& b : gwins) if (b.trunk == key) w = &b;
    const bool hit = w != nullptr;
    if (!hit) {
        w = &new_graph();
        w->mem.resize(2);
        w->trunk = key;
    }
    GraphSnap::D before[2];
    for (int i = 0; i < 2; ++i) {
        auto& d = devs[i];
        before[i] = {d.ar_seq, d.eg_seq, d.head_seq, d.pf_tok, d.q_fin_n, d.q_fin_on, d.q_fin, d.h, d.h2};
    }
    const auto experts = st.experts;
    unsigned eg = 0;
    for (int il = 0; il < g.nl; ++il) eg += L[il].eg >= 0 && L[il].eg_sharded;
    bool ready[2]{};
    for (int i = 0; i < 2; ++i)
        workers[i]->submit([&, i] {
            std::string why;
            ready[i] = trunk_member(w->mem[i], hit, i, p0, T, why);
            if (!ready[i]) {
                (void) cudaGetLastError();
                if (graphs_debug()) std::fprintf(stderr, "ds4: trunk rank=%d hit=%d refused %s\n", i, hit, why.c_str());
            }
        });
    for (auto& wk : workers) wk->wait();
    bool ok = ready[0] && ready[1] && devs[0].ar_seq == devs[1].ar_seq && devs[0].eg_seq == devs[1].eg_seq;
    for (int i = 0; i < 2; ++i) {
        const auto& d = devs[i];
        const auto& b = before[i];
        ok = ok && d.ar_seq == b.ar_seq + 2u * g.nl && d.eg_seq == b.eg_seq + eg &&
             d.head_seq == b.head_seq && d.h == b.h && d.h2 == b.h2 && !d.q_fin_on;
    }
    auto& count = st.trunk[!!wplan.nrow];
    if (hit && lane_refuse) ok = false;   // same-state refusal test, before either rank launches
    if (!ok) {
        // No graph was launched. Drop both execs even on a partial refill.
        for (int i = 0; i < 2; ++i) {
            auto& d = devs[i];
            const auto& b = before[i];
            d.ar_seq = b.ar_seq;
            d.eg_seq = b.eg_seq;
            d.head_seq = b.head_seq;
            d.pf_tok = b.pf_tok;
            d.q_fin_n = b.q_fin_n;
            d.q_fin_on = b.q_fin_on;
            d.q_fin = b.q_fin;
            d.h = b.h;
            d.h2 = b.h2;
        }
        st.experts = experts;
        drop_graph(*w);
        ++count.fallback;
        if (!hit) ++trunk_failures;
        std::fprintf(stderr, "ds4: trunk_graph multi=%d fallback=%llu hit=%d capture_failures=%d\n",
                     !!wplan.nrow, count.fallback, hit, trunk_failures);
        return forward_par(p0, T, err);
    }
    trunk_failures = 0;
    w->used = ++graph_clock;
    wplan.win = ++win_seq;
    win_now.store(wplan.win, std::memory_order_release);
    // A dispatched peer may spin on us. Never retry eager or tear down
    // CUDA after a partial launch (same contract as split dispatch).
    for (int i = 0; i < 2; ++i)
        workers[i]->submit([&, i] {
            Dev& d = devs[i];
            std::string why;
            if (cudaSetDevice(d.id) != cudaSuccess || cudaGraphLaunch(w->mem[i].x, d.st) != cudaSuccess ||
                !head_rows_dev(i, T, why) ||
                (!idle_ev.empty() && cudaEventRecord(idle_ev[i], d.st) != cudaSuccess)) {
                std::fprintf(stderr, "ds4: trunk graph dispatch failed rank=%d %s\n", i, why.c_str());
                std::fflush(stderr);
                std::_Exit(kExitUnknown);
            }
            if (!idle_ev.empty()) idle_win[i].store(wplan.win, std::memory_order_release);
        });
    for (auto& wk : workers) wk->wait();
    graphs_launched += 2;
    if (hit) {
        ++count.replays;
        if (spec_win) ++count.verify_hits;
    } else ++count.captures;
    count.updates += w->mem[0].updates + w->mem[1].updates;
    if (graphs_debug() || count.replays <= 2 || (count.replays % 128 == 0 && hit))
        std::fprintf(stderr, "ds4: trunk_graph multi=%d T=%d captures=%llu replays=%llu verify_hits=%llu set_params=%llu fallback=%llu\n",
                     !!wplan.nrow, T, count.captures, count.replays, count.verify_hits, count.updates, count.fallback);
    return true;
}
