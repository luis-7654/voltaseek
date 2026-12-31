// Reserve a bonus row per request before extending a single complete prefix.
// The proposal probabilities are already stored at their original offsets.
static int draft_winner(int n, int block, int win, const int* keep, const int* rooms, const float* products,
                        float min_cum = .65f) {
    int used = n, winner = -1;
    float best = min_cum;
    for (int c = 0; c < n; ++c) {
        used += keep[c];
        if (keep[c] == block && rooms[c] >= 2 * block + 1 && products[c] >= best)
            best = products[c], winner = c;
    }
    return used + block <= win ? winner : -1;
}

#ifndef DS4_DRAFT_POLICY_ONLY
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

// Isolated from the trunk trace. Read GPU times only after the normal pick
// sync. Keep up to three preceding seed calls (one per conversation).
struct DraftMarks {
    cudaEvent_t ev[2][12] = {};
    uint64_t pass = 0;
    int seeds = 0;
    bool stage = false, good = true;
    ~DraftMarks() {
        for (int di = 0; di < 2; ++di) {
            if (!ev[di][0]) continue;
            check::OnDevice on(di);
            if (on.ok) for (auto e : ev[di]) if (e) cudaEventDestroy(e);
        }
    }
    void mark(Dev& d, int index) {
        if (good && cudaEventRecord(ev[d.id][index], d.st) != cudaSuccess) good = false;
    }
    float ms(int di, int a) const {
        float v = 0;
        return cudaEventElapsedTime(&v, ev[di][a], ev[di][a + 1]) == cudaSuccess ? v : -1.0f;
    }
    void report(int users, int rows) {
        if (!good) {
            std::fprintf(stderr, "ds4: draft_marks event failure\n");
            return;
        }
        float seed[2] = {};
        for (int di = 0; di < 2; ++di) {
            check::OnDevice on(di);
            if (!on.ok) return;
            for (int i = 0; i < seeds; ++i) {
                float t = ms(di, 2 * i);
                if (t < 0) { seed[di] = -1; break; }
                seed[di] += t;
            }
        }
        float proj = 0;
        if (stage) {
            check::OnDevice on(1);
            if (!on.ok) return;
            proj = ms(1, 6);
        }
        std::fprintf(stderr, "ds4: draft_marks users=%d rows=%d seeds=%d seed0_ms=%.4f seed1_ms=%.4f "
                     "stage1_ms=%.4f blocks_xfer_ms=%.4f head_ms=%.4f markov_ms=%.4f\n",
                     users, rows, seeds, seed[0], seed[1], proj, ms(0, 8), ms(0, 9), ms(0, 10));
    }
} draft_marks;

void draft_mark_next() {
    draft_marks.stage = false;
    draft_marks.seeds = 0;
}
bool draft_measure(bool begin_pass = false) {
    const int every = w15::get(w15::draft_marks);
    if (!every) return false;
    const bool due = draft_marks.pass % every == 0;
    if (begin_pass) ++draft_marks.pass;
    return due;
}
bool draft_mark_check(std::string& why) {
    if (devs.size() != 2 || devs[0].id != 0 || devs[1].id != 1 || d_dev != 0 || head_dev != 0 ||
        !block_dev(0) || !block_dev(1)) return why = "need split DSpark with lead CUDA0", false;
    for (Dev& d : devs) {
        check::OnDevice on(d.id);
        if (!on.ok) return why = "DSpark timing device", false;
        check::Twins t(d.st);
        int src = t.floats(64, 1.f), dst = t.floats(64, 1.f, true);
        if (!t.ok()) return why = "DSpark timing scratch", false;
        for (auto& e : draft_marks.ev[d.id])
            if (!e && cudaEventCreate(&e) != cudaSuccess) return why = "DSpark event allocation", false;
        for (int side : {0, 1}) {
            if (side) draft_marks.mark(d, 0);
            if (cudaMemcpyAsync(t.at<float>(dst, side), t.at<float>(src, side), 64 * sizeof(float),
                                cudaMemcpyDeviceToDevice, d.st) != cudaSuccess) return why = "DSpark timing copy", false;
            if (side) draft_marks.mark(d, 1);
        }
        if (!draft_marks.good || !t.same() || draft_marks.ms(d.id, 0) < 0)
            return why = "DSpark timing or copy mismatch", false;
    }
    return true;
}

float* draft_stage = nullptr;   // pinned FP32 rows, owned by host_allocs
bool draft_single_proj = false;
uint64_t draft_seed_windows = 0;

bool draft_seed_early() {
    if (!w15::get(w15::draft_seed) || !taps_local_valid.load(std::memory_order_relaxed) ||
        !use_local_tap() || !par) return false;
    ++draft_seed_windows;
    return true;
}

// The head has already published its shard on st. Nothing overwrites ed between
// verification and seeding. Both the ring write and the H2D wait until acceptance.
bool draft_stage_rows(int row0, int n, std::string& err) {
    Dev& d = devs[1];
    CK(cudaSetDevice(d.id));
    const bool measure = draft_measure();
    if (measure) draft_marks.mark(d, 6);
    if (!draft_project(d, 1, row0, n, err)) return false;
    CK(cudaStreamWaitEvent(d.st, devs[0].ev_seed, 0));
    CK(cudaMemcpyAsync(draft_stage, d.ed, (size_t) n * g.dim * sizeof(float), cudaMemcpyDeviceToHost, d.st));
    CK(cudaEventRecord(d.ev_seed, d.st));
    if (measure) {
        draft_marks.mark(d, 7);
        draft_marks.stage = true;
    }
    return true;
}

// Use the real projections. The same input rows go through each GEMV width
// separately and as one window. Compare after normalization and across cards.
bool draft_seed_check(std::string& err) {
    if (devs.size() != 2 || devs[0].id != 0 || devs[1].id != 1 || head_dev != 0 || groups.size() != 1 ||
        !par || !pk.gguf || part_link() || part_srv || rh_lead || rh_only() || !block_dev(0) || !block_dev(1) ||
        g.dim != 5120 || g.d_targets.size() != 3)
        return err = "need TP2 with local DSpark blocks on CUDA0 and CUDA1", false;
    const int D = g.dim, K = (int) g.d_targets.size() * D;
    const size_t bytes = (size_t) kWin * D * sizeof(float);
    if (!draft_stage && !halloc(draft_stage, (size_t) kWin * kPicks * D, err)) return false;
    std::vector<float> back((size_t) kWin * D);
    // A previous prompt may still be reading draft_stage on CUDA0.
    {
        check::OnDevice on(devs[0].id);
        if (!on.ok) return err = "DSpark seed reader", false;
        CK(cudaStreamSynchronize(devs[0].st));
    }
    for (int di : {1, 0}) {
        Dev& d = devs[di];
        check::OnDevice on(d.id);
        if (!on.ok) return err = "DSpark seed device", false;
        CK(cudaStreamSynchronize(d.st));
        if (di || !draft_single_proj) {
            if ((d.d_proj.fmt != gg::kFmtQ8_0R && d.d_proj.fmt != gg::kFmtGG) || d.d_proj.k != K || d.d_proj.n != D ||
                !d.d_proj_norm || !d.d_taps || !d.ev_seed)
                return err = "need Q8_0_R or GG main_proj, local taps and seed events", false;
            check::Twins t(d.st);
            int x = t.floats((size_t) kWin * K, 0.125f);
            int y = t.floats((size_t) kWin * D, 1.0f, true);
            if (!t.ok()) return err = "DSpark seed buffers", false;
            auto run = [&](int side, int first, int n) {
                float* dst = t.at<float>(y, side) + (size_t) first * D;
                if (!mv(d, {job(d.d_proj, t.at<float>(x, side) + (size_t) first * K, dst, n, K, D)}, err)) return false;
                Finish f;
                f.w = d.d_proj_norm;
                f.eps = g.eps;
                finish(dst, n, D, D, f, d.st);
                return true;
            };
            // Cover every reference row, including the tail of wide verify windows.
            // Retain the single-row and power-of-two GEMV checks in each tile.
            for (int base = 0; base < kWin; base += 16) {
                int first = base;
                for (int width : {1, 2, 4, 8, 1}) {
                    if (first >= kWin) break;
                    const int count = std::min(width, kWin - first);
                    if (!run(0, first, count)) return false;
                    first += count;
                }
            }
            if (!run(1, 0, kWin)) return false;
            if (cudaGetLastError() != cudaSuccess || !t.same()) return err = "DSpark projection width mismatch", false;
            CK(cudaMemcpyAsync(di ? draft_stage : back.data(), t.at<float>(y, 1), bytes, cudaMemcpyDeviceToHost, d.st));
            CK(cudaStreamSynchronize(d.st));
            if (!di && std::memcmp(back.data(), draft_stage, bytes)) return err = "DSpark projection GPU mismatch", false;
        }
    }
    check::OnDevice on(devs[0].id);
    if (!on.ok) return err = "DSpark seed destination", false;
    Dev& d = devs[0];
    CK(cudaMemcpyAsync(d.ed, draft_stage, bytes, cudaMemcpyHostToDevice, d.st));
    CK(cudaMemcpyAsync(back.data(), d.ed, bytes, cudaMemcpyDeviceToHost, d.st));
    CK(cudaStreamSynchronize(d.st));
    if (std::memcmp(back.data(), draft_stage, bytes)) return err = "DSpark projection transfer mismatch", false;
    return true;
}

// Start only. Keep both copies until the byte comparison, then return GPU 0's
// allocation before expert placement. Non-verify paths can still seed on demand.
bool draft_release_projection(std::string& err) {
    for (Dev& d : devs) {
        CK(cudaSetDevice(d.id));
        CK(cudaDeviceSynchronize());   // weight uploads on the default stream
    }
    if (!draft_seed_check(err)) return false;
    Dev& d = devs[0];
    CK(cudaSetDevice(d.id));
    const size_t proj_bytes = d.d_proj.ld > 0 ? align256((size_t) d.d_proj.n * (size_t) d.d_proj.ld) : mat_bytes("mtp.0.main_proj");
    const size_t bytes = proj_bytes + align256((size_t) g.dim * sizeof(float));
    for (const void* ptr : {d.d_proj.raw, (const void*) d.d_proj_norm}) {
        auto it = std::find(d.allocs.begin(), d.allocs.end(), ptr);
        if (it == d.allocs.end()) return err = "DSpark projection ownership", false;
        CK(cudaFree(*it));
        d.allocs.erase(it);
    }
    d.weights = d.weights >= bytes ? d.weights - bytes : 0;
    d.d_proj = {};
    d.d_proj_norm = nullptr;
    draft_single_proj = true;
    std::fprintf(stderr, "ds4: DS4_DRAFT_SEED_GPU1=1 verified, released %zu bytes on CUDA0\n", bytes);
    return true;
}

#if defined(DS4_DRAFT_CONDITIONAL)
int* draft_active = nullptr;                // pinned UVA, one write per row, stream-ordered across ranks
DraftPreconfDyn* h_preconf_dyn = nullptr;   // pinned host mirror for cached draft_preconf graphs, owned by host_allocs
struct DraftStage {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaGraphNode_t last = nullptr;
    int device = -1;
    // Explicit empty ctor (not `= default`): avoids EDG/cudafe++ C++20 flushing Model::Impl NSDMIs early.
    DraftStage() noexcept {}
    DraftStage(const DraftStage&) = delete;
    DraftStage& operator=(const DraftStage&) = delete;
    DraftStage(DraftStage&& o) noexcept : graph(o.graph), exec(o.exec), last(o.last), device(o.device) {
        o.graph = nullptr;
        o.exec = nullptr;
        o.last = nullptr;
        o.device = -1;
    }
    DraftStage& operator=(DraftStage&& o) noexcept {
        if (this != &o) {
            reset();
            graph = o.graph;
            exec = o.exec;
            last = o.last;
            device = o.device;
            o.graph = nullptr;
            o.exec = nullptr;
            o.last = nullptr;
            o.device = -1;
        }
        return *this;
    }
    void reset() noexcept {
        if (!graph && !exec) return;
        check::OnDevice on(device);
        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
        graph = nullptr;
        exec = nullptr;
        last = nullptr;
        device = -1;
    }
    ~DraftStage() { reset(); }
    // Serialize the per-slot bodies: the ordinary kernels share temporary
    // storage and perform a two-rank rendezvous in request order.
    template<class Body>
    bool add(cudaStream_t s, const int* active, Body body, std::string& err) {
        if (!graph) {
            CK(cudaGetDevice(&device));
            CK(cudaGraphCreate(&graph, 0));
        }
        cudaGraphConditionalHandle h;
        CK(cudaGraphConditionalHandleCreate(&h, graph, 0, 0));
        void* args[] = {&h, &active};
        cudaKernelNodeParams pred{};
        pred.func = (void*) draft_condition_kernel;
        pred.gridDim = pred.blockDim = dim3(1);
        pred.kernelParams = args;
        cudaGraphNode_t test;
        CK(cudaGraphAddKernelNode(&test, graph, last ? &last : nullptr, last ? 1 : 0, &pred));
        cudaGraphNodeParams node{};
        node.type = cudaGraphNodeTypeConditional;
        node.conditional.handle = h;
        node.conditional.type = cudaGraphCondTypeIf;
        node.conditional.size = 1;
        CK(cudaGraphAddNode(&last, graph, &test, 1, &node));
        CK(cudaStreamBeginCaptureToGraph(s, node.conditional.phGraph_out[0], nullptr, nullptr, 0,
                                         cudaStreamCaptureModeRelaxed));
        const bool ok = body();
        cudaGraph_t captured = nullptr;
        CK(cudaStreamEndCapture(s, &captured));
        return ok;
    }
};
struct DraftPreconfEntry {
    DraftStage stages[2][ConfVerify::width];
};
DraftPreconfCache<DraftPreconfEntry, 6> draft_preconf_cache;

bool draft_preconf_dyn_check(Dev& d, std::string& why) {
    check::OnDevice on(d.id);
    if (!on.ok) return why = "DSpark preconf dyn device", false;
    using List = maya::kernels::SpecList;
    constexpr int nm = 2, vn = 2049, R = 256;
    constexpr unsigned seq = 29u;
    for (int fast : {0, 1}) {
        check::Twins t(d.st);
        MarkSampleParams mp{};
        mp.seed = 456u;
        mp.counter = (1ull << 33) + 7u;
        mp.top_k = fast ? 64 : 20;
        mp.top_p = 0.95f;
        mp.min_p = 0.01f;
        mp.temperature = 0.65f;
        mp.min_keep = 1;
        DraftPreconfDyn dyn_val{};
        dyn_val.seq = seq;
        dyn_val.mp[1][2] = mp;
        int dyn = t.add<DraftPreconfDyn>(1, false, [&] { return dyn_val; });
        int logits = t.add<float>(nm * vn, false, [&] { return t.noise(1.5f); });
        int gslots = t.add<unsigned>(nm * 4, true, [] { return 0u; });
        int tslots = t.add<MkTopkSlot>(nm, true, [] { return MkTopkSlot{}; });
        int bcast = t.add<unsigned>(nm * 4, true, [] { return 0u; });
        int scr = t.add<uint64_t>(16 * kMkTopkMax, false, [] { return 0ull; });
        int lists = t.add<List>(1, true, [] { return List{}; });
        int embed = t.add<uint16_t>(nm * vn * R, false, [&] { return (uint16_t) t.bits(); });
        int erow_g = t.add<uint16_t>(R, true, [] { return uint16_t{}; });
        int erow_s = t.add<uint16_t>(R, true, [] { return uint16_t{}; });
        int erow_f = t.add<uint16_t>(R, true, [] { return uint16_t{}; });
        int tok_g = t.add<int>(1, true, [] { return -1; });
        int tok_s = t.add<int>(1, true, [] { return -1; });
        int tok_f = t.add<int>(1, true, [] { return -1; });
        if (!t.ok()) return why = "DSpark preconf dyn buffers", false;
        const auto* d_dyn = t.at<DraftPreconfDyn>(dyn, 1);
        for (int m = 0; m < nm; ++m) {
            argmax_share(t.at<float>(logits, 0) + (size_t) m * vn, vn, m * vn, t.at<unsigned>(gslots, 0) + m * 4,
                         seq, d.st);
            argmax_share_dyn(t.at<float>(logits, 1) + (size_t) m * vn, vn, m * vn, t.at<unsigned>(gslots, 1) + m * 4,
                             &d_dyn->seq, d.st);
            topk_share(t.at<float>(logits, 0) + (size_t) m * vn, vn, m * vn, mp.top_k, t.at<MkTopkSlot>(tslots, 0) + m,
                       seq, d.st, fast ? t.at<uint64_t>(scr, 0) : nullptr);
            topk_share_dyn(t.at<float>(logits, 1) + (size_t) m * vn, vn, m * vn, mp.top_k,
                           t.at<MkTopkSlot>(tslots, 1) + m, &d_dyn->seq, d.st, fast ? t.at<uint64_t>(scr, 1) : nullptr);
        }
        markov_pick(t.at<unsigned>(gslots, 0), nm, seq, t.at<int>(tok_g, 0), t.at<uint16_t>(embed, 0),
                    t.at<uint16_t>(erow_g, 0), R, d.st);
        markov_pick_dyn(t.at<unsigned>(gslots, 1), nm, &d_dyn->seq, t.at<int>(tok_g, 1), t.at<uint16_t>(embed, 1),
                        t.at<uint16_t>(erow_g, 1), R, d.st);
        markov_sample_pick(t.at<MkTopkSlot>(tslots, 0), nm, seq, mp, t.at<List>(lists, 0), t.at<int>(tok_s, 0),
                           t.at<unsigned>(bcast, 0), t.at<uint16_t>(embed, 0), t.at<uint16_t>(erow_s, 0), R, d.st);
        markov_sample_pick_dyn(t.at<MkTopkSlot>(tslots, 1), nm, &d_dyn->seq, &d_dyn->mp[1][2], t.at<List>(lists, 1),
                               t.at<int>(tok_s, 1), t.at<unsigned>(bcast, 1), t.at<uint16_t>(embed, 1),
                               t.at<uint16_t>(erow_s, 1), R, d.st);
        markov_follow(t.at<unsigned>(bcast, 0), seq, t.at<int>(tok_f, 0), t.at<uint16_t>(embed, 0),
                      t.at<uint16_t>(erow_f, 0), R, d.st);
        markov_follow_dyn(t.at<unsigned>(bcast, 1), &d_dyn->seq, t.at<int>(tok_f, 1), t.at<uint16_t>(embed, 1),
                          t.at<uint16_t>(erow_f, 1), R, d.st);
        if (cudaGetLastError() != cudaSuccess || !t.same())
            return why = "DSpark preconf dyn kernel mismatch on GPU " + std::to_string(d.id), false;
    }
    return true;
}
#endif

bool w15_check_draft(w15::Id id, int value, std::string& why) {
    if (id == w15::draft_preconf_stop && value) {
#if defined(DS4_DRAFT_CONDITIONAL)
        if (!mk_split || head_nm() != 2 || !pk.gguf || g.d_block != ConfVerify::width)
            return why = "requires a split TP2 GGUF head and five draft rows", false;
        if (!draft_active && !hmap(draft_active, kWin, why)) return false;
        if (!h_preconf_dyn && !halloc(h_preconf_dyn, 1, why)) return false;
        for (Dev& d : devs) {
            if (!d.d_preconf_dyn && !dalloc(d, d.d_preconf_dyn, 1, why)) return false;
            if (!draft_preconf_dyn_check(d, why)) return false;
        }
        std::fprintf(stderr, "ds4: %s=%d verified on every GPU (graph cache enabled)\n", w15::kDefs[id].key, value);
#else
        return why = "requires CUDA 12.4 conditional graphs", false;
#endif
    }
    if (id == w15::draft_marks) return draft_mark_check(why);
    if (id == w15::draft_seed) {
        if (!draft_seed_check(why)) return false;
        std::fprintf(stderr, "ds4: %s=%d verified on both GPUs\n", w15::kDefs[id].key, value);
        return true;
    }
    if (id != w15::draft_vram && id != w15::draft_multi) return true;
    if (devs.empty()) return why = "no GPU", false;
    if (id == w15::draft_vram && !draft_resident_ok()) return why = "need partial single-GPU blocks with k resident experts", false;
    for (Dev& d : devs)
        if (!(id == w15::draft_multi ? draft_multi_check(d, why) : draft_mask_check(d, why))) return false;
    std::fprintf(stderr, "ds4: %s=%d verified on every GPU\n", w15::kDefs[id].key, value);
    return true;
}
void w15_applied_draft(w15::Id id, int value) {
    if (id == w15::draft_marks) {
        draft_marks.pass = draft_marks.seeds = 0;
        draft_marks.stage = false;
    }
    if (id == w15::draft_seed && !value) {
        std::fprintf(stderr, "ds4: draft_seed_windows=%llu\n", (unsigned long long) draft_seed_windows);
        draft_seed_windows = 0;
    }
    if (id == w15::draft_multi && !value) {
        std::fprintf(stderr, "ds4: draft_multi_positions=%llu\n", (unsigned long long) draft_multi_positions);
        draft_multi_positions = 0;
    }
    if (id == w15::draft_vram && !value) {
        std::fprintf(stderr, "ds4: draft_vram_steps=%llu\n", (unsigned long long) draft_vram_steps);
        draft_vram_steps = 0;
    }
#if defined(DS4_DRAFT_CONDITIONAL)
    if (id == w15::draft_preconf_stop && !value) {
        std::fprintf(stderr, "ds4: draft_preconf_cache hits=%llu misses=%llu evictions=%llu\n",
                     (unsigned long long) draft_preconf_cache.hits(),
                     (unsigned long long) draft_preconf_cache.misses(),
                     (unsigned long long) draft_preconf_cache.evictions());
        draft_preconf_cache.clear();
        draft_preconf_cache.reset_stats();
    }
#endif
}

// Keep q contiguous per request, including the second block. Move the
// winner first and compact only retained prefixes of the other requests.
maya::kernels::SpecList* chain_q = nullptr;
bool draft_second(DraftRound& round, const FullDraft* full, int n, std::vector<std::vector<int>>& out,
                  std::vector<std::vector<float>>& conf, std::string& err) {
    const int block = g.d_block;
    if (n < 2 || n > 3 || block != ConfVerify::width || (max_drafts > 0 && max_drafts < 2 * block)) return true;
    int keep[3];
    float products[3] = {};
    for (int c = 0; c < n; ++c) {
        keep[c] = round.planned[c].count;
        if (keep[c] < 1 || keep[c] > full[c].count || (int) out[c].size() != full[c].count ||
            conf[c].size() != out[c].size()) return err = "DSpark asymmetric prefix", false;
        if (round.book)
            keep[c] = round.book->choose(n, round.thinking[c], conf[c].data(), keep[c], round.least);
        if (keep[c] != block || sqs[full[c].seq].pos + 2 * block > o.max_context) continue;
        products[c] = 1.f;
        for (float v : conf[c]) products[c] *= v;
    }
    const int winner = draft_winner(n, block, kWin, keep, round.rooms, products, dspark_chain_cum);
    if (winner < 0) return true;
    Dev& hd = devs[head_dev];
    CK(cudaSetDevice(hd.id));
    if (!chain_q && !dalloc(hd, chain_q, kWin, err)) return false;
    int next = 2 * block;
    for (int c = 0; c < n; ++c) {
        const int dst = c == winner ? 0 : next;
        if (full[c].sampled())
            CK(cudaMemcpyAsync(chain_q + dst, d_specq + full[c].offset, keep[c] * sizeof(*chain_q),
                               cudaMemcpyDeviceToDevice, hd.st));
        if (c != winner) next += keep[c];
    }
    // draft_ writes q[block..2*block) and samples at counter+block.
    // The original q is still intact if the second pass declines the block.
    const FullDraft& run = full[winner];
    const int64_t saved_pos = pos;
    pos = sqs[run.seq].pos;
    seq_point(run.seq, true);
    std::swap(d_specq, chain_q);
    drafts_q = run.sampled();
    dq_temp = run.temperature;
    dq_top_p = run.top_p;
    dq_min_p = run.min_p;
    dq_top_k = run.top_k;
    dq_seed = run.seed;
    dq_counter = run.counter;
    std::vector<int> tail;
    std::vector<float> sure;
    const bool ok = draft_(out[winner].back(), tail, sure, err, block, 0.f, 0.f, 0, block, block);
    drafts_q = false;
    seq_point(sq_bound, true);
    pos = saved_pos;
    if (!ok || (int) tail.size() != block || (int) sure.size() != block) {
        std::swap(d_specq, chain_q);
        return ok;
    }
    out[winner].insert(out[winner].end(), tail.begin(), tail.end());
    conf[winner].insert(conf[winner].end(), sure.begin(), sure.end());
    round.winner = winner;
    return true;
}

#if defined(DS4_DRAFT_CONDITIONAL)
bool draft_preconf(const DraftRound& round, const FullDraft* full, const int* ys, int n,
                   const std::vector<int>& hg, std::string& err, EngramFirst* first_read = nullptr) {
    constexpr int T = ConfVerify::width, W = T + 1, nm = 2;
    const int D = g.dim, V = g.vocab, R = g.d_rank;
    const bool batched = w15::get(w15::draft_preconf_stop) >= 2;
    Dev& hd = devs[hg[0]];
    Dev& peer = devs[hg[1]];
    if (!h_preconf_dyn && !halloc(h_preconf_dyn, 1, err)) return false;
    for (int m = 0; m < nm; ++m) {
        Dev& e = devs[hg[m]];
        if (!e.d_preconf_dyn && !dalloc(e, e.d_preconf_dyn, 1, err)) return false;
        if (batched) {
            if (!e.d_head_ao && !dalloc(e, e.d_head_ao, (size_t) win_cap * D, err)) return false;
            if (!e.d_tail_slot && !dalloc(e, e.d_tail_slot, 8, err)) return false;
            if (!e.d_tail_mask && !dalloc(e, e.d_tail_mask, 8, err)) return false;
        }
    }
    DraftBins bins{};
    bins.least = round.least;
    for (int t = 0; t < 2; ++t)
        for (int b = 0; b < ConfVerify::kBins; ++b) {
            const auto& x = round.book->bins[t][b];
            bins.delta[t][b] = (x.hit - x.conf) / (x.n + ConfVerify::kPrior);
        }
    for (int c = 0; c < n; ++c) bins.think[c] = round.thinking[c];
    const unsigned seq = ++mk_seq;
    // Populate per-round dynamic parameters once in pinned host memory; previous round synced hd.st after peer.ev_out.
    h_preconf_dyn->seq = seq;
    for (int c = 0; c < n; ++c) {
        const FullDraft& q = full[c];
        if (!q.sampled()) continue;
        for (int i = 0; i < T; ++i) {
            MarkSampleParams mp{};
            mp.top_k = q.top_k;
            mp.top_p = q.top_p;
            mp.min_p = q.min_p;
            mp.temperature = q.temperature * (q.qs[i] > 0.f ? q.qs[i] : q_temp_scale > 0.f ? q_temp_scale : 1.f);
            mp.min_keep = 1;
            mp.seed = q.seed;
            mp.counter = q.counter + (uint64_t) i;
            h_preconf_dyn->mp[c][i] = mp;
        }
    }
    DraftPreconfKey key{};
    key.n = n;
    key.dev_id[0] = hd.id;
    key.dev_id[1] = peer.id;
    key.live_gen = live_tune_gen;
    key.markov_q8 = markov_q8 ? 1u : 0u;
    key.topk_fast = topk_fast_live ? 1u : 0u;
    key.batched = batched ? 1u : 0u;
    key.head_cols_gguf = head_cols_gguf;
    key.draft_active = (uintptr_t) draft_active;
    key.d_specq = (uintptr_t) d_specq;
    key.h_mk_embed = (uintptr_t) h_mk_embed;
    key.mk_slots = (uintptr_t) mk_slots;
    key.mk_topk_slots = (uintptr_t) mk_topk_slots;
    for (int c = 0; c < n; ++c) {
        if (full[c].sampled()) {
            key.sampled_mask |= (uint8_t) (1u << c);
            key.keff[c] = mk_effective_k(full[c].top_k, V);
            key.q_offset[c] = full[c].offset;
        }
    }
    for (int m = 0; m < nm; ++m) {
        Dev& e = devs[hg[m]];
        auto& rk = key.rank[m];
        rk.ao = (uintptr_t) e.ao;
        rk.head_raw = (uintptr_t) e.head.raw;
        rk.logits = (uintptr_t) (m ? e.logits_part : hd.logits);
        rk.mk_erow = (uintptr_t) e.mk_erow;
        rk.mk_ints = (uintptr_t) e.mk_ints;
        rk.mk_share = (uintptr_t) (markov_q8 ? (const void*) e.mk_share_q8 : (const void*) e.mk_share);
        rk.topk_scr = (uintptr_t) (topk_fast_live ? e.topk_scr : nullptr);
        rk.dyn = (uintptr_t) e.d_preconf_dyn;
        rk.mk_v0 = e.mk_v0;
        rk.mk_vn = e.mk_vn;
    }
    auto draw = [&](Dev& e, int m, int c, int i, bool indirect, int logit_row = -1) {
        const int r = c * T + i;
        const int lr = logit_row >= 0 ? logit_row : r;
        float* row = m ? e.logits_part + (size_t) lr * e.mk_vn : hd.logits + (size_t) lr * V;
        auto* erow = e.mk_erow + (size_t) c * R;
        auto* tok = e.mk_ints + c * W + i + 1;
        auto* slot = mk_slots + r * nm * 4;
        if (markov_q8) markov_share_q8(row, e.mk_share_q8, erow, e.mk_vn, R, e.st);
        else markov_share(row, e.mk_share, erow, e.mk_vn, R, e.st);
        const FullDraft& q = full[c];
        if (!q.sampled()) {
            if (indirect) {
                argmax_share_dyn(row, e.mk_vn, e.mk_v0, slot + m * 4, &e.d_preconf_dyn->seq, e.st);
                markov_pick_dyn(slot, nm, &e.d_preconf_dyn->seq, tok, h_mk_embed, erow, R, e.st);
            } else {
                argmax_share(row, e.mk_vn, e.mk_v0, slot + m * 4, seq, e.st);
                markov_pick(slot, nm, seq, tok, h_mk_embed, erow, R, e.st);
            }
        } else {
            auto* top = mk_topk_slots + r * nm;
            const int keff = mk_effective_k(q.top_k, V);
            uint64_t* scr = topk_fast_live ? e.topk_scr : nullptr;
            if (indirect) {
                topk_share_dyn(row, e.mk_vn, e.mk_v0, keff, top + m, &e.d_preconf_dyn->seq, e.st, scr);
                if (m) markov_follow_dyn(slot, &e.d_preconf_dyn->seq, tok, h_mk_embed, erow, R, e.st);
                else markov_sample_pick_dyn(top, nm, &e.d_preconf_dyn->seq, &e.d_preconf_dyn->mp[c][i],
                                            d_specq + q.offset + i, tok, slot, h_mk_embed, erow, R, e.st);
            } else {
                topk_share(row, e.mk_vn, e.mk_v0, keff, top + m, seq, e.st, scr);
                if (m) markov_follow(slot, seq, tok, h_mk_embed, erow, R, e.st);
                else markov_sample_pick(top, nm, seq, h_preconf_dyn->mp[c][i], d_specq + q.offset + i, tok, slot,
                                        h_mk_embed, erow, R, e.st);
            }
        }
        return true;
    };
    DraftPreconfEntry* entry = draft_preconf_cache.find(key);
    DraftPreconfEntry built;
    // Finish per-rank setup (and lazy graph capture on cache miss) before submitting any inter-rank waits.
    // Stage 0 is the optional head tail. The first draw itself is mandatory.
    for (int m = 0; m < nm; ++m) {
        Dev& e = devs[hg[m]];
        CK(cudaSetDevice(e.id));
        CK(cudaMemcpyAsync(e.d_preconf_dyn, h_preconf_dyn, sizeof(DraftPreconfDyn), cudaMemcpyHostToDevice, e.st));
        CK(cudaMemsetAsync(e.mk_ints, 0, n * W * sizeof(int), e.st));
        for (int c = 0; c < n; ++c) {
            CK(cudaMemcpyAsync(e.mk_ints + c * W, h_idx + c * W, sizeof(int), cudaMemcpyHostToDevice, e.st));
            CK(cudaMemcpyAsync(e.mk_erow + c * R, h_mk_embed + (size_t) ys[c] * R, R * 2, cudaMemcpyHostToDevice, e.st));
        }
        if (!entry) {
            for (int i = 0; i < T; ++i) {
                auto& stage = built.stages[m][i];
                if (batched && i == 0) {
                    // Wave 20: one batched LM-head pass for all k surviving tails (j = 1..n), then in-place reverse scatter.
                    float* out = m ? e.logits_part : hd.logits;
                    const size_t ld = m ? (size_t) e.mk_vn : (size_t) V;
                    for (int j = 0; j < n; ++j)
                        if (!stage.add(e.st, e.d_tail_mask + j, [&] {
                            const int k = j + 1;
                            if (!head_share(e, m, e.d_head_ao, k * (T - 1), err, false, 0)) return false;
                            const int blocks = (e.mk_vn + 255) / 256;
                            for (int c = n - 1; c >= 0; --c)
                                for (int s = T - 1; s >= 1; --s)
                                    draft_move_row_kernel<<<blocks, 256, 0, e.st>>>(out, ld, e.mk_vn, e.d_tail_slot, c, s, T);
                            return true;
                        }, err)) return false;
                } else {
                    for (int c = 0; c < n; ++c)
                        if (!stage.add(e.st, draft_active + c * T + i, [&] {
                            return i ? draw(e, m, c, i, true) : head_share(e, m, e.ao, T - 1, err, false, c * T + 1);
                        }, err)) return false;
                }
                CK(cudaGraphInstantiateWithFlags(&stage.exec, stage.graph, 0));
            }
        }
    }
    if (!entry) entry = &draft_preconf_cache.insert(key, std::move(built));
    for (int i = 0; i < T; ++i) {
        CK(cudaSetDevice(hd.id));
        for (int c = 0; c < n; ++c)
            confidence(hd.x + (size_t) (c * T + i) * D, d_mk_embed, d_ints + c * W + i,
                       d_conf, 1, D, R, d_confv + c * T + i, hd.st);
        draft_active_kernel<<<1, n, 0, hd.st>>>(bins, d_confv, i, draft_active);
        CK(cudaEventRecord(hd.ev_out, hd.st));
        if (batched && i == 0) {
            // Mandatory step-0 logits: 1 batched LM-head pass for all n conversations, then draw(0) frees out[0..n-1].
            for (int m = 1; m >= 0; --m) {
                Dev& e = devs[hg[m]];
                CK(cudaSetDevice(e.id));
                if (m) CK(cudaStreamWaitEvent(e.st, hd.ev_out, 0));
                draft_pack_head0_kernel<<<dim3((D + 255) / 256, n), 256, 0, e.st>>>(e.ao, e.d_head_ao, n, T, D);
                if (!head_share(e, m, e.d_head_ao, n, err, false, 0)) return false;
                for (int c = 0; c < n; ++c) draw(e, m, c, 0, false, c);
            }
            if (first_read) {
                CK(cudaSetDevice(hd.id));
                CK(first_read->issue(h_idx, d_ints, n, W, hd.st));
            }
            // Surviving tail logits (i = 1..T-1): compact active rows, then 1 batched LM-head pass via conditional graph.
            for (int m = 1; m >= 0; --m) {
                Dev& e = devs[hg[m]];
                CK(cudaSetDevice(e.id));
                draft_tail_plan_kernel<<<1, 1, 0, e.st>>>(draft_active, n, T, e.d_tail_slot, e.d_tail_mask);
                draft_pack_tail_rows_kernel<<<dim3((D + 255) / 256, n * (T - 1)), 256, 0, e.st>>>(
                    e.ao, e.d_head_ao, e.d_tail_slot, n, T, D);
                CK(cudaGraphLaunch(entry->stages[m][0].exec, e.st));
            }
        } else {
            for (int m = 1; m >= 0; --m) {
                Dev& e = devs[hg[m]];
                CK(cudaSetDevice(e.id));
                if (m) CK(cudaStreamWaitEvent(e.st, hd.ev_out, 0));
                if (!i)
                    for (int c = 0; c < n; ++c)
                        if (!head_share(e, m, e.ao, 1, err, false, c * T)) return false;
                CK(cudaGraphLaunch(entry->stages[m][i].exec, e.st));
                if (!i) for (int c = 0; c < n; ++c) draw(e, m, c, 0, false);
            }
            if (!i && first_read) {
                CK(cudaSetDevice(hd.id));
                CK(first_read->issue(h_idx, d_ints, n, W, hd.st));
            }
        }
    }
    // Reuse the mask and h_preconf_dyn only after the follower has consumed the last column.
    CK(cudaSetDevice(peer.id));
    CK(cudaEventRecord(peer.ev_out, peer.st));
    CK(cudaSetDevice(hd.id));
    CK(cudaStreamWaitEvent(hd.st, peer.ev_out, 0));
    return true;
}
#endif
#endif  // DS4_DRAFT_POLICY_ONLY
