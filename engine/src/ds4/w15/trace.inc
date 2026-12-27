using RT = ds4_trace::RoundTimes;
struct TraceRound {
    RT::Edges main, rank[2];
    RT::Times sum{};
    unsigned first = 0;
    int n = 0, every = 0, users = 0;
    ds4_trace::DeviceTimes gpu, batch;
    double start = 0, elapsed = 0;
    bool active = false;
    // The lane may lag after a GPU self-answer. Only consume completed tags.
    struct Lane { double a, b; std::atomic<unsigned> ready{0}; } lane[kTags];
    static RT::Edges*& current() {
        static thread_local RT::Edges* v = nullptr;
        return v;
    }
    struct Worker {
        RT::Edges* old = current();
        Worker(TraceRound& r, int di) {
            if (r.active && di < 2) current() = &r.rank[di];
        }
        ~Worker() { current() = old; }
    };
    void begin(double t, unsigned issued, int count, int interval) {
        gpu = {};
        if (count != users || every != interval) {
            sum = {};
            n = 0;
            batch = {};
            elapsed = 0;
        }
        users = count;
        every = interval;
        start = t;
        first = issued;
        main.clear();
        for (auto& v : rank) v.clear();
        current() = &main;
        active = true;
    }
    void end(double t, unsigned issued, bool ok) {
        active = false;
        current() = nullptr;
        if (!ok) return;
        for (auto& v : rank) main.insert(main.end(), v.begin(), v.end());
        for (unsigned i = 0; i < std::min(issued-first, kTags); ++i) {
            const unsigned seq = issued-i;
            auto& e = lane[seq % kTags];
            if (e.ready.load(std::memory_order_acquire) == seq && seq) RT::add(main, RT::Cpu, e.a, e.b);
        }
        const auto ms = RT::partition(main, start, t);
        batch.samples += gpu.samples;
        for (int i = 0; i < 2; ++i) {
            batch.wait[i] += gpu.wait[i];
            batch.ar[i] += gpu.ar[i];
        }
        elapsed += t - start;
        for (int k = 0; k < RT::Size; ++k) sum[k] += ms[k];
        if (++n < every) return;
        for (auto& x : sum) x /= n;
        std::fprintf(stderr, "ds4: trace_round users=%d n=%d gpu_samples=%d round_ms=%.6f draft=%.6f engram_wait=%.6f "
                     "verify0=%.6f verify1=%.6f verify_both=%.6f head_sync=%.6f cpu=%.6f lane_wait0=%.6f lane_wait1=%.6f "
                     "ar_submit=%.6f ar_gpu0=%.6f ar_gpu1=%.6f sampling=%.6f sampler_sync=%.6f tick=%.6f rollback=%.6f seed=%.6f rest=%.6f\n",
                     users, n, batch.samples, elapsed/n, sum[RT::Draft], sum[RT::Engram], sum[RT::Rank0], sum[RT::Rank1],
                     sum[RT::Both], sum[RT::HeadSync], sum[RT::Cpu], batch.mean(batch.wait[0]), batch.mean(batch.wait[1]),
                     sum[RT::ArSubmit], batch.mean(batch.ar[0]), batch.mean(batch.ar[1]), sum[RT::Sample], sum[RT::SampleSync], sum[RT::Tick], sum[RT::Rollback],
                     sum[RT::Seed], sum[RT::Rest]);
        n = 0;
        batch = {};
        elapsed = 0;
        sum = {};
    }
} trace_round;
struct TracePhase {
    RT::Edges* v = TraceRound::current();
    RT::Kind kind;
    double start;
    explicit TracePhase(RT::Kind k) : kind(k), start(v ? now_ms() : 0) {}
    void stop() {
        if (v) RT::add(*v, kind, start, now_ms());
        v = nullptr;
    }
    ~TracePhase() { stop(); }
};

// Only the two complete TP ranks have a mark for every layer.
bool trace_tp2() {
    if (!par || devs.size() != 2 || groups.size() != 1 || part_srv || part_link() || helper_n || rh_lead)
        return false;
    for (auto& l : L)
        if (!l.mtp && (l.nm != 2 || away(l.il))) return false;
    return true;
}

bool trace_count_windows = false;
bool w15_check_trace(w15::Id id, int value, std::string& why) {
    if (id == w15::trace_eg) {
        Stats a, b;
        a.eg_pf_wait_ms = 9;
        b.eg_pf_wait_ms = 10;
        b.trace_windows = 4;
        if (b.prefetch_wait_since(a) == 0.25 && a.prefetch_wait_since(a) == 0) return true;
        why = "Engram prefetch delta";
        return false;
    }
    if (id == w15::trace_denom) {
        Stats a, b;
        b.trace_windows = 2;
        b.drafts_rounds = 5;
        if (b.rounds_since(a, true) == 2 && b.rounds_since(a, false) == 5 && a.rounds_since(a, true) == 0)
            return true;
        why = "grouped window count";
        return false;
    }
    if (id == w15::trace_round) {
        if (RT::check()) return true;
        why = "round partition failed";
        return false;
    }
    if ((id == w15::trace_path || id == w15::trace_raw) && !ds4_trace::Path::check()) {
        why = "critical path joins";
        return false;
    }
    if (id != w15::trace_raw && id != w15::trace_path && id != w15::trace_unsplit && id != w15::trace_skip_sync && id != w15::trace_experts) return true;
    if (!trace_tp2()) {
        why = "requires two complete TP ranks";
        return false;
    }
    if (id == w15::trace_experts) {
        if (!ds4_trace::check_slots()) {
            why = "distinct slot count";
            return false;
        }
        if (!trace_experts.data && !halloc(trace_experts.data, 4 * kMaxL * kWin * kPicks, why)) return false;
    }
    for (auto& d : devs) {
        check::OnDevice device(d.id);
        ds4_trace::Rank r;
        check::Twins pair(d.st);
        why = "trace event or byte check on device " + std::to_string(d.id);
        if (!device.ok || !r.allocate(d.id, 1)) return false;
        int in = pair.floats(257, 1), out = pair.floats(257, 0, true);
        auto copy = [&](int side) {
            return pair.ok() && cudaMemcpyAsync(pair.at<float>(out, side), pair.at<float>(in, side),
                        257 * sizeof(float), cudaMemcpyDeviceToDevice, d.st) == cudaSuccess;
        };
        if (!copy(0)) return false;
        r.mark(r.events[0], d.st);
        if (!copy(1)) return false;
        if (id == w15::trace_experts) {
            auto* target = trace_experts.plan(int(&d-devs.data()), g.nl-1, true);
            constexpr size_t bytes = kWin * kPicks * sizeof(*target);
            static_assert(bytes <= 257 * sizeof(float));
            if (cudaMemcpyAsync(target, pair.at<float>(out, 1), bytes, cudaMemcpyDeviceToHost, d.st) != cudaSuccess ||
                cudaStreamSynchronize(d.st) != cudaSuccess) return false;
            float reference[257];
            if (cudaMemcpyAsync(reference, pair.at<float>(out, 0), bytes, cudaMemcpyDeviceToHost, d.st) != cudaSuccess ||
                cudaStreamSynchronize(d.st) != cudaSuccess || std::memcmp(reference, target, bytes)) return false;
        }
        r.mark(r.events[1], d.st);
        for (auto m : {ds4_trace::Post, ds4_trace::ArBegin, ds4_trace::ArEnd, ds4_trace::Route,
                       ds4_trace::Experts, ds4_trace::Posted, ds4_trace::Ready, ds4_trace::Combined,
                       ds4_trace::Reduced, ds4_trace::Done})
            r.mark(r.half(0, 0)[m], d.st);
        r.mark(r.events[r.events.size()-3], d.st);
        r.mark(r.events[r.events.size()-2], d.st);
        r.waited[0] = ds4_trace::InlineWait;
        r.sub_valid = false;
        ds4_trace::Timeline t;
        if (!pair.same() || !r.read(d.st, 1, 0, 0, t, true)) return false;
    }
    why.clear();
    return true;
}
void w15_applied_trace(w15::Id id, int value) {
    if (id == w15::trace_experts) trace_experts.step = 0;
    if (id == w15::trace_raw) trace_raw_left = value;
    if (id == w15::trace_round) trace_round.every = 0;
    if (id == w15::trace_denom || id == w15::trace_eg)
        trace_count_windows = w15::get(w15::trace_denom) || w15::get(w15::trace_eg);
}

// A replay writes the same pinned slices as its capture. Only samples have
// these copies. Count actual non-null slots independently on each rank.
struct TraceExperts {
    using Slot = unsigned long long;
    Slot* data = nullptr;
    int rows = 0, users = 0;
    unsigned step = 0;
    bool active = false;
    std::atomic<uint64_t> cpu[kTags]{};
    Slot* plan(int di, int il, bool second) {
        return data + ((di * kMaxL + il) * 2 + int(second)) * kWin * kPicks;
    }
    void lane(unsigned seq, const std::vector<std::pair<int, int>>& picks) {
        unsigned n = 0;
        for (size_t j = 0; j < picks.size(); ++j)
            n += !j || picks[j-1].first != picks[j].first;
        cpu[seq % kTags].store((uint64_t(seq) << 32) | n, std::memory_order_release);
    }
    int count(unsigned seq) {
        if (!seq) return 0;
        auto v = cpu[seq % kTags].load(std::memory_order_acquire);
        return (v >> 32) == seq ? int(unsigned(v)) : -1;
    }
} trace_experts;

void trace_report_experts() {
    auto& x = trace_experts;
    if (!x.rows) return;
    for (auto& d : devs) {
        check::OnDevice device(d.id);
        if (!device.ok || cudaStreamSynchronize(d.st) != cudaSuccess) {
            std::fprintf(stderr, "ds4: trace_experts discarded (stream error)\n");
            return;
        }
    }
    const int cut = wplan.lane_cut;
    for (int side = 0; side < (cut ? 2 : 1); ++side) {
        const int rows = !cut ? x.rows : side ? x.rows - cut : cut;
        std::string layers;
        for (int il = 0; il < g.nl; ++il) {
            auto rank = [&](int di) {
                return ds4_trace::distinct_slots(x.plan(di, il, side), rows, L[il].k_exp, kPicks);
            };
            const unsigned seq = side ? wplan.seq_b[il] : wplan.seq[il];
            char b[48];
            std::snprintf(b, sizeof b, "%s%d/%d/%d", il ? "," : "", rank(0), rank(1), x.count(seq));
            layers += b;
        }
        std::fprintf(stderr, "ds4: trace_experts step=%u users=%d half=%d rows=%d layers=%d gpu0/gpu1/cpu=%s\n",
                     x.step, x.users, side, rows, g.nl, layers.c_str());
    }
}

// Tagged at reservation, before either GPU can publish. Reuse the service
// thread's existing clock readings even on empty and self-answered jobs.
struct TraceService {
    std::atomic<unsigned> ready{0};
    double previous_free, seen, answered;
    using Clock = std::chrono::steady_clock;
    void record(unsigned seq, Clock::time_point last, Clock::time_point begin) {
        previous_free = std::chrono::duration<double, std::milli>(last.time_since_epoch()).count();
        seen = std::chrono::duration<double, std::milli>(begin.time_since_epoch()).count();
        answered = now_ms();
        ready.store(seq, std::memory_order_release);
    }
} trace_service[kTags];
bool trace_path_sample = false;

// Relative us. Each record: layer/side,seq,publisher,pub_hi,previous_free,seen,answered
// then | per rank: consumes,post,attention in/out,route end,need,ready,FFN in/out,
// done,Engram host in/out and submit gates (post,attention,route,posted,finish,FFN).
int trace_raw_left = 0;
void trace_dump(const ds4_trace::Path& path) {
    using namespace ds4_trace;
    const double base = std::min(path.halves[0].card[0].at[Post], path.halves[0].card[1].at[Post]);
    auto us = [base](double t) { return t ? std::to_string(std::llround(1000 * (t - base))) : "-"; };
    std::fprintf(stderr, "ds4: trace_raw step=%u us=relative submitted=%s end=%s,%s\n", gpu_trace.step,
                 us(path.submitted).c_str(), us(path.end[0]).c_str(), us(path.end[1]).c_str());
    for (int il = 0; il < path.layers;) {
        std::string line;
        line.reserve(3000);
        const int stop = std::min(path.layers, il + 4);
        for (; il < stop; ++il)
            for (int b = 0; b <= int(path.split); ++b) {
                const auto& h = path.halves[2 * il + b];
                line += " " + std::to_string(il) + (b ? "B," : "A,") + std::to_string(h.seq) + "," +
                        std::to_string(h.publisher);
                auto add = [&](double t) { line += ','; line += us(t); };
                for (double t : {h.published(), h.previous_free, h.seen, h.answered}) add(t);
                for (const auto& c : h.card) {
                    line += c.consumes ? "|1" : "|0";
                    for (auto k : {Post, ArBegin, ArEnd, Experts, path.split ? ds4_trace::Finish : Posted,
                                   Ready, Combined, Reduced, Done}) add(c.at[k]);
                    add(c.eg_start);
                    add(c.eg_end);
                    for (auto k : {Post, ArBegin, Experts, Posted, ds4_trace::Finish, Combined}) add(c.submit[k]);
                }
            }
        std::fprintf(stderr, "ds4: trace_raw step=%u%s\n", gpu_trace.step, line.c_str());
    }
}

void trace_report_gpu(int rows, double lo, double hi, bool deferred = false) {
    auto& tr = gpu_trace;
    const int cut = wplan.lane_cut;
    if (!tr.report(devs, g.nl, head_dev, rows, cut, lo, hi, deferred) || !tr.tracing_path) return;
    auto& path = tr.path;
    path.split = cut != 0;
    path.submitted = lo;
    auto discard = [&](const char* reason) {
        std::fprintf(stderr, "ds4: trace_path step=%u discarded=%s\n", tr.step, reason);
    };
    // A projected side-stream timeline loses the true collective arrivals.
    if (std::strcmp(tr.mode, "eager") || (cut && !wplan.one_stream) || lane_par || moe_late_part())
        return discard("schedule");
    for (int il = 0; il < g.nl; ++il)
        for (int side = 0; side <= int(path.split); ++side) {
            auto& h = path.halves[2 * il + side];
            h.seq = side ? wplan.seq_b[il] : wplan.seq[il];
            if (!h.seq) continue;
            if (h.publisher < 0 || h.card[0].consumes == h.card[1].consumes) return discard("mailbox");
            auto& job = trace_service[h.seq % kTags];
            if (job.ready.load(std::memory_order_acquire) != h.seq) return discard("incomplete");
            h.previous_free = job.previous_free;
            h.seen = job.seen;
            h.answered = job.answered;
        }
    using P = ds4_trace::Path;
    std::fprintf(stderr, "ds4: trace_path step=%u users=%d rows=%d+%d cpu_ms=%.4f ar_ms=%.4f eg_ms=%.4f align_us=%.2f\n",
                 tr.step, tr.users, cut ? cut : rows, cut ? rows-cut : 0, path.saving(P::Cpu),
                 path.saving(P::Exchange), path.saving(P::Engram), 1000*(tr.rank[0].uncertainty+tr.rank[1].uncertainty));
    if (trace_raw_left > 0) {
        --trace_raw_left;
        trace_dump(path);
    }
}
