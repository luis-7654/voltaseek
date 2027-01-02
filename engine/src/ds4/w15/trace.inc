using RT = ds4_trace::RoundTimes;
struct TraceRound {
    RT::Edges main, rank[2];
    RT::Times sum{};
    uint64_t first = 0;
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
    void begin(double t, uint64_t issued, int count, int interval) {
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
    void end(double t, uint64_t issued, bool ok) {
        active = false;
        current() = nullptr;
        if (!ok) return;
        for (auto& v : rank) main.insert(main.end(), v.begin(), v.end());
        for (unsigned i = 0; i < std::min<uint64_t>(issued-first, kTags); ++i) {
            const unsigned seq = ds4_progress::wire(issued-i);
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
    if (id == w15::trace_block) {
        if (ds4_trace::BlockEstimate::check()) return true;
        why = "QCAL five-row length estimates";
        return false;
    }
    if (id == w15::trace_place) {
        if (trace_tp2() && g.n_exp > 0 && g.n_exp <= 32767 && !lane_par &&
            prof.size() >= (size_t) g.nl * g.n_exp && ds4_trace::Residency::check()) return true;
        why = "requires TP2 trunk lane and victim accounting";
        return false;
    }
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
        constexpr size_t probe_words = (kWin * kPicks * sizeof(*trace_experts.data) + sizeof(float) - 1) / sizeof(float);
        int in = pair.floats(probe_words, 1), out = pair.floats(probe_words, 0, true);
        auto copy = [&](int side) {
            return pair.ok() && cudaMemcpyAsync(pair.at<float>(out, side), pair.at<float>(in, side),
                        probe_words * sizeof(float), cudaMemcpyDeviceToDevice, d.st) == cudaSuccess;
        };
        if (!copy(0)) return false;
        r.mark(r.events[0], d.st);
        if (!copy(1)) return false;
        if (id == w15::trace_experts) {
            auto* target = trace_experts.plan(int(&d-devs.data()), g.nl-1, true);
            constexpr size_t bytes = kWin * kPicks * sizeof(*target);
            static_assert(bytes <= probe_words * sizeof(float));
            if (cudaMemcpyAsync(target, pair.at<float>(out, 1), bytes, cudaMemcpyDeviceToHost, d.st) != cudaSuccess ||
                cudaStreamSynchronize(d.st) != cudaSuccess) return false;
            float reference[probe_words];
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
int trace_parity_boot = 0;
void trace_parity_boot_init() {
    int boot_val = 0;
    if (const char* v = ds4_env("DS4_TRACE_PARITY"); v != nullptr && v[0] != '\0')
        boot_val = std::max(0, std::min(2, std::atoi(v)));
    trace_parity_boot = boot_val;
    int eff = boot_val;
    // Also honor TLLX_LIVE_trace_parity in DS4_LIVE_TUNE at boot (before prewarm / first
    // request) without advancing live_tune_mtime so begin_request() still applies all knobs.
    if (eff == 0) {
        if (const char* path = ds4_env("DS4_LIVE_TUNE"); path != nullptr && path[0] != '\0') {
            if (FILE* f = std::fopen(path, "r"); f != nullptr) {
                char line[512];
                w15::Set tmp;
                while (std::fgets(line, sizeof(line), f) != nullptr) {
                    char* p = line;
                    while (*p == ' ' || *p == '\t') ++p;
                    if (*p == '#' || *p == '\0' || *p == '\n' || *p == '\r') continue;
                    char* eq = std::strchr(p, '=');
                    if (eq == nullptr) continue;
                    *eq = '\0';
                    char* ke = eq;
                    while (ke > p && (ke[-1] == ' ' || ke[-1] == '\t')) *--ke = '\0';
                    char* val = eq + 1;
                    while (*val == ' ' || *val == '\t') ++val;
                    if (std::strcmp(p, w15::kDefs[w15::trace_parity].key) == 0)
                        w15::parse(p, val, tmp);
                }
                std::fclose(f);
                eff = tmp.v[w15::trace_parity];
            }
        }
    }
    if (eff > 0) {
        w15::g_val[w15::trace_parity].store(eff, std::memory_order_relaxed);
        std::fprintf(stderr, "ds4: %s=%d\n", w15::kDefs[w15::trace_parity].key, eff);
        std::fprintf(stderr, "ds4: trace_parity=%d active at boot (%s, before prewarm)\n",
                     eff, boot_val > 0 ? "DS4_TRACE_PARITY" : "DS4_LIVE_TUNE");
    }
}

void w15_applied_trace(w15::Id id, int value) {
    // At a request boundary, publish pending transfers once before comparing runs.
    if (id == w15::trace_parity && value) {
        cache_drain();
        rc_drain();
    }
    if (id == w15::trace_experts) trace_experts.step = 0;
    if (id == w15::trace_raw) trace_raw_left = value;
    if (id == w15::trace_place) {
        trace_place.close();
        trace_place = {};
        trace_place.horizon = value;
        if (value) trace_place.state.resize((size_t) g.nl * g.n_exp);
    }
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
    bool self;
    using Clock = std::chrono::steady_clock;
    void record(unsigned seq, Clock::time_point last, Clock::time_point begin, bool device_reply) {
        self = device_reply;
        previous_free = std::chrono::duration<double, std::milli>(last.time_since_epoch()).count();
        seen = std::chrono::duration<double, std::milli>(begin.time_since_epoch()).count();
        answered = now_ms();
        ready.store(seq, std::memory_order_release);
    }
} trace_service[kTags];
bool trace_path_sample = false;

// Relative us. Each record: layer/side,seq,publisher,self,pub_hi,previous_free,seen,answered
// then | per rank: consumes,post,attention in/out,route in/out,posted,need,ready,FFN in/out,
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
                        std::to_string(h.publisher) + (h.self ? ",1" : ",0");
                auto add = [&](double t) { line += ','; line += us(t); };
                for (double t : {h.published(), h.previous_free, h.seen, h.answered}) add(t);
                for (const auto& c : h.card) {
                    line += c.consumes ? "|1" : "|0";
                    for (auto k : {Post, ArBegin, ArEnd, Route, Experts, Posted, path.split ? ds4_trace::Finish : Posted,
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
            h.self = job.self;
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

// The lane owns this slot until release, even for an empty answer. Copy
// only indices. Join with the still-current placement before the cache tick.
struct TraceRoutes {
    std::atomic<unsigned> ready{0};
    int heat = 0, jobs = 0, rows = 0;
    int16_t picks[kWin*kPicks], expert[kWin*kPicks];
    void capture(unsigned seq, const Layer& l, const Req& req, int n, const std::vector<LaneEnt>& entries) {
        heat = jobs = rows = 0;
        for (int t = 0; t < n; ++t)
            for (int k = 0; k < l.k_exp; ++k) {
                const int e = req.ids[t][k];
                if (e >= 0 && e < l.n_exp) picks[heat++] = (int16_t) e;
            }
        for (auto& en : entries) {
            expert[jobs++] = (int16_t) en.e;
            rows += en.n;
        }
        ready.store(seq, std::memory_order_release);
    }
} trace_routes[kTags];

struct TracePlace {
    unsigned horizon = 0, window = 0;
    bool decode = false, pending = false;
    int users = 0, moves = 0, promoted_hits = 0, promoted_jobs = 0;
    std::vector<ds4_trace::Residency> state;
    std::vector<size_t> victims;
    struct Room { int hits, picks; };
    std::vector<Room> life;

    void close() {
        if (life.empty()) return;
        long long hits[2]{}, picks[2]{};
        for (size_t j = 0; j < life.size(); ++j) {
            const int half = j >= (life.size()+1)/2;
            hits[half] += life[j].hits;
            picks[half] += life[j].picks;
        }
        std::fprintf(stderr, "ds4: trace_room windows=%zu first=%lld/%lld second=%lld/%lld\n",
                     life.size(), hits[0], picks[0], hits[1], picks[1]);
        life.clear();
    }
    void moved(size_t in, size_t out) {
        ++moves;
        promoted_hits += state[in].misses;
        promoted_jobs += state[in].jobs;
        state[in].misses = state[in].jobs = 0;
        if (!state[out].pending) victims.push_back(out);
        state[out].evict(window);
    }

    // Follow the first subsequent prompt, across feed pieces. Exclude
    // intervening decode and other slots from the profile deltas.
    struct Follow { size_t index; uint32_t before, picks; };
    std::vector<Follow> follow;
    int slot = -1;
    void before(int seq, const std::vector<uint32_t>& prof) {
        if (slot < 0 && !victims.empty()) {
            slot = seq;
            for (size_t i : victims) {
                follow.push_back({i, 0, 0});
                state[i].pending = false;
            }
            victims.clear();
        }
        if (slot == seq)
            for (auto& f : follow) f.before = prof[f.index];
    }
    void after(int seq, const std::vector<uint32_t>& prof, bool final, bool ok) {
        if (slot != seq || follow.empty()) return;
        int reused = 0;
        long long picks = 0;
        for (auto& f : follow) {
            f.picks += prof[f.index] - f.before;
            reused += f.picks > 0;
            picks += f.picks;
        }
        if (!final && ok) return;
        if (ok) std::fprintf(stderr, "ds4: trace_prompt victims=%zu reused=%d picks=%lld\n", follow.size(), reused, picks);
        follow.clear();
        slot = -1;
    }
} trace_place;

void trace_place_window() {
    auto& x = trace_place;
    x.pending = false;
    ++x.window;
    int heat[2]{}, room_hits[2]{}, misses = 0, jobs = 0, rows = 0, lost = 0, reused = 0, missing = 0;
    for (int il = 0; il < g.nl; ++il)
        for (int b = 0; b <= int(wplan.lane_cut != 0); ++b) {
            const unsigned seq = b ? wplan.seq_b[il] : wplan.seq[il];
            if (!seq) continue;
            const auto& route = trace_routes[seq % kTags];
            if (route.ready.load(std::memory_order_acquire) != seq) { ++missing; continue; }
            const auto& l = L[il];
            auto* state = x.state.data() + (size_t) il * g.n_exp;
            heat[b] += route.heat;
            jobs += route.jobs;
            rows += route.rows;
            for (int j = 0; j < route.heat; ++j) {
                const int e = route.picks[j];
                reused += state[e].first_use(x.window, x.horizon);
                room_hits[b] += l.slot[e] >= l.n_slots;
                if (l.slot[e] < 0) { ++misses; ++state[e].misses; }
            }
            for (int j = 0; j < route.jobs; ++j) {
                auto& v = state[route.expert[j]];
                ++v.jobs;
                lost += v.recent(x.window, x.horizon);
            }
        }
    if (room.open) x.life.push_back({room_hits[0]+room_hits[1], heat[0]+heat[1]});
    std::fprintf(stderr, "ds4: trace_place window=%u users=%d heat=%d/%d cpu_hits=%d jobs=%d rows=%d room=%d/%d "
                 "moves=%d promoted_hits=%d promoted_jobs=%d reused=%d victim_jobs=%d missing=%d\n",
                 x.window, x.users, heat[0], heat[1], misses, jobs, rows, room_hits[0], room_hits[1],
                 x.moves, x.promoted_hits, x.promoted_jobs, reused, lost, missing);
    x.moves = x.promoted_hits = x.promoted_jobs = 0;
}

ds4_trace::BlockEstimate trace_block;
void trace_block_read(int p, int q, const int* draft) {
    if (w15::get(w15::trace_block) && g.d_block == 5 && h_specp && h_specq_cal &&
        p >= 0 && q >= 0 && p <= kWin-5 && q <= kWin-5)
        trace_block = ds4_trace::BlockEstimate::read(h_specp+p, h_specq_cal+q, draft, fly_cfg().window > 0);
}
