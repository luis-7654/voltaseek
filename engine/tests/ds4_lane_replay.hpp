// tests/ds4_lane_replay.hpp - ds4_lane_bench --replay: the decode CPU lane's calls as a lane census saw them, replayed
// from an anonymised profile (tools/ds4_lane_census.py --export-profile; no model, no GPU, no prompt or token data).
//
//   ds4_lane_bench --replay <profile> [--seed S] [--steps N] [--layers-max M] [--experts-per-layer P] [--parts 1|2]
//       [--threads T] [--warmup-s W] [--abba "<armA>;<armB>" --rounds R] [--check] [--json out.jsonl]
//       [--recode iq1x|iq1_lut|only_q3x|q3x_iq1x|none --recode-mb B | --recode-pct P --recode-policy prof|gain [--recode-gain gain.csv]
//       [--recode-horizon STEPS] [--recode-seed S] [--nt-gate]] [--w15 name=value,...]
//       [--job-rows GU,DN] [--act-local] [--spin-us U] [--smt] [--first-touch]
// --smt appends allowed siblings after one logical CPU per core. Never reuse a CPU in this mode.
// --first-touch places both parts' weights on their own nodes before timing, without requiring mbind.
//
// What is replayed: per step, per profile layer, the layer's lane calls (its lane calls / the profile's steps, a fraction
// by a seeded draw); per call its experts (the profile's experts-a-call histogram), per expert its tokens (tokens-an-
// expert histogram; an entry past kMxCpuMaxN = 8 tokens is split in entries of at most 8, as the chunk path does), the
// expert from the layer's heat (a sorted list of per-expert call counts), pulled back toward the layer's recent calls by
// the reuse-distance histogram.  The generator is its own PRNG (splitmix64) and integer draws: the same seed gives the
// same sequence on every libstdc++ (the sequence hash printed says so).
//
// Weights: synthetic random blocks (ds4_lane_bench's fill()) in the layers' formats - a POOL of P experts per distinct
// format pair (layers with the same pair share its experts; the heat's rank r of a layer maps to pool slot perm_l[r % P],
// perm_l a seeded shuffle).  RAM here is tight (~1.5 GB a node), so P defaults to what keeps the whole set near 400 MB:
// above L3 (45 MB), so the weights stream from DRAM as in production, where an expert's layer comes back ~40 layers
// (a decode step's ~120 MB of other weights) later - never cache-resident.  Reuse therefore matters for the recode
// cache's hit rate (which experts are recoded), not for the caches.
//
// Execution mirrors ds4_model.cu's cpu_experts_iq in its steps arrangement (DS4_CPU_FLOW=0): the caller quantizes each
// token's x once (serial), the gate / up jobs run on one pool a NUMA node (part X = rows [X FF/NH, ..) of gate / up and
// [X E/NH, ..) of down, its weights allocated on node X), then the caller quantizes each entry's h, then the down jobs;
// the entries in LPT order (longest first, ties in order), jobs of lane_rows() rows.  The production default (the flow
// tickets, GU / Q / DN overlapping in one batch) has the same jobs and arithmetic; only the batch boundaries differ, so
// the phases can be timed apart here.  The public gg::iq_cpu_* entry points are called exactly as the engine calls
// them (raw rows and the recode cache's forms), so every kernel switch runs through the real dispatch.
//
// A/B: --abba "<armA>;<armB>" (an arm: name=value, ... of the live switches iq_cpu_live_set knows; unnamed ones stay on
// their environment) replays the identical step sequence in segments A B B A, then B A A B, per round, after the warm-up.
// Every segment's outputs are hashed: the arms must agree to the bit or the run aborts (exit 3).
//
// Recode policy (which pool experts get recoded copies within --recode-mb, or --recode-pct of what every candidate needs):
// `prof` is the engine's preload (heat-ranked, both roles of an expert); `gain` is src/ds4/ds4_recode_plan.hpp's plan
// (MAYA_DS4_Q4X_PLAN=gain): gate+up and down copies chosen separately by measured time saved per byte, from the built-in gain
// table or --recode-gain <csv> (ds4_lane_bench --gain-calibrate writes one), credited over --recode-horizon decode steps.
// --nt-gate applies the same per-role, per-width table to both planning and dispatch.
// --act-local (bench only, --parts 2): node 1's jobs read their own copy of the quantized x and h rows instead of node 0's (the
// engine's: one buffer, first touched by the caller on node 0) - the remote-activation sensitivity.  --recode-seed S: the heat the policy sees is the seed S's (default: the replay's own), so the replay's hot set can have moved
// since the cache was built.  --job-rows GU,DN (bench only): fixed rows a gate+up / down job instead of lane_rows() - the job-size sensitivity.
#pragma once

#include "../src/ds4/ds4_gguf_cpu.hpp"
#include "../src/ds4/ds4_lane_wave.hpp"
#include "../src/ds4/ds4_os.hpp"
#include "../src/ds4/ds4_pool.hpp"
#include "../src/ds4/ds4_recode_plan.hpp"
#include "../src/ds4/ds4_w15.hpp"
#include "../src/ds4/ds4_wave17_hooks.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#if !defined(_WIN32)
#include <sched.h>
#endif

namespace maya::ds4::replay {

namespace gg = maya::ds4::gguf;
namespace rp = maya::ds4::recode_plan;

constexpr size_t kNoRc = ~(size_t) 0;

constexpr int E = 5120, FF = 2304;   // DeepSeek-V4.1-Flash's model dim and expert width
constexpr int kMaxTok = gg::kMxCpuMaxN;
constexpr float kLim = 10.0f;        // (the DS4 gate / up epilogue's limit)

inline double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ---- a fixed PRNG: splitmix64 (the same numbers everywhere) ----
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) { next(); }
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    uint64_t below(uint64_t n) { return n ? next() % n : 0; }
    double u() { return (double) (next() >> 11) * (1.0 / 9007199254740992.0); }
};

// a weighted pick from integer counts
struct Cdf {
    std::vector<uint64_t> cum;
    void set(const std::vector<uint64_t>& w) {
        cum.clear();
        uint64_t s = 0;
        for (uint64_t v : w) cum.push_back(s += v);
    }
    uint64_t total() const { return cum.empty() ? 0 : cum.back(); }
    int pick(Rng& r) const {
        if (total() == 0) return 0;
        const uint64_t x = r.below(total());
        return (int) (std::upper_bound(cum.begin(), cum.end(), x) - cum.begin());
    }
};

// ---- the profile (tools/ds4_lane_census.py's "# ds4 lane profile v1") ----
struct PLayer {
    int il = 0, est = 0, gu_kind = 0, dn_kind = 0;
    std::string gu, dn;
    uint64_t calls = 0, gu_raw = 0, dn_raw = 0, gu_rc = 0, dn_rc = 0;
    std::vector<uint64_t> K, G, R, H;
};
struct Profile {
    std::string source;
    uint64_t steps = 1;
    int experts = 0;
    std::vector<PLayer> layers;
};

inline bool read_profile(const std::string& path, Profile& p, std::string& err) {
    std::ifstream in(path);
    std::string line;
    if (!in || !std::getline(in, line) || line != "# ds4 lane profile v1") {
        err = path + ": not a ds4 lane profile v1 file";
        return false;
    }
    while (std::getline(in, line)) {
        std::istringstream ss(line);
        std::string k;
        if (!(ss >> k) || k[0] == '#') continue;
        if (k == "S") {
            ss >> p.source >> p.steps >> p.experts;
        } else if (k == "L") {
            PLayer l;
            ss >> l.il >> l.gu >> l.dn >> l.calls >> l.est >> l.gu_kind >> l.dn_kind >> l.gu_raw >> l.dn_raw >> l.gu_rc >> l.dn_rc;
            if (!ss) {
                err = "bad L line: " + line;
                return false;
            }
            p.layers.push_back(l);
        } else if (k == "K" || k == "G" || k == "R" || k == "H") {
            if (p.layers.empty()) {
                err = "histogram before a layer: " + line;
                return false;
            }
            std::vector<uint64_t>& v = k == "K" ? p.layers.back().K : k == "G" ? p.layers.back().G : k == "R" ? p.layers.back().R : p.layers.back().H;
            for (uint64_t x; ss >> x;) v.push_back(x);
        } else {
            err = "unexpected line: " + line;
            return false;
        }
    }
    for (const PLayer& l : p.layers)
        if (l.K.size() != 17 || l.G.size() != 17 || l.R.size() != 5 || std::none_of(l.H.begin(), l.H.end(), [](uint64_t w) { return w > 0; })) {
            err = "layer " + std::to_string(l.il) + ": histograms of the wrong size";
            return false;
        }
    if (p.layers.empty() || p.steps == 0) {
        err = "an empty profile";
        return false;
    }
    return true;
}

inline int type_of(const std::string& n) {   // (ggml's type ids; -1: not one the replay runs - MXFP4 layers take the other path)
    return n == "iq1_s" ? 19 : n == "iq1_m" ? 29 : n == "iq2_xxs" ? 16 : n == "iq2_xs" ? 17 : n == "iq2_s" ? 22
         : n == "iq3_xxs" ? 18 : n == "iq3_s" ? 21 : -1;
}

// ---- the recode cache's forms by kind (Q4xLayer::gu_kind / dn_kind in ds4_model.cu; q4x_kind_* ~L2857-2885, the same calls) ----
inline int q3x_kind_type(int kind) { return kind == 6 ? 16 : kind == 7 ? 17 : kind == 8 ? 22 : 0; }
inline bool use_gu_kind(int kind, int nt) { return kind != 0 && (kind != 5 || (nt <= 16 && gg::iq_cpu_iq1_lut_enabled())); }
inline size_t kind_rb(int kind, int n) {
    if (const int qt = q3x_kind_type(kind)) return gg::iq_cpu_q3x_row_bytes(qt, n);
    return kind == 5 ? gg::iq_cpu_iq1_lut_row_bytes(n)
         : kind == 1 ? gg::iq_cpu_q4x_row_bytes(n) : kind == 2 ? gg::iq_cpu_iq1x_row_bytes(n)
         : (kind == 3 || kind == 4) ? gg::iq_cpu_q4x16_row_bytes(n) : 0;
}
inline void kind_convert(int kind, const uint8_t* src, size_t src_row, int rows, int n, uint8_t* dst) {
    if (const int qt = q3x_kind_type(kind)) gg::iq_cpu_q3x_convert(qt, src, src_row, rows, n, dst);
    else if (kind == 5) gg::iq_cpu_iq1_lut_convert(src, src_row, rows, n, dst);
    else if (kind == 1) gg::iq_cpu_q4x_convert(src, src_row, rows, n, dst);
    else if (kind == 2) gg::iq_cpu_iq1x_convert(src, src_row, rows, n, dst);
    else if (kind == 3) gg::iq_cpu_q4x16_convert(17, src, src_row, rows, n, dst);
    else if (kind == 4) gg::iq_cpu_q4x16_convert(22, src, src_row, rows, n, dst);
}
inline void kind_gate_up(int kind, const gg::IqCpu& f, const uint8_t* gate, const uint8_t* up, const void* const* act, int nt,
                         float* const* ff, int r0, int r1, float lim) {
    if (q3x_kind_type(kind)) gg::iq_cpu_q3x_gate_up(f, gate, up, act, nt, ff, r0, r1, lim);
    else if (kind == 5) gg::iq_cpu_iq1_lut_gate_up(f, gate, up, act, nt, ff, r0, r1, lim);
    else if (kind == 1) gg::iq_cpu_q4x_gate_up(f, gate, up, act, nt, ff, r0, r1, lim);
    else if (kind == 2) gg::iq_cpu_iq1x_gate_up(f, gate, up, act, nt, ff, r0, r1, lim);
    else gg::iq_cpu_q4x16_gate_up(f, gate, up, act, nt, ff, r0, r1, lim);
}
inline void kind_down(int kind, const gg::IqCpu& f, const uint8_t* down, const void* const* hq, int nt, float* const* out, int r0, int r1) {
    if (q3x_kind_type(kind)) gg::iq_cpu_q3x_down(f, down, hq, nt, out, r0, r1);
    else if (kind == 1) gg::iq_cpu_q4x_down(f, down, hq, nt, out, r0, r1);
    else if (kind == 2) gg::iq_cpu_iq1x_down(f, down, hq, nt, out, r0, r1);
    else gg::iq_cpu_q4x16_down(f, down, hq, nt, out, r0, r1);
}

// ---- weights: a pool of P experts a format pair, part X's rows (gate, up, down) contiguous on node X ----
inline uint16_t f2h(float f) {   // (normal values only: the blocks' scales)
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    const int e = (int) ((u >> 23) & 0xff) - 127 + 15;
    return (uint16_t) (s | (uint32_t) std::max(1, std::min(30, e)) << 10 | ((u >> 13) & 0x3ffu));
}
// random blocks with weights' scales, ds4_lane_bench's fill() on one matrix: rows of rb bytes, k values a row, ggml type t
inline void fill_matrix(uint8_t* m, int rows, size_t rb, int k, int t, Rng& rng) {
    const size_t bytes = (size_t) rows * rb;
    size_t i = 0;
    for (; i + 8 <= bytes; i += 8) {
        const uint64_t v = rng.next();
        std::memcpy(m + i, &v, 8);
    }
    for (; i < bytes; ++i) m[i] = (uint8_t) rng.next();
    const size_t bb = rb / (size_t) (k / 256);   // (an i-quant's F16 d first in each 256-value block; IQ1_M's in its scale words)
    for (size_t b = 0; b + bb <= bytes; b += bb) {
        const uint16_t h = f2h(0.001f + 0.002f * (float) (rng.next() % 1000) / 1000.0f);
        if (t == 29)
            for (int q = 0; q < 4; ++q) {
                uint16_t sw;
                std::memcpy(&sw, m + b + 48 + 2 * q, 2);
                sw = (uint16_t) ((sw & 0x0FFFu) | (((h >> (4 * q)) & 0xFu) << 12));
                std::memcpy(m + b + 48 + 2 * q, &sw, 2);
            }
        else std::memcpy(m + b, &h, 2);
    }
}

struct Pair {
    std::string name;
    int tg = 0, td = 0, P = 0;
    gg::IqCpu fm;
    size_t gr = 0, dr = 0, part_bytes = 0;
    std::vector<uint8_t*> raw;   // per part: P experts of part_bytes
    int gu_kind = 0, dn_kind = 0;
    size_t gu_half = 0, dn_half = 0, rc_slot_bytes = 0;   // (rc_slot_bytes: both roles, one part)
    std::vector<size_t> rc_off;        // pool slot -> offset of its recoded copy in a part's slab (kNoRc: none)
    std::vector<uint8_t> rc_has_gu, rc_has_dn;   // pool slot -> which roles the copy holds (gate+up first, then down)
    std::vector<uint8_t*> rc_base;     // per part
    size_t rc_used = 0;                // bytes a part's slab holds
    int rc_n = 0;
    std::vector<uint64_t> heat;        // per slot: the layers' call counts it carries
    std::vector<double> rate;          // per slot: lane entries a decode step it carries (the plan's rate)
    std::vector<rp::NtHist> nt_hist;   // per slot: its entries' tokens (the plan's histogram)
    size_t blob() const { return 2 * (size_t) FF * gr + (size_t) E * dr; }
    const uint8_t* mat(int slot, int X, int r, int NH) const {   // part X's rows of gate (0), up (1), down (2)
        const size_t g = (size_t) (FF / NH) * gr;
        return raw[(size_t) X] + (size_t) slot * part_bytes + (r == 0 ? 0 : r == 1 ? g : 2 * g);
    }
    const uint8_t* rc_gu(int slot, int X) const {
        return rc_has_gu[(size_t) slot] ? rc_base[(size_t) X] + rc_off[(size_t) slot] : nullptr;
    }
    const uint8_t* rc_dn(int slot, int X) const {
        return rc_has_dn[(size_t) slot] ? rc_base[(size_t) X] + rc_off[(size_t) slot] + (rc_has_gu[(size_t) slot] ? 2 * gu_half : 0) : nullptr;
    }
};

// ---- recode policy: which experts of the pools get recoded copies within a budget ----
struct RcCand {
    int pair = 0, slot = 0;
    uint64_t heat = 0;
    double weight = 1.0;   // (the engine's preload: iq1x / iq1_lut layers x 2.5, the others x 1.0)
    size_t need = 0;       // bytes of the recoded copies, all parts
    // the gain policy's roles: kind (0: none), bytes (all parts), 256-weight blocks on one node; entries a decode step, their tokens
    int gu_kind = 0, dn_kind = 0;
    size_t gu_need = 0, dn_need = 0;
    uint64_t gu_blocks = 0, dn_blocks = 0;
    double rate = 0.0;
    rp::NtHist hist;
};
struct RcPick {
    int cand = 0;
    bool gu = false, dn = false;
};
// "prof": the engine's preload (q4x_init, ds4_model.cu ~L3026): score = (heat + 1) x weight, greedy by score until the
// budget (an entry that does not fit is skipped, the next tried), both roles of a pick.  "gain": ds4_recode_plan.hpp's plan
// (MAYA_DS4_Q4X_PLAN=gain) over the roles, `info` its summary.
inline std::vector<RcPick> choose_recode(const std::vector<RcCand>& cand, uint64_t budget, const std::string& policy,
                                         const rp::GainTable& table, int nodes, rp::Result* info, std::string& err, bool gate) {
    std::vector<RcPick> chosen;
    if (policy == "gain") {
        std::vector<rp::Item> items;
        std::vector<rp::NtHist> hists;
        for (size_t ci = 0; ci < cand.size(); ++ci) {
            const RcCand& c = cand[ci];
            hists.push_back(c.hist);
            if (c.gu_kind && c.gu_need) items.push_back({c.pair, c.slot, rp::kGu, c.gu_kind, c.gu_need, c.gu_blocks, c.rate, (int) ci});
            if (c.dn_kind && c.dn_need) items.push_back({c.pair, c.slot, rp::kDn, c.dn_kind, c.dn_need, c.dn_blocks, c.rate, (int) ci});
        }
        rp::Params pp;
        pp.budget = budget, pp.nodes = nodes, pp.gate = gate;
        const rp::Result r = rp::plan(table, items, hists, pp);
        if (info != nullptr) *info = r;
        for (const rp::Pick& pk : rp::merge_roles(items, r.chosen)) {   // (the candidates are in (pair, slot) order)
            const auto it = std::lower_bound(cand.begin(), cand.end(), std::make_pair(pk.layer, pk.expert),
                                             [](const RcCand& c, const std::pair<int, int>& k) { return std::make_pair(c.pair, c.slot) < k; });
            chosen.push_back({(int) (it - cand.begin()), pk.gu, pk.dn});
        }
        return chosen;
    }
    if (policy != "prof") {
        err = "unknown --recode-policy " + policy + " (prof, gain)";
        return {};
    }
    std::vector<int> order((size_t) cand.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = (int) i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return ((double) cand[(size_t) a].heat + 1.0) * cand[(size_t) a].weight > ((double) cand[(size_t) b].heat + 1.0) * cand[(size_t) b].weight;
    });
    uint64_t used = 0;
    for (int i : order)
        if (cand[(size_t) i].need > 0 && used + cand[(size_t) i].need <= budget) {
            used += cand[(size_t) i].need;
            chosen.push_back({i, cand[(size_t) i].gu_kind != 0, cand[(size_t) i].dn_kind != 0});
        }
    return chosen;
}

// ---- the sequence ----
struct Ent {
    int slot = 0, n = 0, rank = 0;
};
struct CallPlan {
    int layer = 0;   // index into the replay's layers
    uint32_t xseed = 0;
    std::vector<Ent> ents;
};
struct Seq {
    std::vector<std::vector<CallPlan>> steps;
    uint64_t hash = 0xcbf29ce484222325ull;
    size_t calls = 0, entries = 0, tokens = 0;
    int max_slots = 0, max_ents = 0, max_tok = 0;
    void mix(uint64_t v) {
        for (int i = 0; i < 8; ++i) hash = (hash ^ ((v >> (8 * i)) & 0xff)) * 0x100000001b3ull;
    }
};

struct LayerRun {
    const PLayer* p = nullptr;
    int pair = 0, P = 0;
    Cdf K, G, R;
    std::vector<int> perm;       // heat rank -> pool slot
    std::vector<int> perm_plan;  // the same for the recode policy's view of the heat (--recode-seed: the hot set the cache was built for)
};

inline Seq generate(const std::vector<LayerRun>& L, uint64_t seed, int steps, uint64_t prof_steps) {
    Seq s;
    Rng rng(seed);
    // Track logical experts before folding heat ranks onto the shared weight pools.
    std::vector<std::vector<uint64_t>> last;
    for (const LayerRun& lr : L) last.emplace_back(lr.p->H.size(), 0);
    std::vector<uint64_t> calls(L.size());
    for (int st = 0; st < steps; ++st) {
        s.steps.emplace_back();
        for (size_t li = 0; li < L.size(); ++li) {
            const LayerRun& lr = L[li];
            const double c = (double) lr.p->calls / (double) prof_steps;
            int ncalls = (int) c;
            if (rng.u() < c - (double) ncalls) ++ncalls;
            for (int q = 0; q < ncalls; ++q) {
                CallPlan cp;
                cp.layer = (int) li;
                cp.xseed = (uint32_t) rng.next();
                int k = lr.K.pick(rng) + 1;
                if (k >= 17) k += (int) rng.below(4);
                const uint64_t now = ++calls[li];
                auto& seen = last[li];
                const auto& heat = lr.p->H;
                for (int e = 0; e < k; ++e) {
                    const int rb = lr.R.total() ? lr.R.pick(rng) : -1;
                    // Sample heat conditioned on the requested last-use bucket. If the bucket
                    // is empty (including cold start), use all remaining positive heat.
                    auto eligible = [&](size_t r) {
                        const uint64_t d = now - seen[r];
                        return rb == (!seen[r] ? 4 : d <= 1 ? 0 : d <= 4 ? 1 : d <= 16 ? 2 : 3);
                    };
                    uint64_t all = 0, matched = 0;
                    for (size_t r = 0; r < heat.size(); ++r) {
                        if (seen[r] == now) continue;
                        all += heat[r];
                        if (eligible(r)) matched += heat[r];
                    }
                    if (!all) break;   // K can exceed the observed support
                    uint64_t draw = rng.below(matched ? matched : all);
                    size_t rank = 0;
                    for (; rank < heat.size(); ++rank) {
                        if (seen[rank] == now || (matched && !eligible(rank))) continue;
                        if (draw < heat[rank]) break;
                        draw -= heat[rank];
                    }
                    seen[rank] = now;
                    const int slot = lr.perm[rank % (size_t) lr.P];
                    int n = lr.G.pick(rng) + 1;
                    if (n >= 17) n += (int) rng.below(4);
                    for (; n > 0; n -= kMaxTok) cp.ents.push_back({slot, std::min(n, kMaxTok), (int) rank});   // (entries of at most 8 tokens)
                }
                int slots = 0, mt = 0;
                s.mix((uint64_t) st), s.mix((uint64_t) li), s.mix(cp.xseed), s.mix(cp.ents.size());
                for (const Ent& en : cp.ents) {
                    s.mix((uint64_t) en.rank);
                    s.mix((uint64_t) en.slot << 8 | (uint64_t) en.n);
                    slots += en.n, mt = std::max(mt, en.n);
                    s.tokens += (size_t) en.n;
                }
                s.max_slots = std::max(s.max_slots, slots), s.max_tok = std::max(s.max_tok, mt);
                s.max_ents = std::max(s.max_ents, (int) cp.ents.size());
                ++s.calls, s.entries += cp.ents.size();
                s.steps.back().push_back(std::move(cp));
            }
        }
    }
    return s;
}

// ---- cpus and the lane's pools ----
inline std::vector<int> parse_cpulist(const std::string& t) {
    std::vector<int> v;
    std::stringstream ss(t);
    for (std::string part; std::getline(ss, part, ',');) {
        const size_t d = part.find('-');
        const int a = std::atoi(part.c_str()), b = d == std::string::npos ? a : std::atoi(part.c_str() + d + 1);
        for (int c = a; c <= b; ++c) v.push_back(c);
    }
    return v;
}
inline std::vector<int> allowed_cpus() {
    std::vector<int> v;
#if !defined(_WIN32)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) == 0)
        for (int c = 0; c < CPU_SETSIZE; ++c)
            if (CPU_ISSET(c, &set)) v.push_back(c);
#endif
    return v;
}
// the physical cores' first logical CPU (Linux's thread_siblings_list) among `cpus`, in order; node < 0: any node
inline std::vector<int> physical_cpus(int node, bool smt = false, bool strict = false) {
    std::vector<int> allowed = allowed_cpus(), out;
    if (strict && allowed.empty()) return {};
    if (allowed.empty())
        for (unsigned c = 0; c < std::max(1u, std::thread::hardware_concurrency()); ++c) allowed.push_back((int) c);
    std::vector<int> on_node;
    if (node >= 0) {
        std::ifstream f("/sys/devices/system/node/node" + std::to_string(node) + "/cpulist");
        std::string t;
        if (f && std::getline(f, t)) on_node = parse_cpulist(t);
        if (strict && on_node.empty()) return {};
    }
    std::set<int> seen;
    std::vector<int> siblings;
    for (int c : allowed) {
        if (node >= 0 && !on_node.empty() && std::find(on_node.begin(), on_node.end(), c) == on_node.end()) continue;
        std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list");
        std::string t;
        int first = c;
        if (f && std::getline(f, t)) first = parse_cpulist(t).front();
        // A container may be allowed only the second SMT sibling.
        if (seen.insert(first).second) out.push_back(c);
        else if (smt) siblings.push_back(c);
    }
    out.insert(out.end(), siblings.begin(), siblings.end());
    return out;
}

struct Lane {
    int NH = 1;
    std::vector<std::unique_ptr<Pool>> pools;
    // as ds4_model.cu's run_nodes: every node's pool gets the batch, the caller helps part 0, then waits for all
    void run_nodes(int n, const std::function<void(int)>* f) {
        for (int X = 0; X < NH; ++X) pools[(size_t) X]->start(n, f[X]);
        pools[0]->help();
        for (int X = 0; X < NH; ++X) pools[(size_t) X]->wait();
    }
};

// ---- timing: per thread busy time (per job: two clock reads) ----
inline int my_slot() {
    static std::atomic<int> next{0};
    static thread_local int s = next.fetch_add(1);
    return s;
}
struct alignas(64) Busy {
    uint64_t ns = 0;
};

struct CallRec {
    int pair = 0, ne = 0, ntok = 0;
    double xq = 0, hq = 0, wall[2] = {0, 0}, longest[2] = {0, 0}, kern[2] = {0, 0}, total = 0;   // ms; [0] gate / up, [1] down
    double ovh(int p) const { return std::max(0.0, wall[p] - longest[p]); }
};
struct EntRec {
    int pair, n;
    double gu_us, dn_us;   // job time summed over threads
};

struct Exposure {
    size_t kind[recode_plan::kMaxKind + 1] = {}, fast[3] = {};
    size_t few_dn = 0;
    std::map<std::string, size_t> raw;
    // --check only. Count each selected weight matrix once per entry,
    // irrespective of row tiling and NUMA partitioning. These are logical
    // reads, not hardware counters (cache hits and rereads are invisible).
    bool detail = false;
    struct Work { uint64_t blocks = 0, bytes = 0; };
    std::map<std::tuple<int, int, int, int>, Work> work;

    void add_work(int role, int type, int recode, int nt, size_t raw_rb) {
        const int n = role == rp::kGu ? E : FF;
        const uint64_t rows = role == rp::kGu ? 2 * FF : E;
        auto& w = work[{role, type, recode, nt}];
        w.blocks += rows * (n / 256);
        w.bytes += rows * (recode ? kind_rb(recode, n) : raw_rb);
    }

    void print(char arm) const {
        std::printf("jobs arm %c: lut=%zu iq2_fast=%zu iq2_fast2=%zu iq1x=%zu q3x=%zu q4x=%zu q4x16=%zu",
                    arm, kind[5], fast[1], fast[2], kind[2], kind[6] + kind[7] + kind[8], kind[1], kind[3] + kind[4]);
        std::printf(" few_dn=%zu", few_dn);
        for (const auto& kv : raw) std::printf(" raw_%s=%zu", kv.first.c_str(), kv.second);
        std::printf("\n");
        for (const auto& [key, w] : work) {
            const auto [role, type, recode, nt] = key;
            std::printf("work arm %c: %s type=%d kind=%d nt=%d blocks=%llu weight_bytes=%llu\n",
                        arm, role == rp::kGu ? "gu" : "dn", type, recode, nt,
                        (unsigned long long) w.blocks, (unsigned long long) w.bytes);
        }
    }
};

struct Exec {
    const std::vector<Pair>* pairs = nullptr;
    const std::vector<LayerRun>* layers = nullptr;
    Lane* lane = nullptr;
    int threads = 1;
    std::vector<float> bank;   // 64 rows of x
    std::vector<uint8_t> aq;
    std::vector<float> xhd, yd;
    Busy busy[128];
    std::vector<std::atomic<uint64_t>> ent_gu, ent_dn;
    long jobs_env = 0;
    int rows_gu = 0, rows_dn = 0;   // (--job-rows: fixed rows a gate+up / down job; 0: lane_rows())
    uint8_t* aq_n1 = nullptr;       // (--act-local: node 1's own copy of the quantized x and h rows; its jobs read these)
    bool wave = false;
    rp::NtGate nt_gate;

    void init(const Seq& s) {
        // Align both copies equally so packed_qs has the same offset after --act-local memcpy.
        aq.assign((size_t) (kMaxTok + s.max_slots) * E * 4 + 63, 0);
        xhd.assign((size_t) s.max_slots * FF, 0.f);
        yd.assign((size_t) s.max_slots * E, 0.f);
        std::vector<std::atomic<uint64_t>> a((size_t) s.max_ents * 3 + 8), b((size_t) s.max_ents * 3 + 8);
        ent_gu.swap(a), ent_dn.swap(b);
        Rng r(99);
        bank.resize((size_t) 64 * E);
        for (float& v : bank) v = (float) ((r.u() + r.u() + r.u() - 1.5) * 0.04);
        const char* j = std::getenv("MAYA_DS4_LANE_JOBS");
        if (j == nullptr) j = std::getenv("DS4_LANE_JOBS");
        jobs_env = j != nullptr ? std::max(0L, std::strtol(j, nullptr, 10)) : 0L;
        const char* w = std::getenv("MAYA_DS4_LANE_WAVE");
        if (w == nullptr) w = std::getenv("DS4_LANE_WAVE");
        wave = lane_wave_enabled(w);
    }
    // rows a job (ds4_model.cu's lane_rows, ~L14491: lane_row_block over the pool's threads)
    int lane_rows(int rows_per_node, int ne, int jobs_unit, int wave_unit, int wave_max_r) const {
        return lane_row_block(rows_per_node, ne, lane->pools[0]->size(), jobs_env, jobs_unit, wave, wave_unit, wave_max_r);
    }

    // one cpu_experts_iq call; rc_on: the recode cache's forms where a slot has them (off: raw rows only - the control)
    void call(const CallPlan& cp, bool rc_on, CallRec& rec, std::vector<EntRec>* er, Exposure& jobs) {
        const LayerRun& lr = (*layers)[(size_t) cp.layer];
        const Pair& pr = (*pairs)[(size_t) lr.pair];
        gg::IqCpu fm = pr.fm;
        fm.lane.packed = w15::get(w15::lane_pack) != 0;
        fm.lane.lines = w15::get(w15::lane_lines) != 0;
        const int NH = lane->NH, FFh = FF / NH, Eh = E / NH, ne = (int) cp.ents.size();
        const int RB = rows_gu > 0 ? rows_gu : lane_rows(FFh, ne, 8, 4, 96), RD = rows_dn > 0 ? rows_dn : lane_rows(Eh, ne, 8, 8, 96);   // rows a job: gate / up, down
        const int GB = (FFh + RB - 1) / RB, DB = (Eh + RD - 1) / RD;
        std::vector<int> ord((size_t) ne), slot0((size_t) ne);
        int ntok = 0, sl = 0;
        for (int j = 0; j < ne; ++j) {
            ord[(size_t) j] = j;
            slot0[(size_t) j] = sl, sl += cp.ents[(size_t) j].n;
            ntok = std::max(ntok, cp.ents[(size_t) j].n);
        }
        if (ne > 1)   // (DS4_LANE_LPT, on by default: the longest entries first, the ties in their order)
            std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return cp.ents[(size_t) a].n > cp.ents[(size_t) b].n; });
        rec = CallRec();
        rec.pair = lr.pair, rec.ne = ne, rec.ntok = ntok;
        for (int j = 0; j < ne; ++j) ent_gu[(size_t) j].store(0, std::memory_order_relaxed), ent_dn[(size_t) j].store(0, std::memory_order_relaxed);
        auto* a = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(aq.data()) + 63) & ~uintptr_t(63));
        auto xrow = [&](int t) { return bank.data() + (size_t) ((cp.xseed + (uint32_t) t * 7u) % 64u) * E; };
        const double c0 = now_ms();
        for (int t = 0; t < ntok; ++t) {
            gg::iq_cpu_quant(fm.gu_act, xrow(t), E, a + (size_t) t * E * 4);   // (each token's x once)
            if (fm.lane.packed) gg::lane_pack_qs(a + (size_t) t * E * 4, E / 256, 0, E / 256);
        }
        if (aq_n1 != nullptr) std::memcpy(aq_n1, a, (size_t) ntok * E * 4);   // (--act-local: node 1's copy of the x rows, counted as x-quant)
        const double c1 = now_ms();
        rec.xq = c1 - c0;

        // body(X, j) runs a job and returns its entry's index (its time goes to that entry's account)
        auto timed = [&](int phase, int n, std::vector<std::atomic<uint64_t>>& acct, const std::function<int(int, int)>& body) {
            for (Busy& b : busy) b.ns = 0;
            std::function<void(int)> f[4];
            for (int X = 0; X < NH; ++X)
                f[X] = [&, X](int j) {
                    const auto t0 = std::chrono::steady_clock::now();
                    const int ei = body(X, j);
                    const uint64_t dt = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
                    busy[my_slot()].ns += dt;
                    acct[(size_t) ei].fetch_add(dt, std::memory_order_relaxed);
                };
            const double w0 = now_ms();
            lane->run_nodes(n, f);
            rec.wall[phase] = now_ms() - w0;
            uint64_t sum = 0, mx = 0;
            for (const Busy& b : busy) sum += b.ns, mx = std::max(mx, b.ns);
            rec.kern[phase] = (double) sum * 1e-6, rec.longest[phase] = (double) mx * 1e-6;
        };
        // step 0: entry ord[j / GB]'s gate / up band j % GB over node X's rows (part X's rows of h)
        timed(0, ne * GB, ent_gu, [&](int X, int j) {
            const int ei = ord[(size_t) (j / GB)];
            const Ent& en = cp.ents[(size_t) ei];
            const int r0 = (j % GB) * RB, r1 = std::min(FFh, r0 + RB);   // (rows of part X)
            const void* ap[kMaxTok];
            float* hp[kMaxTok];
            const uint8_t* ab = X == 1 && aq_n1 != nullptr ? aq_n1 : a;
            for (int i = 0; i < en.n; ++i) {
                ap[i] = ab + (size_t) i * E * 4;
                hp[i] = xhd.data() + (size_t) (slot0[(size_t) ei] + i) * FF + (size_t) X * FFh;
            }
            const uint8_t* q4g = rc_on && use_gu_kind(pr.gu_kind, en.n) && nt_gate(rp::kGu, pr.gu_kind, en.n)
                               ? pr.rc_gu(en.slot, X) : nullptr;
            if (q4g != nullptr) kind_gate_up(pr.gu_kind, fm, q4g, q4g + pr.gu_half, ap, en.n, hp, r0, r1, kLim);
            else gg::iq_cpu_gate_up(fm, pr.mat(en.slot, X, 0, NH), pr.mat(en.slot, X, 1, NH), ap, en.n, hp, r0, r1, kLim);
            return ei;
        });
        // step 1: each entry's h quantized, serial on the caller
        const double h0 = now_ms();
        for (int j = 0; j < ne; ++j) {
            const int ei = ord[(size_t) j];
            for (int i = 0; i < cp.ents[(size_t) ei].n; ++i) {
                uint8_t* dst = a + (size_t) (kMaxTok + slot0[(size_t) ei] + i) * E * 4;
                gg::iq_cpu_quant(fm.d_act, xhd.data() + (size_t) (slot0[(size_t) ei] + i) * FF, FF, dst);
                if (fm.lane.packed) gg::lane_pack_qs(dst, FF / 256, 0, FF / 256);
            }
        }
        if (aq_n1 != nullptr) {   // (--act-local: node 1's copy of the h rows: slots' rows past the window)
            int slots = 0;
            for (const Ent& en : cp.ents) slots += en.n;
            std::memcpy(aq_n1 + (size_t) kMaxTok * E * 4, a + (size_t) kMaxTok * E * 4, (size_t) slots * E * 4);
        }
        rec.hq = now_ms() - h0;
        // step 2: entry ord[j / DB]'s down band j % DB
        timed(1, ne * DB, ent_dn, [&](int X, int j) {
            const int ei = ord[(size_t) (j / DB)];
            const Ent& en = cp.ents[(size_t) ei];
            const int r0 = (j % DB) * RD, r1 = std::min(Eh, r0 + RD);
            const void* hp[kMaxTok];
            float* yp[kMaxTok];
            const uint8_t* ab = X == 1 && aq_n1 != nullptr ? aq_n1 : a;
            for (int i = 0; i < en.n; ++i) {
                hp[i] = ab + (size_t) (kMaxTok + slot0[(size_t) ei] + i) * E * 4;
                yp[i] = yd.data() + (size_t) (slot0[(size_t) ei] + i) * E + (size_t) X * Eh;
            }
            const uint8_t* q4d = rc_on && pr.dn_kind && nt_gate(rp::kDn, pr.dn_kind, en.n)
                               ? pr.rc_dn(en.slot, X) : nullptr;
            if (q4d != nullptr) kind_down(pr.dn_kind, fm, q4d, hp, en.n, yp, r0, r1);
            else gg::iq_cpu_down(fm, pr.mat(en.slot, X, 2, NH), hp, en.n, yp, r0, r1);
            return ei;
        });
        rec.total = now_ms() - c0;
        // Every band of an entry takes the same dispatch on both nodes. Count on the
        // caller after timing, with the live switches still fixed for this segment.
        for (const Ent& en : cp.ents) {
            const bool gu = rc_on && use_gu_kind(pr.gu_kind, en.n) && nt_gate(rp::kGu, pr.gu_kind, en.n) &&
                            pr.rc_has_gu[(size_t) en.slot];
            const bool dn = rc_on && pr.dn_kind && nt_gate(rp::kDn, pr.dn_kind, en.n) && pr.rc_has_dn[(size_t) en.slot];
            if (gu) jobs.kind[pr.gu_kind] += NH * GB;
            else jobs.raw[lr.p->gu] += NH * GB;
            if (dn) jobs.kind[pr.dn_kind] += NH * DB;
            else if (gg::iq_cpu_uses_few_rows(pr.td, fm.n_ff, en.n)) jobs.few_dn += NH * DB;
            else if (const int k = gg::iq_cpu_iq2_down_kernel(pr.td, en.n))
                jobs.fast[k] += NH * DB;
            else jobs.raw[lr.p->dn] += NH * DB;
            if (jobs.detail) {
                jobs.add_work(rp::kGu, pr.tg, gu ? pr.gu_kind : 0, en.n, pr.gr);
                jobs.add_work(rp::kDn, pr.td, dn ? pr.dn_kind : 0, en.n, pr.dr);
            }
        }
        if (er != nullptr)
            for (int j = 0; j < ne; ++j)
                er->push_back({lr.pair, cp.ents[(size_t) j].n, (double) ent_gu[(size_t) j].load() * 1e-3, (double) ent_dn[(size_t) j].load() * 1e-3});
    }
    // the outputs' bits of the call just run: its slots' y rows
    uint64_t hash_out(const CallPlan& cp, uint64_t h) const {
        int sl = 0;
        for (const Ent& en : cp.ents) sl += en.n;
        const size_t n = (size_t) sl * E / 2;
        for (size_t i = 0; i < n; ++i) {
            uint64_t word;
            std::memcpy(&word, yd.data() + 2 * i, sizeof word);
            h = (h ^ word) * 0x9E3779B97F4A7C15ull, h ^= h >> 29;
        }
        return h;
    }
};

// ---- statistics ----
inline double quant(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const double x = q * (double) (v.size() - 1);
    const size_t i = (size_t) x;
    return i + 1 < v.size() ? v[i] + (v[i + 1] - v[i]) * (x - (double) i) : v[i];
}
struct StepRec {
    double total = 0, xq = 0, gu = 0, hq = 0, dn = 0, ovh = 0, wait = 0, kern = 0;
};
struct Segment {
    int arm = 0, round = 0, idx = 0;
    uint64_t hash = 0;
    Exposure jobs;
    std::vector<StepRec> steps;
    std::vector<CallRec> calls;
    std::vector<EntRec> ents;
    double total_ms = 0;
};

inline bool w15_live_id(const std::string& name, w15::Id& out) {
    if (name == "lane_q3x") return out = w15::lane_q3x, true;
    if (name == "lane_pack") return out = w15::lane_pack, true;
    if (name == "lane_lines") return out = w15::lane_lines, true;
    if (name == "lane_swiglu_avx2") return out = w15::lane_swiglu_avx2, true;
    return false;
}
inline bool set_w15_switch(const std::string& name, int v) {
    w15::Id id = w15::kNone;
    if (!w15_live_id(name, id)) return false;
    if (v < w15::kDefs[id].lo || v > w15::kDefs[id].hi) return false;
    w15::g_val[id].store(v, std::memory_order_relaxed);
    return true;
}
inline bool parse_switches(bool w15_only, const std::string& s, std::vector<std::pair<std::string, int>>& out, std::string& err) {
    std::stringstream ss(s);
    for (std::string kv; std::getline(ss, kv, ',');) {
        if (kv.empty()) continue;
        const size_t eq = kv.find('=');
        if (eq == std::string::npos) {
            err = "entry '" + kv + "' is not name=value";
            return false;
        }
        const std::string name = kv.substr(0, eq);
        int v = 0;
        const auto end = kv.data() + kv.size();
        const auto parsed = std::from_chars(kv.data() + eq + 1, end, v);
        if (parsed.ec != std::errc{} || parsed.ptr != end) {
            err = "invalid switch value: " + kv;
            return false;
        }
        if (!set_w15_switch(name, v) && (w15_only || !gg::iq_cpu_live_set(name.c_str(), v))) {
            err = "unknown switch or value: " + kv;
            return false;
        }
        out.push_back({name, v});
    }
    return true;
}
inline void reset_w15_switches(const std::vector<std::pair<std::string, int>>& base = {}) {
    w15::g_val[w15::lane_q3x].store(0, std::memory_order_relaxed);
    w15::g_val[w15::lane_pack].store(0, std::memory_order_relaxed);
    w15::g_val[w15::lane_lines].store(0, std::memory_order_relaxed);
    w15::g_val[w15::lane_swiglu_avx2].store(0, std::memory_order_relaxed);
    for (const auto& kv : base) set_w15_switch(kv.first, kv.second);
}

inline void reset_live(const std::vector<std::pair<std::string, int>>& w15_base = {}) {
    for (int i = 0; i < gg::iq_cpu_live_count(); ++i) gg::iq_cpu_live_set(gg::iq_cpu_live_name(i), -1);
    reset_w15_switches(w15_base);
}

inline std::string json_str(const std::string& s) {
    std::string o = "\"";
    for (char c : s) o += c == '"' || c == '\\' ? std::string("\\") + c : std::string(1, c);
    return o + "\"";
}

// ---- main ----
inline int replay_main(int argc, char** argv) {
    std::string profile_path, abba, json_path, recode = "none", rc_policy = "prof", rc_gain, job_rows, w15_arg;
    uint64_t seed = 1, plan_seed = 0;
    bool have_plan_seed = false;
    int steps = 100, layers_max = 0, P = 0, parts = 1, threads = 0, rounds = 1, spin_us = 20000;
    double warm_s = 65.0, rc_mb = 0.0, rc_pct = 0.0, rc_horizon = 0.0;
    bool check = false, act_local = false, nt_gate_on = false, smt = false, first_touch = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> std::string { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
        if (a == "--replay") profile_path = val();
        else if (a == "--seed") seed = std::strtoull(val().c_str(), nullptr, 10);
        else if (a == "--recode-seed") plan_seed = std::strtoull(val().c_str(), nullptr, 10), have_plan_seed = true;
        else if (a == "--steps") steps = std::max(1, std::atoi(val().c_str()));
        else if (a == "--layers-max") layers_max = std::atoi(val().c_str());
        else if (a == "--experts-per-layer") P = std::atoi(val().c_str());
        else if (a == "--parts") parts = std::atoi(val().c_str());
        else if (a == "--threads") threads = std::atoi(val().c_str());
        else if (a == "--warmup-s") warm_s = std::atof(val().c_str());
        else if (a == "--abba") abba = val();
        else if (a == "--rounds") rounds = std::max(1, std::atoi(val().c_str()));
        else if (a == "--check") check = true;
        else if (a == "--json") json_path = val();
        else if (a == "--recode") recode = val();
        else if (a == "--recode-mb") rc_mb = std::atof(val().c_str());
        else if (a == "--recode-policy") rc_policy = val();
        else if (a == "--recode-pct") rc_pct = std::atof(val().c_str());
        else if (a == "--recode-gain") rc_gain = val();
        else if (a == "--recode-horizon") rc_horizon = std::atof(val().c_str());
        else if (a == "--job-rows") job_rows = val();
        else if (a == "--w15") w15_arg = val();
        else if (a == "--nt-gate") nt_gate_on = true;
        else if (a == "--act-local") act_local = true;
        else if (a == "--smt") smt = true;
        else if (a == "--first-touch") first_touch = true;
        else if (a == "--spin-us") spin_us = std::atoi(val().c_str());
        else {
            std::fprintf(stderr, "replay: unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    std::string err;
    Profile prof;
    if (!read_profile(profile_path, prof, err)) {
        std::fprintf(stderr, "replay: %s\n", err.c_str());
        return 2;
    }
    if (parts != 1 && parts != 2) {
        std::fprintf(stderr, "replay: --parts is 1 or 2\n");
        return 2;
    }
    if (recode != "none" && recode != "iq1x" && recode != "iq1_lut" && recode != "q3x_iq1x" && recode != "only_q3x") {
        std::fprintf(stderr, "replay: --recode is iq1x, iq1_lut, q3x_iq1x, only_q3x or none\n");
        return 2;
    }
    std::vector<std::pair<std::string, int>> w15_base;
    if (!w15_arg.empty() && !parse_switches(true, w15_arg, w15_base, err)) {
        std::fprintf(stderr, "replay: --w15 %s\n", err.c_str());
        return 2;
    }
    reset_w15_switches(w15_base);
    const int NH = parts;
    if (!have_plan_seed) plan_seed = seed;

    // the layers and their format pairs
    std::vector<Pair> pairs;
    std::vector<LayerRun> L;
    for (const PLayer& pl : prof.layers) {
        if (layers_max > 0 && (int) L.size() >= layers_max) break;
        const int tg = type_of(pl.gu), td = type_of(pl.dn);
        if (tg < 0 || td < 0) {
            std::fprintf(stderr, "replay: layer %d (%s / %s) skipped: not an i-quant pair\n", pl.il, pl.gu.c_str(), pl.dn.c_str());
            continue;
        }
        size_t pi = 0;
        for (; pi < pairs.size(); ++pi)
            if (pairs[pi].tg == tg && pairs[pi].td == td) break;
        if (pi == pairs.size()) {
            Pair pr;
            pr.name = pl.gu + "/" + pl.dn, pr.tg = tg, pr.td = td;
            if (!gg::iq_cpu_fmt(tg, td, E, FF, pr.fm, err)) {
                std::fprintf(stderr, "replay: layer %d skipped: %s\n", pl.il, err.c_str());
                continue;
            }
            pr.gr = pr.fm.gu_row, pr.dr = pr.fm.d_row;
            pairs.push_back(std::move(pr));
        }
        LayerRun lr;
        lr.p = &pl, lr.pair = (int) pi;
        L.push_back(std::move(lr));
    }
    if (L.empty()) {
        std::fprintf(stderr, "replay: no layer to replay\n");
        return 2;
    }
    if (P <= 0) {   // the pools' raw bytes near 400 MB (above L3), 2..32 experts a pair
        size_t blob = 0;
        for (const Pair& p : pairs) blob += p.blob();
        P = (int) std::max<size_t>(2, std::min<size_t>(32, (400ull << 20) / std::max<size_t>(1, blob)));
    }
    for (LayerRun& lr : L) {
        lr.P = P;
        lr.K.set(lr.p->K), lr.G.set(lr.p->G), lr.R.set(lr.p->R);
        for (int v = 0; v < 2; ++v) {   // (the heat rank -> pool slot map: a seeded shuffle; v 1: the policy's, --recode-seed)
            Rng pr((v ? plan_seed : seed) * 1000003ull + (uint64_t) lr.p->il);
            std::vector<int>& perm = v ? lr.perm_plan : lr.perm;
            perm.resize((size_t) P);
            for (int i = 0; i < P; ++i) perm[(size_t) i] = i;
            for (int i = P - 1; i > 0; --i) std::swap(perm[(size_t) i], perm[pr.below((uint64_t) i + 1)]);
        }
    }
    const Seq seq = generate(L, seed, steps, prof.steps);
    char hbuf[32];
    std::snprintf(hbuf, sizeof hbuf, "%016llx", (unsigned long long) seq.hash);
    std::printf("replay: profile %s (%s, %zu layers, %llu steps), seed %llu: %d steps = %zu lane calls, %zu entries, %zu tokens, sequence hash %s\n",
                profile_path.c_str(), prof.source.c_str(), L.size(), (unsigned long long) prof.steps, (unsigned long long) seed, steps,
                seq.calls, seq.entries, seq.tokens, hbuf);
    using Experts = std::set<std::pair<int, int>>;
    Experts logical, pooled;
    for (size_t i = 0; i < seq.steps.size(); ++i) {
        Experts step_logical, step_pooled;
        for (const CallPlan& cp : seq.steps[i]) {
            for (const Ent& en : cp.ents) {
                step_logical.emplace(cp.layer, en.rank);
                step_pooled.emplace(L[(size_t) cp.layer].pair, en.slot);
            }
        }
        logical.insert(step_logical.begin(), step_logical.end());
        pooled.insert(step_pooled.begin(), step_pooled.end());
        std::printf("replay: step %zu distinct layer/expert=%zu pool experts=%zu\n", i + 1, step_logical.size(), step_pooled.size());
    }
    std::printf("replay: overall distinct layer/expert=%zu pool experts=%zu\n", logical.size(), pooled.size());
    if (seq.calls == 0) {
        std::fprintf(stderr, "replay: the sequence has no lane call\n");
        return 2;
    }

    // The caller participates in part 0. Both pools need the same number of CPUs.
    if (first_touch && NH != 2) {
        std::fprintf(stderr, "replay: --first-touch needs --parts 2\n");
        return 2;
    }
    const bool strict = smt || first_touch;
    std::vector<int> cpus0 = physical_cpus(NH > 1 ? 0 : -1, smt, strict);
    std::vector<int> cpus1 = NH > 1 ? physical_cpus(1, smt, strict) : std::vector<int>{};
    if (threads <= 0) threads = strict && NH == 2 ? 2 * (int) std::min(cpus0.size(), cpus1.size())
                                                  : (int) (cpus0.size() + cpus1.size());
    if (strict && (threads == 0 || threads % NH != 0)) {
        std::fprintf(stderr, "replay: need a positive, even split over the selected parts\n");
        return 2;
    }
    if (threads > 128) {
        std::fprintf(stderr, "replay: at most 128 threads supported for busy time accounting\n");
        return 2;
    }
    const int per_node = std::max(1, threads / NH);
    if (!strict && NH == 1 && (int) cpus0.size() < per_node) {   // (fewer physical cores than threads asked, a CI runner: any allowed CPU)
        std::fprintf(stderr, "replay: only %zu physical cores allowed for %d threads: using the allowed logical CPUs\n", cpus0.size(), per_node);
        cpus0 = allowed_cpus();
        if ((int) cpus0.size() < per_node)
            for (int c = (int) cpus0.size(); c < per_node; ++c) cpus0.push_back(cpus0.empty() ? 0 : cpus0[(size_t) c % cpus0.size()]);
    }
    if ((int) cpus0.size() < per_node || (NH > 1 && (int) cpus1.size() < per_node)) {
        std::fprintf(stderr, "replay: %d threads a node requested, %zu / %zu %s allowed\n", per_node,
                     cpus0.size(), cpus1.size(), smt ? "logical CPUs" : "physical cores");
        return 2;
    }
    if (strict) {
        std::set<int> used;
        for (int x = 0; x < NH; ++x) {
            std::printf("replay: part %d CPUs", x);
            for (int i = 0; i < per_node; ++i) {
                const int cpu = (x ? cpus1 : cpus0)[i];
                if (!used.insert(cpu).second) {
                    std::fprintf(stderr, "replay: CPU %d selected twice\n", cpu);
                    return 2;
                }
                std::printf(" %d", cpu);
            }
            std::printf("\n");
        }
    }
    Lane lane;
    lane.NH = NH;
    {
        std::vector<int> v0(cpus0.begin() + 1, cpus0.begin() + per_node);   // (workers; the caller is cpus0[0])
        lane.pools.push_back(std::make_unique<Pool>(per_node - 1, v0, spin_us));
        if (NH > 1) lane.pools.push_back(std::make_unique<Pool>(per_node, std::vector<int>(cpus1.begin(), cpus1.begin() + per_node), spin_us));
        os::pin_self(cpus0[0]);
    }
    threads = per_node * NH;

    // Populate the pages on the destination socket, then return the caller to part 0.
    // This is a placement request. Verify the resulting distribution separately.
    auto allocate = [&](size_t bytes, int part) -> uint8_t* {
        if (!first_touch) return (uint8_t*) os::anon_alloc(bytes, NH > 1 ? part : -1, NH);
        const int cpu = (part ? cpus1 : cpus0).front();
        os::pin_self(cpu);
        if (allowed_cpus() != std::vector<int>{cpu}) {
            std::fprintf(stderr, "replay: first touch could not pin CPU %d\n", cpu);
            return nullptr;
        }
        auto* p = (uint8_t*) os::anon_alloc(bytes, -1, NH);
        if (p) std::memset(p, 0, bytes);
        os::pin_self(cpus0.front());
        if (allowed_cpus() != std::vector<int>{cpus0.front()}) {
            std::fprintf(stderr, "replay: failed to return to the first CPU\n");
            os::anon_free(p, bytes);
            return nullptr;
        }
        return p;
    };

    // weights
    size_t raw_bytes = 0, rc_bytes = 0;
    for (size_t pi = 0; pi < pairs.size(); ++pi) {
        Pair& pr = pairs[pi];
        pr.P = P;
        const int FFh = FF / NH, Eh = E / NH;
        pr.part_bytes = (2 * (size_t) FFh * pr.gr + (size_t) Eh * pr.dr + 4095) & ~(size_t) 4095;
        for (int X = 0; X < NH; ++X) {
            uint8_t* m = allocate(pr.part_bytes * (size_t) P, X);
            if (m == nullptr) {
                std::fprintf(stderr, "replay: out of memory for %s's weights (%zu MB): lower --experts-per-layer\n", pr.name.c_str(),
                             pr.part_bytes * (size_t) P >> 20);
                return 2;
            }
            pr.raw.push_back(m);
            raw_bytes += pr.part_bytes * (size_t) P;
            for (int e = 0; e < P; ++e) {
                Rng rng(1234 + pi * 100003 + (uint64_t) e * 1009 + (uint64_t) X);
                uint8_t* base = m + (size_t) e * pr.part_bytes;
                fill_matrix(base, FFh, pr.gr, E, pr.tg, rng);
                fill_matrix(base + (size_t) FFh * pr.gr, FFh, pr.gr, E, pr.tg, rng);
                fill_matrix(base + 2 * (size_t) FFh * pr.gr, Eh, pr.dr, FF, pr.td, rng);
            }
        }
        gg::iq_cpu_prepare_rows(pr.tg);
        gg::iq_cpu_prepare_rows(pr.td);
        pr.rc_off.assign((size_t) P, kNoRc);
        pr.rc_has_gu.assign((size_t) P, 0), pr.rc_has_dn.assign((size_t) P, 0);
        pr.heat.assign((size_t) P, 0);
        pr.rate.assign((size_t) P, 0.0);
        pr.nt_hist.assign((size_t) P, rp::NtHist());
        for (rp::NtHist& h : pr.nt_hist) std::fill(h.w, h.w + rp::kMaxNt, 0.0);
    }
    gg::iq_cpu_row_hint(E);

    // the recode cache's forms: kinds by format (Q4xLayer's), the copies by the policy within --recode-mb
    rp::NtGate active_gate;
    if (recode != "none") {
        for (Pair& pr : pairs) {
            const bool use_q3x = recode == "q3x_iq1x" || recode == "only_q3x";
            const int mg = use_q3x
                ? (pr.tg == 19 ? (recode == "q3x_iq1x" ? 2 : 0) : pr.tg == 16 ? 6 : pr.tg == 17 ? 7 : pr.tg == 22 ? 8 : 0)
                : (pr.tg == 19 ? (recode == "iq1x" ? 2 : 5) : pr.tg == 16 ? 1 : pr.tg == 17 ? 3 : pr.tg == 22 ? 4 : 0);
            const int md = use_q3x
                ? (pr.td == 19 ? (recode == "q3x_iq1x" ? 2 : 0) : pr.td == 16 ? 6 : pr.td == 17 ? 7 : pr.td == 22 ? 8 : 0)
                : (pr.td == 16 ? 1 : pr.td == 17 ? 3 : pr.td == 22 ? 4 : 0);
            const bool g_ok = q3x_kind_type(mg) ? gg::iq_cpu_q3x_ok(pr.tg)
                            : mg == 2 ? gg::iq_cpu_iq1x_ok(pr.tg) : mg == 5 ? gg::iq_cpu_iq1_lut_ok(pr.tg) : mg == 1 ? gg::iq_cpu_q4x_ok(pr.tg)
                            : (mg == 3 || mg == 4) ? gg::iq_cpu_q4x16_ok(pr.tg) : false;
            const bool d_ok = q3x_kind_type(md) ? gg::iq_cpu_q3x_ok(pr.td)
                            : md == 2 ? gg::iq_cpu_iq1x_ok(pr.td) : md == 1 ? gg::iq_cpu_q4x_ok(pr.td)
                            : (md == 3 || md == 4) ? gg::iq_cpu_q4x16_ok(pr.td) : false;
            pr.gu_kind = g_ok ? mg : 0, pr.dn_kind = d_ok ? md : 0;
            const int FFh = FF / NH, Eh = E / NH;
            if (pr.gu_kind) {
                const int rows = pr.gu_kind == 5 ? (FFh + 15) / 16 * 16 : FFh;   // (iq1_lut: row_bytes x round_up(rows, 16))
                pr.gu_half = (kind_rb(pr.gu_kind, E) * (size_t) rows + 63) & ~(size_t) 63;
            }
            if (pr.dn_kind) pr.dn_half = (kind_rb(pr.dn_kind, FF) * (size_t) Eh + 63) & ~(size_t) 63;
            pr.rc_slot_bytes = (pr.gu_kind ? 2 * pr.gu_half : 0) + pr.dn_half;
        }
        for (const LayerRun& lr : L) {   // (the heat each pool slot carries: its rank's calls, summed over the layers)
            for (size_t r = 0; r < lr.p->H.size(); ++r) pairs[(size_t) lr.pair].heat[(size_t) lr.perm_plan[r % (size_t) P]] += lr.p->H[r];
            // the plan's rate and tokens: the layer's lane entries a decode step spread by the heat's shares, the layer's
            // entries' tokens (G: tokens an expert per call, 1..16 and 17+; past 8 tokens an entry is split in entries of 8)
            double ks = 0.0, kn = 0.0, hs = 0.0;
            for (size_t i = 0; i < lr.p->K.size(); ++i) ks += (double) lr.p->K[i] * (double) (i + 1 + (i == 16 ? 1 : 0)), kn += (double) lr.p->K[i];
            for (uint64_t v : lr.p->H) hs += (double) v;
            const double ent_step = kn > 0.0 ? (double) lr.p->calls / (double) prof.steps * ks / kn : 0.0;
            double groups = 0.0, ew[rp::kMaxNt] = {};
            for (size_t i = 0; i < lr.p->G.size(); ++i) {
                const double v = (double) lr.p->G[i];
                groups += v;
                const int n = (int) i + 1;
                if (n <= rp::kMaxNt) ew[n - 1] += v;
                else if (n <= 16) ew[rp::kMaxNt - 1] += v, ew[n - rp::kMaxNt - 1] += v;
                else ew[rp::kMaxNt - 1] += 2.0 * v, ew[1] += v;   // (17+: ~18 tokens = 8 + 8 + 2)
            }
            double es = 0.0;
            for (double v : ew) es += v;
            // K counts groups, while the histogram and the gain table count split entries.
            const double split_step = groups > 0.0 ? ent_step * es / groups : ent_step;
            for (size_t r = 0; r < lr.p->H.size() && hs > 0.0; ++r) {
                Pair& pr = pairs[(size_t) lr.pair];
                const size_t sl = (size_t) lr.perm_plan[r % (size_t) P];
                const double rt = split_step * (double) lr.p->H[r] / hs;
                pr.rate[sl] += rt;
                for (int k = 0; k < rp::kMaxNt && es > 0.0; ++k) pr.nt_hist[sl].w[k] += rt * ew[k] / es;
            }
        }
        std::vector<RcCand> cand;
        size_t need_all = 0;
        for (size_t pi = 0; pi < pairs.size(); ++pi) {
            const Pair& pr = pairs[pi];
            if (pr.rc_slot_bytes == 0) continue;
            for (int e = 0; e < P; ++e) {
                RcCand c;
                c.pair = (int) pi, c.slot = e, c.heat = pr.heat[(size_t) e];
                c.weight = (pr.gu_kind == 2 || pr.gu_kind == 5 || pr.dn_kind == 2) ? 2.5 : 1.0;
                c.need = pr.rc_slot_bytes * (size_t) NH;
                c.gu_kind = pr.gu_kind, c.dn_kind = pr.dn_kind;
                c.gu_need = pr.gu_kind ? 2 * pr.gu_half * (size_t) NH : 0, c.dn_need = pr.dn_kind ? pr.dn_half * (size_t) NH : 0;
                c.gu_blocks = (uint64_t) 2 * (uint64_t) (FF / NH) * (uint64_t) (E / 256), c.dn_blocks = (uint64_t) (E / NH) * (uint64_t) (FF / 256);
                c.rate = pr.rate[(size_t) e];
                c.hist = pr.nt_hist[(size_t) e];
                need_all += c.need;
                cand.push_back(c);
            }
        }
        if (rc_pct > 0.0) rc_mb = rc_pct / 100.0 * (double) need_all / 1048576.0;
        rp::GainTable table = rp::GainTable::builtin();
        if (!rc_gain.empty() && !rp::GainTable::load(rc_gain, table, err)) {
            std::fprintf(stderr, "replay: --recode-gain %s\n", err.c_str());
            return 2;
        }
        if (rc_horizon > 0.0) table.horizon_steps = rc_horizon;
        if (nt_gate_on) active_gate = rp::NtGate(table);
        rp::Result info;
        const std::vector<RcPick> chosen = choose_recode(cand, (uint64_t) (rc_mb * 1048576.0), rc_policy, table, NH, &info, err, nt_gate_on);
        if (!err.empty()) {
            std::fprintf(stderr, "replay: %s\n", err.c_str());
            return 2;
        }
        size_t n_gu = 0, n_dn = 0;
        for (const RcPick& pk : chosen) {   // (a pick's copy: gate+up first, then down; offsets in pick order)
            Pair& pr = pairs[(size_t) cand[(size_t) pk.cand].pair];
            const size_t sl = (size_t) cand[(size_t) pk.cand].slot;
            if (!pk.gu && !pk.dn) continue;
            pr.rc_off[sl] = pr.rc_used;
            pr.rc_has_gu[sl] = pk.gu, pr.rc_has_dn[sl] = pk.dn;
            pr.rc_used += (pk.gu ? 2 * pr.gu_half : 0) + (pk.dn ? pr.dn_half : 0);
            ++pr.rc_n, n_gu += pk.gu, n_dn += pk.dn;
        }
        const double cv0 = now_ms();
        for (Pair& pr : pairs) {
            if (pr.rc_n == 0) continue;
            const int FFh = FF / NH, Eh = E / NH;
            for (int X = 0; X < NH; ++X) {
                uint8_t* m = allocate(pr.rc_used, X);
                if (m == nullptr) {
                    std::fprintf(stderr, "replay: out of memory for %s's recoded copies\n", pr.name.c_str());
                    return 2;
                }
                pr.rc_base.push_back(m);
                rc_bytes += pr.rc_used;
                for (int e = 0; e < P; ++e) {
                    if (pr.rc_off[(size_t) e] == kNoRc) continue;
                    uint8_t* dst = m + pr.rc_off[(size_t) e];
                    if (pr.rc_has_gu[(size_t) e]) {
                        kind_convert(pr.gu_kind, pr.mat(e, X, 0, NH), pr.gr, FFh, E, dst);
                        kind_convert(pr.gu_kind, pr.mat(e, X, 1, NH), pr.gr, FFh, E, dst + pr.gu_half);
                        dst += 2 * pr.gu_half;
                    }
                    if (pr.rc_has_dn[(size_t) e]) kind_convert(pr.dn_kind, pr.mat(e, X, 2, NH), pr.dr, Eh, FF, dst);
                }
            }
        }
        std::printf("replay: recode %s (policy %s, budget %.1f MB of %.1f MB all candidates need): %zu pool experts recoded (%zu gate+up, %zu down roles), "
                    "%.1f MB, build %.0f ms (one thread)\n",
                    recode.c_str(), rc_policy.c_str(), rc_mb, (double) need_all / 1048576.0, (size_t) std::count_if(chosen.begin(), chosen.end(), [](const RcPick& k) { return k.gu || k.dn; }),
                    n_gu, n_dn, (double) rc_bytes / 1048576.0, now_ms() - cv0);
        if (rc_policy == "gain")
            std::printf("replay: plan: %d roles eligible of %zu, %d chosen, %.1f MB, expected saving %.1f us a decode step (%.0f-step horizon), build %.1f ms wall at %d threads\n",
                        info.n_eligible, cand.size() * 2, (int) info.chosen.size(), (double) info.bytes / 1048576.0, info.save_step_us, table.horizon_steps,
                        info.build_us * 1e-3, table.conv_threads);
    }
    std::printf("replay: nt_gate=%d w15=[%s]\n", (int) nt_gate_on, w15_arg.c_str());
    std::printf("replay: %d threads (%d a node, %d part%s), %zu format pairs, P = %d experts a pair, weights %.1f MB%s, row jobs %s\n",
                threads, per_node, NH, NH > 1 ? "s" : "", pairs.size(), P, (double) raw_bytes / 1048576.0,
                rc_bytes ? (", recoded " + std::to_string((int) (rc_bytes >> 20)) + " MB").c_str() : "",
                job_rows.empty() ? "lane_rows()" : ("fixed " + job_rows).c_str());
    for (const Pair& pr : pairs) {
        int n = 0;
        for (const LayerRun& lr : L) n += lr.pair == (int) (&pr - pairs.data());
        std::printf("  %-18s %2d layers, expert %.2f MB raw%s\n", pr.name.c_str(), n, (double) pr.blob() / 1048576.0,
                    pr.rc_n ? (", recoded " + std::to_string(pr.rc_n) + " of " + std::to_string(P) + " (gu kind " + std::to_string(pr.gu_kind) + ", dn kind " + std::to_string(pr.dn_kind) + ")").c_str() : "");
    }

    Exec ex;
    ex.pairs = &pairs, ex.layers = &L, ex.lane = &lane, ex.threads = threads;
    ex.nt_gate = active_gate;
    ex.init(seq);
    if (act_local) {
        if (NH < 2) {
            std::fprintf(stderr, "replay: --act-local needs --parts 2\n");
            return 2;
        }
        ex.aq_n1 = allocate(ex.aq.size(), 1);
        if (ex.aq_n1 == nullptr) {
            std::fprintf(stderr, "replay: out of memory for --act-local\n");
            return 2;
        }
        if (!first_touch) std::memset(ex.aq_n1, 0, ex.aq.size());
    }
    if (!job_rows.empty()) {
        ex.rows_gu = std::atoi(job_rows.c_str());
        const size_t cm = job_rows.find(',');
        ex.rows_dn = cm == std::string::npos ? ex.rows_gu : std::atoi(job_rows.c_str() + cm + 1);
        if (ex.rows_gu < 1 || ex.rows_dn < 1) {
            std::fprintf(stderr, "replay: --job-rows GU,DN: rows a job, positive\n");
            return 2;
        }
    }
    std::FILE* jf = json_path.empty() ? nullptr : std::fopen(json_path.c_str(), "w");
    if (!json_path.empty() && jf == nullptr) {
        std::fprintf(stderr, "replay: cannot write %s\n", json_path.c_str());
        return 2;
    }

    // arms
    std::vector<std::string> arm_s;
    if (!abba.empty()) {
        const size_t sc = abba.find(';');
        if (sc == std::string::npos) {
            std::fprintf(stderr, "replay: --abba needs \"<armA>;<armB>\"\n");
            return 2;
        }
        arm_s = {abba.substr(0, sc), abba.substr(sc + 1)};
    } else {
        arm_s = {""};
    }
    auto set_arm = [&](int a) {
        reset_live(w15_base);
        std::vector<std::pair<std::string, int>> kv;
        std::string e2;
        if (!parse_switches(false, arm_s[(size_t) a], kv, e2)) {
            std::fprintf(stderr, "replay: %s\n", e2.c_str());
            std::exit(2);
        }
    };
    for (size_t a = 0; a < arm_s.size(); ++a) {   // (validate the arms up front)
        std::vector<std::pair<std::string, int>> kv;
        if (!parse_switches(false, arm_s[a], kv, err)) {
            std::fprintf(stderr, "replay: %s\n", err.c_str());
            return 2;
        }
    }
    reset_live(w15_base);

    // one segment: the whole sequence once
    auto run_seg = [&](int arm, int round, bool rc_on, bool keep) {
        Segment sg;
        sg.arm = arm, sg.round = round;
        sg.jobs.detail = check;
        uint64_t h = 0x84222325cbf29ce4ull;
        const double t0 = now_ms();
        for (const auto& step : seq.steps) {
            StepRec sr;
            for (const CallPlan& cp : step) {
                CallRec cr;
                ex.call(cp, rc_on, cr, keep ? &sg.ents : nullptr, sg.jobs);
                h = ex.hash_out(cp, h);
                sr.total += cr.total, sr.xq += cr.xq, sr.hq += cr.hq, sr.gu += cr.wall[0], sr.dn += cr.wall[1];
                sr.ovh += cr.ovh(0) + cr.ovh(1);
                sr.kern += cr.kern[0] + cr.kern[1];
                sr.wait += std::max(0.0, ex.threads * cr.wall[0] - cr.kern[0]) + std::max(0.0, ex.threads * cr.wall[1] - cr.kern[1]);
                if (keep) sg.calls.push_back(cr);
            }
            if (keep) sg.steps.push_back(sr);
        }
        sg.total_ms = now_ms() - t0;
        sg.hash = h;
        return sg;
    };

    // --check: the sequence once with a raw control (every live switch 0, no recoded copy) and with each arm
    if (check) {
        reset_live();
        for (int i = 0; i < gg::iq_cpu_live_count(); ++i) gg::iq_cpu_live_set(gg::iq_cpu_live_name(i), 0);
        const Segment ctl = run_seg(-1, 0, false, false);
        std::printf("check: raw control (all live switches 0, no recoded copy): output hash %016llx\n", (unsigned long long) ctl.hash);
        ctl.jobs.print('-');
        int bad = 0;
        for (size_t a = 0; a < arm_s.size(); ++a) {
            set_arm((int) a);
            const Segment sg = run_seg((int) a, 0, true, false);
            const bool same = sg.hash == ctl.hash;
            std::printf("check: arm %zu [%s]: output hash %016llx  %s\n", a, arm_s[a].c_str(), (unsigned long long) sg.hash, same ? "bit-identical" : "MISMATCH");
            sg.jobs.print((char) ('A' + a));
            bad += !same;
        }
        reset_live();
        std::printf("check: %s\n", bad ? "FAILED" : "ALL OK");
        if (jf) std::fclose(jf);
        return bad ? 1 : 0;
    }

    // warm-up: the same replay, the arms alternating, for --warmup-s
    if (warm_s > 0) {
        const double w0 = now_ms();
        int n = 0;
        while ((now_ms() - w0) * 1e-3 < warm_s) {
            set_arm(n++ % (int) arm_s.size());
            run_seg(0, 0, true, false);
        }
        std::printf("warm-up: %d replays in %.1f s\n", n, (now_ms() - w0) * 1e-3);
    }

    // the segments: per round A B B A then B A A B (one arm: the segments in a row)
    std::vector<Segment> segs;
    std::vector<std::vector<int>> pairs_idx;   // adjacent (A, B) segment index pairs
    for (int r = 0; r < rounds; ++r) {
        const std::vector<int> order = arm_s.size() == 2 ? std::vector<int>{0, 1, 1, 0, 1, 0, 0, 1} : std::vector<int>{0, 0, 0, 0};
        for (size_t i = 0; i < order.size(); ++i) {
            set_arm(order[i]);
            segs.push_back(run_seg(order[i], r, true, true));
            Segment& s = segs.back();
            s.idx = (int) segs.size() - 1;
            std::printf("segment %2d round %d arm %c: %.1f ms, outputs %016llx\n", s.idx, r, 'A' + order[i], s.total_ms, (unsigned long long) s.hash);
            s.jobs.print((char) ('A' + s.arm));
            if (s.hash != segs.front().hash) {
                std::fprintf(stderr, "replay: the arms' outputs differ (segment %d [%s] vs segment 0 [%s]): not bit-exact - aborting\n", s.idx,
                             arm_s[(size_t) order[i]].c_str(), arm_s[(size_t) segs.front().arm].c_str());
                reset_live();
                return 3;
            }
            if (arm_s.size() == 2 && i % 2 == 1) {
                const int ia = segs.back().arm == 0 ? s.idx : s.idx - 1, ib = segs.back().arm == 0 ? s.idx - 1 : s.idx;
                pairs_idx.push_back({ia, ib});
            }
            if (jf)
                std::fprintf(jf, "{\"event\":\"segment\",\"idx\":%d,\"round\":%d,\"arm\":%s,\"total_ms\":%.4f,\"hash\":\"%016llx\"}\n", s.idx, r,
                             json_str(arm_s[(size_t) order[i]]).c_str(), s.total_ms, (unsigned long long) s.hash);
        }
    }
    reset_live();

    // the report: per arm
    auto field = [](const StepRec& s, int f) { return f == 0 ? s.total : f == 1 ? s.xq : f == 2 ? s.gu : f == 3 ? s.hq : f == 4 ? s.dn : f == 5 ? s.ovh : f == 6 ? s.wait : s.kern; };
    static const char* fname[8] = {"total", "x-quant", "gate/up", "h-quant", "down", "dispatch ovh", "wait", "kernel (sum)"};
    if (jf)
        std::fprintf(jf, "{\"event\":\"config\",\"profile\":%s,\"seed\":%llu,\"steps\":%d,\"seqhash\":\"%s\",\"threads\":%d,\"parts\":%d,\"P\":%d,\"weight_bytes\":%zu,\"recode_bytes\":%zu,\"recode\":%s}\n",
                     json_str(profile_path).c_str(), (unsigned long long) seed, steps, hbuf, threads, NH, P, raw_bytes, rc_bytes, json_str(recode).c_str());
    for (size_t a = 0; a < arm_s.size(); ++a) {
        std::vector<StepRec> st;
        std::vector<CallRec> calls;
        std::vector<EntRec> ents;
        int nseg = 0;
        for (const Segment& s : segs)
            if (s.arm == (int) a) {
                st.insert(st.end(), s.steps.begin(), s.steps.end());
                calls.insert(calls.end(), s.calls.begin(), s.calls.end());
                ents.insert(ents.end(), s.ents.begin(), s.ents.end());
                ++nseg;
            }
        std::printf("\narm %c [%s]: %d segments x %d steps, %zu calls; ms a step (median, min, max, IQR over steps and segments)\n", (int) ('A' + a),
                    arm_s[a].c_str(), nseg, steps, calls.size());
        for (int f = 0; f < 8; ++f) {
            std::vector<double> v;
            for (const StepRec& s : st) v.push_back(field(s, f));
            std::printf("  %-14s %9.4f %9.4f %9.4f %9.4f\n", fname[f], quant(v, 0.5), quant(v, 0.0), quant(v, 1.0), quant(v, 0.75) - quant(v, 0.25));
            if (jf)
                std::fprintf(jf, "{\"event\":\"arm\",\"arm\":%s,\"phase\":\"%s\",\"median\":%.5f,\"min\":%.5f,\"max\":%.5f,\"iqr\":%.5f}\n",
                             json_str(arm_s[a]).c_str(), fname[f], quant(v, 0.5), quant(v, 0.0), quant(v, 1.0), quant(v, 0.75) - quant(v, 0.25));
        }
        std::vector<double> ct;
        for (const CallRec& c : calls) ct.push_back(c.total);
        std::printf("  call wall      median %.4f ms, IQR %.4f, min %.4f, max %.4f; weight %.1f MB%s\n", quant(ct, 0.5), quant(ct, 0.75) - quant(ct, 0.25),
                    quant(ct, 0.0), quant(ct, 1.0), (double) raw_bytes / 1048576.0,
                    rc_bytes ? (", recoded " + std::to_string(rc_bytes >> 20) + " MB").c_str() : "");
        // by format (calls) and by tokens an expert (entries' kernel time, gate / up + down, over threads)
        std::printf("  by format          calls  call ms (med)  gate/up ms  down ms   kernel us/entry (med)\n");
        for (size_t pi = 0; pi < pairs.size(); ++pi) {
            std::vector<double> tot, gu, dn, ku;
            for (const CallRec& c : calls)
                if (c.pair == (int) pi) tot.push_back(c.total), gu.push_back(c.wall[0]), dn.push_back(c.wall[1]);
            for (const EntRec& e : ents)
                if (e.pair == (int) pi) ku.push_back(e.gu_us + e.dn_us);
            if (tot.empty()) continue;
            std::printf("    %-16s %6zu %12.4f %11.4f %8.4f %14.1f\n", pairs[pi].name.c_str(), tot.size(), quant(tot, 0.5), quant(gu, 0.5), quant(dn, 0.5), quant(ku, 0.5));
        }
        std::printf("  by tokens/expert   entries  kernel us (med): gate/up  down   per token\n");
        static const int lo[5] = {1, 2, 3, 5, 9}, hi[5] = {1, 2, 4, 8, 99};
        for (int b = 0; b < 5; ++b) {
            std::vector<double> gu, dn, pt;
            for (const EntRec& e : ents)
                if (e.n >= lo[b] && e.n <= hi[b]) gu.push_back(e.gu_us), dn.push_back(e.dn_us), pt.push_back((e.gu_us + e.dn_us) / e.n);
            if (gu.empty()) continue;
            std::printf("    n %d%s%-5s %9zu %21.1f %6.1f %10.1f\n", lo[b], hi[b] > lo[b] ? "-" : " ", hi[b] > lo[b] ? std::to_string(hi[b]).c_str() : "", gu.size(),
                        quant(gu, 0.5), quant(dn, 0.5), quant(pt, 0.5));
        }
    }
    if (arm_s.size() == 2) {
        std::printf("\nB/A ratio of the steps' median total, each adjacent pair of segments (<1: B faster):\n");
        std::vector<double> ratios;
        for (const auto& pr : pairs_idx) {
            std::vector<double> a, b;
            for (const StepRec& s : segs[(size_t) pr[0]].steps) a.push_back(s.total);
            for (const StepRec& s : segs[(size_t) pr[1]].steps) b.push_back(s.total);
            ratios.push_back(quant(b, 0.5) / std::max(1e-12, quant(a, 0.5)));
            std::printf("  segments %d (A) %d (B): %.4f\n", pr[0], pr[1], ratios.back());
        }
        std::printf("  median %.4f, min %.4f, max %.4f\n", quant(ratios, 0.5), quant(ratios, 0.0), quant(ratios, 1.0));
        if (jf) std::fprintf(jf, "{\"event\":\"ratio\",\"median\":%.5f,\"min\":%.5f,\"max\":%.5f,\"n\":%zu}\n", quant(ratios, 0.5), quant(ratios, 0.0), quant(ratios, 1.0), ratios.size());
    }
    if (jf) std::fclose(jf);
    return 0;
}

}  // namespace maya::ds4::replay
