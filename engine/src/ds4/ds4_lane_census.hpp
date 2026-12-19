// src/ds4/ds4_lane_census.hpp - DS4_LANE_CENSUS=<file> (off by default): what the decode CPU lane computes, per layer
// and expert - its calls (an expert in one cpu_experts_iq call, whatever its token count), its rows (tokens) and how
// many of the calls the recode cache served (gate / up, down) - written as CSV every DS4_LANE_CENSUS_SEC seconds (60)
// and at exit, so tools/ds4_lane_census.py can say which formats the lane's time goes to, how hot each expert is and
// which experts would be worth recoding per GB of RAM.  Counting only: no decision of the engine reads it.
//
// The file (written whole to <file>.tmp, then renamed):
//   # ds4 lane census v1, then a header line per record kind, then
//   L,il,gu_type,dn_type,gu_kind,dn_kind,gu_raw_bytes,dn_raw_bytes,gu_rc_bytes,dn_rc_bytes,lane_calls
//   E,il,e,in_ram,rc_gu,rc_dn,prof,calls,rows,rc_gu_calls,rc_dn_calls
// lane_calls: the layer's cpu_experts_iq calls (one a decode step and conversation group that has a RAM expert there);
// bytes: an expert's whole matrices (all NUMA parts), raw as the lane reads them, rc as the recode cache holds them
// (0: no form for that role); kinds as Q4xLayer's (1 q4x, 2 iq1x, 3 q4x16 from IQ2_XS, 4 q4x16 from IQ2_S, 5 iq1_lut).
// E rows: every expert the lane computed, and every expert with a RAM copy (in_ram), computed or not.
//
// DS4_LANE_CENSUS_GROUPS=1 (MAYA_DS4_LANE_CENSUS_GROUPS; off: the file is v1's bytes) adds the shapes the totals hide,
// per layer, and the header "# ds4 lane census v2" (tools/ds4_lane_census.py --export-profile turns them into the
// anonymised profile ds4_lane_bench --replay reads):
//   G,il,n1..n16,n17plus     the layer's entries by their token count n (an expert's rows in one call)
//   C,il,k1..k16,k17plus     the layer's lane calls by their number of entries k (experts; calls without one: none)
//   R,il,d1,d2_4,d5_16,d17plus,first   the entries by the distance, in the layer's lane calls, to the same expert's
//                                      previous entry (first: it had none since the process began)
// (a layer with no call has no G / C / R record)
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace maya::ds4 {

class LaneCensus {
public:
    struct Layer {   // a layer's formats and sizes (an expert's)
        const char* gu_type = "";
        const char* dn_type = "";
        int gu_kind = 0, dn_kind = 0;
        uint64_t gu_raw = 0, dn_raw = 0, gu_rc = 0, dn_rc = 0;
    };
    struct Expert {   // an expert's state at the time of writing
        bool in_ram = false, rc_gu = false, rc_dn = false;
        uint32_t prof = 0;
    };

    /// DS4_LANE_CENSUS / MAYA_DS4_LANE_CENSUS: the file (unset or empty: off); DS4_LANE_CENSUS_SEC: seconds between
    /// writes (60; 0: only at exit)
    static std::string env_path() {
        const char* v = std::getenv("MAYA_DS4_LANE_CENSUS");
        if (v == nullptr) v = std::getenv("DS4_LANE_CENSUS");
        return v != nullptr ? std::string(v) : std::string();
    }
    static double env_every_s() {
        const char* v = std::getenv("MAYA_DS4_LANE_CENSUS_SEC");
        if (v == nullptr) v = std::getenv("DS4_LANE_CENSUS_SEC");
        return v != nullptr ? std::atof(v) : 60.0;
    }

    /// DS4_LANE_CENSUS_GROUPS / MAYA_DS4_LANE_CENSUS_GROUPS: 1 adds the G / C / R records (off by default)
    static bool env_groups() {
        const char* v = std::getenv("MAYA_DS4_LANE_CENSUS_GROUPS");
        if (v == nullptr) v = std::getenv("DS4_LANE_CENSUS_GROUPS");
        return v != nullptr && std::atoi(v) != 0;
    }

    bool on() const { return nl_ > 0; }
    void init(int n_layers, int n_exp, std::string path, double every_s, double now_ms) {
        init(n_layers, n_exp, std::move(path), every_s, now_ms, env_groups());
    }
    void init(int n_layers, int n_exp, std::string path, double every_s, double now_ms, bool groups) {
        if (n_layers <= 0 || n_exp <= 0 || path.empty()) return;
        nl_ = n_layers, ne_ = n_exp, path_ = std::move(path);
        every_ms_ = every_s * 1000.0;
        last_ms_.store((long long) now_ms, std::memory_order_relaxed);
        const size_t n = (size_t) n_layers * (size_t) n_exp;
        calls_.reset(new std::atomic<uint32_t>[n]);
        rows_.reset(new std::atomic<uint32_t>[n]);
        rcg_.reset(new std::atomic<uint32_t>[n]);
        rcd_.reset(new std::atomic<uint32_t>[n]);
        lcalls_.reset(new std::atomic<uint32_t>[(size_t) n_layers]);
        for (size_t i = 0; i < n; ++i) calls_[i] = 0, rows_[i] = 0, rcg_[i] = 0, rcd_[i] = 0;
        for (int i = 0; i < n_layers; ++i) lcalls_[(size_t) i] = 0;
        groups_ = groups;
        if (groups_) {
            const size_t g = (size_t) n_layers * kBuckets, r = (size_t) n_layers * kReuse;
            gh_.reset(new std::atomic<uint32_t>[g]);
            ch_.reset(new std::atomic<uint32_t>[g]);
            rh_.reset(new std::atomic<uint32_t>[r]);
            last_.reset(new std::atomic<uint32_t>[n]);
            for (size_t i = 0; i < g; ++i) gh_[i] = 0, ch_[i] = 0;
            for (size_t i = 0; i < r; ++i) rh_[i] = 0;
            for (size_t i = 0; i < n; ++i) last_[i] = 0;
        }
    }
    /// one cpu_experts_iq call of layer il
    void call(int il) {
        if (il < 0 || il >= nl_) return;
        const uint32_t idx = lcalls_[(size_t) il].fetch_add(1, std::memory_order_relaxed) + 1;
        if (groups_) cur() = Cur{this, il, idx, 0};   // (this thread's call: its ents follow)
    }
    /// expert e of layer il in that call for n tokens; rc_gu / rc_dn: its gate / up, down from the recode cache
    void ent(int il, int e, int n, bool rc_gu, bool rc_dn) {
        if (il < 0 || il >= nl_ || e < 0 || e >= ne_) return;
        const size_t i = (size_t) il * (size_t) ne_ + (size_t) e;
        calls_[i].fetch_add(1, std::memory_order_relaxed);
        rows_[i].fetch_add((uint32_t) n, std::memory_order_relaxed);
        if (rc_gu) rcg_[i].fetch_add(1, std::memory_order_relaxed);
        if (rc_dn) rcd_[i].fetch_add(1, std::memory_order_relaxed);
        if (groups_) group(il, i, n);
    }
    /// time for the periodic write: true for one caller a period (it writes), false for everyone else
    bool due(double now_ms) {
        if (!on() || every_ms_ <= 0.0) return false;
        long long last = last_ms_.load(std::memory_order_relaxed);
        if ((double) (now_ms - (double) last) < every_ms_) return false;
        return last_ms_.compare_exchange_strong(last, (long long) now_ms, std::memory_order_relaxed);
    }
    /// the file, whole: layer(il, Layer&) and expert(il, e, Expert&) fill what the counters do not know
    template <class LayerFn, class ExpertFn>
    bool write(LayerFn&& layer, ExpertFn&& expert) const {
        if (!on()) return false;
        const std::string tmp = path_ + ".tmp";
        std::FILE* f = std::fopen(tmp.c_str(), "w");
        if (f == nullptr) return false;
        std::fprintf(f, groups_ ? "# ds4 lane census v2\n" : "# ds4 lane census v1\n");
        std::fprintf(f, "# L,il,gu_type,dn_type,gu_kind,dn_kind,gu_raw_bytes,dn_raw_bytes,gu_rc_bytes,dn_rc_bytes,lane_calls\n");
        std::fprintf(f, "# E,il,e,in_ram,rc_gu,rc_dn,prof,calls,rows,rc_gu_calls,rc_dn_calls\n");
        if (groups_) {
            std::fprintf(f, "# G,il,n1..n16,n17plus  (entries by tokens an expert)\n");
            std::fprintf(f, "# C,il,k1..k16,k17plus  (lane calls by entries a call)\n");
            std::fprintf(f, "# R,il,d1,d2_4,d5_16,d17plus,first  (entries by lane calls since the expert's previous one)\n");
        }
        for (int il = 0; il < nl_; ++il) {
            Layer L;
            if (!layer(il, L)) continue;
            std::fprintf(f, "L,%d,%s,%s,%d,%d,%llu,%llu,%llu,%llu,%u\n", il, L.gu_type, L.dn_type, L.gu_kind, L.dn_kind,
                         (unsigned long long) L.gu_raw, (unsigned long long) L.dn_raw, (unsigned long long) L.gu_rc,
                         (unsigned long long) L.dn_rc, lcalls_[(size_t) il].load(std::memory_order_relaxed));
            for (int e = 0; e < ne_; ++e) {
                const size_t i = (size_t) il * (size_t) ne_ + (size_t) e;
                const uint32_t c = calls_[i].load(std::memory_order_relaxed);
                Expert X;
                expert(il, e, X);
                if (c == 0 && !X.in_ram && !X.rc_gu && !X.rc_dn) continue;
                std::fprintf(f, "E,%d,%d,%d,%d,%d,%u,%u,%u,%u,%u\n", il, e, (int) X.in_ram, (int) X.rc_gu, (int) X.rc_dn,
                             X.prof, c, rows_[i].load(std::memory_order_relaxed), rcg_[i].load(std::memory_order_relaxed),
                             rcd_[i].load(std::memory_order_relaxed));
            }
            if (groups_ && lcalls_[(size_t) il].load(std::memory_order_relaxed) > 0) {
                for (int k = 0; k < 2; ++k) {
                    const auto& h = k == 0 ? gh_ : ch_;
                    std::fprintf(f, k == 0 ? "G,%d" : "C,%d", il);
                    for (int b = 0; b < kBuckets; ++b)
                        std::fprintf(f, ",%u", h[(size_t) il * kBuckets + (size_t) b].load(std::memory_order_relaxed));
                    std::fputc('\n', f);
                }
                std::fprintf(f, "R,%d", il);
                for (int b = 0; b < kReuse; ++b)
                    std::fprintf(f, ",%u", rh_[(size_t) il * kReuse + (size_t) b].load(std::memory_order_relaxed));
                std::fputc('\n', f);
            }
        }
        const bool ok = std::fflush(f) == 0 && !std::ferror(f);
        if (std::fclose(f) != 0 || !ok) return false;
        return std::rename(tmp.c_str(), path_.c_str()) == 0;
    }

private:
    static constexpr int kBuckets = 17, kReuse = 5;   // 1..16 and 17plus; d1, d2_4, d5_16, d17plus, first
    struct Cur {   // the lane call this thread is in (its ents come between its call() and the next)
        const LaneCensus* owner = nullptr;
        int il = -1;
        uint32_t idx = 0, k = 0;
    };
    static Cur& cur() {
        static thread_local Cur c;
        return c;
    }
    static int bucket(int n) { return n < 1 ? 0 : n > 16 ? 16 : n - 1; }
    // (entry i = (il, e) of n tokens: the count by n, the call's entry count - the call counts once, in the bucket of
    //  its entries so far, moved up with each one, so a write at any time holds whole calls - and the reuse distance)
    void group(int il, size_t i, int n) {
        Cur& c = cur();
        if (c.owner != this || c.il != il) c = Cur{this, il, lcalls_[(size_t) il].load(std::memory_order_relaxed), 0};
        const size_t base = (size_t) il * kBuckets;
        gh_[base + (size_t) bucket(n)].fetch_add(1, std::memory_order_relaxed);
        if (c.k > 0) ch_[base + (size_t) bucket((int) c.k)].fetch_sub(1, std::memory_order_relaxed);
        ch_[base + (size_t) bucket((int) ++c.k)].fetch_add(1, std::memory_order_relaxed);
        uint32_t prev = last_[i].load(std::memory_order_relaxed);
        while (prev < c.idx && !last_[i].compare_exchange_weak(prev, c.idx, std::memory_order_relaxed)) {}
        const uint32_t d = prev == 0 ? 0 : c.idx > prev ? c.idx - prev : 1;
        const int b = prev == 0 ? 4 : d <= 1 ? 0 : d <= 4 ? 1 : d <= 16 ? 2 : 3;
        rh_[(size_t) il * kReuse + (size_t) b].fetch_add(1, std::memory_order_relaxed);
    }

    bool groups_ = false;
    std::unique_ptr<std::atomic<uint32_t>[]> gh_, ch_, rh_, last_;
    int nl_ = 0, ne_ = 0;
    std::string path_;
    double every_ms_ = 0.0;
    std::atomic<long long> last_ms_{0};
    std::unique_ptr<std::atomic<uint32_t>[]> calls_, rows_, rcg_, rcd_, lcalls_;
};

}  // namespace maya::ds4
