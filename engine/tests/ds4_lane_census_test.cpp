// tests/ds4_lane_census_test.cpp - DS4_LANE_CENSUS's counters and file (src/ds4/ds4_lane_census.hpp; no GPU, no
// model): counts from several threads at once add up, the period lets one writer through, and the file holds what
// was counted - its L / E records as tools/ds4_lane_census.py reads them.  argv[1]: where to write (kept for that
// tool's own test), else a file in the working directory, removed after.  Then the v2 file (DS4_LANE_CENSUS_GROUPS:
// G / C / R records - tokens an expert, experts a call, reuse distance): threads' counts add up, the reuse
// distances match a plain reference, and with the switch off the file stays v1's.
#include "../src/ds4/ds4_lane_census.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using maya::ds4::LaneCensus;

namespace {
int fails = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++fails;
    }
}
void setv(const char* k, const char* v) {   // (v == nullptr: unset)
#if defined(_WIN32)
    _putenv_s(k, v != nullptr ? v : "");
#else
    if (v != nullptr) setenv(k, v, 1);
    else unsetenv(k);
#endif
}
}  // namespace

int main(int argc, char** argv) {
    const std::string path = argc > 1 ? argv[1] : "ds4_lane_census_test.csv";
    constexpr int NL = 4, NE = 16, T = 4, CALLS = 5000;
    LaneCensus c;
    expect(!c.on(), "off before init");
    c.init(NL, NE, "", 60.0, 0.0);
    expect(!c.on(), "an empty path keeps it off");
    c.init(NL, NE, path, 1.0, 1000.0);
    expect(c.on(), "on after init");

    // T threads, each CALLS calls of layers 0-2 (3 stays empty): expert e of layer l in every (e + l)-th call, for
    // 1 + e % 3 tokens, its gate / up recoded on even experts, its down on experts below 4
    std::vector<std::thread> th;
    for (int t = 0; t < T; ++t)
        th.emplace_back([&] {
            for (int k = 0; k < CALLS; ++k)
                for (int l = 0; l < 3; ++l) {
                    c.call(l);
                    for (int e = 0; e < NE; ++e)
                        if (k % (e + l + 1) == 0) c.ent(l, e, 1 + e % 3, e % 2 == 0, e < 4);
                }
        });
    for (auto& t : th) t.join();
    c.ent(-1, 0, 1, false, false), c.ent(NL, 0, 1, false, false), c.ent(0, NE, 1, false, false);   // (ignored)

    expect(!c.due(1500.0), "not due inside the period");
    expect(c.due(2000.0), "due after the period");
    expect(!c.due(2000.5), "one writer a period");

    const auto layer = [](int il, LaneCensus::Layer& o) {
        o.gu_type = il == 0 ? "IQ1_S" : "IQ2_XXS";
        o.dn_type = il == 0 ? "IQ1_S" : "IQ2_XS";
        o.gu_kind = il == 0 ? 2 : 1, o.dn_kind = il == 0 ? 2 : 3;
        o.gu_raw = 2u * 2304u * 1000u, o.dn_raw = 5120u * 450u;
        o.gu_rc = o.gu_raw * 8 / 5, o.dn_rc = o.dn_raw * 2;
        return true;
    };
    const auto expert = [](int il, int e, LaneCensus::Expert& o) {
        o.in_ram = il == 3 && e < 2;   // (two cold copies in the layer the lane never called)
        o.rc_gu = il < 3 && e % 2 == 0, o.rc_dn = il < 3 && e < 4;
        o.prof = (uint32_t) (100 * il + e);
    };
    expect(c.write(layer, expert), "write");

    std::ifstream in(path);
    std::string line;
    std::getline(in, line);
    expect(line == "# ds4 lane census v1", "header");
    int nl = 0, ne = 0;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::vector<std::string> p;
        std::stringstream ss(line);
        for (std::string f; std::getline(ss, f, ',');) p.push_back(f);
        expect(p.size() == 11, "11 fields a record");
        if (p.size() != 11) continue;
        if (p[0] == "L") {
            const int il = std::stoi(p[1]);
            expect(std::stoul(p[10]) == (il < 3 ? (unsigned long) T * CALLS : 0ul), "lane calls a layer");
            ++nl;
        } else if (p[0] == "E") {
            const int il = std::stoi(p[1]), e = std::stoi(p[2]);
            const unsigned long calls = std::stoul(p[7]), rows = std::stoul(p[8]);
            unsigned long want = 0;
            if (il < 3)
                for (int k = 0; k < CALLS; ++k) want += k % (e + il + 1) == 0;
            want *= T;
            expect(calls == want, "calls an expert (all threads' counts)");
            expect(rows == want * (unsigned long) (1 + e % 3), "rows an expert");
            expect(std::stoul(p[9]) == (e % 2 == 0 ? want : 0ul), "recoded gate / up calls");
            expect(std::stoul(p[10]) == (e < 4 ? want : 0ul), "recoded down calls");
            expect(std::stoi(p[3]) == (il == 3 && e < 2), "in_ram");
            expect(std::stoul(p[6]) == (unsigned long) (100 * il + e), "prof");
            ++ne;
        } else {
            expect(false, "record kind");
        }
    }
    expect(nl == NL, "an L record a layer");
    expect(ne == 3 * NE + 2, "E records: every called expert and the cold copies, no others");
    expect(std::fopen((path + ".tmp").c_str(), "r") == nullptr, "no .tmp left");
    {   // (the switch off, as above: the header and records are v1's, byte for byte what the lines above read)
        std::ifstream f1(path);
        std::stringstream all;
        all << f1.rdbuf();
        expect(all.str().find("v2") == std::string::npos && all.str().find("\nG,") == std::string::npos &&
                   all.str().find("\nC,") == std::string::npos && all.str().find("\nR,") == std::string::npos,
               "no v2 records without the switch");
    }
    if (argc <= 1) std::remove(path.c_str());

    // ---- v2: G / C / R
    setv("DS4_LANE_CENSUS_GROUPS", nullptr), setv("MAYA_DS4_LANE_CENSUS_GROUPS", nullptr);
    expect(!LaneCensus::env_groups(), "groups off by default");
    setv("DS4_LANE_CENSUS_GROUPS", "1");
    expect(LaneCensus::env_groups(), "groups on by DS4_LANE_CENSUS_GROUPS=1");
    setv("MAYA_DS4_LANE_CENSUS_GROUPS", "0");
    expect(!LaneCensus::env_groups(), "MAYA_ name first");
    setv("DS4_LANE_CENSUS_GROUPS", nullptr), setv("MAYA_DS4_LANE_CENSUS_GROUPS", nullptr);
    const std::string p2 = path + ".v2";
    const auto layer2 = [](int, LaneCensus::Layer& o) {
        o.gu_type = "IQ1_S", o.dn_type = "IQ2_XS";
        return true;
    };
    const auto expert2 = [](int, int, LaneCensus::Expert&) {};
    // threads: layer l's call k has m = 1 + k % 4 entries, expert e of n = 1 + (k + e) % 20 tokens (n up to 20: 17plus)
    LaneCensus c2;
    c2.init(NL, NE, p2, 0.0, 0.0, true);
    th.clear();
    for (int t = 0; t < T; ++t)
        th.emplace_back([&] {
            for (int k = 0; k < CALLS; ++k)
                for (int l = 0; l < 2; ++l) {
                    c2.call(l);
                    for (int e = 0; e < 1 + k % 4; ++e) c2.ent(l, e, 1 + (k + e) % 20, false, false);
                }
        });
    for (auto& t : th) t.join();
    // single thread, layer 2: the reuse distances against a plain reference (last call of each expert)
    std::vector<std::vector<int>> seq = {{0}, {0, 1}, {2}, {1}};
    for (int i = 0; i < 5; ++i) seq.push_back({3});
    seq.push_back({1}), seq.push_back({3});
    for (int i = 0; i < 19; ++i) seq.push_back({4});
    seq.push_back({1});
    seq.push_back({5, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4});   // (17 entries, the expert 5 twice in one call)
    unsigned long want_r[5] = {0, 0, 0, 0, 0}, want_c[17] = {0}, want_g[17] = {0};
    {
        std::map<int, int> last;
        int idx = 0;
        for (const auto& call : seq) {
            c2.call(2);
            ++idx;
            ++want_c[std::min<size_t>(call.size(), 17) - 1];
            for (int e : call) {
                c2.ent(2, e, 1 + (idx + e) % 17, false, false);
                ++want_g[std::min(1 + (idx + e) % 17, 17) - 1];
                const auto it = last.find(e);
                const int d = it == last.end() ? -1 : std::max(1, idx - it->second);
                ++want_r[d < 0 ? 4 : d <= 1 ? 0 : d <= 4 ? 1 : d <= 16 ? 2 : 3];
                last[e] = idx;
            }
        }
    }
    expect(c2.write(layer2, expert2), "write v2");
    {
        std::ifstream in2(p2);
        std::getline(in2, line);
        expect(line == "# ds4 lane census v2", "v2 header");
        int ng = 0, nc = 0, nr = 0;
        while (std::getline(in2, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::vector<std::string> q;
            std::stringstream ss(line);
            for (std::string f; std::getline(ss, f, ',');) q.push_back(f);
            const int il = q.size() > 1 ? std::stoi(q[1]) : -1;
            if (q[0] == "L" || q[0] == "E") {
                expect(q.size() == 11, "v2: L / E records unchanged");
            } else if (q[0] == "G" || q[0] == "C") {
                expect(q.size() == 19, "G / C: 17 buckets");
                if (q.size() != 19) continue;
                unsigned long sum = 0;
                for (int b = 0; b < 17; ++b) {
                    const unsigned long v = std::stoul(q[(size_t) b + 2]);
                    sum += v;
                    if (il < 2) {
                        unsigned long w = 0;   // (layer 0 / 1: n = 1 + (k + e) % 20, m = 1 + k % 4, all threads)
                        for (int k = 0; k < CALLS; ++k) {
                            if (q[0] == "C") w += (b < 16 ? 1 + k % 4 == b + 1 : 1 + k % 4 >= 17);
                            else
                                for (int e = 0; e < 1 + k % 4; ++e) w += (b < 16 ? 1 + (k + e) % 20 == b + 1 : 1 + (k + e) % 20 >= 17);
                        }
                        expect(v == w * T, q[0] == "G" ? "G: entries by tokens" : "C: calls by entries");
                    } else if (il == 2) {
                        expect(v == (q[0] == "G" ? want_g[b] : want_c[b]), "layer 2's G / C");
                    }
                }
                unsigned long calls = 0, ents = 0;
                if (il < 2)
                    for (int k = 0; k < CALLS; ++k) calls += 1, ents += 1 + k % 4;
                expect(il >= 2 || sum == (q[0] == "G" ? ents : calls) * T, "G / C total");
                (q[0] == "G" ? ng : nc)++;
            } else if (q[0] == "R") {
                expect(q.size() == 7, "R: 5 buckets");
                if (q.size() != 7) continue;
                unsigned long sum = 0;
                for (int b = 0; b < 5; ++b) {
                    sum += std::stoul(q[(size_t) b + 2]);
                    if (il == 2) expect(std::stoul(q[(size_t) b + 2]) == want_r[b], "layer 2's reuse distances");
                }
                if (il < 2) {
                    unsigned long ents = 0;
                    for (int k = 0; k < CALLS; ++k) ents += 1 + k % 4;
                    expect(sum == ents * T, "R: every entry in one bucket");
                    expect(std::stoul(q[6]) == 4, "R: the first entries, one per expert (4 experts)");
                }
                ++nr;
            } else {
                expect(false, "v2 record kind");
            }
        }
        expect(ng == 3 && nc == 3 && nr == 3, "a G / C / R record for each layer with calls (layer 3: none)");
    }
    std::remove(p2.c_str());
    if (fails) return 1;
    std::puts("lane census: ok");
    return 0;
}
