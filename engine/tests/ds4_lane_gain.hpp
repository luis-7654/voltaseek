// tests/ds4_lane_gain.hpp - ds4_lane_bench --gain-calibrate <out.csv>: the recode plan's gain table (src/ds4/ds4_recode_plan.hpp)
// measured on this machine - what MAYA_DS4_Q4X_PLAN=gain reads through MAYA_DS4_Q4X_GAIN=<out.csv>.
//
//   ds4_lane_bench --gain-calibrate gain.csv [--threads T] [--reps R] [--only gu:2,dn:1,...] [--mb MB] [--iq1s-rows 0|1] [--w15 name=value,...]
//
// For every role (gu = gate+up, dn = down) and recode kind (1 q4x, 2 iq1x, 3 / 4 q4x16, 5 iq1_lut, 6-8 q3x) the machine runs, and for
// nt = 1..8 tokens an entry: a stream of whole experts' matrices (more than L3 holds, as the lane sees them) through the
// lane's 64-row jobs on one pool of T threads (one NUMA node's), once with the raw rows (the production dispatch with its
// environment's switches) and once with the recoded form, and writes the wall ns a 256-weight block (median of R passes; the
// min is printed).  A matrix is the NH = 2 shape (gate / up 1152 rows of 5120, down 2560 rows of 2304).  Then one thread's
// conversion speed, ns a block.  Run one socket: `numactl -N0 -m0 build/cpu/ds4_lane_bench --gain-calibrate gain.csv --threads 14`
// (the node's physical cores; the box's 14), under the bench lock and with the machine otherwise idle.
#pragma once

#include "ds4_lane_replay.hpp"
#include "../src/ds4/ds4_recode_plan.hpp"

namespace maya::ds4::replay {

namespace rp = maya::ds4::recode_plan;

inline int gain_calibrate_main(int argc, char** argv) {
    std::string out_path, only, w15_arg;
    int threads = 14, reps = 11;
    bool iq1s_rows = false;
    double mb = 96.0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> std::string { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
        if (a == "--gain-calibrate") out_path = val();
        else if (a == "--iq1s-rows") {
            const std::string v = val();
            if (v != "0" && v != "1") {
                std::fprintf(stderr, "gain-calibrate: --iq1s-rows expects 0 or 1\n");
                return 2;
            }
            iq1s_rows = v == "1";
        } else if (a == "--threads") threads = std::max(1, std::atoi(val().c_str()));
        else if (a == "--reps") reps = std::max(3, std::atoi(val().c_str()));
        else if (a == "--only") only = "," + val() + ",";
        else if (a == "--mb") mb = std::max(8.0, std::atof(val().c_str()));
        else if (a == "--w15") w15_arg = val();
        else {
            std::fprintf(stderr, "gain-calibrate: unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    reset_w15_switches();
    if (!w15_arg.empty()) {
        std::vector<std::pair<std::string, int>> kv;
        std::string err;
        if (!parse_switches(true, w15_arg, kv, err)) {
            std::fprintf(stderr, "gain-calibrate: --w15 %s\n", err.c_str());
            return 2;
        }
    }
    std::printf("gain-calibrate: w15 lane_q3x=%d lane_pack=%d lane_lines=%d lane_swiglu_avx2=%d\n",
                w15::get(w15::lane_q3x), w15::get(w15::lane_pack), w15::get(w15::lane_lines), w15::get(w15::lane_swiglu_avx2));
    constexpr int NH = 2, FFh = FF / NH, Eh = E / NH, kJob = 64;
    std::vector<int> cpus = physical_cpus(-1);
    if ((int) cpus.size() < threads) cpus = allowed_cpus();
    if ((int) cpus.size() < threads) {
        std::fprintf(stderr, "gain-calibrate: %d threads asked, %zu CPUs allowed\n", threads, cpus.size());
        return 2;
    }
    std::vector<int> v0(cpus.begin() + 1, cpus.begin() + threads);
    Pool pool(threads - 1, v0, 20000);
    os::pin_self(cpus[0]);
    gg::iq_cpu_iq1s_rows(iq1s_rows);
    std::printf("gain-calibrate: raw IQ1_S --iq1s-rows %d (other dispatch switches from environment)\n", (int) iq1s_rows);
    gg::iq_cpu_row_hint(E);

    // the raw type of a kind, gate+up and down (a kind takes one raw type)
    static const int kind_type[rp::kMaxKind + 1] = {0, 16, 19, 17, 22, 19, 16, 17, 22};
    rp::GainTable gt;
    gt.conv_threads = 16;
    Rng rng(4242);
    std::vector<float> xs((size_t) kMaxTok * E), hs((size_t) kMaxTok * FF);
    for (float& v : xs) v = (float) ((rng.u() + rng.u() + rng.u() - 1.5) * 0.04);
    for (float& v : hs) v = (float) ((rng.u() + rng.u() + rng.u() - 1.5) * 0.04);
    std::printf("gain-calibrate: %d threads (cpus %d..), %d reps, >= %.0f MB a stream; ns a 256-weight block (median / min), wall of the thread set\n",
                threads, cpus[0], reps, mb);
    std::printf("  role kind type    nt   raw med/min       recoded med/min     gain ns   ratio\n");
    for (int role = rp::kGu; role < rp::kRoles; ++role)
        for (int kind = 1; kind <= rp::kMaxKind; ++kind) {
            const bool gu = role == rp::kGu;
            if (!gu && kind == 5) continue;   // (iq1_lut is gate+up only)
            char tag[16];
            std::snprintf(tag, sizeof tag, ",%s:%d,", gu ? "gu" : "dn", kind);
            if (!only.empty() && only.find(tag) == std::string::npos) continue;
            const int ty = kind_type[kind];
            const bool ok = q3x_kind_type(kind) ? gg::iq_cpu_q3x_ok(ty)
                          : kind == 5 ? gg::iq_cpu_iq1_lut_ok(ty) : kind == 2 ? gg::iq_cpu_iq1x_ok(ty) : kind == 1 ? gg::iq_cpu_q4x_ok(ty) : gg::iq_cpu_q4x16_ok(ty);
            if (!ok) continue;
            gg::IqCpu fm;
            std::string err;
            if (!gg::iq_cpu_fmt(gu ? ty : 19, gu ? 16 : ty, E, FF, fm, err)) {
                std::printf("  %s kind %d: skipped (%s)\n", gu ? "gu" : "dn", kind, err.c_str());
                continue;
            }
            fm.lane.packed = w15::get(w15::lane_pack) != 0;
            fm.lane.lines = w15::get(w15::lane_lines) != 0;
            gg::iq_cpu_prepare_rows(ty);
            const int k = gu ? E : FF, rows = gu ? FFh : Eh;
            const size_t rb = gu ? fm.gu_row : fm.d_row;
            const int nmat = gu ? 2 : 1;
            const size_t raw_entry = (size_t) nmat * rows * rb;
            const int M = (int) std::max<double>(4.0, std::ceil(mb * 1048576.0 / (double) raw_entry));
            const size_t half = kind == 5 ? (((size_t) (rows + 15) / 16 * 16 * kind_rb(kind, k) + 63) & ~(size_t) 63)
                                          : (((size_t) rows * kind_rb(kind, k) + 63) & ~(size_t) 63);
            const size_t rc_entry = (size_t) nmat * half;
            const double blocks = (double) M * nmat * rows * (k / 256);
            std::vector<uint8_t> raw(raw_entry * (size_t) M), rc(rc_entry * (size_t) M);
            for (int e = 0; e < M; ++e)
                for (int m = 0; m < nmat; ++m) {
                    Rng r2(1000 + (uint64_t) e * 17 + (uint64_t) m);
                    fill_matrix(raw.data() + (size_t) e * raw_entry + (size_t) m * rows * rb, rows, rb, k, ty, r2);
                }
            // one thread's conversion, once per kind (the gate+up role's matrices): min of 3
            if (gu) {
                double best = 1e30;
                for (int r = 0; r < 3; ++r) {
                    const double t0 = now_ms();
                    kind_convert(kind, raw.data(), rb, rows, k, rc.data());
                    best = std::min(best, now_ms() - t0);
                }
                gt.conv_ns[kind] = best * 1e6 / ((double) rows * (k / 256));
            }
            for (int e = 0; e < M; ++e)
                for (int m = 0; m < nmat; ++m)
                    kind_convert(kind, raw.data() + (size_t) e * raw_entry + (size_t) m * rows * rb, rb, rows, k,
                                 rc.data() + (size_t) e * rc_entry + (size_t) m * half);
            const int actt = gu ? fm.gu_act : fm.d_act;
            std::vector<uint8_t> act((size_t) kMaxTok * E * 4, 0);
            for (int t = 0; t < kMaxTok; ++t) {
                uint8_t* dst = act.data() + (size_t) t * E * 4;
                gg::iq_cpu_quant(actt, gu ? xs.data() + (size_t) t * E : hs.data() + (size_t) t * FF, k, dst);
                if (fm.lane.packed) gg::lane_pack_qs(dst, k / 256, 0, k / 256);
            }
            std::vector<float> outb((size_t) M * kMaxTok * rows);
            const int NB = (rows + kJob - 1) / kJob;
            for (int nt = 1; nt <= kMaxTok; ++nt) {
                double t_med[2] = {0, 0}, t_min[2] = {0, 0};
                std::vector<double> ts[2];   // (0 raw, 1 recoded; the passes alternate their order so drift hits both)
                auto pass = [&](int form) {
                    const double t0 = now_ms();
                    pool.run(M * NB, [&](int j) {
                        const int e = j / NB, b = j % NB, r0 = b * kJob, r1 = std::min(rows, r0 + kJob);
                        const void* ap[kMaxTok];
                        float* op[kMaxTok];
                        for (int t = 0; t < nt; ++t) {
                            ap[t] = act.data() + (size_t) t * E * 4;
                            op[t] = outb.data() + ((size_t) e * kMaxTok + (size_t) t) * rows;
                        }
                        const uint8_t* w = raw.data() + (size_t) e * raw_entry;
                        const uint8_t* q = rc.data() + (size_t) e * rc_entry;
                        if (gu) {
                            if (form == 0) gg::iq_cpu_gate_up(fm, w, w + (size_t) rows * rb, ap, nt, op, r0, r1, kLim);
                            else kind_gate_up(kind, fm, q, q + half, ap, nt, op, r0, r1, kLim);
                        } else {
                            if (form == 0) gg::iq_cpu_down(fm, w, ap, nt, op, r0, r1);
                            else kind_down(kind, fm, q, ap, nt, op, r0, r1);
                        }
                    });
                    return now_ms() - t0;
                };
                pass(0), pass(1);   // (warm-up)
                for (int r = 0; r < reps; ++r)
                    for (int f = 0; f < 2; ++f) ts[(r & 1) ? 1 - f : f].push_back(pass((r & 1) ? 1 - f : f));
                for (int f = 0; f < 2; ++f) {
                    t_med[f] = quant(ts[f], 0.5) * 1e6 / blocks, t_min[f] = quant(ts[f], 0.0) * 1e6 / blocks;
                }
                std::printf("  %-4s %d %-8d %2d  %8.3f /%8.3f  %8.3f /%8.3f  %8.3f  %6.3f\n", gu ? "gu" : "dn", kind, ty, nt, t_med[0], t_min[0], t_med[1], t_min[1],
                            t_med[0] - t_med[1], t_med[0] / t_med[1]);
                gt.add(role, kind, nt, t_med[0], t_med[1]);
            }
        }
    std::printf("  conversion, one thread, ns a block:");
    for (int k = 1; k <= rp::kMaxKind; ++k)
        if (gt.conv_ns[k] > 0.0) std::printf("  kind %d: %.1f", k, gt.conv_ns[k]);
    std::printf("\n");
    if (!out_path.empty()) {
        std::FILE* f = std::fopen(out_path.c_str(), "w");
        if (f == nullptr) {
            std::fprintf(stderr, "gain-calibrate: cannot write %s\n", out_path.c_str());
            return 2;
        }
        const std::string s = gt.csv();
        std::fputs(s.c_str(), f);
        std::fclose(f);
        std::printf("gain-calibrate: wrote %s\n", out_path.c_str());
    }
    return 0;
}

}  // namespace maya::ds4::replay
