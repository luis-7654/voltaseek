#pragma once
#include "ds4_step_trace.hpp"
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <string>

namespace ds4_trace {
struct Rank {
    int device = -1;
    std::vector<cudaEvent_t> events;
    std::vector<WaitKind> waited;
    std::vector<cudaEvent_t> sub;   // attention sub-marks, SubWidth a half
    bool valid = true, sub_valid = true;
    int sub_next = SubWidth;        // the half's next sub-mark (layer() resets it)
    double uncertainty = 0;

    bool allocate(int id, int layers) {
        device = id;
        valid = true;
        sub_valid = true;
        waited.resize(2 * layers);
        events.resize(5 + Width * 2 * layers); // embed pair, halves, head pair, clock anchor
        sub.resize(SubWidth * 2 * layers);
        if (cudaSetDevice(id) != cudaSuccess) return false;
        for (auto& e : events)
            if (!e && cudaEventCreate(&e) != cudaSuccess) return false;
        for (auto& e : sub)
            if (!e && cudaEventCreate(&e) != cudaSuccess) return false;
        return true;
    }
    ~Rank() {
        if (device < 0) return;
        cudaSetDevice(device);
        for (auto e : events) if (e) cudaEventDestroy(e);
        for (auto e : sub) if (e) cudaEventDestroy(e);
    }
    cudaEvent_t* half(int il, int side) { return events.data() + 2 + Width * (2 * il + side); }
    cudaEvent_t* sub_half(int il, int side) { return sub.data() + SubWidth * (2 * il + side); }
    void mark(cudaEvent_t e, cudaStream_t s) {
        if (cudaEventRecord(e, s) != cudaSuccess) valid = false;
    }
    // Record the half's sub-marks up to `upto`; skipped ones last zero.
    // A failed eager record drops only the attention parts.
    bool sub_marks(int il, int side, int upto, cudaStream_t s, bool capture) {
        cudaEvent_t* e = sub_half(il, side);
        for (; sub_next <= upto && sub_next < SubWidth; ++sub_next) {
            if (capture) {
                if (!inside(e[sub_next], s, true)) return false;
            } else if (cudaEventRecord(e[sub_next], s) != cudaSuccess) sub_valid = false;
        }
        return true;
    }
    // Insert an explicit timed node on the captured stream's frontier.
    // Plain capture of cudaEventRecord encodes dependencies only.
    bool inside(cudaEvent_t e, cudaStream_t s, bool capture) {
        if (!capture) { mark(e, s); return true; }
        return capture_event(e, s);
    }
    static bool capture_event(cudaEvent_t e, cudaStream_t s) {
#if !defined(MAYA_USE_HIP) && CUDART_VERSION >= 11030
        cudaStreamCaptureStatus status;
        cudaGraph_t graph;
        const cudaGraphNode_t* deps;
        size_t n;
        cudaGraphNode_t node;
        return cudaStreamGetCaptureInfo(s, &status, nullptr, &graph, &deps, &n) == cudaSuccess &&
               status == cudaStreamCaptureStatusActive &&
               cudaGraphAddEventRecordNode(&node, graph, deps, n, e) == cudaSuccess &&
               cudaStreamUpdateCaptureDependencies(s, &node, 1, cudaStreamSetCaptureDependencies) == cudaSuccess;
#else
        return false;
#endif
    }
    static double clock_ms() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    bool read(cudaStream_t s, int layers, double lo, double hi, Timeline& out, bool single = false,
              Path* path = nullptr, int rank = 0) {
        if (!valid || cudaSetDevice(device) != cudaSuccess || cudaStreamSynchronize(s) != cudaSuccess) return false;
        // Bracket an idle-stream marker on the host. Never subtract events
        // from different devices or assume their first kernels start together.
        auto anchor = events.back();
        double a = clock_ms();
        if (cudaEventRecord(anchor, s) != cudaSuccess || cudaEventSynchronize(anchor) != cudaSuccess) return false;
        double b = clock_ms();
        uncertainty = (b-a)/2;
        std::vector<double> t(events.size()-1);
        for (size_t i = 0; i < t.size(); ++i) {
            const auto mark = i >= 2 && i < t.size()-2 ? Mark((i-2)%Width) : Width;
            if (single && mark != Width && ((i-2)/Width)%2) continue;
            if (single && mark == Ready && waited[(i-2)/Width] != InlineWait) {
                t[i] = t[i - (Ready - Posted)];
                continue;
            }
            if (single && mark == Finish && waited[(i-2)/Width] != LateWait) continue;
            const bool side = !single && mark >= Ready && mark <= Reduced;
            const auto kind = side ? waited[(i-2)/Width] : InlineWait;
            const bool missing = mark == Ready && (kind == NoWait || kind == SplitLocal);
            float ms = 0;
            if (!missing && cudaEventElapsedTime(&ms, events[i], anchor) != cudaSuccess) return false;
            const double stamp = (a+b)/2 - ms;
            t[i] = side ? finish_time(kind, mark, t[i - (mark - Finish)], stamp) : stamp;
        }
        if (single)
            for (int il = 0; il < layers; ++il) {
                auto* m = &t[2 + 2 * il * Width];
                if (waited[2 * il] != LateWait) m[Finish] = m[Reduced];
            }
        if (path) {
            path->end[rank] = t.back();
            for (int i = 0; i < 2 * layers; i += single ? 2 : 1) {
                auto& c = path->halves[i].card[rank];
                std::copy_n(&t[2 + Width * i], Width, c.at);
                c.consumes = waited[i] == InlineWait;
            }
        }
        std::vector<double> st(sub_valid ? sub.size() : 0);
        for (size_t i = 0; i < st.size(); ++i) {
            if (single && (i/SubWidth)%2) continue;
            float ms;
            if (cudaEventElapsedTime(&ms, sub[i], anchor) != cudaSuccess) {
                (void) cudaGetLastError();   // (a sub-mark never recorded: not this step's error)
                st.clear();
                break;
            }
            st[i] = (a+b)/2 - ms;
        }
        return out.build(t, layers, lo, hi, st.empty() ? nullptr : &st, single);
    }
};

struct Trace {
    Rank rank[2];
    DeviceTimes* totals = nullptr;
    Path path;
    bool tracing_path = false;
    void submit(int di, int il, int side, Mark mark) {
        if (tracing_path)
            path.halves[2 * il + side].card[di].submit[mark] = Rank::clock_ms();
    }
    unsigned every = 0, step = 0;
    bool active = false;
    const char* mode = "eager";
    int users = 1;

    void configure(unsigned n) {
        if (n != every) step = 0;
        every = n;
    }
    template<class Devices>
    void start(Devices& devs, int layers, bool replay_path) {
        tracing_path = replay_path;
        if (tracing_path) {
            path.layers = layers;
            path.halves.assign(2 * layers, PathHalf{});
        }
        mode = "eager";
        users = 1;
        int old;
        if (cudaGetDevice(&old) != cudaSuccess) return;
        active = rank[0].allocate(devs[0].id, layers) && rank[1].allocate(devs[1].id, layers);
        cudaSetDevice(old);
        if (!active) std::fprintf(stderr, "ds4: gpu_trace unavailable (events)\n");
    }
    template<class Devices>
    bool report(Devices& devs, int layers, int head, int rows, int cut, double lo, double hi,
                bool deferred = false) {
        Timeline t[2];
        const bool single = cut == 0;
        const int parts = (single ? 1 : 2) * layers;
        auto* p = tracing_path ? &path : nullptr;
        bool ok = rank[0].read(devs[0].st, layers, lo, hi, t[0], single, p, 0) &&
                  rank[1].read(devs[1].st, layers, lo, hi, t[1], single, p, 1);
        cudaSetDevice(devs[head].id);
        if (!ok) {
            std::fprintf(stderr, "ds4: gpu_trace discarded (event order or CUDA error)\n");
            return false;
        }
        if (totals) totals->add(t);
        char buf[256];
        std::snprintf(buf, sizeof buf, "ds4: gpu_trace step=%u n=%u rows=%d+%d layers=%d mode=%s head_rank=%d "
                      "sync_ms=%.4f align_us=%.2f peer_overlap_ms=%.4f", step, every, single ? rows : cut, single ? 0 : rows-cut, layers,
                      (std::string(users == 3 ? "triple-" : users == 2 ? "pair-" : "") + mode).c_str(),
                      head, hi-lo, 1000*(rank[0].uncertainty+rank[1].uncertainty), peer_overlap(t[0], t[1]));
        std::string line(buf);
        if (deferred) line += " skip_sync=1 through_sampler=1";
        for (int k = 0; k < Count; ++k) {
            double ms = t[head].sync[k];
            std::snprintf(buf, sizeof buf, " %s=%.4f/%.2f/%.4f/%.4f", names[k], ms,
                          hi > lo ? 100*ms/(hi-lo) : 0, t[0].full[k], t[1].full[k]);
            line += buf;
            if (k >= Attention && k <= Residual) {
                std::snprintf(buf, sizeof buf, "/%.2f", 1000*t[head].full[k]/parts);
                line += buf;
            }
        }
        // Appended: attn split into parts with the same columns (they sum to
        // attn), then the Q6_K calls inside attn_proj / attn_out. Colons, not
        // slashes: parsers that sum every slash field to sync_ms stay right.
        if (t[0].parts && t[1].parts) {
            auto field = [&](const char* name, double sync, double r0, double r1, double head_full) {
                std::snprintf(buf, sizeof buf, " %s=%.4f:%.2f:%.4f:%.4f:%.2f", name, sync,
                              hi > lo ? 100*sync/(hi-lo) : 0, r0, r1, 1000*head_full/parts);
                line += buf;
            };
            for (int k = 0; k < PartCount; ++k)
                field(part_names[k], t[head].part_sync[k], t[0].part_full[k], t[1].part_full[k], t[head].part_full[k]);
            for (int k = 0; k < DetailCount; ++k)
                field(detail_names[k], t[head].detail_sync[k], t[0].detail_full[k], t[1].detail_full[k],
                      t[head].detail_full[k]);
        } else line += " attn_split=discarded";
        std::fprintf(stderr, "%s\n", line.c_str());
        return true;
    }
};
}  // namespace ds4_trace
