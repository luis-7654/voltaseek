static bool pipe_unsplit_window(int rows, const int* seq, int mode, bool pingpong = false) {
    if (!seq || mode < 2 || rows < 2) return false;
    const int max_rows = mode >= 4 ? 48 : 16;
    if (rows > max_rows) return false;
    const int runs = ds4_lane_pipe::runs(rows, seq);
    if (pingpong && runs >= 4) return false;
    return runs == 2 || (mode >= 3 && runs == 3) || (mode >= 4 && runs >= 4 && runs <= 8);
}

#ifndef DS4_PIPE_POLICY_ONLY
// Wave 15/16, the split pipeline, the lane's answer on the GPU and the decode's all-reduce: members of Model::Impl (included in its body, ds4_model.cu).
// Before a value's first use, no window running: false (and why) keeps the switch off.
bool w15_check_pipe(w15::Id id, int value, std::string& why) {
    if (id == w15::lane_l3_predec && value) return l3_start(why);
    if (id == w15::pipe_gpu0_pub && value != 0) {
        const GroupLaunch group = [](const RoutePair& g, cudaStream_t s) {
            gf::MoeWin mw{};
            mw.T = g.T, mw.k = g.k, mw.plan_ptr = g.plan_ptr;
            mw.grp_ptr = g.grp_ptr, mw.grp_start = g.grp_start, mw.grp_ent = g.grp_ent, mw.n_groups = g.n_groups;
            gf::moe_win_group(mw, s, true);
        };
        int checked = 0;
        for (Dev& d : devs) {
            if (d.pub_cnt == nullptr || d.grp_ptr == nullptr) continue;
            if (!route_group_check(d.id, d.st, g.dim, g.route_scale, d.pub_cnt, group, why, true)) return false;
            ++checked;
        }
        if (checked == 0) {
            why = "no device with pub_cnt and grp_ptr";
            return false;
        }
    }
    if (id == w15::pipe_unsplit_v2 && value != 0) {
        if (devs.size() != 2 || groups.size() != 1) {
            why = "requires one TP2 group";
            return false;
        }
        if (!multi_attn || !multi_kv) {
            why = "requires multi_attn and multi_kv";
            return false;
        }
        for (const Dev& d : devs) {
            if (d.mext == nullptr) {
                why = "multi attention buffer not allocated";
                return false;
            }
            if (sparse_v2 && d.attn_scr.v2 == nullptr) {
                why = "sparse_v2 scratch not allocated";
                return false;
            }
        }
        // Verify UnsplitPeer keeps split publisher and consumer ranks identical for every tp_balance mode.
        for (int m = 0; m <= 31; ++m) {
            const int u = m | ds4_lane_pipe::UnsplitPeer;
            for (int mi = 0; mi < 2; ++mi) {
                if (ds4_lane_pipe::publishes(u, false, mi, 1u, true) != ds4_lane_pipe::publishes(m, true, mi, 1u, true) ||
                    ds4_lane_pipe::consumes(u, false, mi, 0, 1u) != ds4_lane_pipe::consumes(m, true, mi, 0, 1u) ||
                    ds4_lane_pipe::consumes(u, false, mi, 1, 1u) != ds4_lane_pipe::consumes(m, true, mi, 1, 1u)) {
                    why = "UnsplitPeer rank symmetry check failed";
                    return false;
                }
            }
        }
    }
    if (id == w15::pipe_pcie_hybrid && value != 0) {
        if (!tp2s.ready) {
            why = "requires DS4_TP2_STREAM_EXPERTS=<k0>,<k1> at boot on TP2 GGUF";
            return false;
        }
    }
    if (id == w15::pipe_idma_hw && value != 0) {
        if (devs.empty()) {
            why = "no device";
            return false;
        }
        void* raw = nullptr;
        if (cudaHostAlloc(&raw, 2 * sizeof(unsigned), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
            raw == nullptr) {
            why = "host-mapped flag alloc failed";
            return false;
        }
        unsigned* flag = (unsigned*) raw;
        flag[0] = 1u;
        flag[1] = 0u;
        bool ok = true;
        for (Dev& d : devs) {
            check::OnDevice on(d.id);
            if (!on.ok || d.st == nullptr) {
                why = "device switch or stream unavailable";
                ok = false;
                break;
            }
            const bool queued = gg::wait_late(flag, 1u, flag + 1, d.st, true);
            if (cudaStreamSynchronize(d.st) != cudaSuccess || !queued || flag[1] != 0u) {
                why = "wait_late hw smoke test failed on CUDA" + std::to_string(d.id);
                ok = false;
                break;
            }
        }
        cudaFreeHost(raw);
        if (!ok) return false;
    }
    return true;
}
// The switch has its new value (another file's setter, a cache to drop); no window running.
void w15_applied_pipe(w15::Id id, int) {
    if (id == w15::pipe_pf_q6r_fix && attn_pf && !pf_sets.empty()) {
        std::string err;
        if (!pf_build(err)) std::fprintf(stderr, "ds4: prefetch refresh failed: %s\n", err.c_str());
    }
}
#endif
