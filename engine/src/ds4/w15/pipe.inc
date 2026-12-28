// Wave 15/16, the split pipeline, the lane's answer on the GPU and the decode's all-reduce: members of Model::Impl (included in its body, ds4_model.cu).
// Before a value's first use, no window running: false (and why) keeps the switch off.
bool w15_check_pipe(w15::Id id, int value, std::string& why) {
    if (id == w15::pipe_gpu0_pub && value != 0) {
        const GroupLaunch group = [](const RoutePair& g, cudaStream_t s) {
            gf::MoeWin mw{};
            mw.T = g.T, mw.k = g.k, mw.plan_ptr = g.plan_ptr;
            mw.grp_ptr = g.grp_ptr, mw.grp_start = g.grp_start, mw.grp_ent = g.grp_ent, mw.n_groups = g.n_groups;
            gf::moe_win_group(mw, s, true);
        };
        for (Dev& d : devs)
            if (d.pub_cnt != nullptr && !route_group_check(d.id, d.st, g.dim, g.route_scale, d.pub_cnt, group, why, true))
                return false;
    }
    return true;
}
// The switch has its new value (another file's setter, a cache to drop); no window running.
void w15_applied_pipe(w15::Id id, int value) { (void) id, (void) value; }
