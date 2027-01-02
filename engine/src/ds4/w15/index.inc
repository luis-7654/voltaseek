// Wave 15/16, the decode's indexer, top-k and sparse attention: members of Model::Impl (included in its body, ds4_model.cu).
// Before a value's first use, no window running: false (and why) keeps the switch off.
bool w15_check_index(w15::Id id, int value, std::string& why) {
    if (value) {
        for (Dev& d : devs) {
            if (id == w15::index_v7_tc && !index_v7_tc_check(d.id, d.st, why)) return false;
            if (id == w15::index_hc_chunk_fuse && !hc_mix_f16_fused_check(d.id, d.st, why)) return false;
            if (id == w15::index_router_t16 && !router_t16_check(d.id, d.st, why)) return false;
            if (id == w15::index_q8r_wmma && !gguf::q8r_wmma_check(d.id, d.st, why)) return false;
            if (id == w15::index_tp2 && !index_tp2_check(d.id, d.st, &d.tks, why)) return false;
        }
    }
    if (id == w15::index_v7_wide && value != 0) {
        for (Dev& d : devs)
            if (!index_v7_wide_check(d.id, d.st, why, value)) return false;
    }
    if (id == w15::index_v2_pair && value != 0) {
        for (size_t di = 0; di < devs.size(); ++di) {
            Dev& d = devs[di];
            int heads = 0;
            for (const Layer& l : L)
                for (int m = 0; m < l.nm && !l.mtp; ++m)
                    if (member(l, m).dev == (int) di) heads = std::max(heads, member(l, m).ahn);
            if (heads && !sparse_v2_check(d.id, d.st, heads, (int) topk_stride(), d.attn_scr, why, true)) return false;
        }
    }
    return true;
}
// The switch has its new value (another file's setter, a cache to drop); no window running.
#if defined(__CUDACC__) && !defined(MAYA_USE_HIP) && !defined(DS4_CUDA_CPU)
SparseHeadPolicy sparse_head_policy;
#endif
void w15_applied_index(w15::Id id, int value) {
#if defined(__CUDACC__) && !defined(MAYA_USE_HIP) && !defined(DS4_CUDA_CPU)
    if (id == w15::index_sampler_fast && value && !devs.empty()) {
        auto& hd = devs[(size_t) head_dev];
        if (hd.fly_out && h_fly_ok) sparse_head_policy.bind(hd.logits, fly_live.window, fly_gpu);
    }
#endif
    if (id == w15::index_v7_wide) index_v7_wide_set(value);
    if (id == w15::index_v2_pair) sparse_v2_pair_set(value != 0);
}
