// Wave 15/16, the decode's HC, dense projections and their quantised inputs: members of Model::Impl (included in its body, ds4_model.cu).
// Before a value's first use, no window running: false (and why) keeps the switch off.
bool w15_check_dense(w15::Id id, int value, std::string& why) {
    if ((id == w15::dense_q6r_cap || id == w15::dense_q6r_occ || id == w15::dense_q6r_ncol12 ||
         id == w15::dense_q6r_wmma_fast) && value != 0) {
        if (devs.empty()) {
            why = "no device";
            return false;
        }
        for (Dev& d : devs) {
            if (id == w15::dense_q6r_ncol12 || id == w15::dense_q6r_wmma_fast) {
                if (!gg::iq::dense_w17_check(d.id, d.st, id == w15::dense_q6r_wmma_fast, why)) return false;
            } else if (!gg::iq::q6r_v5_check(d.id, d.st, why)) return false;
        }
    }
    return true;
}
// The switch has its new value (another file's setter, a cache to drop); no window running.
void w15_applied_dense(w15::Id id, int value) {
    if (id == w15::dense_q6r_occ) q6r::occ_mode.store(value, std::memory_order_relaxed);
    if (id == w15::dense_q6r_ncol12) q6r::allow_ncol12.store(value, std::memory_order_relaxed);
    if (id == w15::dense_q6r_wmma_fast) q6r::wmma_fast.store(value, std::memory_order_relaxed);
    if (id == w15::dense_q6r_cap) q6r::cap_stage.store(value != 0 ? 1 : 0, std::memory_order_relaxed);
}
