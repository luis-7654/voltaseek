// Wave 15, the CPU lane's bands, packing and epilogue: members of Model::Impl (included in its body, ds4_model.cu).
// Before a value's first use, no window running: false (and why) keeps the switch off.
bool w15_check_lane(w15::Id id, int value, std::string& why) {
    (void) value;
    if (id == w15::lane_cost && !lane_cost_check()) {
        why = "IQ cost bands changed rows or completion counts";
        return false;
    }
    if (id == w15::lane_pack && !gg::lane_rows_check({true})) {
        why = "packed IQ rows differ or AVX2/FMA/F16C unavailable";
        return false;
    }
    if (id == w15::lane_single && !gg::lane_single_check()) {
        why = "single-pick Down differs from SUM";
        return false;
    }
    return true;
}
// The switch has its new value (another file's setter, a cache to drop); no window running.
void w15_applied_lane(w15::Id id, int value) { (void) id, (void) value; }
