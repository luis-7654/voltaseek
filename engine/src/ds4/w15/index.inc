// Wave 15/16, the decode's indexer, top-k and sparse attention: members of Model::Impl (included in its body, ds4_model.cu).
// Before a value's first use, no window running: false (and why) keeps the switch off.
bool w15_check_index(w15::Id id, int value, std::string& why) {
    if (id == w15::index_v7_wide && value != 0) {
        for (Dev& d : devs)
            if (!index_v7_wide_check(d.id, d.st, why, value)) return false;
    }
    return true;
}
// The switch has its new value (another file's setter, a cache to drop); no window running.
void w15_applied_index(w15::Id id, int value) {
    if (id == w15::index_v7_wide) index_v7_wide_set(value);
}
