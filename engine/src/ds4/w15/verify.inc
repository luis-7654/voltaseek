// Wave 15, verify lengths, copied suffixes, the sampler and the head: members of Model::Impl (included in its body, ds4_model.cu).
// Before a value's first use, no window running: false (and why) keeps the switch off.
bool w15_check_verify(w15::Id id, int value, std::string& why) {
    (void) value;
    if (id == w15::verify_adapt && !VerifyHistory::check_prefix()) {
        why = "per-request prefix, probe or censored acceptance mismatch";
        return false;
    }
    if (id == w15::verify_suffix && !check_group_suffix()) {
        why = "group continuation differs from solo lookup";
        return false;
    }
    if (id == w15::verify_conf && !LiveVerify::check()) {
        why = "confidence prefix or delayed row cost mismatch";
        return false;
    }
    return true;
}
// The switch has its new value (another file's setter, a cache to drop); no window running.
void w15_applied_verify(w15::Id id, int value) { (void) id, (void) value; }
