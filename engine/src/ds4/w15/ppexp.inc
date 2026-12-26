// Wave 15, the prompt's experts, their stream and its readers: members of Model::Impl (included in its body, ds4_model.cu).
// Before a value's first use, no window running: false (and why) keeps the switch off.
bool w15_check_ppexp(w15::Id id, int value, std::string& why) {
    (void) id, (void) value, (void) why;
    if (id == w15::ppexp_native) {
        if (devs.empty()) return why = "no prompt devices", false;
        for (Dev& d : devs)
            if (!gg::iq::ppexp_check(d.id, d.st, why)) return false;
    }
    return true;
}
// The switch has its new value (another file's setter, a cache to drop); no window running.
void w15_applied_ppexp(w15::Id id, int value) { (void) id, (void) value; }
