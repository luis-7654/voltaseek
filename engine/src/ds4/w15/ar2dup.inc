// Wave 15, the prompt's all-reduce through the copy engines: members of Model::Impl (included in its body, ds4_model.cu).
// Before a value's first use, no window running: false (and why) keeps the switch off.
bool w15_check_ar2dup(w15::Id id, int value, std::string& why) {
    (void) id, (void) value, (void) why;
    return true;
}
// The switch has its new value (another file's setter, a cache to drop); no window running.
void w15_applied_ar2dup(w15::Id id, int value) { (void) id, (void) value; }
