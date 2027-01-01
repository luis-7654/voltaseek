// Wave 15, the decode's VRAM experts (ds4_iq_planes.cuh, win_experts): members of Model::Impl (included in its body, ds4_model.cu).
// Before a value's first use, no window running: false (and why) keeps the switch off.
bool w15_check_gpuexp(w15::Id id, int value, std::string& why) {
    if (id != w15::gpuexp_q8xor && id != w15::gpuexp_q8k && id != w15::gpuexp_ticket
        && id != w15::gpuexp_iq1cta && id != w15::gpuexp_ne4 && id != w15::gpuexp_hist
        && id != w15::gpuexp_decode_tc && id != w15::gpuexp_iq1_lut4) return true;
    if (devs.empty()) return why = "no GPU", false;
    for (Dev& d : devs)
        if (!(id == w15::gpuexp_q8xor ? gg::q8r_xor_check(d.id, d.st, why)
                                       : gg::iq::gpuexp_check(d.id, d.st, id, why))) return false;
    std::fprintf(stderr, "ds4: %s=%d verified on every GPU\n", w15::kDefs[id].key, value);
    return true;
}
// The switch has its new value (another file's setter, a cache to drop); no window running.
void w15_applied_gpuexp(w15::Id id, int value) {
    if (id == w15::gpuexp_hist && !value)
        for (Dev& d : devs) gg::iq::gpuexp_report(d.id, d.st);
}
