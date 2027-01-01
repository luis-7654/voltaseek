// Wave 15's work packages in Model::Impl, and the live-tune file's hook for their switches
#include "gpuexp.inc"
#include "dense.inc"
#include "index.inc"
#include "engram.inc"
#include "draft.inc"
#include "verify.inc"
#include "lane.inc"
#include "band.inc"
#include "pipe.inc"
#include "vram.inc"
#include "ar2dup.inc"
#include "ppattn.inc"
#include "ppexp.inc"
#include "xw.inc"
#include "ttft.inc"
#include "trace.inc"

bool w15_check(w15::Id id, int value, std::string& why) {
    return w15_check_gpuexp(id, value, why) &&
           w15_check_dense(id, value, why) &&
           w15_check_index(id, value, why) &&
           w15_check_engram(id, value, why) &&
           w15_check_draft(id, value, why) &&
           w15_check_verify(id, value, why) &&
           w15_check_lane(id, value, why) &&
           w15_check_band(id, value, why) &&
           w15_check_pipe(id, value, why) &&
           w15_check_vram(id, value, why) &&
           w15_check_ar2dup(id, value, why) &&
           w15_check_ppattn(id, value, why) &&
           w15_check_ppexp(id, value, why) &&
           w15_check_xw(id, value, why) &&
           w15_check_ttft(id, value, why) &&
           w15_check_trace(id, value, why);
}
void w15_applied(w15::Id id, int value) {
    w15_applied_gpuexp(id, value);
    w15_applied_dense(id, value);
    w15_applied_index(id, value);
    w15_applied_engram(id, value);
    w15_applied_draft(id, value);
    w15_applied_verify(id, value);
    w15_applied_lane(id, value);
    w15_applied_band(id, value);
    w15_applied_pipe(id, value);
    w15_applied_vram(id, value);
    w15_applied_ar2dup(id, value);
    w15_applied_ppattn(id, value);
    w15_applied_ppexp(id, value);
    w15_applied_xw(id, value);
    w15_applied_ttft(id, value);
    w15_applied_trace(id, value);
}
uint64_t w15_good[w15::kCount] = {}, w15_bad[w15::kCount] = {};   // (a bit a value: checked, refused)
// (live_tune_reload, between windows) a value is checked once, a refused one leaves its switch off
void w15_apply(const w15::Set& next) {
    for (int i = 1; i < w15::kCount; ++i) {
        const auto id = (w15::Id) i;
        const uint64_t bit = 1ull << (next.v[i] & 63);
        int v = next.v[i];
        if (v == w15::get(id)) continue;
        if (v != 0 && !(w15_good[i] & bit)) {
            std::string why;
            const bool ok = !(w15_bad[i] & bit) && w15_check(id, v, why);
            if (!ok && !(w15_bad[i] & bit))
                std::fprintf(stderr, "ds4: %s=%d refused: %s\n", w15::kDefs[i].key, v, why.empty() ? "its check" : why.c_str());
            (ok ? w15_good : w15_bad)[i] |= bit;
            if (!ok) v = 0;
        }
        if (v == w15::get(id)) continue;
        w15::g_val[i].store(v, std::memory_order_relaxed);
        w15_applied(id, v);
        std::fprintf(stderr, "ds4: %s=%d\n", w15::kDefs[i].key, v);
    }
}
