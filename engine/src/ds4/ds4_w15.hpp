// src/ds4/ds4_w15.hpp - Wave 15's live switches in one table: a line in w15/<package>.def declares a switch, its key in the
// DS4_LIVE_TUNE file sets it (absent: 0, off), w15::get(w15::<id>) reads it anywhere in the engine.  The model checks a
// value before its first use (w15/<package>.inc, w15_check_<package>); a refused one stays off and says so.
#pragma once

#include <atomic>
#include <cstdlib>
#include <cstring>

namespace maya::ds4::w15 {

enum Id : int {
    kNone,
#define W15(id, key, lo, hi, what) id,
#include "w15/all.def"
#undef W15
    kCount
};

struct Def {
    const char* key;
    int lo, hi;
    const char* what;
};
inline constexpr Def kDefs[kCount] = {
    {"", 0, 0, ""},
#define W15(id, key, lo, hi, what) {key, lo, hi, what},
#include "w15/all.def"
#undef W15
};
static_assert([] {
    for (int i = 1; i < kCount; ++i)
        if (kDefs[i].lo > 0 || kDefs[i].hi < 0 || kDefs[i].hi - kDefs[i].lo > 63) return false;
    return true;
}(), "0 is every switch's off, 64 values at most");

inline std::atomic<int> g_val[kCount] = {};
inline int get(Id id) { return g_val[id].load(std::memory_order_relaxed); }

struct Set {   // (what a live-tune file asks for)
    int v[kCount] = {};
};
/// A line of the file: true if the key is one of the table's (its value clamped to the range)
inline bool parse(const char* key, const char* value, Set& set) {
    for (int i = 1; i < kCount; ++i)
        if (std::strcmp(key, kDefs[i].key) == 0) {
            const int x = std::atoi(value);
            set.v[i] = x < kDefs[i].lo ? kDefs[i].lo : x > kDefs[i].hi ? kDefs[i].hi : x;
            return true;
        }
    return false;
}

}   // namespace maya::ds4::w15
