#pragma once

namespace maya::ds4::moe_skinny {

// Der Plan hat acht Plätze je Zeile, DeepSeek belegt die ersten sechs.
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr int slot(int y) { return y / 6 * 8 + y % 6; }

constexpr bool use(bool enabled, int rows, int picks, int dim, int ff, bool tp2_fix = false) {
    return enabled && rows >= 2 && rows <= 4 && picks == 6 && dim == 5120 &&
           (ff == 768 || ff == 1536 || (tp2_fix && (ff == 1024 || ff == 1280)));
}

} // namespace maya::ds4::moe_skinny
