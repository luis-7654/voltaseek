#pragma once

namespace maya::ds4 {
// Gate/up writes a contiguous band per socket. Quantize on the writer's
// pool, giving a straddling Q8_K block to the next socket. Half-open
// boundaries must be identical for both writers (2304 gives 4+5 blocks).
struct QuantBand {
    int first, count;
};

inline QuantBand quant_band(int blocks, int nodes, int node) {
    if (nodes <= 0 || node < 0 || node >= nodes || blocks < nodes) return {0, 0};
    const int first = node * blocks / nodes;
    return {first, (node + 1) * blocks / nodes - first};
}
}  // namespace maya::ds4
