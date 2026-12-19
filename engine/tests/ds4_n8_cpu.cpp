#include "../src/ds4/ds4_n8.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

// Referenz für Byte-Vorzeichen, ungerade Teilblockzahlen und den XOR-Baum.
static float sum(const float* x, int n, int width, bool pair) {
    float a[32]{}, b[32]{};
    int lanes = pair ? width / 2 : width;
    for (int lane = 0; lane < lanes; ++lane)
        for (int j = lane; j < n; j += lanes) {
            float& acc = pair && (j / lanes) % 2 ? b[lane] : a[lane];
            acc = std::fma(x[j], x[n - j - 1], acc);
        }
    if (pair)
        for (int i = 0; i < lanes; ++i) a[i] += b[i];
    for (int d = lanes / 2; d; d /= 2)
        for (int i = 0; i < d; ++i) a[i] += a[i + d];
    return a[0];
}

int main() {
    using namespace maya::ds4::n8;
    for (unsigned bits = 0; bits < 256; ++bits)
        for (unsigned v = 1; v <= 62; ++v)
            for (int half : {0, 4}) {
                unsigned signs = bits >> half;
                unsigned got = apply(v * 0x01010101u, mask(signs));
                for (int j = 0; j < 4; ++j)
                    if (((got >> (8 * j)) & 255) != ((signs >> j) & 1 ? 256 - v : v)) return 1;
            }
    std::mt19937 rng(19);
    for (int n : {24, 48, 72, 160})
        for (int r = 0; r < 1000; ++r) {
            float x[160];
            for (auto& v : x) v = std::uniform_real_distribution<float>(-100, 100)(rng);
            int w = n == 160 ? 32 : 16;
            float a = sum(x, n, w, false), b = sum(x, n, w, true);
            if (std::memcmp(&a, &b, sizeof a)) return 2;
        }
    std::puts("OK: 256 Vorzeichenmuster, 62 Beträge, 4000 FP32-Bäume");
}
