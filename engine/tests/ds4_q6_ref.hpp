#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

// Testdaten mit normalem positivem FP16-d (Exponent 9, beliebige Mantisse).
inline float q6_reference(const uint8_t* w, const float* x, int k) {
    float lane[32] = {};
    for (int i = 0; i < k; i += 32) {
        const uint8_t* p = w + (i / 256) * 210;
        const int half = i / 128 % 2, q = i / 32 % 4;
        float a = 0;
        for (int j = 0; j < 32; ++j) a = std::max(a, std::fabs(x[i+j]));
        const float scale = a / 127.f;
        int dot = 0;
        for (int j = 0; j < 32; ++j) {
            const int l = p[half*64 + (q%2)*32 + j] >> (4*(q/2));
            const int h = p[128 + half*32 + j] >> (2*q);
            const int s = int8_t(p[192 + i/16%16 + j/16]);
            const int v = (l & 15) + 16*(h & 3) - 32;
            dot += s * v * (a ? int(std::nearbyint(x[i+j] / scale)) : 0);
        }
        const float d = (1024 + p[208] + 256*(p[209]&3)) / 65536.f;
        float& sum = lane[i/32%32];
        sum = std::fma(scale, d * float(dot), sum);
    }
    for (int step = 16; step; step /= 2)
        for (int i = 0; i < step; ++i) lane[i] += lane[i+step];
    return lane[0];
}
