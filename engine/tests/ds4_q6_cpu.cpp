#include "ds4_q6_ref.hpp"
#include <cstdio>
#include <random>
#include <vector>

int main() {
    std::mt19937 rng(37);
    for (int k : {1280,4096,5120,6144}) {
        const int stride = k/256*210;
        std::vector<uint8_t> w(9*stride);
        std::vector<float> x(k*8);
        for (auto& b : w) b = rng();
        for (int i = 209; i < int(w.size()); i += 210) w[i] = 36 | (w[i]&3);
        for (auto& a : x) a = float(int(rng()%255)-127);
        for (int r = 0; r < 9; ++r) {
            std::vector<uint8_t> copy;
            for (int i = 0; i < stride; i += 840) {
                const int start = r*stride+i, off = start%16;
                const int bytes = off+std::min(840,stride-i);
                uint8_t tile[864] = {};
                for (int lane = 0; lane < 32; ++lane) {
                    for (int t = lane; t < bytes/16; t += 32)
                        std::memcpy(tile+16*t, w.data()+start-off+16*t, 16);
                    if (lane < bytes%16/2) {
                        int t = bytes/16*16 + lane*2;
                        std::memcpy(tile+t, w.data()+start-off+t, 2);
                    }
                }
                copy.insert(copy.end(),tile+off,tile+bytes);
            }
            if (std::memcmp(copy.data(),w.data()+r*stride,stride)) return 1;
            for (int b = 0; b < 8; ++b) {
                const float* a = x.data()+b*k;
                if (q6_reference(copy.data(),a,k) != q6_reference(w.data()+r*stride,a,k)) return 2;
            }
        }
        // Alle Codes 0, Skalen +1, d=1/64, Eingabe 127.
        std::fill(w.begin(),w.end(),0);
        for (int i = 0; i < stride; i += 210) {
            std::fill(w.begin()+i+192,w.begin()+i+208,1);
            w[i+209] = 36;
        }
        std::fill(x.begin(),x.end(),127.f);
        if (q6_reference(w.data(),x.data(),k) != -63.5f*k) return 3;
        std::printf("K=%d CPU OK\n",k);
    }
}
