// src/ds4/ds4_twin_check.cuh - what the engine's own checks of a kernel against the one it replaces share: buffers in
// pairs on a GPU, both filled alike, one for each kernel, compared byte for byte.  Host code.
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace maya::ds4::check {

// a launch into side 0, the one to check into side 1, then every byte of both compared
class Twins {
public:
    explicit Twins(cudaStream_t s, uint32_t seed = 0x51a7c3d9u) : s_(s), x_(seed) {}
    Twins(const Twins&) = delete;
    Twins& operator=(const Twins&) = delete;
    ~Twins() {
        (void) cudaStreamSynchronize(s_);   // (its launches and the copies out of keep_)
        for (const Pair& b : b_)
            for (void* p : b.d)
                if (p != nullptr) cudaFree(p);
        (void) cudaGetLastError();
    }
    // n values filled by next(); out: compared by same()
    template <class T, class F>
    int add(size_t n, bool out, F next) {
        std::vector<char> h(n * sizeof(T));
        for (size_t i = 0; i < n; ++i) {
            const T v = next();
            std::memcpy(h.data() + i * sizeof(T), &v, sizeof(T));
        }
        Pair b;
        b.n = h.size(), b.out = out;
        for (void*& p : b.d)
            ok_ = ok_ && cudaMalloc(&p, std::max<size_t>(b.n, 16)) == cudaSuccess &&
                  cudaMemcpyAsync(p, h.data(), b.n, cudaMemcpyHostToDevice, s_) == cudaSuccess;
        keep_.push_back(std::move(h));
        b_.push_back(b);
        return (int) b_.size() - 1;
    }
    int floats(size_t n, float amp, bool out = false) {
        return add<float>(n, out, [&] { return noise(amp); });
    }
    template <class T>
    T* at(int i, int side) const { return static_cast<T*>(b_[(size_t) i].d[side]); }
    bool ok() const { return ok_; }
    // both sides' outputs so far (the stream drained first); at: the first buffer that differs
    bool same(int* at = nullptr) {
        if (!ok_ || cudaStreamSynchronize(s_) != cudaSuccess) return ok_ = false;
        std::vector<char> h[2];
        for (const Pair& b : b_) {
            if (!b.out) continue;
            for (int k = 0; k < 2; ++k) {
                h[k].resize(b.n);
                if (cudaMemcpyAsync(h[k].data(), b.d[k], b.n, cudaMemcpyDeviceToHost, s_) != cudaSuccess ||
                    cudaStreamSynchronize(s_) != cudaSuccess)
                    return ok_ = false;
            }
            if (std::memcmp(h[0].data(), h[1].data(), b.n) != 0) {
                if (at != nullptr) *at = (int) (&b - b_.data());
                return false;
            }
        }
        return true;
    }
    uint32_t bits() { return x_ = x_ * 1664525u + 1013904223u, x_ ^ x_ >> 15; }
    float noise(float amp) {   // (0 and -0 too, and an outlier now and then)
        const uint32_t r = bits();
        if (r % 97 == 5) return r & 256 ? 0.0f : -0.0f;
        const float v = amp * ((float) (bits() & 0xffffffu) * 0x1p-23f - 1.0f);
        return r % 211 == 7 ? 40.0f * v : v;
    }

private:
    struct Pair {
        void* d[2] = {nullptr, nullptr};
        size_t n = 0;
        bool out = false;
    };
    cudaStream_t s_;
    std::vector<Pair> b_;
    std::vector<std::vector<char>> keep_;
    uint32_t x_;
    bool ok_ = true;
};
// the current device for a scope
struct OnDevice {
    int was = 0;
    bool ok = false;
    explicit OnDevice(int dev) { ok = cudaGetDevice(&was) == cudaSuccess && cudaSetDevice(dev) == cudaSuccess; }
    ~OnDevice() { (void) cudaSetDevice(was), (void) cudaGetLastError(); }
};

}  // namespace maya::ds4::check
