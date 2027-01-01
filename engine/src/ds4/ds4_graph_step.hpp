#pragma once

#include <cstddef>
#include <cstring>
#include <type_traits>

namespace maya::ds4::graphs {

// One pinned staging page and one device page per rank. Only the prefix
// written by this traversal is uploaded. A full page falls back to the
// ordinary by-value kernel, which is still checked by the node journal.
struct alignas(16) GraphStepParams {
    unsigned char data[16384];
};
struct StepWriter {
    GraphStepParams *host, *device;
    size_t used = 0;

    template<class T> const T* put(const T& value) {
        static_assert(std::is_trivially_copyable_v<T> && alignof(T) <= alignof(GraphStepParams));
        const size_t at = (used + alignof(T) - 1) & ~(alignof(T) - 1);
        if (at + sizeof(T) > sizeof(host->data)) return nullptr;
        std::memcpy(host->data + at, &value, sizeof(T));
        used = at + sizeof(T);
        return reinterpret_cast<const T*>(device->data + at);
    }
};
inline thread_local StepWriter* step = nullptr;
} // namespace maya::ds4::graphs
