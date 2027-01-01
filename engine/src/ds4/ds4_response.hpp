#pragma once

#include <cstddef>

namespace maya::ds4::gguf {

enum class WaitMode { Software, Hardware };
enum class ImportMode { Mapped, Dma };

struct ResponsePlan {
    WaitMode wait = WaitMode::Software;
    ImportMode import = ImportMode::Mapped;
    // A deferred side-stream import outlives the stream's scratch. Each
    // half then supplies its own pair of buffers until the main stream joins.
    float* part = nullptr;
    int* flags = nullptr;
};

template<class Args, class Slot>
bool mapped_response(const Args& a, const Slot& slot, unsigned seq, int dim) {
    return seq && a.wait_ptr == &slot.seq && a.wait_val == seq && !a.cpu_picks &&
           a.cpu_part == &slot.part[0][0] && a.cpu_flag == slot.cpu &&
           a.cpu_stride == sizeof(slot.part[0]) / sizeof(float) &&
           a.T > 0 && (size_t) a.T <= sizeof(slot.cpu) / sizeof(int) &&
           a.n_embd == dim && dim > 0 && (size_t) dim <= a.cpu_stride;
}

// Mutate only the caller's private copy, and only after all enqueues succeed.
// Keep the full row width even for potentially mixed FP16/FP32 answers.
template<class Args, class Wait, class Rows, class Flags>
bool prepare_response(Args& a, ResponsePlan plan, Wait wait, Rows rows, Flags flags) {
    if (!a.wait_ptr) return true;
    const bool dma = plan.import == ImportMode::Dma;
    if (dma && (!plan.part || !plan.flags || !a.cpu_part || !a.cpu_flag || a.cpu_picks ||
                a.T <= 0 || a.n_embd <= 0 || a.cpu_stride < (size_t) a.n_embd)) return false;
    int* mirror = !dma && plan.wait == WaitMode::Software ? plan.flags : nullptr;
    if (!wait(plan.wait, mirror)) return false;
    if (dma) {
        const size_t width = (size_t) a.n_embd * sizeof(float);
        if (!rows(plan.part, width, a.cpu_part, a.cpu_stride * sizeof(float), width, a.T) ||
            !flags(plan.flags, a.cpu_flag, (size_t) a.T * sizeof(int))) return false;
        a.cpu_part = plan.part;
        a.cpu_stride = a.n_embd;
        mirror = plan.flags;
    }
    if (mirror) a.cpu_flag = mirror;
    a.wait_ptr = nullptr;
    a.wait_late = nullptr;
    return true;
}

}  // namespace maya::ds4::gguf
