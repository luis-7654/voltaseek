#include "ds4_response.hpp"
#include <cstdlib>
#include <initializer_list>
#include <cstring>

using namespace maya::ds4::gguf;
static void check(bool ok) { if (!ok) std::abort(); }

struct Slot {
    unsigned seq, late;
    int cpu[48];
    float part[48][8192];
};
struct Args {
    const unsigned* wait_ptr;
    unsigned wait_val;
    unsigned* wait_late;
    const float* cpu_part;
    const int* cpu_flag;
    const float* cpu_picks;
    size_t cpu_stride;
    int T, n_embd;
};

int main() {
    static Slot slot{}, other{};
    static float packed[48][5120];
    int flags[49]{};
    flags[48] = -1;
    for (int i = 0; i < 48; ++i) {
        slot.cpu[i] = i + 1;
        slot.part[i][5119] = float(i + 1);
    }
    const Args initial{&slot.seq, 17, &slot.late, slot.part[0], slot.cpu, nullptr, 8192, 48, 5120};
    check(mapped_response(initial, slot, 17, 5120));
    check(!mapped_response(initial, other, 17, 5120));
    check(!mapped_response(initial, slot, 18, 5120));
    for (int i = 0; i < 6; ++i) {
        Args a = initial;
        if (i == 0) a.wait_ptr = &other.seq;
        if (i == 1) a.cpu_part = other.part[0];
        if (i == 2) a.cpu_flag = other.cpu;
        if (i == 3) a.cpu_picks = slot.part[0];
        if (i == 4) a.cpu_stride = 5120;
        if (i == 5) a.T = 49;
        check(!mapped_response(a, slot, 17, 5120));
    }
    for (auto mode : {WaitMode::Software, WaitMode::Hardware})
        for (auto import : {ImportMode::Mapped, ImportMode::Dma}) {
            const bool dma = import == ImportMode::Dma;
            for (int fail = 0; fail <= (dma ? 3 : 1); ++fail) {
                Args a = initial;
                int step = 0;
                ResponsePlan plan{mode, import, packed[0], flags};
                auto wait = [&](WaitMode m, int* mirror) {
                    check(++step == 1 && m == mode);
                    check(mirror == (!dma && mode == WaitMode::Software ? flags : nullptr));
                    return fail != step;
                };
                auto rows = [&](float* dst, size_t dp, const float* src, size_t sp, size_t w, int h) {
                    check(++step == 2 && dst == packed[0] && src == slot.part[0]);
                    check(dp == 5120 * 4 && sp == 8192 * 4 && w == dp && h == 48);
                    for (int i = 0; i < h; ++i) std::memcpy(packed[i], slot.part[i], w);
                    return fail != step;
                };
                auto copy = [&](int* dst, const int* src, size_t n) {
                    check(++step == 3 && dst == flags && src == slot.cpu && n == 48 * sizeof(int));
                    std::memcpy(dst, src, n);
                    return fail != step;
                };
                check(prepare_response(a, plan, wait, rows, copy) == !fail);
                if (fail) {
                    check(step == fail && a.wait_ptr == initial.wait_ptr && a.wait_late == initial.wait_late);
                    check(a.cpu_part == initial.cpu_part && a.cpu_flag == initial.cpu_flag);
                    continue;
                }
                check(!a.wait_ptr && !a.wait_late && prepare_response(a, plan, wait, rows, copy));
                check(step == (dma ? 3 : 1) && a.cpu_stride == (dma ? 5120 : 8192));
                check(a.cpu_flag == (dma || mode == WaitMode::Software ? flags : slot.cpu));
                check(a.cpu_part == (dma ? packed[0] : slot.part[0]));
                if (dma) check(flags[47] == 48 && flags[48] == -1 && packed[47][5119] == 48);
            }
        }
}
