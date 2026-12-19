// Feed committed tokens back into the real lookup drafter. Verifier picks
// are deterministic fixtures, not measured logits. No model or CUDA needed.
#include "ds4_fly.hpp"
#include "maya/spec/suffix_drafter.hpp"
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <vector>

using Tokens = std::vector<int32_t>;
constexpr int escape = 200;
constexpr int limit = 12;

// One span of distinct tokens, followed by a choice: exit or copy it again.
// Every accepted window also commits the next target pick (the bonus row
// on a full hit). A run cannot force an escape back onto a matching path.
static int cycles(int period, int width, int window, bool protect, bool wants_exit) {
    maya::spec::SuffixDrafter lookup(3, 64, 4096);
    Tokens history(period + 3);
    std::iota(history.begin(), history.begin() + 3, period - 3);
    std::iota(history.begin() + 3, history.end(), 0);
    lookup.append(history.data(), history.size());
    const auto cfg = maya::ds4::fly_parse(window ? "1" : "0", "8", "0.02");
    std::vector<float> logits(escape + 1, -12.f);
    logits[escape] = 0.f;
    logits[0] = -2.94f;
    while (history.size() < static_cast<size_t>((limit + 1) * period + 3)) {
        const auto start = history.size();
        int32_t draft[15], pick[16];
        const int n = lookup.propose(width, draft);
        for (int i = 0; i <= n; ++i) {
            const int next = (start - 3 + i) % period;
            pick[i] = wants_exit && next == 0 ? escape : next;
            if (i < n && draft[i] != next) throw std::runtime_error("unexpected proposal");
        }
        history.insert(history.end(), draft, draft + n);
        int m = 0;
        while (m < n && draft[m] == pick[m]) ++m;
        m = maya::ds4::fly_extend(m, n, pick, draft, cfg, [&](int row, int tok) {
            return !maya::ds4::fly_preserve_pick(protect, 0, false, history, start + row + 1) &&
                   maya::ds4::fly_guard_host(logits.data(), logits.size(), tok, 1.f, cfg);
        });
        history.resize(start + m);
        if (pick[m] == escape) return static_cast<int>(history.size() - 3) / period - 1;
        history.push_back(pick[m]);
        lookup.append(history.data() + start, m + 1);
    }
    return limit;
}

int main() {
    const char* names[] = {"exact","FLy","protected","target-repeats"};
    for (int width : {7, 15}) {
        for (int mode = 0; mode <= 3; ++mode) {
            int any = 0, capped = 0;
            std::printf("width=%d mode=%s", width, names[mode]);
            for (int period = 3; period <= 128; ++period) {
                const int rounds = cycles(period, width, mode != 0, mode >= 2, mode != 3);
                any += rounds > 0;
                capped += rounds == limit;
                if (period == 16 || period == 77 || period == 97)
                    std::printf(" p%d=%d", period, rounds);
            }
            if ((mode == 0 || mode == 2) && any) throw std::runtime_error("unwanted repeat");
            if (mode == 3 && capped != 126) throw std::runtime_error("target matches must pass");
            if (mode == 1 && capped == 0) throw std::runtime_error("missing unprotected reproduction");
            std::printf(" any=%d capped=%d /126\n", any, capped);
        }
    }
    for (int gap : {16384, 16385, 32768}) {
        Tokens h(gap, 17);
        h[0] = 1; h[1] = 2; h[2] = 3; h[3] = 4; h[4] = 5;
        h.insert(h.end(), {1,2,3});
        maya::spec::SuffixDrafter lookup(3, 64, 65536);
        lookup.append(h.data(), h.size());
        int32_t draft[2], pick[] = {6,5};
        if (lookup.propose(2,draft) != 2 || draft[0] != 4 || draft[1] != 5)
            throw std::runtime_error("missing lookup");
        h.insert(h.end(), draft, draft + 2);
        float logits[] = {-12,-12,-12,-12,-2.94f,-12,0};
        auto cfg = maya::ds4::fly_parse("1","8","0.02");
        int kept = maya::ds4::fly_extend(0, 2, pick, draft, cfg, [&](int row, int tok) {
            return !maya::ds4::fly_preserve_pick(true, 0, false, h, gap + 4 + row) &&
                   maya::ds4::fly_guard_host(logits, 7, tok, 1.f, cfg);
        });
        if (kept) throw std::runtime_error("old rejection overridden");
        std::printf("distance=%d protected override=%d\n", gap, kept > 0);
    }
}
