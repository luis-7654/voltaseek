#include "ds4_full_suffix.hpp"
#include "ds4_fly.hpp"
#include <cassert>
#include <cstdlib>
#include <cstdio>
using namespace maya::ds4;

static void check_edit(int cap) {
    std::vector<int> original;
    for (int i = 1; i <= 80; ++i) original.push_back(i);
    for (int edit = 0; edit < (int) original.size(); ++edit) {
        auto target = original;
        target[edit] = 900;
        maya::spec::SuffixDrafter source(3, 64, 256);
        source.append(original.data(), original.size());
        std::vector<int> output;
        int copied = 0, rounds = 0, rows = 0;
        while (output.size() < target.size()) {
            const int pos = (int) output.size(), room = (int) target.size() - pos;
            const int ds = std::min(room - 1, 5);
            // Simulate an unchanged DSpark block and exact target verdicts.
            std::vector<int> drafts(original.begin() + pos, original.begin() + pos + ds);
            const int extra = append_full_suffix(source, drafts, 5, room, 16, 512 - pos, 0, cap);
            ++rounds;
            rows += ds + extra + 1;
            const int kept = verified_prefix(target.data() + pos, drafts.data(), ds + extra, 0,
                                             [](int, int) { assert(false); return 0; });
            copied += std::max(0, kept - ds);
            output.insert(output.end(), drafts.begin(), drafts.begin() + kept);
            output.push_back(target[pos + kept]);
            source.append(output.data() + pos, kept + 1);
        }
        if (output != target || (cap ? copied <= 0 : copied != 0)) std::abort();
        std::printf("%d,%d,%d,%d,%d\n", edit, cap, rounds, rows, copied);
    }
}

int main() {
    std::puts("edit,cap,rounds,rows,copied");
    check_edit(0);
    check_edit(8);
}
