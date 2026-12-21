#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../src/ds4/ds4_prompt_rows.hpp"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

int main() {
    std::mt19937 rng(1214);
    maya::ds4::PromptRows groups;
    for (int tokens : {1, 128, 129, 511, 512, 2663, 14000, 128, 8192}) {
        std::vector<float> dense(tokens), sparse(tokens);
        for (int n : {0, 1, 73, 512, 512, 37, 0, 1024}) {
            std::vector<int> picks(n);
            std::vector<float> values(n);
            for (int j = 0; j < n; ++j) {
                // Include duplicates, first and last prompt rows, and sums
                // where interchanging just two picks changes the FP32 result.
                picks[j] = j % 4 == 0 ? 0 : j % 3 == 0 ? tokens - 1 : int(rng() % tokens);
                values[j] = j % 3 == 0 ? 1e15f : j % 3 == 1 ? -1e15f : 1.0f;
                dense[picks[j]] += values[j];
            }
            groups.group(tokens, picks.data(), n);
            std::vector<int> seen(n), per_row(tokens);
            for (int t : groups.rows) {
                assert(!per_row[t]++);
                int last = -1;
                for (int j = groups.head[t]; j >= 0; j = groups.next[j]) {
                    assert(j < n && j > last && picks[j] == t && !seen[j]++);
                    sparse[t] += values[j];
                    last = j;
                }
            }
            assert(std::accumulate(seen.begin(), seen.end(), 0) == n);
            for (int t = 0; t < tokens; ++t) assert((groups.head[t] >= 0) == (per_row[t] != 0));
            assert(!std::memcmp(sparse.data(), dense.data(), tokens * sizeof(float)));
        }
    }
    std::puts("ds4_prompt_rows_test: ok");
}
