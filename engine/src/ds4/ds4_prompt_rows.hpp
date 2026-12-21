#pragma once

#include <vector>

namespace maya::ds4 {

// A batch contains at most one scratch row per pick, often far fewer
// than the prompt length. Give each touched token to exactly one worker.
// Constructing chains backwards preserves the original expert sum order.
struct PromptRows {
    std::vector<int> rows, head, next;

    void group(int tokens, const int* picks, int n) {
        if ((int) head.size() != tokens)
            head.assign(tokens, -1);
        else
            for (int t : rows) head[t] = -1;
        rows.clear();
        next.resize(n);
        for (int i = n - 1; i >= 0; --i) {
            const int t = picks[i];
            if (head[t] < 0) rows.push_back(t);
            next[i] = head[t];
            head[t] = i;
        }
    }
};

}  // namespace maya::ds4
