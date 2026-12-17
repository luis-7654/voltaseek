#pragma once

#include <charconv>
#include <cmath>
#include <sstream>
#include <string>
#include <vector>

namespace ds4_lane_bench {
struct Request {
    bool pair = false;
    int min_rows = 0, tokens = 0;
    float confidence = 0;
    std::vector<int> ids;
};

// A PAIR keeps every draft like --multi-check. Its reference logits cost
// two full vocabulary rows per step, so bound the output length separately.
inline bool parse(const std::string& line, int slots, int vocab, int context, Request& r) {
    std::istringstream input(line);
    std::string verb, ids, extra;
    r = {};
    if (!(input >> verb >> r.min_rows >> r.tokens >> r.confidence >> ids) || input >> extra) return false;
    r.pair = verb == "PAIR";
    if (r.pair ? slots != 2 || r.confidence != 0 : verb != "SOLO") return false;
    if (r.min_rows < 0 || r.min_rows == 1 || r.min_rows > 16 || r.tokens < 2 ||
        r.tokens > (r.pair ? 128 : 8192) || !std::isfinite(r.confidence) ||
        (r.confidence != -1 && (r.confidence < 0 || r.confidence > 1))) return false;
    const char* p = ids.data();
    const char* end = p + ids.size();
    while (p < end) {
        int id = 0;
        const auto read = std::from_chars(p, end, id);
        if (read.ec != std::errc{} || id < 0 || id >= vocab) return false;
        r.ids.push_back(id);
        if (read.ptr == end) break;
        if (*read.ptr != ',' || read.ptr + 1 == end) return false;
        p = read.ptr + 1;
    }
    return !r.ids.empty() && (long long) r.ids.size() + r.tokens + 16 <= context;
}
}  // namespace ds4_lane_bench
