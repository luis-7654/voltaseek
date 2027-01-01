#pragma once

// MAYA_DS4_ROOM_CACHE: the prompt path's own room holds experts between prompts.
//
// Two tensor-parallel GPUs keep about 2 GB each for the rows of a prompt chunk. Runs of chunks and a picture's encoding
// use it, a decode never does. Between them it takes copies of the CPU lane's most used experts, each GPU its part. The
// copies in RAM stay, so the next prompt has the room back as soon as the table entries are cleared.
//
// Here: which experts go in and where, and the hand-over to the threads that copy them. No CUDA.

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <limits>
#include <mutex>
#include <vector>

namespace ds4_room {

// A TP share must be a positive, whole number of weight blocks. Reject bad
// weights before adding or multiplying them, including in the scratch sizing pass.
inline bool split_ff(const std::vector<int>& weights, int ff, int block, int member, int& first, int& count) {
    if (member < 0 || (size_t) member >= weights.size() || block <= 0 || ff <= 0) return false;
    int total = 0, before = 0;
    for (size_t i = 0; i < weights.size(); ++i) {
        const int w = weights[i];
        if (w <= 0 || w > ff - total) return false;
        total += w;
        if ((int) i < member) before += w;
    }
    if (ff % total || (ff / total) % block) return false;
    first = (ff / total) * before;
    count = (ff / total) * weights[(size_t) member];
    return true;
}

// The staging ring is split into equal batches. An explicit small budget
// still needs one slot in each batch, and an oversized one must not wrap.
inline int ring_slots_mb(size_t mb, size_t stride, int parts) {
    if (!stride || parts <= 0 || mb > (std::numeric_limits<size_t>::max() >> 20)) return 0;
    const size_t slots = std::max((size_t) parts, (mb << 20) / stride / parts * parts);
    if (slots > (size_t) std::numeric_limits<int>::max() || slots > std::numeric_limits<size_t>::max() / stride) return 0;
    return (int) slots;
}

struct Want {
    float heat;   // how much the expert was used lately
    int layer, expert;
    float cost = 1.0f;   // optional CPU-miss cost weight (DS4_PLACE_COST_W=1; 1.0 = unweighted heat/size)
};
struct Put {
    int layer, expert;
    size_t at[2];   // its parts' places in the two rooms
};

// The most used experts per byte that fit both rooms, in that order. size(layer, m): member m's part in bytes, already
// a multiple of the slots' alignment. A layer can give one GPU twice the other's share, so one room may fill first:
// smaller parts further down still go in, until 64 in a row find no place.
template<class Size>
std::vector<Put> pack(std::vector<Want> want, const size_t (&room)[2], Size size, const size_t* ring = nullptr,
                      bool top_down = false) {
    std::vector<Put> out;
    const auto worth = [&](const Want& w) {
        return (double) w.heat * (double) w.cost / (double) (size(w.layer, 0) + size(w.layer, 1));
    };
    std::sort(want.begin(), want.end(), [&](const Want& a, const Want& b) {
        const double x = worth(a), y = worth(b);
        return x != y ? x > y : a.layer != b.layer ? a.layer < b.layer : a.expert < b.expert;
    });
    size_t used[2] = {0, 0}, extra[2] = {};
    int misses = 0;
    for (const Want& w : want) {
        const size_t s[2] = {size(w.layer, 0), size(w.layer, 1)};
        if (ring) {
            // A part never straddles allocations. Keep looking for one-sided drafter blocks even
            // when no trunk expert fits. Offsets past the first span name the separate ring.
            Put p{w.layer, w.expert, {}};
            bool fits = true;
            for (int m = 0; m < 2; ++m) {
                if (s[m] <= room[m] - used[m]) p.at[m] = top_down ? room[m] - used[m] - s[m] : used[m];
                else if (s[m] <= ring[m] - extra[m]) p.at[m] = room[m] + extra[m];
                else fits = false;
            }
            if (!fits) continue;
            out.push_back(p);
            for (int m = 0; m < 2; ++m) (p.at[m] < room[m] ? used[m] : extra[m]) += s[m];
            continue;
        }
        if (used[0] + s[0] > room[0] || used[1] + s[1] > room[1]) {
            if (++misses == 64) break;
            continue;
        }
        misses = 0;
        const size_t at0 = top_down ? room[0] - used[0] - s[0] : used[0];
        const size_t at1 = top_down ? room[1] - used[1] - s[1] : used[1];
        out.push_back({w.layer, w.expert, {at0, at1}});
        used[0] += s[0];
        used[1] += s[1];
    }
    return out;
}

// The plan's experts as a table, [layer x experts + expert] 1 where the room holds one.
inline std::vector<char> marks(const std::vector<Put>& plan, size_t layers, size_t experts) {
    std::vector<char> in(layers * experts, 0);
    for (const Put& p : plan)
        if (p.layer >= 0 && (size_t) p.layer < layers && p.expert >= 0 && (size_t) p.expert < experts)
            in[(size_t) p.layer * experts + (size_t) p.expert] = 1;
    return in;
}

// One owner, several copying threads. After end() returned, no thread touches the rooms and nothing of that filling is
// reported any more.
class Filler {
    std::mutex mu_;
    std::condition_variable work_, idle_;
    size_t next_ = 0, n_ = 0, done_ = 0;
    int busy_ = 0;
    bool quit_ = false, failed_ = false;
    std::vector<size_t> ready_;

public:
    // Owner: copy items 0 .. n - 1, in order of their worth. Only while no filling is on.
    void start(size_t n) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            next_ = done_ = 0;
            n_ = n;
            failed_ = false;
            ready_.clear();
        }
        work_.notify_all();
    }
    // Thread: the next item, waited for. false: the thread ends.
    bool take(size_t& i) {
        std::unique_lock<std::mutex> lk(mu_);
        work_.wait(lk, [&] { return quit_ || next_ < n_; });
        if (quit_) return false;
        i = next_++;
        ++busy_;
        return true;
    }
    // Thread: item i is copied, or could not be: then nothing more of this filling starts.
    void finish(size_t i, bool ok) {
        std::lock_guard<std::mutex> lk(mu_);
        if (ok) ready_.push_back(i), ++done_;
        else failed_ = true, n_ = next_;
        if (--busy_ == 0) idle_.notify_all();
    }
    // Owner: what was copied since the last call.
    std::vector<size_t> ready() {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<size_t> r;
        r.swap(ready_);
        return r;
    }
    bool failed() {
        std::lock_guard<std::mutex> lk(mu_);
        return failed_;
    }
    // Owner: every item copied and collected.
    bool complete() {
        std::lock_guard<std::mutex> lk(mu_);
        return done_ == n_ && next_ == n_ && busy_ == 0 && ready_.empty();
    }
    // Owner: nothing more starts, the copies under way are waited for, what they copied is forgotten.
    void end() {
        std::unique_lock<std::mutex> lk(mu_);
        n_ = next_;
        idle_.wait(lk, [&] { return busy_ == 0; });
        ready_.clear();
    }
    // After end(), quit() and joining all workers, reuse the pinned stages
    // when a parity run gives the room back to normal decoding.
    void restart() {
        std::lock_guard<std::mutex> lk(mu_);
        quit_ = false;
    }
    // Owner, before it joins the threads.
    void quit() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_ = true;
        }
        work_.notify_all();
    }
};

}  // namespace ds4_room
