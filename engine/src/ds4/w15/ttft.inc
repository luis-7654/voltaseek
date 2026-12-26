// Wave 15, the time to the first token: members of Model::Impl (included in its body, ds4_model.cu).
// Before a value's first use, no window running: false (and why) keeps the switch off.
bool w15_check_ttft(w15::Id id, int value, std::string& why) {
    if (id == w15::ttft_cuts) {
        if (!shared_run_continues(true, 125, 125, 260) || shared_run_continues(true, 125, 125, 125) ||
            shared_run_continues(false, 125, 125, 260) || shared_run_continues(true, 125, 124, 260)) {
            why = "shared run crossed a read piece or a partial cut";
            return false;
        }
    }
    if (id == w15::ttft_share) {
        ShareClock clock;
        clock.begin(value, .5, true);
        clock.record(60);
        clock.record(60);
        clock.take(value, 120, 100);
        if (clock.surplus != (value == 2 ? 20 : 0) || clock.queued != 0 ||
            DecodeFirst::due(0, clock.surplus, 10, 1, .5, 750)) {
            why = "READ_SHARE surplus changed minimum rounds or charged the wrong time";
            return false;
        }
        clock.begin(value, .5, false);
        if (clock.surplus != 0) {
            why = "READ_SHARE credited an idle queue";
            return false;
        }
    }
    if (id == w15::ttft_short) {
        ReadChoice old{10000, 0}, fresh{1, 0};
        while (old.skipped < 4 && fresh.before(old)) ++old.skipped;
        if (old.skipped != 3 || !old.before(fresh) || fresh.before(fresh) || old.before({10, 4})) {
            why = "short read priority, ties or starvation bound";
            return false;
        }
    }
    if (id == w15::ttft_marks) {
        const int stride = value == 1 ? 64 : 256;
        if (decode_mark_due(value, stride - 1, 0) || !decode_mark_due(value, stride, 0) ||
            decode_mark_due(value, stride + 9, stride + 1) || !decode_mark_due(value, 2 * stride + 7, stride + 1)) {
            why = "wrong committed block for decode mark";
            return false;
        }
        // Two independent reads of the bound state, never replace a user's checkpoint.
        Check ref, copy;
        snap_into(ref);
        snap_into(copy);
        bool same = ref.pos == copy.pos && ref.swa == copy.swa && ref.win == copy.win;
        for (size_t i = 0; i < ref.comp.size(); ++i)
            if (!ref.comp[i].empty())
                same = same && !std::memcmp(ref.comp[i].data(), copy.comp[i].data(), ref.comp[i].size() * sizeof(float));
        if (!same) {
            why = "decode snapshot differs from the original checkpoint bytes";
            return false;
        }
    }
    if (id == w15::ttft_settle) {
        struct State {
            bool reading = false, inflight = false, held = false, done = false;
            const char* finish = "";
            std::vector<int> got, sent;
        };
        for (int end = 0; end < 3; ++end) {
            State ref, early;
            auto publish = [&](State& a, bool pause) {
                return write_ready(a, false, pause, [&] { return end == 1; },
                    [&](State& x) { x.sent.push_back(123); x.done = end == 2; }, [](State&) {});
            };
            const bool step = publish(ref, false);
            if (publish(early, true) || step != publish(early, false) || early.sent != ref.sent ||
                early.done != ref.done || early.held || std::strcmp(early.finish, ref.finish)) {
                why = "early publication changed first token, Stop or EOS";
                return false;
            }
        }
    }
    if (id == w15::ttft_cv) {
        Worker w;
        using Clock = std::chrono::steady_clock;
        w.busy = true;
        const bool premature = w.wait_until(Clock::now());
        w.busy = false;
        int ref = 0, got = 0;
        w.start();
        w.submit([&] { ref = 0x123456; });
        w.wait();
        w.submit([&] { got = 0x123456; });
        const bool done = w.wait_until(Clock::now() + std::chrono::milliseconds(500));
        const bool ok = done && got == ref && w.wait_until(Clock::now());
        w.stop();
        if (premature || !ok) {
            why = "chunk worker timed wait missed a result or returned early";
            return false;
        }
    }
    return true;
}
// The switch has its new value (another file's setter, a cache to drop); no window running.
void w15_applied_ttft(w15::Id id, int value) { (void) id, (void) value; }
