// Wave 15, the time to the first token: members of Model::Impl (included in its body, ds4_model.cu).
// Before a value's first use, no window running: false (and why) keeps the switch off.
bool w15_check_ttft(w15::Id id, int value, std::string& why) {
    (void) value;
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
