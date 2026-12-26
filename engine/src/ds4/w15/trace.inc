// Only the two complete TP ranks have a mark for every layer.
bool trace_tp2() {
    if (!par || devs.size() != 2 || groups.size() != 1 || part_srv || part_link() || helper_n || rh_lead)
        return false;
    for (auto& l : L)
        if (!l.mtp && (l.nm != 2 || away(l.il))) return false;
    return true;
}

bool w15_check_trace(w15::Id id, int value, std::string& why) {
    if (id != w15::trace_unsplit && id != w15::trace_skip_sync) return true;
    if (!trace_tp2()) {
        why = "requires two complete TP ranks";
        return false;
    }
    for (auto& d : devs) {
        check::OnDevice device(d.id);
        ds4_trace::Rank r;
        check::Twins pair(d.st);
        why = "trace event or byte check on device " + std::to_string(d.id);
        if (!device.ok || !r.allocate(d.id, 1)) return false;
        int in = pair.floats(257, 1), out = pair.floats(257, 0, true);
        auto copy = [&](int side) {
            return pair.ok() && cudaMemcpyAsync(pair.at<float>(out, side), pair.at<float>(in, side),
                        257 * sizeof(float), cudaMemcpyDeviceToDevice, d.st) == cudaSuccess;
        };
        if (!copy(0)) return false;
        r.mark(r.events[0], d.st);
        if (!copy(1)) return false;
        r.mark(r.events[1], d.st);
        for (auto m : {ds4_trace::Post, ds4_trace::ArBegin, ds4_trace::ArEnd, ds4_trace::Route,
                       ds4_trace::Experts, ds4_trace::Posted, ds4_trace::Reduced, ds4_trace::Ready, ds4_trace::Done})
            r.mark(r.half(0, 0)[m], d.st);
        r.mark(r.events[r.events.size()-3], d.st);
        r.mark(r.events[r.events.size()-2], d.st);
        r.sub_valid = false;
        ds4_trace::Timeline t;
        if (!pair.same() || !r.read(d.st, 1, 0, 0, t, true)) return false;
    }
    why.clear();
    return true;
}
void w15_applied_trace(w15::Id id, int value) { (void) id, (void) value; }
