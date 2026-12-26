// The same host bytes feed both ranks. Compare a truncated window read with sharing
// the prefix of a longer flight. Use scratch destinations and leave counters alone.
bool engram_check_prefix(std::string& why, bool by_row = false) {
    if (!pk.eg_layers || !eg_io.threads() || pk.eg_ngram > 8 || !pk.eg_vocab) {
        why = "no local Engram reader or unsupported geometry";
        return false;
    }
    const size_t hd = pk.eg_hd, per = (pk.eg_ngram - 1) * pk.eg_heads * (hd + hd / 32);
    const int32_t ids[] = {pk.eg_map.front(), pk.eg_map.back(), pk.eg_map.front()};
    for (int li = 0; li < pk.eg_layers; ++li) {
        if (away(g.eg_layers[(size_t) li])) continue;
        std::vector<uint8_t> all(3 * per), direct(2 * per), shared(2 * per);
        EgBatch src, dst, prefix;
        // Keep duplicate destinations separate so we can compare without populating the cache.
        eg_issue(0, 3, li, all.data(), src, false, false, true, nullptr, ids);
        eg_issue(0, 2, li, direct.data(), dst, false, false, true, nullptr, ids);
        std::memcpy(shared.data(), all.data(), shared.size());
        for (size_t i = 0; i < dst.reads.size(); ++i) {
            const auto& r = dst.reads[i];
            if (i >= src.reads.size() || src.reads[i].key != r.key) {
                why = "Engram prefix row order";
                return false;
            }
            prefix.shared.push_back({&src, (int) i, shared.data() + (r.dst - direct.data()),
                                     shared.data() + (r.scales - direct.data())});
        }
        eg_io.submit(src, kEgNow, by_row);
        eg_io.take_shared(prefix, eg_cache_blk ? eg_cache.row_bytes() : hd, eg_cache_blk ? 0 : hd / 32);
        eg_io.wait(src);
        eg_io.submit(dst);
        eg_io.wait(dst);
        if (shared != direct || std::find(dst.ok.begin(), dst.ok.end(), 0) != dst.ok.end() ||
            std::find(src.ok.begin(), src.ok.end(), 0) != src.ok.end()) {
            why = "Engram prefix read failed or bytes differ at table " + std::to_string(li);
            return false;
        }
    }
    return true;
}

bool w15_check_engram(w15::Id id, int value, std::string& why) {
    (void) value;
    if (id == w15::engram_cut) return engram_check_prefix(why);
    if (id == w15::engram_row) return engram_check_prefix(why, true);
    if (id == w15::engram_wait) {
        EgBatch b;
        b.t0 = 5;
        b.t1.store(11);
        const bool legacy = b.io_ns(9, 21) == 6;
        b.time_wait = true;
        const bool cached = b.io_ns(9, 21) == 0;
        b.shared.push_back({});
        const bool shared = b.io_ns(9, 21) == 12;
        b.reads.emplace_back();
        if (!legacy || !cached || !shared || b.io_ns(9, 21) != 12) {
            why = "Engram wait accounting";
            return false;
        }
        return engram_check_prefix(why);
    }
    return true;
}
void w15_applied_engram(w15::Id id, int value) { (void) id, (void) value; }
