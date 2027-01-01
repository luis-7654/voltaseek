#if defined(__linux__)
// Keys identify a physical row and layer. Bind both the data and any separate
// scales to the opened files and their tensor layout, even on an in-place repack.
bool engram_store(const char* path) {
    uint64_t model = 14695981039346656037ull;
    const auto mix = [&](uint64_t x) {
        for (int i = 0; i < 8; ++i, x >>= 8) model = (model ^ (x & 255)) * 1099511628211ull;
    };
    mix((uint64_t) pk.eg_hd);
    mix((uint64_t) pk.eg_layers);
    if (pk.eg_layers > 8) mix(2);   // wider layer stride in eg_row_key
    mix(eg_cache_blk);
    for (int li = 0; li < pk.eg_layers; ++li) {
        const std::string p = "layers." + std::to_string(g.eg_layers[(size_t) li]) + ".engram.embed.";
        for (const char* part : {"weight", "scale"}) {
            const Tensor* t = pk.get(p + part);
            if (!t) {
                if (*part == 'w') return false;
                mix(0);
                continue;
            }
            struct stat sb{};
            if ((size_t) t->file >= pk.fds.size() || ::fstat((int) pk.fds[(size_t) t->file], &sb)) return false;
            mix(sb.st_dev);
            mix(sb.st_ino);
            mix((uint64_t) sb.st_size);
            mix((uint64_t) sb.st_mtim.tv_sec);
            mix((uint64_t) sb.st_mtim.tv_nsec);
            mix((uint64_t) sb.st_ctim.tv_sec);
            mix((uint64_t) sb.st_ctim.tv_nsec);
            mix(t->off);
            mix(t->bytes);
            mix(t->dtype.size());
            for (char c : t->dtype) mix((unsigned char) c);
        }
    }
    return eg_cache.persist(path, model);
}
#endif

// The same host bytes feed both ranks. Compare a truncated window read with sharing
// the prefix of a longer flight. Use scratch destinations and leave counters alone.
bool engram_check_prefix(std::string& why, bool by_row = false, bool join = false) {
    if (!pk.eg_layers || !eg_io.threads() || pk.eg_ngram > 8 || !pk.eg_vocab) {
        why = "no local Engram reader or unsupported geometry";
        return false;
    }
    const size_t hd = pk.eg_hd, per = (pk.eg_ngram - 1) * pk.eg_heads * (hd + hd / 32);
    const int32_t ids[] = {pk.eg_map.front(), pk.eg_map.back(), pk.eg_map.front()};
    for (int li = 0; li < pk.eg_layers; ++li) {
        if (away(g.eg_layers[(size_t) li])) continue;
        std::vector<uint8_t> all(3 * per), direct(2 * per), shared(2 * per);
        std::vector<std::unique_ptr<EgBatch>> tables;
        for (int i = 0; i < 3; ++i) tables.emplace_back(new EgBatch());
        EgBatch& src = *tables[0];
        EgBatch& dst = *tables[2];
        EgBatch prefix;
        // Keep duplicate destinations separate so we can compare without populating the cache.
        eg_issue(0, 3, li, all.data(), src, false, false, true, nullptr, ids, 0, true);
        eg_issue(0, 2, li, direct.data(), dst, false, false, true, nullptr, ids, 0, true);
        // A warm cache must not turn this into a comparison of zero reads.
        if (dst.reads.empty()) return why = "Engram check has no physical rows", false;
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
        if (join) {
            eg_io.submit(*tables[1]);
            eg_io.submit(dst, kEgLow);
            eg_io.wait_all(tables);
        }
        eg_io.take_shared(prefix, eg_cache_blk ? eg_cache.row_bytes() : hd, eg_cache_blk ? 0 : hd / 32);
        eg_io.wait(src);
        if (!join) eg_io.submit(dst);
        eg_io.wait(dst);
        if (shared != direct || std::find(dst.ok.begin(), dst.ok.end(), 0) != dst.ok.end() ||
            std::find(src.ok.begin(), src.ok.end(), 0) != src.ok.end()) {
            why = "Engram prefix read failed or bytes differ at table " + std::to_string(li);
            return false;
        }
    }
    return true;
}

// A sampled pick is broadcast, a greedy pick isn't. Both are in column one.
struct EngramFirst {
    cudaEvent_t ready = nullptr;
    int dev = -1;
    ~EngramFirst() {
        if (!ready) return;
        if (dev >= 0) {
            check::OnDevice on(dev);
            if (on.ok) cudaEventDestroy(ready);
        } else {
            cudaEventDestroy(ready);
        }
    }
    cudaError_t issue(int* host, const int* device, int n, int stride, cudaStream_t stream) {
        const size_t pitch = (size_t) stride * sizeof(int);
        auto rc = cudaGetDevice(&dev);
        if (rc == cudaSuccess) rc = cudaEventCreateWithFlags(&ready, cudaEventDisableTiming);
        if (rc == cudaSuccess)
            rc = cudaMemcpy2DAsync(host + 1, pitch, device + 1, pitch, sizeof(int), (size_t) n,
                                   cudaMemcpyDeviceToHost, stream);
        return rc == cudaSuccess ? cudaEventRecord(ready, stream) : rc;
    }
};
bool engram_check_first(std::string& why) {
    int saved = 0;
    if (cudaGetDevice(&saved) != cudaSuccess) { why = "no current device"; return false; }
    bool ok = true;
    for (Dev& dev : devs) {
        int *device = nullptr, *host = nullptr;
        ok = cudaSetDevice(dev.id) == cudaSuccess &&
             cudaMalloc((void**) &device, 18 * sizeof(int)) == cudaSuccess &&
             cudaMallocHost((void**) &host, 18 * sizeof(int)) == cudaSuccess;
        for (int n : {2, 3}) {
            if (!ok) break;
            EngramFirst first;
            int ref[18] = {};
            for (int i = 0; i < 18; ++i) host[i] = -1, ref[i] = i * 19;
            ref[1] = 0;
            ref[13] = g.vocab - 1;
            ok = cudaMemcpyAsync(device, ref, sizeof ref, cudaMemcpyHostToDevice, dev.st) == cudaSuccess &&
                 first.issue(host, device, n, 6, dev.st) == cudaSuccess &&
                 cudaEventSynchronize(first.ready) == cudaSuccess;
            for (int i = 0; i < 18 && ok; ++i)
                ok = host[i] == (i < n * 6 && i % 6 == 1 ? ref[i] : -1);
            if (!ok) (void) cudaStreamSynchronize(dev.st);
        }
        if (host) cudaFreeHost(host);
        if (device) cudaFree(device);
        if (!ok) break;
    }
    if (cudaSetDevice(saved) != cudaSuccess || !ok) {
        why = "Engram first draft column copy or guard mismatch";
        return false;
    }
    return engram_check_prefix(why);
}

bool w15_check_engram(w15::Id id, int value, std::string& why) {
    (void) value;
    if (id == w15::engram_cut) return engram_check_prefix(why) && engram_check_prefix(why, true);
    if (id == w15::engram_fly_nocache) return engram_check_prefix(why, true);
    if (id == w15::engram_hint) return engram_check_prefix(why);
    if (id == w15::engram_row) return engram_check_prefix(why, true);
    if (id == w15::engram_join) return engram_check_prefix(why, false, true);
    if (id == w15::engram_first) return engram_check_first(why);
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

// x16 and acc are unused until attention. Limit each cache to the current
// slab range, including the final short microbatch of an XW window.
void engram_pp_weights(Chunk& c, const Layer& l, int rows, uint16_t*& key, uint16_t*& value) const {
    if (!l.eg_sharded || rows <= 256 || !w15::get(w15::engram_pp_cache)) return;
    const size_t nk = (size_t) l.eg_wk.k * l.eg_wk.n, nv = (size_t) l.eg_wv.k * l.eg_wv.n;
    const size_t cap = (size_t) rows * g.dim;
    if (nk + nv <= c.w16_elems && !DS4_OPT15(CHECK)) {
        key = c.w16;
        value = key + nk;
    } else if (nk <= 2 * cap && nv <= cap) {
        key = reinterpret_cast<uint16_t*>(c.acc);
        value = c.x16;
    }
}
