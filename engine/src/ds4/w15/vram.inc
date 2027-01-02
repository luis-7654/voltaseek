std::vector<int> vram_wait;
long long vram_ranked = 0;

// The plan is immutable until the last filler has stopped. A slot lies wholly in one span.
static uint8_t* vram_addr(uint8_t* base, size_t bytes, uint8_t* ring, size_t at) {
    return at < bytes ? base + at : ring + (at - bytes);
}

// Exercise the handover on private, deliberately reversed spans. No write to a live plan.
bool vram_room_check(int mode, std::string& why) {
    const char* reason = nullptr;
    if (!room.open && !room_spans(reason)) return why = reason, false;
    if (!tab_bufs()) return why = "no table update buffers", false;
    const size_t bytes[2] = {512, 256}, rings[2] = {256, 512};
    auto size = [](int, int) -> size_t { return 256; };
    const auto plan = ds4_room::pack({{4,0,0},{3,0,1},{2,0,2},{1,0,3}}, bytes, size, mode == 2 ? rings : nullptr);
    if (plan.size() != (mode == 2 ? 3u : 1u)) return why = "room boundaries", false;
    int prev = 0;
    if (cudaGetDevice(&prev) != cudaSuccess) return why = "current device", false;
    bool ok = true;
    for (int m = 0; m < 2 && ok; ++m) {
        const auto& d = devs[(size_t) room.dev[m]];
        const Chunk& c = *chunks[(size_t) room.dev[m]];
        uint8_t* mem = nullptr;
        ok = (mode != 2 || (c.ring && c.ring_base_bytes())) && cudaSetDevice(d.id) == cudaSuccess &&
             cudaMalloc(&mem, 1280) == cudaSuccess;
        if (!ok) break;
        uint8_t expected[1280] = {}, got[1280];
        ok = cudaMemsetAsync(mem, 0, sizeof(got), d.st) == cudaSuccess;
        for (const auto& p : plan) {
            const size_t off = (size_t) p.expert * 256;
            std::memset(expected + (off < bytes[m] ? 768 + off : off - bytes[m]), p.expert + 1, 256);
            ok = ok && cudaMemsetAsync(vram_addr(mem + 768, bytes[m], mem, p.at[m]), p.expert + 1, 256, d.st) == cudaSuccess;
        }
        for (int clear = 0; clear <= 1 && ok; ++clear) {
            if (clear) {
                std::memset(expected, 0, sizeof(expected));
                ok = cudaMemsetAsync(mem + 768, 0, bytes[m], d.st) == cudaSuccess &&
                     cudaMemsetAsync(mem, 0, rings[m], d.st) == cudaSuccess;
            }
            ok = ok && cudaMemcpyAsync(got, mem, sizeof(got), cudaMemcpyDeviceToHost, d.st) == cudaSuccess &&
                 cudaStreamSynchronize(d.st) == cudaSuccess && std::memcmp(expected, got, sizeof(got)) == 0;
        }
        ok = cudaFree(mem) == cudaSuccess && ok;
    }
    if (cudaSetDevice(prev) != cudaSuccess || !ok) return why = "room spans, ring or clear", false;
    return true;
}

bool w15_check_vram(w15::Id id, int value, std::string& why) {
    if (id == w15::vram_copy) return vram_pair_check(why);
    if (id == w15::vram_rank || id == w15::vram_heat) {
        if (!o.expert_cache || !pk.gguf || !copy_mode || copy_swap || !ram_slots.empty())
            return why = "needs the GGUF copy cache without copy swaps or RAM tier", false;
        uint32_t a[] = {0, 1024}, b[] = {0, 0}, c[] = {0xffffffffu, 1023};
        if (place::prompt_scale(a,b,2) != .5f || place::prompt_scale(a,c,2) != 1.f ||
            place::prompt_scale(a,a,2) != 1.f) return why = "prompt scale", false;
        std::vector<place::Move> moves{{0,1,2,place::move_gain(12,4,1,8,2)}, {2,1,2,1.}, {1,1,2,1.}};
        std::sort(moves.begin(), moves.end());
        const int expected[] = {1,2,0}, got[] = {moves[0].layer,moves[1].layer,moves[2].layer};
        if (std::memcmp(expected, got, sizeof(got))) return why = "swap priority", false;
    }
    if (id == w15::vram_room) return vram_room_check(value, why);
    if (id == w15::vram_room_partial) {
        const size_t bytes[2] = {512, 512};
        auto size = [](int, int) -> size_t { return 256; };
        const auto plan = ds4_room::pack({{4, 0, 0}, {3, 0, 1}}, bytes, size, nullptr, true);
        if (plan.size() != 2 || plan[0].at[0] != 256 || plan[1].at[0] != 0)
            return why = "top-down room packing order", false;
    }
    if (id == w15::vram_vmm_lend && value != 0) {
        if (!vmm_kv.active || !pk.gguf || !copy_mode || copy_swap || devs.size() != 2 || groups.size() != 1 ||
            groups[0].mem.size() != 2 || part_srv || part_link())
            return why = "needs DS4_PAGED_KV_MB on TP2 GGUF copy_mode without copy_swap", false;
        VmmLendPlanner pl;
        const size_t lim[2] = {8ull << 20, 8ull << 20};
        if (pl.push(0, 1, 3ull << 20, 3ull << 20, lim) != 0 || pl.push(0, 2, 4ull << 20, 4ull << 20, lim) != 1 ||
            pl.push(0, 3, 2ull << 20, 2ull << 20, lim) != -1)
            return why = "VmmLendPlanner pack invariant", false;
        std::vector<VmmLendPut> ev;
        const size_t keep[2] = {4ull << 20, 4ull << 20};
        pl.shrink_to(keep, ev);
        if (ev.size() != 1 || ev[0].expert != 2 || pl.items.size() != 1 ||
            pl.needed_mapped(0, 2ull << 20) != (4ull << 20))
            return why = "VmmLendPlanner shrink invariant", false;
    }
    return true;
}
void w15_applied_vram(w15::Id id, int value) {
    if (id == w15::vram_rank) vram_wait.clear();
    if (id == w15::vram_heat || id == w15::vram_room_partial) (void) room_shut();
    if (id == w15::vram_room) {
        const char* why = nullptr;
        if (room_shut() && !room_spans(why)) room.on = false;
    }
    if (id == w15::vram_vmm_lend) {
        if (value == 0) vmm_lend_shut();
    }
}

// DS4_VRAM_POOL (load only, CHANGES THE ANSWERS): keep the layer arenas contiguous
// for prompt GEMMs. The worker stages into a shared slot, never over a live expert.
bool vram_pool = false, vram_busy[2] = {};
uint8_t* vram_stage[2] = {};
size_t vram_stride[2] = {};

void vram_pool_init() {
    if (!lane_flag("DS4_VRAM_POOL")) return;
    bool ok = pk.gguf && o.expert_cache && devs.size() == 2 && groups.size() == 1 && groups[0].mem.size() == 2 &&
              !part_link() && !part_srv && !rh_only() && !helper_n && !recent_n;
    for (const auto& c : chunks) if (c && (c->borrow || c->tp_lend)) ok = false;
    for (const Layer& l : L) {
        if (l.mtp) continue;
        if (l.nm != 2 || l.lay.fmt != gg::kFmtMXFP4 || l.n_cls != 1) { ok = false; break; }
        for (int m = 0; m < 2; ++m) {
            const Layer& x = member(l, m);
            if (x.dev < 0 || x.dev > 1) { ok = false; break; }
            vram_stride[x.dev] = std::max(vram_stride[x.dev], align256(unit(x)));
        }
    }
    for (int di = 0; ok && di < 2; ++di) {
        Dev& d = devs[di];
        const size_t n = vram_stride[di];
        size_t fr = 0, total = 0;
        ok = n && !d.integrated && cudaSetDevice(d.id) == cudaSuccess && mem_info(&fr, &total) == cudaSuccess &&
             fr >= keep_b(d) + 2 * n && cudaMalloc(&vram_stage[di], 2 * n) == cudaSuccess;
        if (!ok) break;
        // Full-width copy through both slots, including the last byte.
        std::vector<uint8_t> got(n);
        uint8_t* p = vram_stage[di];
        ok = cudaMemsetAsync(p, 0x5a, n, d.st) == cudaSuccess &&
             cudaMemsetAsync(p + n, 0, n, d.st) == cudaSuccess &&
             cudaMemcpyAsync(p + n, p, n, cudaMemcpyDeviceToDevice, d.st) == cudaSuccess &&
             cudaMemcpyAsync(got.data(), p + n, n, cudaMemcpyDeviceToHost, d.st) == cudaSuccess &&
             cudaStreamSynchronize(d.st) == cudaSuccess &&
             std::all_of(got.begin(), got.end(), [](uint8_t v) { return v == 0x5a; });
    }
    for (int di = 0; di < 2; ++di) {
        if (!vram_stage[di]) continue;
        Dev& d = devs[di];
        if (ok) {
            d.allocs.push_back(vram_stage[di]);
            d.scratch += 2 * vram_stride[di];   // charged before the placement snapshot
        } else {
            cudaSetDevice(d.id);
            cudaFree(vram_stage[di]);
            vram_stage[di] = nullptr;
        }
    }
    if (!ok) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "ds4: DS4_VRAM_POOL stays off: layout, room or copy check\n");
        return;
    }
    vram_pool = true;
    std::fprintf(stderr, "ds4: DS4_VRAM_POOL=1: two trunk spares, %zu + %zu bytes each, checked\n",
                 vram_stride[0], vram_stride[1]);
}

void vram_claim(Swap& sw, const Layer& l) {
    if (!vram_pool || l.mtp) return;
    sw.pool = vram_busy[0] ? 1 : 0;
    if (vram_busy[sw.pool]) std::abort();   // cache_inflight() caps the queue at two
    vram_busy[sw.pool] = true;
}
uint8_t* vram_target(const Swap& sw, const Layer& l, const Layer& x) const {
    return sw.pool < 0 ? sat(l, x, l.spare_vram, unit(x)) : vram_stage[x.dev] + sw.pool * vram_stride[x.dev];
}

// Only the owner retires a slot. Both streams must finish reading it before a worker can reuse it.
void vram_prepare_copy(const Swap& sw, Layer& l) {
    if (sw.pool < 0) return;
    if (sw.ready) {
        const int slot = l.slot[sw.out];
        bool ok = slot >= 0 && slot < l.n_slots;
        for (int m = 0; m < 2 && ok; ++m) {
            const Layer& x = member(l, m);
            const Dev& d = devs[x.dev];
            ok = cudaSetDevice(d.id) == cudaSuccess &&
                 cudaMemcpyAsync(sat(l, x, slot, unit(x)), vram_target(sw, l, x), unit(x),
                                 cudaMemcpyDeviceToDevice, d.st) == cudaSuccess;
        }
        for (const Dev& d : devs)
            ok = cudaSetDevice(d.id) == cudaSuccess && cudaStreamSynchronize(d.st) == cudaSuccess && ok;
        if (!ok) {
            std::fprintf(stderr, "ds4: shared spare copy failed - the expert tables are unknown\n");
            std::abort();
        }
    }
}

// Drain every submitted stream, including when the other rank could not start.
template<class Submit>
bool vram_pair(const int (&di)[2], const cudaStream_t (&st)[2], Submit submit) {
    int started = 0;
    bool ok = true;
    for (int m = 0; m < 2 && ok; ++m) {
        if (cudaSetDevice(devs[di[m]].id) != cudaSuccess) { ok = false; break; }
        ++started;
        ok = submit(m);
    }
    for (int m = 0; m < started; ++m)
        ok = cudaSetDevice(devs[di[m]].id) == cudaSuccess && cudaStreamSynchronize(st[m]) == cudaSuccess && ok;
    return ok;
}
std::atomic<unsigned> vram_pairs{0};
bool vram_pair_check(std::string& why) {
    if (devs.size() != 2 || !pk.gguf || !copy_mode || cache_ths.empty()) return why = "needs two GPUs and GGUF swaps", false;
    const int di[2] = {0, 1};
    const cudaStream_t st[2] = {devs[0].st, devs[1].st};
    const size_t n[2] = {257, 1024};
    uint8_t* mem[2] = {};
    uint8_t* pin = nullptr;
    int prev = 0;
    if (cudaGetDevice(&prev) != cudaSuccess || cudaHostAlloc((void**) &pin, 4096, cudaHostAllocPortable) != cudaSuccess)
        return why = "swap staging", false;
    std::memset(pin, 0, 4096);
    uint8_t ref[2048] = {};
    bool ok = true;
    for (int m = 0; m < 2 && ok; ++m) {
        uint8_t* src = pin + m * 1024;
        for (size_t j = 0; j < n[m]; ++j) src[j] = (uint8_t) (j + 17 * m);
        ok = cudaSetDevice(devs[m].id) == cudaSuccess && cudaMalloc(&mem[m], n[m]) == cudaSuccess &&
             cudaMemcpyAsync(mem[m], src, n[m], cudaMemcpyHostToDevice, st[m]) == cudaSuccess &&
             cudaMemcpyAsync(ref + m * 1024, mem[m], n[m], cudaMemcpyDeviceToHost, st[m]) == cudaSuccess &&
             cudaMemsetAsync(mem[m], 0, n[m], st[m]) == cudaSuccess && cudaStreamSynchronize(st[m]) == cudaSuccess;
    }
    ok = ok && vram_pair(di, st, [&](int m) {
        return cudaMemcpyAsync(mem[m], pin + m * 1024, n[m], cudaMemcpyHostToDevice, st[m]) == cudaSuccess &&
               cudaMemcpyAsync(pin + 2048 + m * 1024, mem[m], n[m], cudaMemcpyDeviceToHost, st[m]) == cudaSuccess;
    }) && std::memcmp(ref, pin + 2048, sizeof(ref)) == 0;
    for (int m = 0; m < 2; ++m)
        if (mem[m]) ok = cudaSetDevice(devs[m].id) == cudaSuccess && cudaFree(mem[m]) == cudaSuccess && ok;
    ok = cudaFreeHost(pin) == cudaSuccess && cudaSetDevice(prev) == cudaSuccess && ok;
    if (!ok) why = "serial and paired transfers differ";
    return ok;
}

// DS4_VRAM_SCRATCH at load. Releasing bytes to placement can change the answers.
const int vram_scratch = [] {
    const char* v = ds4_env("DS4_VRAM_SCRATCH");
    return v ? std::clamp(std::atoi(v), 0, 3) : 0;
}();
int vram_split_cap = 0;
bool vram_sharded = false;

int vram_heads(int di, int splits) {
    if (!(vram_scratch & 1)) return g.heads;
    int heads = 0;
    // DSpark goes through sparse_attn's BF16 branch before v2, including multi.
    for (const Layer& l : L)
        for (int m = 0; !l.mtp && m < l.nm; ++m)
            if (member(l, m).dev == di) heads = std::max(heads, member(l, m).ahn);
    if (!heads || heads >= g.heads) return g.heads;
    vram_split_cap = splits;
    std::fprintf(stderr, "ds4: DS4_VRAM_SCRATCH: CUDA%d v2 for %d heads, %d splits at kWin\n",
                 devs[di].id, heads, splits);
    return heads;
}
size_t vram_eg_width() const {
    return vram_sharded ? 2 * g.dim + g.dim / 2 : (g.hc + 1) * g.dim;
}
// Decide after load_dense: even one unsharded fallback needs all five projections.
bool vram_eg_alloc(std::string& err) {
    if (!(vram_scratch & 2) || g.eg_layers.empty()) return true;
    vram_sharded = eg_tp2 && g.hc == 4 && g.dim % 8 == 0;
    for (const Layer& l : L)
        for (int m = 0; m < l.nm; ++m) {
            const Layer& x = member(l, m);
            if (x.eg >= 0 && !x.eg_sharded) vram_sharded = false;
        }
    for (Dev& d : devs)
        if (!dalloc(d, d.eg_kv, (size_t) win_cap * vram_eg_width(), err)) return false;
    std::fprintf(stderr, "ds4: DS4_VRAM_SCRATCH: eg_kv %zu floats per row, sharded=%d\n",
                 vram_eg_width(), int(vram_sharded));
    return true;
}

// Both kinds of expert workspace are dead at the end of their call on d.st.
// Keep the bounds, w16 and row buffers beyond them intact.
const int vram_arena = [] {
    const char* v = ds4_env("DS4_VRAM_ARENA");
    return v ? std::clamp(std::atoi(v), 0, 3) : 0;
}();
static size_t vram_arena_bytes(const Chunk& c) {
    return c.own && c.bounds ? (size_t) ((uint8_t*) c.bounds - c.own) : 0;
}

// Only permanent dense and KV allocations qualify. Chunk rollback, the
// releasable main_proj and resizable expert arenas retain individual ownership.
const bool vmm_arena = lane_flag("DS4_VMM_ARENA");
const bool dead_vram_free = lane_flag("DS4_DEAD_VRAM_FREE");
const bool lay_chunk_alias = lane_flag("DS4_LAY_CHUNK_ALIAS");
static constexpr size_t weight_block = size_t(64) << 20;
void* arena_take(Dev& d, size_t bytes) {
    constexpr size_t page = size_t(2) << 20;
    if (bytes < page || bytes >= weight_block) return nullptr;
    Dev::WeightArena* best = nullptr;
    for (auto& a : d.weight_arenas)
        if (weight_block - a.used >= bytes && (!best || a.used > best->used)) best = &a;
    if (!best) {
        void* base = nullptr;
        if (cudaMalloc(&base, weight_block) != cudaSuccess) {
            (void) cudaGetLastError();   // the individual allocation may still fit
            return nullptr;
        }
        d.weight_arenas.push_back({static_cast<uint8_t*>(base), 0});
        best = &d.weight_arenas.back();
    }
    void* ptr = best->base + best->used;
    best->used += bytes;
    d.arena_rounded += (bytes + page - 1) & ~(page - 1);
    ++d.arena_count;
    return ptr;
}

// Sparse v2 requires a non-null rows pointer even with dedicated partials.
// The fallback decodes into the same storage, on the same stream. A multi
// span uses either mscr or attn_scr, never both. Keep full fallback capacity.
bool attn_rows_alloc(Dev& d, AttnScratch& scr, int rows, std::string& err, size_t* acct = nullptr) {
    const size_t count = (size_t) rows * topk_stride() * g.hd;
    if (dead_vram_free && d.attn_scr.v2 && d.attn_scr.v2_floats * 2 >= count) {
        scr.rows = reinterpret_cast<uint16_t*>(d.attn_scr.v2);
        return true;
    }
    return dalloc(d, scr.rows, count, err, acct);
}
