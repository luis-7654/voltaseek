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
    return true;
}
void w15_applied_vram(w15::Id id, int) {
    if (id == w15::vram_rank) vram_wait.clear();
    if (id == w15::vram_heat) (void) room_shut();
    if (id == w15::vram_room) {
        const char* why = nullptr;
        if (room_shut() && !room_spans(why)) room.on = false;
    }
}
