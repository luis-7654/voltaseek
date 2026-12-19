// tests/ds4_plugin_cpu_test.cpp - the runtime kernel plugins' registry checks (src/ds4/ds4_plugin.cu) on the CPU alone:
// a good descriptor taken, every kind of mismatch refused with its reason, the slot mask, the lookup table's ranges -
// and, given a plugin's cubin (argv[1]), its descriptor read from the ELF and checked, then refused once corrupted.
// No CUDA call, no GPU:  g++ -std=c++20 -DDS4_PLUGIN_CPU_ONLY -Isrc/ds4 -I<cuda>/include tests/ds4_plugin_cpu_test.cpp
#define DS4_PLUGIN_CPU_ONLY 1
#include "../src/ds4/ds4_plugin.cu"

#include <cstdio>
#include <fstream>
#include <iterator>

using namespace maya::ds4;
static int g_fail = 0, g_n = 0;
#define EXPECT(c, ...)                                                                                              \
    do {                                                                                                            \
        ++g_n;                                                                                                      \
        if (!(c)) {                                                                                                 \
            ++g_fail;                                                                                               \
            std::printf("FAIL %s:%d: %s  ", __FILE__, __LINE__, #c);                                             \
            std::printf(__VA_ARGS__);                                                                               \
            std::printf("\n");                                                                                      \
        }                                                                                                           \
    } while (0)

static constexpr ds4p::Kernel kGood[] = {
    ds4p::kernel("k_mv_a", ds4p::kSlotMvQ6K, 14, 1, 256, 8, 0, 8191),
    ds4p::kernel("k_mv_b", ds4p::kSlotMvQ6K, 14, 1, 256, 16, 8192, 0),
    ds4p::kernel("k_gu", ds4p::kSlotGateUp, 29, 1, 256, 0),
    ds4p::kernel("k_dn", ds4p::kSlotDown, 16, 4, 128, 16),
    ds4p::kernel("k_set", ds4p::kSlotSetGateUp, 29, 2),
    ds4p::kernel("k_setd", ds4p::kSlotSetDown, 29, 1),
};
static constexpr ds4p::Info kInfo = ds4p::make_info("unit-test-v1", kGood);

// a mutation of the good descriptor must be refused, and its reason must name what is wrong
template <typename F>
static void refuse(const char* what, const char* reason_has, F mutate) {
    ds4p::Info in = kInfo;
    mutate(in);
    std::string why;
    const bool ok = plugin::check_info(in, why);
    EXPECT(!ok, "%s: taken", what);
    EXPECT(why.find(reason_has) != std::string::npos, "%s: reason '%s' lacks '%s'", what, why.c_str(), reason_has);
    std::printf("  refused %-28s -> %s\n", what, why.c_str());
}

static std::vector<unsigned char> read_all(const char* p) {
    std::ifstream f(p, std::ios::binary);
    return std::vector<unsigned char>(std::istreambuf_iterator<char>(f), {});
}

// where ds4p_info's bytes are in the image (the descriptor found by its magic and name, which check_cubin read)
static size_t info_at(const std::vector<unsigned char>& img, const ds4p::Info& in) {
    for (size_t i = 0; i + sizeof(ds4p::Info) <= img.size(); i += 4)
        if (std::memcmp(img.data() + i, &in, 64) == 0) return i;
    return std::string::npos;
}

int main(int argc, char** argv) {
    std::printf("ds4p ABI %u: Info %zu B, Kernel %zu B, MvJob %zu, Args %zu, SetArgs %zu, layout %08x\n", ds4p::kAbi,
                sizeof(ds4p::Info), sizeof(ds4p::Kernel), sizeof(gguf::iq::MvJob), sizeof(gguf::iq::Args),
                sizeof(gguf::iq::SetArgs), ds4p::layout_hash());
    {
        std::string why;
        EXPECT(plugin::check_info(kInfo, why), "good descriptor refused: %s", why.c_str());
        std::printf("  taken   the good descriptor (%u kernels)\n", kInfo.n_kernels);
    }
    std::printf("-- refusals (each the whole plugin: the built-in kernels)\n");
    refuse("magic", "magic", [](ds4p::Info& i) { i.magic ^= 1; });
    refuse("ABI version", "ABI 2", [](ds4p::Info& i) { i.abi = 2; });
    refuse("descriptor size", "descriptor sizes", [](ds4p::Info& i) { i.info_size -= 68; });
    refuse("MvJob size", "parameter sizes", [](ds4p::Info& i) { i.mvjob_size = 72; });
    refuse("Jobs size", "parameter sizes", [](ds4p::Info& i) { i.jobs_size = 80 * 16; });
    refuse("Args size", "parameter sizes", [](ds4p::Info& i) { i.args_size = 144; });
    refuse("SetArgs size", "parameter sizes", [](ds4p::Info& i) { i.setargs_size += 8; });
    refuse("field layout", "parameter layout", [](ds4p::Info& i) { i.layout_hash ^= 0x10; });
    refuse("flags", "flags", [](ds4p::Info& i) { i.flags = 1; });
    refuse("no kernels", "0 kernels", [](ds4p::Info& i) { i.n_kernels = 0; });
    refuse("too many kernels", "65 kernels", [](ds4p::Info& i) { i.n_kernels = 65; });
    refuse("unterminated name", "no name", [](ds4p::Info& i) { std::memset(i.k[0].name, 'x', ds4p::kNameLen); });
    refuse("empty name", "no name", [](ds4p::Info& i) { i.k[2].name[0] = '\0'; });
    refuse("slot 0", "slot 0", [](ds4p::Info& i) { i.k[0].slot = 0; });
    refuse("slot 9", "slot 9", [](ds4p::Info& i) { i.k[0].slot = 9; });
    refuse("mv of IQ1_M", "type 29 for slot mv", [](ds4p::Info& i) { i.k[0].type = 29; });
    refuse("gate_up of type 99", "type 99", [](ds4p::Info& i) { i.k[2].type = 99; });
    refuse("mv of 9 columns", "variant 9", [](ds4p::Info& i) { i.k[0].variant = 9; });
    refuse("gate_up NE 3", "variant 3", [](ds4p::Info& i) { i.k[2].variant = 3; });
    refuse("set RM 3", "variant 3", [](ds4p::Info& i) { i.k[4].variant = 3; });
    refuse("block of 48", "48 threads", [](ds4p::Info& i) { i.k[3].threads = 48; });
    refuse("block of 2048", "2048 threads", [](ds4p::Info& i) { i.k[3].threads = 2048; });
    refuse("set with own rows", "the sets take the built-in grid", [](ds4p::Info& i) { i.k[4].rows = 64; });
    refuse("rows 5000", "5000 rows", [](ds4p::Info& i) { i.k[0].rows = 5000; });
    refuse("range upside down", "rows 9..3", [](ds4p::Info& i) { i.k[3].min_n = 9, i.k[3].max_n = 3; });
    refuse("overlapping ranges", "both take", [](ds4p::Info& i) { i.k[1].min_n = 8000; });
    refuse("two unbounded", "both take", [](ds4p::Info& i) { i.k[0].max_n = 0, i.k[0].min_n = 9000; });
    refuse("5 entries a key", "more than 4", [](ds4p::Info& i) {
        for (int j = 0; j < 5; ++j) {
            i.k[j] = ds4p::kernel("k", ds4p::kSlotDown, 16, 8, 0, 0, 100u * j, 100u * j + 99);
            i.k[j].name[1] = (char) ('0' + j);
        }
        i.n_kernels = 5;
    });

    std::printf("-- the slot mask (TLLX_LIVE_plugin_off)\n");
    EXPECT(plugin::parse_off("") == 0, "empty");
    EXPECT(plugin::parse_off("mv") == 1u << ds4p::kSlotMvQ6K, "mv");
    EXPECT(plugin::parse_off(" gu , dn\n") == (1u << ds4p::kSlotGateUp | 1u << ds4p::kSlotDown), "gu,dn");
    EXPECT(plugin::parse_off("set") == (1u << ds4p::kSlotSetGateUp | 1u << ds4p::kSlotSetDown), "set");
    EXPECT(plugin::parse_off("bogus,set_dn") == 1u << ds4p::kSlotSetDown, "unknown words ignored");
    EXPECT(plugin::parse_off("all") == ~0u, "all");
    std::printf("  mv=%x gu,dn=%x set=%x all=%x\n", plugin::parse_off("mv"), plugin::parse_off("gu,dn"),
                plugin::parse_off("set"), plugin::parse_off("all"));

    std::printf("-- the lookup table\n");
    {
        std::vector<const void*> fns;
        for (uint32_t i = 0; i < kInfo.n_kernels; ++i) fns.push_back((const void*) (uintptr_t) (0x1000 + i));
        plugin::Table t;
        plugin::build_table(kInfo, fns, 0, t);
        auto nm = [](const plugin::Entry* e) { return e ? e->name : "(built-in)"; };
        const plugin::Entry* a = t.find(ds4p::kSlotMvQ6K, 14, 1, 4096);
        const plugin::Entry* b = t.find(ds4p::kSlotMvQ6K, 14, 1, 16384);
        const plugin::Entry* c = t.find(ds4p::kSlotMvQ6K, 14, 2, 4096);
        const plugin::Entry* d = t.find(ds4p::kSlotDown, 16, 4, 7168);
        const plugin::Entry* e = t.find(ds4p::kSlotSetGateUp, 29, 2, 300);
        const plugin::Entry* f = t.find(ds4p::kSlotSetGateUp, 29, 1, 300);
        EXPECT(a && std::strcmp(a->name, "k_mv_a") == 0 && a->rows == 8, "mv 1 col 4096 rows: %s", nm(a));
        EXPECT(b && std::strcmp(b->name, "k_mv_b") == 0 && b->rows == 16, "mv 1 col 16384 rows: %s", nm(b));
        EXPECT(c == nullptr, "mv 2 cols: none (built-in)");
        EXPECT(d && d->threads == 128 && d->fn == (const void*) (uintptr_t) 0x1003, "down IQ2_XXS NE4: %s", nm(d));
        EXPECT(e && e->threads == 256, "set_gu IQ1_M RM2: %s (threads 0 -> 256)", nm(e));
        EXPECT(f == nullptr, "set_gu IQ1_M RM1: none");
        EXPECT(t.find(99, 14, 1, 1) == nullptr && t.find(1, 99, 1, 1) == nullptr && t.find(1, 14, 99, 1) == nullptr,
               "out-of-range keys");
        std::printf("  mv(1 col, 4096)=%s mv(1 col, 16384)=%s mv(2 cols)=%s dn(IQ2_XXS, NE4)=%s set_gu(RM2)=%s\n",
                    nm(a), nm(b), nm(c), nm(d), nm(e));
        plugin::Table t2;
        plugin::build_table(kInfo, fns, plugin::parse_off("mv,set"), t2);
        EXPECT(t2.find(ds4p::kSlotMvQ6K, 14, 1, 4096) == nullptr && t2.find(ds4p::kSlotSetGateUp, 29, 2, 300) == nullptr &&
                   t2.find(ds4p::kSlotDown, 16, 4, 7168) != nullptr && t2.e.size() == 2,
               "off=mv,set: %zu entries", t2.e.size());
        std::printf("  off=mv,set: %zu of %u entries left\n", t2.e.size(), kInfo.n_kernels);
        // ne_bucket: gu_ne / dn_ne's instances
        const int want56[] = {1, 1, 4, 4, 4, 5, 6, 8, 8, 16, 16};
        const int want[] = {1, 1, 4, 4, 4, 8, 8, 8, 8, 16, 16};
        for (int ne = 0; ne <= 10; ++ne) {
            EXPECT(plugin::ne_bucket(ne, true) == want56[ne], "ne_bucket(%d, 56)", ne);
            EXPECT(plugin::ne_bucket(ne, false) == want[ne], "ne_bucket(%d)", ne);
        }
    }

    if (argc > 1) {
        std::printf("-- the plugin %s\n", argv[1]);
        std::vector<unsigned char> img = read_all(argv[1]);
        ds4p::Info in{};
        std::string why;
        const bool ok = plugin::check_cubin(img.data(), img.size(), in, why);
        EXPECT(ok, "the plugin's cubin refused: %s", why.c_str());
        if (ok) {
            std::printf("  taken   %s: %zu bytes, %u kernels:\n", in.name, img.size(), in.n_kernels);
            for (uint32_t i = 0; i < in.n_kernels; ++i)
                std::printf("    %-22s slot %d type %d variant %d threads %d rows %u n %u..%u\n", in.k[i].name,
                            in.k[i].slot, in.k[i].type, in.k[i].variant, in.k[i].threads, in.k[i].rows, in.k[i].min_n,
                            in.k[i].max_n);
            const size_t at = info_at(img, in);
            EXPECT(at != std::string::npos, "the descriptor's bytes not found in the image");
            if (at != std::string::npos) {
                auto corrupt = [&](const char* what, const char* has, auto mutate) {
                    std::vector<unsigned char> c = img;
                    ds4p::Info x;
                    std::memcpy(&x, c.data() + at, sizeof x);
                    mutate(x);
                    std::memcpy(c.data() + at, &x, sizeof x);
                    ds4p::Info y{};
                    std::string w;
                    const bool r = plugin::check_cubin(c.data(), c.size(), y, w);
                    EXPECT(!r && w.find(has) != std::string::npos, "%s: %s", what, r ? "taken" : w.c_str());
                    std::printf("  refused %-28s -> %s\n", what, w.c_str());
                };
                corrupt("cubin: ABI 7", "ABI 7", [](ds4p::Info& x) { x.abi = 7; });
                corrupt("cubin: old Args", "parameter sizes", [](ds4p::Info& x) { x.args_size = 144; });
                corrupt("cubin: other layout", "parameter layout", [](ds4p::Info& x) { x.layout_hash += 1; });
                corrupt("cubin: a kernel not there", "no such kernel", [](ds4p::Info& x) { x.k[0].name[5] = 'Z'; });
            }
            std::vector<unsigned char> half(img.begin(), img.begin() + (long) img.size() / 2);
            ds4p::Info y{};
            std::string w;
            EXPECT(!plugin::check_cubin(half.data(), half.size(), y, w), "a truncated cubin taken");
            std::printf("  refused %-28s -> %s\n", "cubin: truncated", w.c_str());
            std::vector<unsigned char> junk(4096, 0x5a);
            EXPECT(!plugin::check_cubin(junk.data(), junk.size(), y, w), "junk taken");
            std::printf("  refused %-28s -> %s\n", "not a cubin", w.c_str());
        }
    }
    std::printf("%d checks, %d failed\n", g_n, g_fail);
    return g_fail != 0;
}
