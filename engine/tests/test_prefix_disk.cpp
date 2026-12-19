#include "ds4_prefix_disk.hpp"
#include <cassert>
#include <iostream>

int main(int argc, char** argv) {
    namespace fs = std::filesystem;
    assert(argc == 2);
    maya::ds4::PrefixDisk disk;
    assert(disk.open(".", "model-a/build-a"));
    std::vector<uint8_t> v;
    std::vector<int32_t> t;
    if (std::string(argv[1]) == "save") {
        for (int i = 0; i < 2; ++i) {
            t = {1,2,3};
            if (i) t.push_back(4);
            v.assign(40 + t.size()*4, 0);
            std::memcpy(v.data(), "DS4SLOT2", 8);
            uint64_t n = t.size();
            std::memcpy(v.data()+16, &n, 8);
            std::memcpy(v.data()+24, t.data(), 4*n);
            assert(disk.write(i, t, v));
        }
        return 0;
    }
    assert(disk.read(0, 100, t, v) && t == std::vector<int32_t>({1,2,3}));
    assert(disk.read(1, 100, t, v) && t == std::vector<int32_t>({1,2,3,4}));
    assert(!disk.read(1, 50, t, v));
    maya::ds4::PrefixDisk other;
    assert(other.open(".", "model-b/build-a") && !other.read(0, 100, t, v));
    auto path = fs::path("shared-prefix-v1/1.kv");
    std::ofstream(path, std::ios::binary | std::ios::in).seekp(-1, std::ios::end).put(1);
    assert(!disk.read(1, 100, t, v));
    fs::resize_file(path, 8);
    assert(!disk.read(1, 100, t, v));
    disk.drop(0);
    assert(!disk.read(0, 100, t, v));
    std::cout << "PrefixDisk restart, isolation, budget, corruption and eviction passed\n";
}
