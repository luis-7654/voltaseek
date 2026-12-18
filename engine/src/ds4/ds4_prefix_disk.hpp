#pragma once
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#ifndef _WIN32
#include <unistd.h>
#include <sys/stat.h>
#endif

namespace maya::ds4 {
// Private, single-writer directory inside the slot volume. The file contains a
// complete model slot (including token IDs), never a second prompt transcript.
// Fixed indices are reused on eviction. A failed write only loses a cache hit.
class PrefixDisk {
    std::filesystem::path dir;
    std::string identity;
    std::filesystem::path path(int i) const { return dir / (std::to_string(i) + ".kv"); }
    static uint64_t checksum(const std::vector<uint8_t>& v) {
        // Accidental corruption, not authentication. Only trust the engine's own directory.
        uint64_t h = 14695981039346656037ull;
        for (auto b : v) h = (h ^ b) * 1099511628211ull;
        return h;
    }
public:
    bool open(const std::filesystem::path& root, const std::string& id) {
#ifndef _WIN32
        if (root.empty() || id.empty()) return false;
        auto d = root / "shared-prefix-v1";
        ::mkdir(d.c_str(), 0700);
        struct stat st{};
        if (::lstat(d.c_str(), &st) || !S_ISDIR(st.st_mode) || st.st_uid != geteuid() || (st.st_mode & 077))
            return false;
        dir = d;
        identity = id;
        return true;
#else
        return false;
#endif
    }
    void drop(int i) const {
        std::error_code ec;
        if (!dir.empty() && i >= 0) std::filesystem::remove(path(i), ec);
    }
    bool write(int i, const std::vector<int32_t>& t, const std::vector<uint8_t>& v) const {
        if (dir.empty() || i < 0 || t.empty() || v.empty()) return false;
        std::error_code ec;
        if (std::filesystem::space(dir, ec).available < v.size() + (1ull << 30) || ec) return false;
        auto tmp = dir / "writing.tmp";
        std::filesystem::remove(tmp, ec);
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        const uint64_t head[] = {identity.size(), t.size(), v.size(), checksum(v)};
        f.write((const char*)head, sizeof head);
        f.write(identity.data(), identity.size());
        f.write((const char*)v.data(), v.size());
        f.close();
        if (f) {
            std::filesystem::rename(tmp, path(i), ec);
            if (!ec) return true;
        }
        std::filesystem::remove(tmp, ec);
        return false;
    }
    bool read(int i, uint64_t budget, std::vector<int32_t>& t, std::vector<uint8_t>& v) const {
        if (dir.empty()) return false;
        std::error_code ec;
        auto file = path(i);
        if (!std::filesystem::is_regular_file(std::filesystem::symlink_status(file, ec))) return false;
        std::ifstream f(file, std::ios::binary);
        uint64_t h[4];
        if (!f.read((char*)h, sizeof h) || h[0] != identity.size() || !h[1] || h[2] > budget ||
            h[1] > h[2]/4 || std::filesystem::file_size(file, ec) != sizeof h + h[0] + h[2] || ec) return false;
        std::string id(h[0], 0);
        if (!f.read(id.data(), id.size()) || id != identity) return false;
        v.resize(h[2]);
        if (!f.read((char*)v.data(), v.size()) || checksum(v) != h[3]) return false;
        // DS4SLOT2: derive the lookup key from the slot itself. Model::slot_load
        // checks its identity and entire layout again before it is used.
        if (v.size() < 40 || std::memcmp(v.data(), "DS4SLOT2", 8)) return false;
        uint64_t len, n, pics;
        std::memcpy(&len, v.data()+8, 8);
        if (len > v.size()-40 || h[1] > (v.size()-40-len)/4) return false;
        std::memcpy(&n, v.data()+16+len, 8);
        if (n != h[1]) return false;
        std::memcpy(&pics, v.data()+24+len+4*n, 8);
        if (pics) return false;
        t.resize(n);
        std::memcpy(t.data(), v.data()+24+len, n*4);
        return true;
    }
};
}
