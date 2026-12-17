#include "core/weights.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "core/json_min.hpp"

namespace nemo {

FileMap::~FileMap() {
    if (base) munmap(const_cast<uint8_t*>(base), len);
    if (fd >= 0) close(fd);
}

static FileMap map_file(const std::string& path) {
    FileMap m;
    m.fd = open(path.c_str(), O_RDONLY);
    if (m.fd < 0) throw std::runtime_error("open failed: " + path);
    struct stat st;
    if (fstat(m.fd, &st) != 0) throw std::runtime_error("fstat failed: " + path);
    m.len = static_cast<size_t>(st.st_size);
    m.base = static_cast<const uint8_t*>(mmap(nullptr, m.len, PROT_READ, MAP_PRIVATE, m.fd, 0));
    if (m.base == MAP_FAILED) throw std::runtime_error("mmap failed: " + path);
    return m;
}

static std::string read_all(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("manifest not found: " + path);
    std::string text;
    char buf[1 << 16];
    size_t got;
    while ((got = fread(buf, 1, sizeof buf, f)) > 0) text.append(buf, got);
    fclose(f);
    return text;
}

WeightStore::WeightStore(const std::string& dir) {
    Value root = Json::parse_object(read_all(dir + "/manifest.json"));

    const Object& files = root.as_obj().at("files").as_obj();
    dense_ = map_file(dir + "/" + files.at("dense").as_str());
    experts_ = map_file(dir + "/" + files.at("experts").as_str());
    dense_size_ = dense_.len;
    experts_size_ = experts_.len;

    for (const auto& [key, val] : root.as_obj().at("tensors").as_obj().m) {
        const Object& o = val.as_obj();
        TensorMeta t;
        t.file = o.at("f").as_str();
        t.off = static_cast<uint64_t>(o.at("off").as_num());
        t.n = static_cast<uint64_t>(o.at("n").as_num());
        t.dt = o.at("dt").as_str();
        t.role = o.at("role").as_str();
        t.layer = static_cast<int>(o.at("layer").as_num());
        double ex = o.at("expert").t == Value::T::Null ? -1.0 : o.at("expert").as_num();
        t.expert = ex < 0 ? -1 : static_cast<int64_t>(ex);
        for (const Value& d : o.at("shape").as_arr().v) t.shape.push_back(static_cast<int64_t>(d.as_num()));
        const FileMap& m = t.file == "dense" ? dense_ : experts_;
        if (t.off + t.n > m.len) throw std::runtime_error("manifest out of range: " + key);
        tensors_[key] = std::move(t);
    }

    for (const auto& [lay, lv] : root.as_obj().at("expert_ranges").as_obj().m) {
        for (const auto& [ex, rv] : lv.as_obj().m) {
            const Object& o = rv.as_obj();
            ranges_[lay][ex] = ExpertRange{
                static_cast<uint64_t>(o.at("off").as_num()),
                static_cast<uint64_t>(o.at("n").as_num())};
        }
    }
}

WeightStore::~WeightStore() = default;

const TensorMeta* WeightStore::tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

const ExpertRange* WeightStore::expert_range(int layer, int expert) const {
    auto it = ranges_.find(std::to_string(layer));
    if (it == ranges_.end()) return nullptr;
    auto jt = it->second.find(std::to_string(expert));
    return jt == it->second.end() ? nullptr : &jt->second;
}

const uint8_t* WeightStore::data(const TensorMeta& t) const {
    const FileMap& m = t.file == "dense" ? dense_ : experts_;
    return m.base + t.off;
}

const uint8_t* WeightStore::data(const std::string& name) const {
    const TensorMeta* t = tensor(name);
    return t ? data(*t) : nullptr;
}

std::pair<const uint8_t*, size_t> WeightStore::mapping(const std::string& file) const {
    const FileMap& m = file == "dense" ? dense_ : experts_;
    if (file != "dense" && file != "experts") return {nullptr, 0};
    return {m.base, m.len};
}

}  // namespace nemo
