// WeightStore: mmap-backed accessor over the nemo-engine native weight layout
// (weights/dense.bin + weights/experts.bin + manifest.json produced by converter/convert.py).
//
// Design intent (see README.md): dense.bin stays resident; experts.bin is the
// streaming surface — expert_range() gives the contiguous byte span of one routed
// expert so the engine can pread it from NVMe into the expert arena.
#pragma once
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <sys/mman.h>
#include <unistd.h>

namespace nemo {

struct TensorMeta {
    std::string file;      // "dense" | "experts"
    uint64_t off = 0;      // byte offset in the mapped file
    uint64_t n = 0;        // byte length
    std::string dt;        // "U8" | "BF16" | "F32" | ...
    std::vector<int64_t> shape;
    std::string role;      // dense | expert | mtp_expert
    int layer = -1;
    int64_t expert = -1;
};

struct ExpertRange {
    uint64_t off = 0;
    uint64_t n = 0;
};

// Read-only mmap of one weight file. Move-only: ownership of the mapping
// transfers on move; copy would double-unmap.
struct FileMap {
    const uint8_t* base = nullptr;
    size_t len = 0;
    int fd = -1;
    FileMap() = default;
    FileMap(const FileMap&) = delete;
    FileMap& operator=(const FileMap&) = delete;
    FileMap(FileMap&& o) noexcept : base(o.base), len(o.len), fd(o.fd) {
        o.base = nullptr; o.len = 0; o.fd = -1;
    }
    FileMap& operator=(FileMap&& o) noexcept {
        if (this != &o) {
            if (base) munmap(const_cast<uint8_t*>(base), len);
            if (fd >= 0) close(fd);
            base = o.base; len = o.len; fd = o.fd;
            o.base = nullptr; o.len = 0; o.fd = -1;
        }
        return *this;
    }
    ~FileMap();
};

class WeightStore {
public:
    // Opens <dir>/manifest.json and mmaps dense.bin / experts.bin read-only.
    // Does NOT commit pages: mapping alone touches no RAM beyond page tables.
    explicit WeightStore(const std::string& dir);
    ~WeightStore();
    WeightStore(const WeightStore&) = delete;
    WeightStore& operator=(const WeightStore&) = delete;

    const std::map<std::string, TensorMeta>& tensors() const { return tensors_; }
    const TensorMeta* tensor(const std::string& name) const;
    // Contiguous span of one routed/MTP expert (all four tensors, layer-major).
    const ExpertRange* expert_range(int layer, int expert) const;
    const std::map<std::string, std::map<std::string, ExpertRange>>& expert_ranges() const { return ranges_; }

    // Read-only byte view of a tensor (maps into the file; caller must not free store).
    const uint8_t* data(const TensorMeta& t) const;
    const uint8_t* data(const std::string& name) const;

    // The read-only mapping of "dense" or "experts" (base, mapped length); {nullptr, 0} if
    // absent. Page-aligned (mmap), so GPU backends can wrap it without a copy (F9).
    std::pair<const uint8_t*, size_t> mapping(const std::string& file) const;

    uint64_t dense_bytes() const { return dense_size_; }
    uint64_t experts_bytes() const { return experts_size_; }

private:
    FileMap dense_, experts_;
    std::map<std::string, TensorMeta> tensors_;
    std::map<std::string, std::map<std::string, ExpertRange>> ranges_;
    uint64_t dense_size_ = 0, experts_size_ = 0;
};

}  // namespace nemo