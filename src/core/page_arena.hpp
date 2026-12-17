// PageArena: page-aligned anonymous memory handed out by a bump allocator, in chunks a
// Backend can bind in place (Backend::register_region needs page-aligned bases). Used by
// NemoModel for
//   - the per-forward activation WORKSPACE (reset() at every forward / MTP step: chunks are
//     reused in order, so a forward of the same shape gets the same addresses), and
//   - load-time FP8 weights (codes + scales quantized from BF16), which before the batching
//     round lived on the heap and were staged (copied) into a GPU buffer on EVERY call.
// Chunks are never unmapped before the arena dies (a backend may still reference them),
// and a chunk created after the backend exists is registered immediately (on_chunk).
#pragma once
#include <sys/mman.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <new>
#include <vector>

namespace nemo {

class PageArena {
public:
    explicit PageArena(size_t chunk_bytes = size_t(1) << 20) : chunk_(round(chunk_bytes)) {}
    ~PageArena() {
        for (const Chunk& c : chunks_) munmap(c.base, c.size);
    }
    PageArena(const PageArena&) = delete;
    PageArena& operator=(const PageArena&) = delete;

    // Called for every chunk now (existing ones) and later (new ones).
    void on_chunk(std::function<void(void*, size_t)> f) {
        cb_ = std::move(f);
        if (cb_)
            for (const Chunk& c : chunks_) cb_(c.base, c.size);
    }

    void* alloc(size_t bytes, size_t align = 256) {
        bytes = std::max<size_t>(bytes, 1);
        for (; cur_ < chunks_.size(); ++cur_, used_ = 0) {
            const size_t off = (used_ + align - 1) / align * align;
            if (off + bytes <= chunks_[cur_].size) {
                used_ = off + bytes;
                return static_cast<uint8_t*>(chunks_[cur_].base) + off;
            }
        }
        const size_t sz = std::max(chunk_, round(bytes));
        void* m = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (m == MAP_FAILED) throw std::bad_alloc();
        chunks_.push_back(Chunk{m, sz});
        cur_ = chunks_.size() - 1;
        used_ = bytes;
        if (cb_) cb_(m, sz);
        return m;
    }
    template <class T>
    T* make(size_t n) { return static_cast<T*>(alloc(n * sizeof(T))); }

    void reset() { cur_ = 0; used_ = 0; }
    size_t mapped_bytes() const {
        size_t s = 0;
        for (const Chunk& c : chunks_) s += c.size;
        return s;
    }

private:
    struct Chunk { void* base; size_t size; };
    static size_t round(size_t b) { return (b + 16383) / 16384 * 16384; }
    size_t chunk_;
    std::vector<Chunk> chunks_;
    size_t cur_ = 0, used_ = 0;
    std::function<void(void*, size_t)> cb_;
};

}  // namespace nemo
