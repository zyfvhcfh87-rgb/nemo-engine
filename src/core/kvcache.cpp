#include "core/kvcache.hpp"

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>

namespace nemo {

namespace {

constexpr size_t kPage = 16384;  // Apple Silicon page; also a multiple of 4 KiB pages

size_t round_up(size_t x, size_t a) { return (x + a - 1) / a * a; }

size_t page_size() {
    long p = sysconf(_SC_PAGESIZE);
    return std::max(kPage, p > 0 ? size_t(p) : kPage);
}

// Anonymous, zero-filled, page-aligned, lazily committed.
uint8_t* map_anon(size_t bytes) {
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    if (p == MAP_FAILED) throw std::bad_alloc();
    return static_cast<uint8_t*>(p);
}

// a * b with overflow check (sizes reach ~10^10 at 1M context).
size_t mul_checked(size_t a, size_t b, const char* who) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a)
        throw std::invalid_argument(std::string(who) + ": size overflow");
    return a * b;
}

}  // namespace

// ---- accounting -------------------------------------------------------------------

uint64_t CacheDims::gdp_bytes_per_seq() const {
    return GdpStateStore::slot_stride(gdp, gdp_layers);
}

CacheBudget cache_budget(const CacheDims& d, int64_t ctx_tokens, int batch) {
    if (ctx_tokens < 0 || batch < 0) throw std::invalid_argument("cache_budget: negative size");
    CacheBudget b;
    b.ctx_tokens = ctx_tokens;
    b.batch = batch;
    b.kv = uint64_t(batch) * uint64_t(ctx_tokens) * d.kv_bytes_per_token();
    b.indexer = uint64_t(batch) * uint64_t(ctx_tokens) * d.indexer_bytes_per_token();
    b.gdp = uint64_t(batch) * d.gdp_bytes_per_seq();
    return b;
}

std::vector<TokenRange> chunk_ranges(int64_t begin, int64_t n, int64_t chunk) {
    if (chunk <= 0 || n < 0 || begin < 0) throw std::invalid_argument("chunk_ranges: bad args");
    std::vector<TokenRange> out;
    out.reserve(size_t((n + chunk - 1) / chunk));
    for (int64_t s = begin; s < begin + n; s += chunk)
        out.push_back({s, std::min(s + chunk, begin + n)});
    return out;
}

// ---- PlaneStore -------------------------------------------------------------------

namespace detail {

PlaneStore::PlaneStore(int n_layers, int n_slots, int64_t capacity, std::vector<size_t> row_bytes,
                       const char* who)
    : who_(who), n_layers_(n_layers), n_slots_(n_slots), capacity_(capacity),
      row_bytes_(std::move(row_bytes)) {
    if (n_layers <= 0 || n_slots <= 0 || capacity <= 0 || row_bytes_.empty())
        throw std::invalid_argument(std::string(who) + ": n_layers, n_slots, capacity must be > 0");
    const size_t pg = page_size();
    for (size_t rb : row_bytes_) {
        if (rb == 0) throw std::invalid_argument(std::string(who) + ": zero row size");
        size_t bytes = mul_checked(mul_checked(size_t(n_slots), size_t(capacity), who), rb, who);
        mapped_.push_back(round_up(bytes, pg));
    }
    maps_.assign(row_bytes_.size() * size_t(n_layers), nullptr);
    try {
        for (size_t p = 0; p < row_bytes_.size(); ++p)
            for (int l = 0; l < n_layers; ++l) maps_[p * size_t(n_layers) + size_t(l)] = map_anon(mapped_[p]);
    } catch (...) {
        for (size_t i = 0; i < maps_.size(); ++i)
            if (maps_[i]) munmap(maps_[i], mapped_[i / size_t(n_layers)]);
        throw;
    }
    len_.assign(size_t(n_layers) * size_t(n_slots), 0);
}

PlaneStore::~PlaneStore() {
    for (size_t i = 0; i < maps_.size(); ++i)
        if (maps_[i]) munmap(maps_[i], mapped_[i / size_t(n_layers_)]);
}

void PlaneStore::check(int layer, int slot) const {
    if (layer < 0 || layer >= n_layers_ || slot < 0 || slot >= n_slots_)
        throw std::out_of_range(std::string(who_) + ": layer/slot out of range");
}

int64_t PlaneStore::length(int layer, int slot) const {
    check(layer, slot);
    return len_[size_t(layer) * size_t(n_slots_) + size_t(slot)];
}

int64_t PlaneStore::seq_len(int slot) const {
    check(0, slot);
    int64_t m = capacity_;
    for (int l = 0; l < n_layers_; ++l) m = std::min(m, len_[size_t(l) * size_t(n_slots_) + size_t(slot)]);
    return m;
}

int64_t PlaneStore::advance(int layer, int slot, int64_t n) {
    check(layer, slot);
    int64_t& L = len_[size_t(layer) * size_t(n_slots_) + size_t(slot)];
    if (n < 0) throw std::invalid_argument(std::string(who_) + ": negative append");
    if (n > capacity_ - L) throw std::length_error(std::string(who_) + ": append exceeds capacity");
    int64_t at = L;
    L += n;
    return at;
}

void PlaneStore::check_range(int layer, int slot, TokenRange r) const {
    int64_t L = length(layer, slot);
    if (r.begin < 0 || r.begin > r.end || r.end > L)
        throw std::out_of_range(std::string(who_) + ": view range outside written rows");
}

uint8_t* PlaneStore::row(int plane, int layer, int slot, int64_t pos) const {
    return base(plane, layer) + offset(plane, slot, pos);
}

uint8_t* PlaneStore::base(int plane, int layer) const {
    if (plane < 0 || size_t(plane) >= row_bytes_.size() || layer < 0 || layer >= n_layers_)
        throw std::out_of_range(std::string(who_) + ": plane/layer out of range");
    return maps_[size_t(plane) * size_t(n_layers_) + size_t(layer)];
}

void PlaneStore::truncate(int slot, int64_t len) {
    check(0, slot);
    if (len < 0) throw std::invalid_argument(std::string(who_) + ": negative truncate");
    for (int l = 0; l < n_layers_; ++l) {
        int64_t& L = len_[size_t(l) * size_t(n_slots_) + size_t(slot)];
        L = std::min(L, len);
    }
}

uint64_t PlaneStore::reserved_bytes() const {
    uint64_t s = 0;
    for (size_t b : mapped_) s += uint64_t(b) * uint64_t(n_layers_);
    return s;
}

}  // namespace detail

// ---- KVCache ----------------------------------------------------------------------

KVCache::KVCache(const Config& c)
    : s_(c.n_layers, c.n_slots, c.capacity,
         {size_t(std::max(c.kv_heads, 0)) * size_t(std::max(c.head_dim, 0)),
          size_t(std::max(c.kv_heads, 0)) * size_t(std::max(c.head_dim, 0))},
         "KVCache") {}

void KVCache::append(int layer, int slot, const uint8_t* k, const uint8_t* v, int64_t n) {
    if (n > 0 && (!k || !v)) throw std::invalid_argument("KVCache: null rows");
    KVSpan w = reserve(layer, slot, n);
    if (n == 0) return;
    std::memcpy(w.k, k, size_t(n) * w.row_bytes);
    std::memcpy(w.v, v, size_t(n) * w.row_bytes);
}

KVSpan KVCache::reserve(int layer, int slot, int64_t n) {
    int64_t at = s_.advance(layer, slot, n);
    return {s_.row(0, layer, slot, at), s_.row(1, layer, slot, at), at, n, row_bytes()};
}

KVView KVCache::view(int layer, int slot, TokenRange r) const {
    s_.check_range(layer, slot, r);
    return {s_.row(0, layer, slot, r.begin), s_.row(1, layer, slot, r.begin), r.begin, r.n(), row_bytes()};
}

// ---- IndexerCache -------------------------------------------------------------------

IndexerCache::IndexerCache(const Config& c)
    : k_heads_(c.k_heads),
      s_(c.n_layers, c.n_slots, c.capacity,
         {size_t(std::max(c.k_heads, 0)) * size_t(std::max(c.head_dim, 0)),
          size_t(std::max(c.k_heads, 0)) * sizeof(float)},
         "IndexerCache") {}

void IndexerCache::append(int layer, int slot, const uint8_t* key, const float* scale, int64_t n) {
    if (n > 0 && (!key || !scale)) throw std::invalid_argument("IndexerCache: null rows");
    IndexerSpan w = reserve(layer, slot, n);
    if (n == 0) return;
    std::memcpy(w.key, key, size_t(n) * w.key_row_bytes);
    std::memcpy(w.scale, scale, size_t(n) * size_t(k_heads_) * sizeof(float));
}

IndexerSpan IndexerCache::reserve(int layer, int slot, int64_t n) {
    int64_t at = s_.advance(layer, slot, n);
    return {s_.row(0, layer, slot, at), reinterpret_cast<float*>(s_.row(1, layer, slot, at)), at, n,
            key_row_bytes(), k_heads_};
}

IndexerView IndexerCache::view(int layer, int slot, TokenRange r) const {
    s_.check_range(layer, slot, r);
    return {s_.row(0, layer, slot, r.begin), reinterpret_cast<const float*>(s_.row(1, layer, slot, r.begin)),
            r.begin, r.n(), key_row_bytes(), k_heads_};
}

// ---- GdpStateStore ------------------------------------------------------------------

size_t GdpStateStore::layer_stride(const GdpShape& s) { return round_up(s.layer_bytes(), 256); }

size_t GdpStateStore::slot_stride(const GdpShape& s, int n_layers) {
    return round_up(size_t(n_layers) * layer_stride(s), kPage);
}

GdpStateStore::GdpStateStore(const Config& c)
    : n_layers_(c.n_layers), n_slots_(c.n_slots), shape_(c.shape) {
    const GdpShape& s = shape_;
    if (n_layers_ <= 0 || n_slots_ <= 0 || s.H <= 0 || s.DK <= 0 || s.DV <= 0 || s.NH <= 0 || s.KCONV < 1)
        throw std::invalid_argument("GdpStateStore: bad config");
    layer_stride_ = layer_stride(s);
    slot_stride_ = slot_stride(s, n_layers_);
    mapped_ = round_up(mul_checked(slot_stride_, size_t(n_slots_), "GdpStateStore"), page_size());
    base_ = map_anon(mapped_);  // zero-filled: every slot starts in the reset state
}

GdpStateStore::~GdpStateStore() {
    if (base_) munmap(base_, mapped_);
}

void GdpStateStore::check(int slot, int layer) const {
    if (slot < 0 || slot >= n_slots_ || layer < 0 || layer >= n_layers_)
        throw std::out_of_range("GdpStateStore: slot/layer out of range");
}

uint8_t* GdpStateStore::block(int slot, int layer) const {
    check(slot, layer);
    return base_ + offset(slot, layer);
}
float* GdpStateStore::S(int slot, int layer) const {
    return reinterpret_cast<float*>(block(slot, layer) + shape_.off_S());
}
float* GdpStateStore::conv_q(int slot, int layer) const {
    return reinterpret_cast<float*>(block(slot, layer) + shape_.off_conv_q());
}
float* GdpStateStore::conv_k(int slot, int layer) const {
    return reinterpret_cast<float*>(block(slot, layer) + shape_.off_conv_k());
}
float* GdpStateStore::conv_v(int slot, int layer) const {
    return reinterpret_cast<float*>(block(slot, layer) + shape_.off_conv_v());
}

void GdpStateStore::reset(int slot) {
    check(slot, 0);
    std::memset(base_ + size_t(slot) * slot_stride_, 0, slot_stride_);
}

void GdpStateStore::copy(int src, int dst) {
    check(src, 0);
    check(dst, 0);
    if (src == dst) return;
    std::memcpy(base_ + size_t(dst) * slot_stride_, base_ + size_t(src) * slot_stride_, slot_stride_);
}

}  // namespace nemo
