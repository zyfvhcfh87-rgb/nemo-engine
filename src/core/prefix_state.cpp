#include "core/prefix_state.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace nemo {

static_assert(sizeof(float) == 4 && sizeof(int32_t) == 4, "prefix state: 32-bit float / int");
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "prefix state v1 is little-endian; the raw regions are written in host order"
#endif

namespace {

constexpr char kMagic[8] = {'N', 'E', 'M', 'O', 'P', 'X', '0', '1'};
constexpr uint64_t kFnvOffset = 14695981039346656037ull;
constexpr uint64_t kFnvPrime = 1099511628211ull;
constexpr size_t kIoChunk = size_t(8) << 20;   // read / write / hash granularity

using Clock = std::chrono::steady_clock;
double us_since(Clock::time_point t) { return std::chrono::duration<double, std::micro>(Clock::now() - t).count(); }

void put_u32(uint8_t* p, size_t off, uint32_t v) {
    for (int i = 0; i < 4; ++i) p[off + size_t(i)] = uint8_t((v >> (8 * i)) & 0xFFu);
}
void put_u64(uint8_t* p, size_t off, uint64_t v) {
    for (int i = 0; i < 8; ++i) p[off + size_t(i)] = uint8_t((v >> (8 * i)) & 0xFFu);
}
uint32_t get_u32(const uint8_t* p, size_t off) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= uint32_t(p[off + size_t(i)]) << (8 * i);
    return v;
}
uint64_t get_u64(const uint8_t* p, size_t off) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= uint64_t(p[off + size_t(i)]) << (8 * i);
    return v;
}
uint64_t pad8(uint64_t n) { return (n + 7) & ~uint64_t(7); }

uint64_t unix_us_now() {
    return uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::system_clock::now().time_since_epoch())
                        .count());
}

bool ensure_parent_dir(const std::string& path) {
    const size_t slash = path.find_last_of('/');
    if (slash == std::string::npos || slash == 0) return true;
    const std::string dir = path.substr(0, slash);
    for (size_t i = 1; i <= dir.size(); ++i) {
        if (i != dir.size() && dir[i] != '/') continue;
        const std::string part = dir.substr(0, i);
        if (::mkdir(part.c_str(), 0700) != 0 && errno != EEXIST) return false;
    }
    return true;
}

bool write_all(int fd, const uint8_t* p, size_t n) {
    size_t done = 0;
    while (done < n) {
        const ssize_t w = ::write(fd, p + done, std::min(n - done, kIoChunk));
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        done += size_t(w);
    }
    return true;
}

bool pread_exact(int fd, uint64_t off, uint8_t* dst, size_t n) {
    size_t done = 0;
    while (done < n) {
        const ssize_t r = ::pread(fd, dst + done, std::min(n - done, kIoChunk), static_cast<off_t>(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += size_t(r);
    }
    return true;
}

// Checked u64 arithmetic for the size computations.
bool add_ok(uint64_t a, uint64_t b, uint64_t* out) {
    if (a > UINT64_MAX - b) return false;
    *out = a + b;
    return true;
}

// Meta block size (padded parts) from the header counts; false on overflow.
bool meta_bytes_of(uint32_t config_bytes, uint32_t n_regions, int64_t n_tokens, bool snap, uint32_t vocab,
                   uint64_t aux_bytes, uint64_t* out) {
    uint64_t t = pad8(config_bytes) + uint64_t(n_regions) * 8 + pad8(uint64_t(n_tokens) * 4);
    if (snap) t += pad8(uint64_t(vocab) * 4);
    return add_ok(t, pad8(aux_bytes), out);
}

void append_padded(std::vector<uint8_t>& b, const void* p, size_t n) {
    const uint8_t* s = static_cast<const uint8_t*>(p);
    b.insert(b.end(), s, s + n);
    b.resize(size_t(pad8(b.size())), 0);
}

}  // namespace

// ---- hashing ---------------------------------------------------------------------------
uint64_t fnv1a64(const uint8_t* p, size_t n, uint64_t h) {
    for (size_t i = 0; i < n; ++i) {
        h ^= uint64_t(p[i]);
        h *= kFnvPrime;
    }
    return h;
}

PrefixHasher::PrefixHasher() {
    for (int i = 0; i < 4; ++i) lane_[i] = kFnvOffset ^ uint64_t(i + 1);
}

void PrefixHasher::block(const uint8_t* p) {
    for (int i = 0; i < 4; ++i) {
        uint64_t w;
        std::memcpy(&w, p + 8 * i, 8);   // little-endian host (static_assert above)
        lane_[i] = (lane_[i] ^ w) * kFnvPrime;
    }
}

void PrefixHasher::update(const uint8_t* p, size_t n) {
    total_ += n;
    if (nbuf_ > 0) {
        const size_t take = std::min(n, sizeof buf_ - nbuf_);
        std::memcpy(buf_ + nbuf_, p, take);
        nbuf_ += take;
        p += take;
        n -= take;
        if (nbuf_ < sizeof buf_) return;
        block(buf_);
        nbuf_ = 0;
    }
    while (n >= 32) {
        block(p);
        p += 32;
        n -= 32;
    }
    if (n > 0) {
        std::memcpy(buf_, p, n);
        nbuf_ = n;
    }
}

uint64_t PrefixHasher::digest() const {
    uint64_t l[4] = {lane_[0], lane_[1], lane_[2], lane_[3]};
    l[0] = fnv1a64(buf_, nbuf_, l[0]);   // the < 32-byte tail
    uint8_t fin[40];
    for (int i = 0; i < 4; ++i) put_u64(fin, size_t(8 * i), l[i]);
    put_u64(fin, 32, total_);
    return fnv1a64(fin, sizeof fin);
}

uint64_t prefix_hash(const uint8_t* p, size_t n) {
    PrefixHasher h;
    h.update(p, n);
    return h.digest();
}

// ---- write -----------------------------------------------------------------------------
bool write_prefix_state(const std::string& path, PrefixStateMeta meta, const std::vector<ByteRegion>& regions,
                        std::string* err, PrefixIoStats* st) {
    const Clock::time_point t0 = Clock::now();
    auto fail = [&](const std::string& m) {
        if (err) *err = m;
        return false;
    };
    if (path.empty()) return fail("empty path");
    const bool snap = meta.snap_len > 0;
    if (meta.config.size() > kPrefixMaxConfigBytes) return fail("config descriptor too long");
    if (regions.size() > kPrefixMaxRegions) return fail("too many regions");
    if (meta.aux.size() > kPrefixMaxAuxBytes) return fail("aux blob too large");
    if (meta.vocab == 0 || meta.vocab > kPrefixMaxVocab || meta.dim == 0 || meta.dim > kPrefixMaxDim)
        return fail("vocab / dim out of range");
    if (meta.n_tokens() <= 0 || meta.n_tokens() > kPrefixMaxTokens || meta.n_tokens() > meta.capacity)
        return fail("token count out of range");
    if (meta.snap_len < 0 || meta.snap_len > meta.n_tokens() || meta.mtp_len < 0 || meta.mtp_len > meta.n_tokens())
        return fail("snapshot / mtp length out of range");
    if (snap ? meta.snap_logits.size() != size_t(meta.vocab) : !meta.snap_logits.empty())
        return fail("snapshot logits do not match vocab");
    meta.region_bytes.clear();
    uint64_t state_bytes = 0;
    for (const ByteRegion& r : regions) {
        if (r.n > 0 && !r.p) return fail("null region");
        meta.region_bytes.push_back(uint64_t(r.n));
        if (!add_ok(state_bytes, r.n, &state_bytes)) return fail("state size overflow");
    }
    if (meta.created_unix_us == 0) meta.created_unix_us = unix_us_now();

    // meta block
    std::vector<uint8_t> mb;
    append_padded(mb, meta.config.data(), meta.config.size());
    for (uint64_t b : meta.region_bytes) {
        uint8_t w[8];
        put_u64(w, 0, b);
        mb.insert(mb.end(), w, w + 8);
    }
    append_padded(mb, meta.ids.data(), meta.ids.size() * 4);
    if (snap) append_padded(mb, meta.snap_logits.data(), meta.snap_logits.size() * 4);
    append_padded(mb, meta.aux.data(), meta.aux.size());
    uint64_t expect_meta = 0;
    meta_bytes_of(uint32_t(meta.config.size()), uint32_t(regions.size()), meta.n_tokens(), snap, meta.vocab,
                  meta.aux.size(), &expect_meta);
    if (expect_meta != mb.size()) return fail("internal: meta size");

    // state hash first (one pass over the live regions; the write below is a second pass)
    const Clock::time_point th = Clock::now();
    PrefixHasher hs;
    for (const ByteRegion& r : regions)
        for (size_t o = 0; o < r.n; o += kIoChunk) hs.update(r.p + o, std::min(kIoChunk, r.n - o));
    double hash_us = us_since(th);

    uint64_t total = 0;
    if (!add_ok(kPrefixHeaderBytes, mb.size(), &total) || !add_ok(total, state_bytes, &total)) return fail("file size overflow");

    uint8_t h[kPrefixHeaderBytes] = {};
    std::memcpy(h, kMagic, 8);
    put_u32(h, 8, kPrefixStateVersion);
    put_u32(h, 12, uint32_t(kPrefixHeaderBytes));
    put_u64(h, 16, meta.manifest_hash);
    put_u64(h, 24, meta.created_unix_us);
    put_u32(h, 32, meta.slot);
    put_u32(h, 36, snap ? 1u : 0u);
    put_u64(h, 40, uint64_t(meta.capacity));
    put_u64(h, 48, uint64_t(meta.n_tokens()));
    put_u64(h, 56, uint64_t(meta.snap_len));
    put_u64(h, 64, uint64_t(meta.mtp_len));
    put_u32(h, 72, meta.vocab);
    put_u32(h, 76, meta.dim);
    put_u32(h, 80, uint32_t(meta.config.size()));
    put_u32(h, 84, uint32_t(regions.size()));
    put_u64(h, 88, uint64_t(meta.aux.size()));
    put_u64(h, 96, fnv1a64(mb.data(), mb.size()));
    put_u64(h, 104, hs.digest());
    put_u64(h, 112, total);
    put_u64(h, 120, fnv1a64(h, 120));

    if (!ensure_parent_dir(path)) return fail("cannot create parent directory: " + std::string(std::strerror(errno)));
    const std::string tmp = path + ".tmp." + std::to_string(static_cast<long long>(::getpid()));
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return fail("open tmp: " + std::string(std::strerror(errno)));
#ifdef F_NOCACHE
    (void)::fcntl(fd, F_NOCACHE, 1);   // ~0.5 GB at 100K tokens: keep it out of the page cache
#endif
    bool ok = write_all(fd, h, sizeof h) && write_all(fd, mb.data(), mb.size());
    for (size_t i = 0; ok && i < regions.size(); ++i) ok = write_all(fd, regions[i].p, regions[i].n);
    int saved_errno = ok ? 0 : errno;
    if (ok && ::fsync(fd) != 0) {
        ok = false;
        saved_errno = errno;
    }
    if (::close(fd) != 0 && ok) {
        ok = false;
        saved_errno = errno;
    }
    if (ok && ::rename(tmp.c_str(), path.c_str()) != 0) {
        ok = false;
        saved_errno = errno;
    }
    if (!ok) {
        ::unlink(tmp.c_str());
        return fail("write/rename: " + std::string(std::strerror(saved_errno)));
    }
    const size_t slash = path.find_last_of('/');
    const std::string dir = slash == std::string::npos ? "." : slash == 0 ? "/" : path.substr(0, slash);
    const int dfd = ::open(dir.c_str(), O_RDONLY);
    if (dfd >= 0) {
        ::fsync(dfd);
        ::close(dfd);
    }
    if (st) {
        st->bytes = total;
        st->state_bytes = state_bytes;
        st->hash_us = hash_us;
        st->us = us_since(t0);
    }
    return true;
}

// ---- read ------------------------------------------------------------------------------
PrefixStateReader::~PrefixStateReader() {
    if (fd_ >= 0) ::close(fd_);
}

bool PrefixStateReader::open(const std::string& path, std::string* err) {
    auto fail = [&](const std::string& m) {
        if (err) *err = m;
        return false;
    };
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
    missing_ = false;
    meta_ = PrefixStateMeta{};
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        missing_ = errno == ENOENT;
        return fail(missing_ ? "missing" : "open: " + std::string(std::strerror(errno)));
    }
#ifdef F_NOCACHE
    (void)::fcntl(fd_, F_NOCACHE, 1);
#endif
    struct stat sb {};
    if (::fstat(fd_, &sb) != 0 || !S_ISREG(sb.st_mode)) return fail("not a regular file");
    file_bytes_ = uint64_t(sb.st_size);
    if (file_bytes_ < kPrefixHeaderBytes) return fail("truncated header");
    uint8_t h[kPrefixHeaderBytes];
    if (!pread_exact(fd_, 0, h, sizeof h)) return fail("read header");
    if (std::memcmp(h, kMagic, 8) != 0) return fail("bad magic");
    if (get_u32(h, 8) != kPrefixStateVersion) return fail("unsupported version " + std::to_string(get_u32(h, 8)));
    if (get_u32(h, 12) != kPrefixHeaderBytes) return fail("bad header size");
    if (get_u64(h, 120) != fnv1a64(h, 120)) return fail("header hash mismatch");
    const uint32_t flags = get_u32(h, 36);
    if (flags & ~1u) return fail("unknown flags");
    const bool snap = (flags & 1u) != 0;
    const int64_t capacity = int64_t(get_u64(h, 40)), n_tokens = int64_t(get_u64(h, 48));
    const int64_t snap_len = int64_t(get_u64(h, 56)), mtp_len = int64_t(get_u64(h, 64));
    const uint32_t vocab = get_u32(h, 72), dim = get_u32(h, 76), config_bytes = get_u32(h, 80), n_regions = get_u32(h, 84);
    const uint64_t aux_bytes = get_u64(h, 88), meta_hash = get_u64(h, 96), total = get_u64(h, 112);
    if (capacity <= 0 || capacity > kPrefixMaxTokens * 64) return fail("capacity out of range");
    if (n_tokens <= 0 || n_tokens > kPrefixMaxTokens || n_tokens > capacity) return fail("token count out of range");
    if (snap_len < 0 || snap_len > n_tokens || snap != (snap_len > 0)) return fail("snapshot length out of range");
    if (mtp_len < 0 || mtp_len > n_tokens) return fail("mtp length out of range");
    if (vocab == 0 || vocab > kPrefixMaxVocab || dim == 0 || dim > kPrefixMaxDim) return fail("vocab / dim out of range");
    if (config_bytes > kPrefixMaxConfigBytes || n_regions > kPrefixMaxRegions || aux_bytes > kPrefixMaxAuxBytes)
        return fail("meta counts out of range");
    uint64_t mbytes = 0;
    if (!meta_bytes_of(config_bytes, n_regions, n_tokens, snap, vocab, aux_bytes, &mbytes)) return fail("meta size overflow");
    if (total != file_bytes_) return fail("file size " + std::to_string(file_bytes_) + " != header total " + std::to_string(total));
    if (mbytes > total - kPrefixHeaderBytes) return fail("truncated meta");
    // meta (bounded above: <= 64 KiB + 32 KiB + 64 MiB ids + 64 MiB logits + 64 MiB aux)
    std::vector<uint8_t> mb(static_cast<size_t>(mbytes));
    if (!pread_exact(fd_, kPrefixHeaderBytes, mb.data(), mb.size())) return fail("read meta");
    if (fnv1a64(mb.data(), mb.size()) != meta_hash) return fail("meta hash mismatch");
    size_t o = 0;
    meta_.config.assign(reinterpret_cast<const char*>(mb.data()), config_bytes);
    o += size_t(pad8(config_bytes));
    uint64_t state = 0;
    for (uint32_t i = 0; i < n_regions; ++i, o += 8) {
        const uint64_t b = get_u64(mb.data(), o);
        meta_.region_bytes.push_back(b);
        if (!add_ok(state, b, &state)) return fail("region size overflow");
    }
    meta_.ids.resize(size_t(n_tokens));
    std::memcpy(meta_.ids.data(), mb.data() + o, size_t(n_tokens) * 4);
    o += size_t(pad8(uint64_t(n_tokens) * 4));
    if (snap) {
        meta_.snap_logits.resize(vocab);
        std::memcpy(meta_.snap_logits.data(), mb.data() + o, size_t(vocab) * 4);
        o += size_t(pad8(uint64_t(vocab) * 4));
    }
    meta_.aux.assign(reinterpret_cast<const char*>(mb.data()) + o, size_t(aux_bytes));
    uint64_t expect = 0;
    if (!add_ok(kPrefixHeaderBytes + mbytes, state, &expect) || expect != total) return fail("state size != file size");
    meta_.manifest_hash = get_u64(h, 16);
    meta_.created_unix_us = get_u64(h, 24);
    meta_.slot = get_u32(h, 32);
    meta_.capacity = capacity;
    meta_.snap_len = snap_len;
    meta_.mtp_len = mtp_len;
    meta_.vocab = vocab;
    meta_.dim = dim;
    state_off_ = kPrefixHeaderBytes + mbytes;
    state_bytes_ = state;
    state_hash_ = get_u64(h, 104);
    return true;
}

bool PrefixStateReader::read_state(const std::vector<ByteRegion>& dst, std::string* err, PrefixIoStats* st) {
    const Clock::time_point t0 = Clock::now();
    auto fail = [&](const std::string& m) {
        if (err) *err = m;
        return false;
    };
    if (fd_ < 0) return fail("not open");
    if (dst.size() != meta_.region_bytes.size()) return fail("region count mismatch");
    for (size_t i = 0; i < dst.size(); ++i) {
        if (uint64_t(dst[i].n) != meta_.region_bytes[i]) return fail("region " + std::to_string(i) + " size mismatch");
        if (dst[i].n > 0 && !dst[i].p) return fail("null region");
    }
    PrefixHasher hs;
    double hash_us = 0;
    uint64_t off = state_off_;
    for (const ByteRegion& r : dst) {
        for (size_t o = 0; o < r.n; o += kIoChunk) {
            const size_t n = std::min(kIoChunk, r.n - o);
            if (!pread_exact(fd_, off, r.p + o, n)) return fail("read state: truncated or io error");
            const Clock::time_point th = Clock::now();
            hs.update(r.p + o, n);
            hash_us += us_since(th);
            off += n;
        }
    }
    if (hs.digest() != state_hash_) return fail("state hash mismatch");
    if (st) {
        st->bytes = file_bytes_;
        st->state_bytes = state_bytes_;
        st->hash_us = hash_us;
        st->us = us_since(t0);
    }
    return true;
}

bool remove_prefix_state(const std::string& path) { return !path.empty() && ::unlink(path.c_str()) == 0; }

int remove_prefix_temps(const std::string& path) {
    if (path.empty()) return 0;
    const size_t slash = path.find_last_of('/');
    const std::string dir = slash == std::string::npos ? "." : slash == 0 ? "/" : path.substr(0, slash);
    const std::string stem = (slash == std::string::npos ? path : path.substr(slash + 1)) + ".tmp.";
    DIR* d = ::opendir(dir.c_str());
    if (!d) return 0;
    std::vector<std::string> victims;
    while (const dirent* e = ::readdir(d))
        if (std::strncmp(e->d_name, stem.c_str(), stem.size()) == 0) victims.emplace_back(e->d_name);
    ::closedir(d);
    int n = 0;
    for (const std::string& v : victims) n += ::unlink((dir + "/" + v).c_str()) == 0 ? 1 : 0;
    return n;
}

}  // namespace nemo
