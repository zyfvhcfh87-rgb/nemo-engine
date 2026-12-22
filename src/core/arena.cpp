#include "core/arena.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_set>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace nemo {

namespace {

// ---- snapshot format v1 (little endian): 96 B header + n_entries * 16 B records ---------
constexpr size_t kSnapHeaderBytes = 96;
constexpr size_t kSnapRecordBytes = 16;
constexpr uint32_t kSnapVersion = 1;
constexpr char kSnapMagic[8] = {'N', 'E', 'M', 'O', 'A', 'W', '0', '1'};

constexpr uint64_t kFnvOffset = 14695981039346656037ull;
constexpr uint64_t kFnvPrime = 1099511628211ull;

uint64_t fnv1a_update(uint64_t h, const uint8_t* p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        h ^= uint64_t(p[i]);
        h *= kFnvPrime;
    }
    return h;
}
uint64_t fnv1a(const uint8_t* p, size_t n) { return fnv1a_update(kFnvOffset, p, n); }

void put_u16(uint8_t* p, size_t off, uint16_t v) {
    p[off] = uint8_t(v & 0xFFu);
    p[off + 1] = uint8_t((v >> 8) & 0xFFu);
}
void put_u32(uint8_t* p, size_t off, uint32_t v) {
    for (int i = 0; i < 4; ++i) p[off + size_t(i)] = uint8_t((v >> (8 * i)) & 0xFFu);
}
void put_u64(uint8_t* p, size_t off, uint64_t v) {
    for (int i = 0; i < 8; ++i) p[off + size_t(i)] = uint8_t((v >> (8 * i)) & 0xFFu);
}
uint16_t get_u16(const uint8_t* p, size_t off) {
    return uint16_t(uint16_t(p[off]) | (uint16_t(p[off + 1]) << 8));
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

uint64_t unix_us_now() {
    return uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::system_clock::now().time_since_epoch())
                        .count());
}

// mkdir -p for the parent directory of `path` (best effort; an existing dir is fine).
bool ensure_parent_dir(const std::string& path) {
    const size_t slash = path.find_last_of('/');
    if (slash == std::string::npos || slash == 0) return true;
    std::string dir = path.substr(0, slash);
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
        const ssize_t w = ::write(fd, p + done, n - done);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        done += size_t(w);
    }
    return true;
}

// Read exactly n bytes at off (loops on short reads / EINTR).
bool pread_exact(int fd, uint64_t off, uint8_t* dst, size_t n) {
    size_t done = 0;
    while (done < n) {
        const ssize_t r = ::pread(fd, dst + done, n - done, static_cast<off_t>(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += size_t(r);
    }
    return true;
}

bool write_snapshot_atomic(const std::string& path, const std::vector<uint8_t>& hdr,
                           const std::vector<uint8_t>& body, std::string* err) {
    if (!ensure_parent_dir(path)) {
        if (err) *err = "cannot create parent directory";
        return false;
    }
    const std::string tmp = path + ".tmp." + std::to_string(static_cast<long long>(::getpid()));
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) {
        if (err) *err = std::string("open tmp: ") + std::strerror(errno);
        return false;
    }
    bool ok = write_all(fd, hdr.data(), hdr.size()) && write_all(fd, body.data(), body.size());
    if (ok && ::fsync(fd) != 0) ok = false;
    if (::close(fd) != 0) ok = false;
    if (ok && ::rename(tmp.c_str(), path.c_str()) != 0) ok = false;
    if (!ok) {
        if (err) *err = std::string("write/rename: ") + std::strerror(errno);
        ::unlink(tmp.c_str());
        return false;
    }
    // Best-effort directory fsync so the rename is durable.
    const size_t slash = path.find_last_of('/');
    const std::string dir = slash == std::string::npos ? "." : path.substr(0, slash);
    const int dfd = ::open(dir.c_str(), O_RDONLY);
    if (dfd >= 0) {
        ::fsync(dfd);
        ::close(dfd);
    }
    return true;
}

}  // namespace

// ---- PreadReader ---------------------------------------------------------------

PreadReader::PreadReader(const std::string& path, bool no_cache) {
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("PreadReader: cannot open " + path);
    owns_ = true;
#ifdef F_NOCACHE
    if (no_cache) ::fcntl(fd_, F_NOCACHE, 1);
#else
    (void)no_cache;
#endif
}

PreadReader::PreadReader(int fd) : fd_(fd), owns_(false) {}

PreadReader::~PreadReader() {
    if (owns_ && fd_ >= 0) ::close(fd_);
}

bool PreadReader::read(uint64_t off, uint64_t n, uint8_t* dst) {
    uint64_t done = 0;
    while (done < n) {
        ssize_t r = ::pread(fd_, dst + done, static_cast<size_t>(n - done), static_cast<off_t>(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;  // EOF before n bytes: span outside the file
        done += static_cast<uint64_t>(r);
    }
    return true;
}

// ---- ThreadedPreadReader --------------------------------------------------------

ThreadedPreadReader::ThreadedPreadReader(const std::string& path, int n_threads, bool no_cache)
    : PreadReader(path, no_cache) {
    if (n_threads < 1) n_threads = 1;
    for (int i = 0; i < n_threads; ++i) threads_.emplace_back([this] { worker(); });
}

ThreadedPreadReader::~ThreadedPreadReader() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    for (auto& t : threads_) t.join();
}

void ThreadedPreadReader::read_async(uint64_t off, uint64_t n, uint8_t* dst, Done done) {
    read_async_prio(off, n, dst, std::move(done), IoPrio::Demand);
}

void ThreadedPreadReader::read_async_prio(uint64_t off, uint64_t n, uint8_t* dst, Done done, IoPrio prio) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        (prio == IoPrio::Demand ? q_ : pq_).push_back(Job{off, n, dst, std::move(done)});
    }
    cv_.notify_one();
}

bool ThreadedPreadReader::promote(const uint8_t* dst) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto it = pq_.begin(); it != pq_.end(); ++it)
        if (it->dst == dst) {
            q_.push_back(std::move(*it));
            pq_.erase(it);
            return true;
        }
    return false;
}

void ThreadedPreadReader::worker() {
    for (;;) {
        Job j;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return stop_ || !q_.empty() || !pq_.empty(); });
            std::deque<Job>& src = !q_.empty() ? q_ : pq_;
            if (src.empty()) return;  // stop_ and drained
            j = std::move(src.front());
            src.pop_front();
        }
        bool ok = read(j.off, j.n, j.dst);
        j.done(ok);
    }
}

// ---- policy names ------------------------------------------------------------------

const char* arena_policy_name(ArenaPolicy p) {
    return p == ArenaPolicy::Slru ? "slru" : "lru";
}

bool parse_arena_policy(const std::string& s, ArenaPolicy* out) {
    if (s == "lru") *out = ArenaPolicy::Lru;
    else if (s == "slru") *out = ArenaPolicy::Slru;
    else return false;
    return true;
}

// ---- access trace sink -------------------------------------------------------------

struct ExpertArena::TraceSink {
    FILE* f = nullptr;
    std::vector<uint8_t> buf;
    static constexpr size_t kFlushBytes = size_t(1) << 20;
    ~TraceSink() {
        flush();
        if (f) std::fclose(f);
    }
    void put(uint8_t op, uint8_t flag, int layer, uint32_t arg) {
        uint8_t r[arena_trace::kRecordBytes];
        r[0] = op;
        r[1] = flag;
        put_u16(r, 2, uint16_t(layer));
        put_u32(r, 4, arg);
        buf.insert(buf.end(), r, r + arena_trace::kRecordBytes);
        if (buf.size() >= kFlushBytes) flush();
    }
    void flush() {
        if (f && !buf.empty()) {
            (void)std::fwrite(buf.data(), 1, buf.size(), f);   // best effort (debug tool)
            std::fflush(f);
        }
        buf.clear();
    }
};

void ExpertArena::trace_locked(uint8_t op, uint8_t flag, int layer, uint32_t arg) {
    if (trace_) trace_->put(op, flag, layer, arg);
}

void ExpertArena::trace_list_locked(uint8_t op, int layer, const std::vector<int>& ids) {
    if (!trace_) return;
    trace_->put(op, 0, layer, uint32_t(ids.size()));
    for (int e : ids) trace_->put(arena_trace::Id, 0, layer, uint32_t(e));
}

void ExpertArena::flush_trace() {
    std::lock_guard<std::mutex> lk(mu_);
    if (trace_) trace_->flush();
}

// ---- ExpertArena -----------------------------------------------------------------

ExpertArena::ExpertArena(const ArenaConfig& cfg, SpanResolver resolve, std::shared_ptr<ExpertReader> reader)
    : cfg_(cfg), resolve_(std::move(resolve)), reader_(std::move(reader)) {
    uint64_t align = cfg.slot_align ? cfg.slot_align : 64;
    if (align & (align - 1)) throw std::invalid_argument("ExpertArena: slot_align must be a power of two");
    if (align < 64) align = 64;
    if (cfg.slot_bytes == 0) throw std::invalid_argument("ExpertArena: slot_bytes must be > 0");
    if (!resolve_ || !reader_) throw std::invalid_argument("ExpertArena: resolver and reader required");
    slot_bytes_ = (cfg.slot_bytes + align - 1) & ~(align - 1);
    uint64_t n_slots = cfg.budget_bytes / slot_bytes_;
    if (n_slots == 0) throw std::invalid_argument("ExpertArena: budget smaller than one slot");

    void* p = nullptr;
    // posix_memalign reserves address space; pages are committed on first write
    // (the pread into a slot), so an idle arena costs no RAM.
    if (posix_memalign(&p, static_cast<size_t>(align), static_cast<size_t>(n_slots * slot_bytes_)) != 0)
        throw std::bad_alloc();
    base_ = static_cast<uint8_t*>(p);

    slots_.resize(static_cast<size_t>(n_slots));
    free_.reserve(slots_.size());
    for (int s = static_cast<int>(slots_.size()) - 1; s >= 0; --s) free_.push_back(s);  // pop -> slot 0 first
    map_.reserve(slots_.size() * 2);
    if (cfg.policy == ArenaPolicy::Slru) {
        if (!(cfg.slru_protected > 0.0 && cfg.slru_protected < 1.0)) {
            std::free(base_);
            throw std::invalid_argument("ExpertArena: slru_protected must be in (0, 1)");
        }
        // Probation keeps at least one slot.
        prot_cap_ = std::min<size_t>(slots_.size() - 1, size_t(std::floor(cfg.slru_protected * double(slots_.size()))));
    } else if (cfg.policy != ArenaPolicy::Lru) {
        std::free(base_);
        throw std::invalid_argument("ExpertArena: unknown policy");
    }
    if (!cfg.trace_path.empty()) {
        auto t = std::make_unique<TraceSink>();
        t->f = std::fopen(cfg.trace_path.c_str(), "wb");
        if (!t->f) {
            std::free(base_);
            throw std::runtime_error("ExpertArena: cannot open trace file " + cfg.trace_path);
        }
        uint8_t h[arena_trace::kHeaderBytes] = {};
        std::memcpy(h, "NEMOAT01", 8);
        put_u32(h, 8, 1);
        put_u32(h, 12, uint32_t(slots_.size()));
        put_u64(h, 16, slot_bytes_);
        put_u32(h, 24, uint32_t(cfg.policy));
        t->buf.reserve(TraceSink::kFlushBytes + arena_trace::kRecordBytes * 8);
        t->buf.insert(t->buf.end(), h, h + arena_trace::kHeaderBytes);
        trace_ = std::move(t);
    }
}

ExpertArena::~ExpertArena() {
    wait_idle();
    trace_.reset();  // flushes
    std::free(base_);
}

void ExpertArena::wait_idle() {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return inflight_ == 0; });
}

void ExpertArena::wait_restore() {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return restore_pending_ == 0; });
}

void ExpertArena::touch_locked(int s) {
    Slot& sl = slots_[s];
    sl.use = ++use_seq_;
    std::list<int>& l = list_of(sl);
    l.splice(l.begin(), l, sl.lru);
}

void ExpertArena::use_locked(int s) {
    Slot& sl = slots_[s];
    if (cfg_.policy != ArenaPolicy::Slru || sl.seg == kProt) {
        touch_locked(s);
        return;
    }
    if (!sl.used) {  // first demand use since insertion: stays on probation (MRU)
        sl.used = true;
        touch_locked(s);
        return;
    }
    sl.use = ++use_seq_;
    prot_.splice(prot_.begin(), lru_, sl.lru);  // iterator stays valid across lists
    sl.seg = kProt;
    ++st_.seg_promotions;
    balance_locked();
}

void ExpertArena::balance_locked() {
    while (prot_.size() > prot_cap_) {
        const int d = prot_.back();
        lru_.splice(lru_.begin(), prot_, std::prev(prot_.end()));
        slots_[d].seg = kProb;  // keeps used=true: its next demand use promotes it again
        ++st_.seg_demotions;
    }
}

void ExpertArena::unlink_locked(int s) {
    Slot& sl = slots_[s];
    list_of(sl).erase(sl.lru);
}

void ExpertArena::scan_layer(int layer, const std::vector<std::pair<int, uint32_t>>& uses) {
    std::lock_guard<std::mutex> lk(mu_);
    if (trace_) {
        trace_locked(arena_trace::ScanLayer, 0, layer, uint32_t(uses.size()));
        for (const auto& [e, n] : uses)
            trace_locked(arena_trace::Id, 0, layer, uint32_t(e) | std::min<uint32_t>(n, 65535) << 16);
    }
    const std::vector<int>& ml = cfg_.moe_layers;
    const size_t n_layers = ml.size();
    const size_t cur = size_t(std::find(ml.begin(), ml.end(), layer) - ml.begin());
    scan_.clear();
    scan_head_ = 0;
    if (cur == n_layers) return;
    scan_uses_.resize(n_layers);
    std::unordered_map<int, uint32_t>& hot = scan_uses_[cur];
    for (auto& [e, n] : hot) n /= 2;
    std::unordered_set<int> member;
    for (const auto& [e, n] : uses) {
        hot[e] += std::min<uint32_t>(n, 65535);
        member.insert(e);
    }
    std::unordered_map<int, size_t> pos;
    for (size_t i = 0; i < n_layers; ++i) pos[ml[i]] = i;
    struct Rank { size_t back; uint32_t uses; uint64_t stamp; ScanCand c; };
    std::vector<Rank> r;
    r.reserve(map_.size());
    for (const auto& [key, s] : map_) {
        const int l = int(uint32_t(key >> 32)), e = int(uint32_t(key));
        const auto p = pos.find(l);
        const size_t lp = p == pos.end() ? cur : p->second;   // a layer the scan never visits: first out
        if (l == layer && member.count(e)) continue;          // needed right now
        const auto u = scan_uses_[lp].find(e);
        const bool known = p != pos.end() && u != scan_uses_[lp].end();
        const uint32_t score = known ? u->second : 0;
        const size_t back = (cur + n_layers - lp) % n_layers;
        r.push_back({back + (score >= kRecentBonus ? n_layers : 0), score, slots_[size_t(s)].use, {s, key}});
    }
    std::sort(r.begin(), r.end(), [](const Rank& a, const Rank& b) {
        return std::tie(a.back, a.uses, a.stamp) < std::tie(b.back, b.uses, b.stamp);
    });
    for (const Rank& x : r) scan_.push_back(x.c);
}

void ExpertArena::end_scan() {
    std::lock_guard<std::mutex> lk(mu_);
    trace_locked(arena_trace::ScanEnd, 0, 0, 0);
    scan_.clear();
    scan_head_ = 0;
}

int ExpertArena::scan_victim_locked(uint64_t gen_guard) {
    for (size_t i = scan_head_; i < scan_.size(); ++i) {
        const Slot& sl = slots_[size_t(scan_[i].slot)];
        if (sl.st == St::Empty || sl.key != scan_[i].key) {   // evicted since the order was built
            if (i == scan_head_) ++scan_head_;
            continue;
        }
        if (sl.st != St::Ready || sl.pins > 0 || sl.waiters > 0) continue;
        if (gen_guard != 0 && sl.gen == gen_guard) continue;
        return scan_[i].slot;
    }
    return -1;
}

int ExpertArena::victim_locked(uint64_t gen_guard) {
    if (!scan_.empty()) {
        const int s = scan_victim_locked(gen_guard);
        if (s >= 0) return s;
    }
    auto pick = [&](const std::list<int>& l) {
        for (auto it = l.rbegin(); it != l.rend(); ++it) {
            const Slot& sl = slots_[*it];
            if (sl.st != St::Ready || sl.pins > 0 || sl.waiters > 0) continue;
            if (gen_guard != 0 && sl.gen == gen_guard) continue;  // loaded by this prefetch call
            return *it;
        }
        return -1;
    };
    const int v = pick(lru_);  // Lru: the only list; Slru: probation first
    if (v >= 0 || prot_.empty()) return v;
    return pick(prot_);
}

int ExpertArena::claim_locked(uint64_t key, uint64_t nbytes, uint64_t gen_guard, bool used) {
    int s;
    if (!free_.empty()) {
        s = free_.back();
        free_.pop_back();
    } else {
        s = victim_locked(gen_guard);
        if (s < 0) return -1;
        Slot& v = slots_[s];
        note_evicted_locked(v);
        map_.erase(v.key);
        unlink_locked(s);
        ++st_.evictions;
    }
    Slot& sl = slots_[s];
    sl.key = key;
    sl.st = St::Loading;
    sl.pins = 0;
    sl.waiters = 0;
    sl.prefetched = false;
    sl.requested = false;
    sl.restoring = false;
    sl.gen = gen_guard;
    sl.use = ++use_seq_;
    sl.nbytes = nbytes;
    sl.seg = kProb;
    sl.used = used;
    lru_.push_front(s);
    sl.lru = lru_.begin();
    map_[key] = s;
    ++inflight_;
    return s;
}

void ExpertArena::note_evicted_locked(const Slot& v) {
    if (v.prefetched) ++st_.prefetch_wasted;
}

void ExpertArena::submit(int s, uint64_t key, const ExpertRange& r, IoPrio prio) {
    // Called WITHOUT the lock: the reader may complete inline.
    reader_->read_async_prio(r.off, r.n, slot_ptr(s), [this, s, key](bool ok) { complete(s, key, ok); }, prio);
}

void ExpertArena::complete(int s, uint64_t key, bool ok) {
    std::lock_guard<std::mutex> lk(mu_);
    Slot& sl = slots_[s];
    // A Loading slot is never evicted, so it still belongs to `key`.
    if (sl.restoring) {
        sl.restoring = false;
        if (ok) {
            sl.st = St::Ready;
            st_.warm_bytes += sl.nbytes;
        } else {
            ++st_.warm_failed;
            map_.erase(key);
            unlink_locked(s);
            if (sl.waiters == 0) {
                sl = Slot{};
                free_.push_back(s);
            } else {
                sl.st = St::Failed;  // the last waiter frees it
            }
        }
        if (restore_pending_ > 0) --restore_pending_;
        --inflight_;
        cv_.notify_all();
        return;
    }
    if (ok) {
        sl.st = St::Ready;
        st_.bytes_read += sl.nbytes;
    } else {
        ++st_.io_errors;
        map_.erase(key);
        unlink_locked(s);
        if (sl.waiters == 0) {
            sl = Slot{};
            free_.push_back(s);
        } else {
            sl.st = St::Failed;  // the last waiter frees it
        }
    }
    --inflight_;
    cv_.notify_all();
}

const uint8_t* ExpertArena::fetch(int layer, int expert, bool pin) {
    const uint64_t key = key_of(layer, expert);
    std::unique_lock<std::mutex> lk(mu_);
    trace_locked(arena_trace::Fetch, pin ? 1 : 0, layer, uint32_t(expert));
    int s;
    bool late_prefetch = false;
    auto it = map_.find(key);
    if (it != map_.end()) {
        s = it->second;
        Slot& sl = slots_[s];
        if (sl.requested) {  // started by request() for this very use: a miss
            ++st_.misses;
            sl.requested = false;
        } else {
            ++st_.hits;
        }
        const bool queued_prefetch = sl.prefetched && sl.st == St::Loading;
        late_prefetch = queued_prefetch;
        if (sl.prefetched) {
            ++st_.prefetch_hits;
            sl.prefetched = false;
        }
        use_locked(s);
        ++sl.waiters;  // hold across a possible wait on Loading
        if (queued_prefetch) {
            // Needed now: if the prefetch read is still queued, move it ahead of other
            // prefetches. Lock order is arena -> reader only; still, call it unlocked.
            lk.unlock();
            const bool p = reader_->promote(slot_ptr(s));
            lk.lock();
            if (p) ++st_.promoted;
        }
    } else {
        ExpertRange r;
        if (!resolve_(layer, expert, &r) || r.n > slot_bytes_) return nullptr;
        s = claim_locked(key, r.n, 0, true);
        if (s < 0) {
            ++st_.exhausted;
            return nullptr;
        }
        ++st_.misses;
        ++slots_[s].waiters;
        lk.unlock();
        submit(s, key, r, IoPrio::Demand);
        lk.lock();
    }
    if (slots_[s].st == St::Loading) {
        const auto t0 = std::chrono::steady_clock::now();
        cv_.wait(lk, [&] { return slots_[s].st != St::Loading; });
        const uint64_t us = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
        st_.wait_us += us;
        if (late_prefetch) st_.wait_prefetch_us += us;
        ++st_.wait_count;
    }
    Slot& sl = slots_[s];
    --sl.waiters;
    if (sl.st == St::Failed) {
        if (sl.waiters == 0) {
            sl = Slot{};
            free_.push_back(s);
        }
        return nullptr;
    }
    if (pin) ++sl.pins;
    return slot_ptr(s);
}

const uint8_t* ExpertArena::try_fetch(int layer, int expert) {
    const uint64_t key = key_of(layer, expert);
    std::unique_lock<std::mutex> lk(mu_);
    trace_locked(arena_trace::TryFetch, 0, layer, uint32_t(expert));
    auto it = map_.find(key);
    if (it != map_.end()) {
        Slot& sl = slots_[it->second];
        if (sl.st != St::Ready) return nullptr;  // still loading
        if (sl.requested) {
            ++st_.misses;
            sl.requested = false;
        } else {
            ++st_.hits;
        }
        if (sl.prefetched) {
            ++st_.prefetch_hits;
            sl.prefetched = false;
        }
        use_locked(it->second);
        return slot_ptr(it->second);
    }
    ExpertRange r;
    if (!resolve_(layer, expert, &r) || r.n > slot_bytes_) return nullptr;
    int s = claim_locked(key, r.n, 0, true);
    if (s < 0) {
        ++st_.exhausted;
        return nullptr;
    }
    ++st_.misses;
    lk.unlock();
    submit(s, key, r, IoPrio::Demand);
    return nullptr;
}

void ExpertArena::release(int layer, int expert) {
    std::lock_guard<std::mutex> lk(mu_);
    trace_locked(arena_trace::Release, 0, layer, uint32_t(expert));
    auto it = map_.find(key_of(layer, expert));
    if (it != map_.end() && slots_[it->second].pins > 0) --slots_[it->second].pins;
}

void ExpertArena::release_all() {
    std::lock_guard<std::mutex> lk(mu_);
    trace_locked(arena_trace::ReleaseAll, 0, 0, 0);
    for (auto& sl : slots_) sl.pins = 0;  // waiters (blocked fetches) are tracked separately
}

// ---- wave fetch ------------------------------------------------------------------------

void ExpertArena::drop_hold_locked(int s) {
    Slot& sl = slots_[s];
    if (sl.waiters > 0) --sl.waiters;
    if (sl.st == St::Failed && sl.waiters == 0) {
        sl = Slot{};
        free_.push_back(s);
    }
}

void ExpertArena::wave_begin(int layer, const std::vector<int>& ids, ExpertWave& w) {
    if (w.open) throw std::logic_error("ExpertArena::wave_begin: the previous wave is still open");
    w = ExpertWave{};
    w.layer = layer;
    struct Pending { int s; uint64_t key; ExpertRange r; };
    std::vector<Pending> todo;
    {
        std::lock_guard<std::mutex> lk(mu_);
        trace_list_locked(arena_trace::WaveBegin, layer, ids);
        ++st_.waves;
        std::vector<int> slot_of(ids.size(), -1);
        // Pass 1: hold the resident / in-flight part of the union and make it MRU, so the
        // misses claimed below (and any prefetch before wave_finish) evict something else.
        for (size_t i = 0; i < ids.size(); ++i) {
            auto it = map_.find(key_of(layer, ids[i]));
            if (it == map_.end()) continue;
            const int s = it->second;
            Slot& sl = slots_[s];
            if (sl.requested) {   // started by request() for this very use: a miss
                ++st_.misses;
                sl.requested = false;
            } else {
                ++st_.hits;
            }
            if (sl.prefetched) {
                ++st_.prefetch_hits;
                sl.prefetched = false;
            }
            use_locked(s);
            ++sl.waiters;
            slot_of[i] = s;
        }
        // Pass 2: claim a slot per miss, request order; held slots are never victims.
        for (size_t i = 0; i < ids.size(); ++i) {
            if (slot_of[i] >= 0) continue;
            const uint64_t key = key_of(layer, ids[i]);
            ExpertRange r;
            if (!resolve_(layer, ids[i], &r) || r.n > slot_bytes_) {
                w.unknown.push_back(ids[i]);
                continue;
            }
            const int s = claim_locked(key, r.n, 0, true);
            if (s < 0) {
                ++st_.exhausted;
                w.deferred.push_back(ids[i]);
                continue;
            }
            ++st_.misses;
            ++slots_[s].waiters;
            slot_of[i] = s;
            todo.push_back({s, key, r});
        }
        for (size_t i = 0; i < ids.size(); ++i)
            if (slot_of[i] >= 0) {
                w.ids.push_back(ids[i]);
                w.slots.push_back(slot_of[i]);
            }
        w.misses = todo.size();
        w.open = true;
    }
    for (const auto& p : todo) submit(p.s, p.key, p.r, IoPrio::Demand);  // every read in flight before anyone waits
}

bool ExpertArena::wave_end(ExpertWave& w, bool pin, std::vector<const uint8_t*>* ptrs) {
    if (ptrs) ptrs->clear();
    if (!w.open) return false;
    std::unique_lock<std::mutex> lk(mu_);
    trace_locked(pin ? arena_trace::WaveFinish : arena_trace::WaveAbort, 0, w.layer, 0);
    cv_.wait(lk, [&] {
        for (int s : w.slots)
            if (slots_[s].st == St::Loading) return false;
        return true;
    });
    bool ok = true;
    for (int s : w.slots) ok = ok && slots_[s].st == St::Ready;
    for (int s : w.slots) {
        if (ok && pin) {
            ++slots_[s].pins;
            if (ptrs) ptrs->push_back(slot_ptr(s));
        }
        drop_hold_locked(s);
    }
    w.open = false;
    return ok;
}

bool ExpertArena::wave_finish(ExpertWave& w, std::vector<const uint8_t*>& ptrs) {
    if (!w.open) throw std::logic_error("ExpertArena::wave_finish: no open wave");
    return wave_end(w, true, &ptrs);
}

void ExpertArena::wave_abort(ExpertWave& w) noexcept {
    try {
        wave_end(w, false, nullptr);
    } catch (...) {
        // a lock failure: nothing sensible left to do on an error path
    }
}

size_t ExpertArena::prefetch(int layer, const std::vector<int>& expert_ids) {
    struct Pending { int s; uint64_t key; ExpertRange r; };
    std::vector<Pending> todo;
    {
        std::lock_guard<std::mutex> lk(mu_);
        trace_list_locked(arena_trace::Prefetch, layer, expert_ids);
        const uint64_t gen = ++gen_;
        for (int e : expert_ids) {
            const uint64_t key = key_of(layer, e);
            auto it = map_.find(key);
            if (it != map_.end()) {
                // Already resident or in flight: make it MRU so this prefetch
                // round's own misses cannot evict it.
                ++st_.prefetch_resident;
                slots_[it->second].gen = gen;
                touch_locked(it->second);
                continue;
            }
            ExpertRange r;
            if (!resolve_(layer, e, &r) || r.n > slot_bytes_) {
                ++st_.prefetch_skipped;
                continue;
            }
            int s = claim_locked(key, r.n, gen, false);
            if (s < 0) {
                ++st_.prefetch_skipped;
                continue;
            }
            slots_[s].prefetched = true;
            ++st_.prefetch_issued;
            if (cfg_.demote_unused_prefetch) pf_keys_[layer].push_back(key);
            todo.push_back({s, key, r});
        }
    }
    for (const auto& p : todo) submit(p.s, p.key, p.r, IoPrio::Prefetch);  // async reader: returns immediately
    return todo.size();
}

size_t ExpertArena::prefetch(int layer, const std::vector<int>& expert_ids, size_t max_reads, std::vector<int>* kept) {
    struct Pending { int s; uint64_t key; ExpertRange r; };
    std::vector<Pending> todo;
    if (kept) kept->clear();
    {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<int> traced;
        if (trace_) traced.reserve(expert_ids.size());
        const uint64_t gen = ++gen_;
        for (int e : expert_ids) {
            const uint64_t key = key_of(layer, e);
            auto it = map_.find(key);
            if (it != map_.end()) {
                // Already resident or in flight: MRU, exactly as prefetch() (no read, no budget).
                ++st_.prefetch_resident;
                slots_[it->second].gen = gen;
                touch_locked(it->second);
                if (kept) kept->push_back(e);
                if (trace_) traced.push_back(e);
                continue;
            }
            if (todo.size() >= max_reads) {
                ++st_.prefetch_over_budget;   // would need a read; the budget is spent
                continue;
            }
            if (kept) kept->push_back(e);
            if (trace_) traced.push_back(e);
            ExpertRange r;
            if (!resolve_(layer, e, &r) || r.n > slot_bytes_) {
                ++st_.prefetch_skipped;
                continue;
            }
            int s = claim_locked(key, r.n, gen, false);
            if (s < 0) {
                ++st_.prefetch_skipped;
                continue;
            }
            slots_[s].prefetched = true;
            ++st_.prefetch_issued;
            if (cfg_.demote_unused_prefetch) pf_keys_[layer].push_back(key);
            todo.push_back({s, key, r});
        }
        // Trace after the walk (same lock, so the same position among the calls): the kept ids,
        // in order. Replaying them through plain prefetch() at the same capacity reproduces this
        // call: the dropped ids were non-resident and never claimed a slot.
        if (trace_) trace_list_locked(arena_trace::Prefetch, layer, traced);
    }
    // In order: the reader's prefetch FIFO reads the first (likeliest) ids first.
    for (const auto& p : todo) submit(p.s, p.key, p.r, IoPrio::Prefetch);
    return todo.size();
}

size_t ExpertArena::request(int layer, const std::vector<int>& expert_ids) {
    struct Pending { int s; uint64_t key; ExpertRange r; };
    std::vector<Pending> todo;
    std::vector<const uint8_t*> promote;
    {
        std::lock_guard<std::mutex> lk(mu_);
        trace_list_locked(arena_trace::Request, layer, expert_ids);
        const uint64_t gen = ++gen_;
        const size_t max_inflight = std::max<size_t>(1, slots_.size() / 2);
        for (int e : expert_ids) {
            const uint64_t key = key_of(layer, e);
            auto it = map_.find(key);
            if (it != map_.end()) {
                Slot& sl = slots_[it->second];
                sl.gen = gen;  // this call must not evict it
                touch_locked(it->second);
                if (sl.st == St::Loading && sl.prefetched) promote.push_back(slot_ptr(it->second));
                continue;
            }
            if (inflight_ >= max_inflight) break;  // leave room for fetch() to make progress
            ExpertRange r;
            if (!resolve_(layer, e, &r) || r.n > slot_bytes_) continue;  // fetch() reports it
            int s = claim_locked(key, r.n, gen, false);
            if (s < 0) break;
            slots_[s].requested = true;
            ++st_.demand_issued;
            todo.push_back({s, key, r});
        }
    }
    size_t np = 0;
    for (const uint8_t* p : promote) np += reader_->promote(p);
    if (np) {
        std::lock_guard<std::mutex> lk(mu_);
        st_.promoted += np;
    }
    for (const auto& p : todo) submit(p.s, p.key, p.r, IoPrio::Demand);
    return todo.size();
}

void ExpertArena::end_layer(int layer) {
    if (!cfg_.demote_unused_prefetch && !trace_) return;
    std::lock_guard<std::mutex> lk(mu_);
    trace_locked(arena_trace::EndLayer, 0, layer, 0);
    if (!cfg_.demote_unused_prefetch) return;
    auto it = pf_keys_.find(layer);
    if (it == pf_keys_.end()) return;
    for (uint64_t key : it->second) {
        auto m = map_.find(key);
        if (m == map_.end()) continue;  // already evicted (counted then)
        Slot& sl = slots_[m->second];
        if (!sl.prefetched) continue;   // fetched: a prefetch hit
        sl.prefetched = false;
        ++st_.prefetch_wasted;
        // Next victim (once Ready): the LRU / probation tail. A never-used prefetch is always
        // on probation; a protected one (restored from a crafted snapshot) leaves protected.
        lru_.splice(lru_.end(), list_of(sl), sl.lru);
        sl.seg = kProb;
    }
    it->second.clear();
}

int ExpertArena::next_moe_layer(int layer) const {
    if (cfg_.moe_layers.empty()) return layer + 1;
    for (size_t i = 0; i < cfg_.moe_layers.size(); ++i)
        if (cfg_.moe_layers[i] == layer) return i + 1 < cfg_.moe_layers.size() ? cfg_.moe_layers[i + 1] : -1;
    // `layer` is not a MoE layer (e.g. called from an attention layer): next one after it.
    for (int l : cfg_.moe_layers)
        if (l > layer) return l;
    return -1;
}

size_t ExpertArena::prefetch_next_layer(int layer, const std::vector<int>& selected_ids) {
    int next = next_moe_layer(layer);
    if (next < 0) return 0;
    return prefetch(next, selected_ids);
}

// ---- warm-start snapshot ------------------------------------------------------------------

bool ExpertArena::save_snapshot(const std::string& path, uint64_t manifest_hash, uint64_t experts_bytes,
                                std::string* err) {
    auto fail = [&](const std::string& e) {
        if (err) *err = e;
        return false;
    };
    if (path.empty()) return fail("empty snapshot path");
    if (err) err->clear();
    try {
        wait_idle();  // clean exit is idle; skip Loading
        std::vector<uint8_t> body;
        uint32_t n_slots = 0, n_entries = 0;
        uint64_t use_seq = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (inflight_ != 0) return fail("arena not idle");
            if (slots_.empty()) return fail("arena has no slots");
            if (slots_.size() > 0xFFFFFFFEull) return fail("too many slots");
            n_slots = uint32_t(slots_.size());
            body.reserve((lru_.size() + prot_.size()) * kSnapRecordBytes);
            // Body order = eviction order, LRU -> MRU: lru_ back -> front (Slru: probation),
            // then prot_ back -> front (Slru protected; empty under Lru).
            std::vector<int> order;
            order.reserve(lru_.size() + prot_.size());
            for (auto it = lru_.rbegin(); it != lru_.rend(); ++it) order.push_back(*it);
            for (auto it = prot_.rbegin(); it != prot_.rend(); ++it) order.push_back(*it);
            for (int s : order) {
                const Slot& sl = slots_[s];
                if (sl.st == St::Loading) return fail("arena not idle (loading slot)");
                const uint32_t layer = uint32_t(sl.key >> 32);
                const uint32_t expert = uint32_t(sl.key & 0xFFFFFFFFull);
                if (layer > 0xFFFFu || expert > 0xFFFFu) return fail("layer/expert exceeds u16");
                uint8_t flags = 0;
                if (sl.prefetched) flags |= 0x01;
                if (sl.requested) flags |= 0x02;
                if (sl.pins > 0) flags |= 0x04;
                uint8_t rec[kSnapRecordBytes] = {};
                put_u32(rec, 0, uint32_t(s));
                put_u16(rec, 4, uint16_t(layer));
                put_u16(rec, 6, uint16_t(expert));
                put_u32(rec, 8, uint32_t(sl.use));
                rec[12] = flags;
                if (cfg_.policy == ArenaPolicy::Slru)  // byte 13: v1-reserved, ignored by older readers
                    rec[13] = uint8_t(0x80u | (sl.seg == kProt ? 0x01u : 0u) | (sl.used ? 0x02u : 0u));
                body.insert(body.end(), rec, rec + kSnapRecordBytes);
            }
            n_entries = uint32_t(body.size() / kSnapRecordBytes);
            use_seq = use_seq_;
        }
        const uint64_t body_fnv = fnv1a(body.data(), body.size());
        std::vector<uint8_t> hdr(kSnapHeaderBytes, 0);
        std::memcpy(hdr.data(), kSnapMagic, 8);
        put_u32(hdr.data(), 8, kSnapVersion);
        put_u32(hdr.data(), 12, uint32_t(kSnapHeaderBytes));
        put_u64(hdr.data(), 16, manifest_hash);
        put_u64(hdr.data(), 24, experts_bytes);
        put_u64(hdr.data(), 32, slot_bytes_);
        put_u64(hdr.data(), 40, slot_bytes_ * uint64_t(n_slots));
        put_u32(hdr.data(), 48, n_slots);
        put_u32(hdr.data(), 52, n_entries);
        put_u64(hdr.data(), 56, unix_us_now());
        put_u64(hdr.data(), 64, body_fnv);
        put_u64(hdr.data(), 72, use_seq);
        return write_snapshot_atomic(path, hdr, body, err);
    } catch (const std::exception& e) {
        return fail(std::string("save: ") + e.what());
    } catch (...) {
        return fail("save: unknown error");
    }
}

ArenaRestoreResult ExpertArena::restore_snapshot(const std::string& path, uint64_t manifest_hash,
                                                 uint64_t experts_bytes,
                                                 std::shared_ptr<ExpertReader> warm_reader,
                                                 bool load_prefetched, int restore_pct) {
    ArenaRestoreResult res;
    const auto t0 = std::chrono::steady_clock::now();
    auto reject = [&](const std::string& e) {
        res.ok = false;
        res.error = e;
        return res;
    };
    if (restore_pct < 0 || restore_pct > 100) return reject("restore percentage outside 0..100");
    if (!warm_reader) return reject("no warm reader");
    if (path.empty()) return reject("empty snapshot path");

    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (errno == ENOENT) {
            res.missing = true;
            res.error = "missing";
        } else {
            res.error = std::string("open: ") + std::strerror(errno);
        }
        return res;
    }
    struct stat sb {};
    if (::fstat(fd, &sb) != 0 || !S_ISREG(sb.st_mode) || sb.st_size < 0) {
        ::close(fd);
        return reject("not a regular file");
    }
    const uint64_t fsize = uint64_t(sb.st_size);
    if (fsize < kSnapHeaderBytes) {
        ::close(fd);
        return reject("truncated header");
    }
    uint8_t hdr[kSnapHeaderBytes];
    if (!pread_exact(fd, 0, hdr, kSnapHeaderBytes)) {
        ::close(fd);
        return reject("cannot read header");
    }
    auto reject_open = [&](const std::string& e) {
        ::close(fd);
        return reject(e);
    };
    if (std::memcmp(hdr, kSnapMagic, 8) != 0) return reject_open("bad magic");
    if (get_u32(hdr, 8) != kSnapVersion) return reject_open("bad version");
    if (get_u32(hdr, 12) != uint32_t(kSnapHeaderBytes)) return reject_open("bad header_bytes");
    const uint64_t h_manifest = get_u64(hdr, 16);
    const uint64_t h_experts = get_u64(hdr, 24);
    const uint64_t h_slot = get_u64(hdr, 32);
    const uint64_t h_cap = get_u64(hdr, 40);
    const uint32_t h_n_slots = get_u32(hdr, 48);
    const uint32_t h_n_entries = get_u32(hdr, 52);
    const uint64_t created_us = get_u64(hdr, 56);
    const uint64_t h_body_fnv = get_u64(hdr, 64);
    const uint64_t h_use_seq = get_u64(hdr, 72);
    if (h_manifest != manifest_hash) return reject_open("manifest hash mismatch");
    if (h_experts != experts_bytes) return reject_open("experts_bytes mismatch");
    if (h_slot != slot_bytes_) return reject_open("slot_bytes mismatch");
    if (h_n_slots == 0) return reject_open("n_slots == 0");
    if (h_slot > 0 && uint64_t(h_n_slots) > UINT64_MAX / h_slot) return reject_open("capacity overflow");
    if (h_cap != h_slot * uint64_t(h_n_slots)) return reject_open("capacity_bytes mismatch");
    if (h_n_entries > h_n_slots) return reject_open("n_entries > n_slots");
    if (h_n_entries > (1u << 20)) return reject_open("n_entries implausible");
    const uint64_t expect = kSnapHeaderBytes + uint64_t(kSnapRecordBytes) * uint64_t(h_n_entries);
    if (fsize != expect) return reject_open("size mismatch (truncated or trailing bytes)");
    std::vector<uint8_t> body(size_t(kSnapRecordBytes) * h_n_entries);
    if (!body.empty() && !pread_exact(fd, kSnapHeaderBytes, body.data(), body.size())) {
        return reject_open("cannot read body");
    }
    ::close(fd);
    if (fnv1a(body.data(), body.size()) != h_body_fnv) return reject("body fnv mismatch");

    struct Rec {
        uint32_t slot;
        uint16_t layer, expert;
        uint32_t use;
        uint8_t flags;
        uint8_t seg;  // byte 13 (see save_snapshot)
        ExpertRange range;
    };
    std::vector<Rec> recs(static_cast<size_t>(h_n_entries));
    std::unordered_set<uint32_t> seen_slots;
    std::unordered_set<uint64_t> seen_keys;
    seen_slots.reserve(size_t(h_n_entries) * 2 + 1);
    seen_keys.reserve(size_t(h_n_entries) * 2 + 1);
    try {
        for (size_t i = 0; i < recs.size(); ++i) {
            const uint8_t* rp = body.data() + i * kSnapRecordBytes;
            Rec& rec = recs[i];
            rec.slot = get_u32(rp, 0);
            rec.layer = get_u16(rp, 4);
            rec.expert = get_u16(rp, 6);
            rec.use = get_u32(rp, 8);
            rec.flags = rp[12];
            rec.seg = rp[13];
            if (rec.slot >= h_n_slots) return reject("record slot out of range");
            if ((rec.flags & 0x07u) != rec.flags) return reject("unknown flag bits");
            if (!seen_slots.insert(rec.slot).second) return reject("duplicate slot");
            const uint64_t key = key_of(int(rec.layer), int(rec.expert));
            if (!seen_keys.insert(key).second) return reject("duplicate key");
            ExpertRange r;
            if (!resolve_(int(rec.layer), int(rec.expert), &r) || r.n > slot_bytes_)
                return reject("record does not resolve");
            rec.range = r;
        }
    } catch (const std::exception& e) {
        return reject(std::string("record validation: ") + e.what());
    }

    // Validate even the discarded records above. The saved eviction order is cold to
    // hot (SLRU probation then protected). Select its tail without resizing the arena.
    const uint64_t wanted = uint64_t(h_n_entries) * uint64_t(restore_pct) / 100;
    const uint32_t m = uint32_t(std::min<uint64_t>(wanted, slots_.size()));

    struct Job {
        int s;
        uint64_t key;
        ExpertRange r;
    };
    std::vector<Job> jobs;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (inflight_ != 0 || !map_.empty() || !lru_.empty() || !prot_.empty()) return reject("arena not empty");
        // Capacity: keep the MRU m records (body tail), LRU-truncated on a smaller arena.
        std::vector<uint8_t> occupied(slots_.size(), 0);
        std::vector<int> target(size_t(m), -1);
        for (uint32_t j = 0; j < m; ++j) {
            const Rec& rec = recs[size_t(h_n_entries - m + j)];
            int s = -1;
            if (rec.slot < occupied.size() && !occupied[rec.slot]) {
                s = int(rec.slot);
            } else {
                for (size_t k = 0; k < occupied.size(); ++k)
                    if (!occupied[k]) {
                        s = int(k);
                        break;
                    }
            }
            if (s < 0) return reject("no free slot for restored record");
            occupied[size_t(s)] = 1;
            target[size_t(j)] = s;
        }
        lru_.clear();
        prot_.clear();
        map_.clear();
        free_.clear();
        use_seq_ = std::max(use_seq_, h_use_seq);
        jobs.reserve(size_t(m));
        for (uint32_t j = 0; j < m; ++j) {
            const Rec& rec = recs[size_t(h_n_entries - m + j)];  // LRU -> MRU
            const int s = target[size_t(j)];
            Slot& sl = slots_[size_t(s)];
            sl = Slot{};
            sl.key = key_of(int(rec.layer), int(rec.expert));
            sl.st = St::Loading;
            sl.pins = 0;
            sl.waiters = 0;
            sl.prefetched = load_prefetched && (rec.flags & 0x01u) != 0;
            sl.requested = false;
            sl.restoring = true;
            sl.gen = 0;
            sl.use = rec.use;
            sl.nbytes = rec.range.n;
            sl.seg = kProb;
            sl.used = false;
            if (cfg_.policy == ArenaPolicy::Slru) {
                if (rec.seg & 0x80u) {  // saved under Slru: same segment / promotion state
                    sl.seg = (rec.seg & 0x01u) ? kProt : kProb;
                    sl.used = (rec.seg & 0x02u) != 0;
                } else {                // legacy / Lru snapshot: probation; used unless prefetched-only
                    sl.used = (rec.flags & 0x01u) == 0;
                }
            }
            std::list<int>& l = list_of(sl);
            l.push_front(s);
            sl.lru = l.begin();
            map_[sl.key] = s;
            ++inflight_;
            ++restore_pending_;
            jobs.push_back({s, sl.key, rec.range});
            ++res.entries;
            res.bytes += rec.range.n;
        }
        for (int k = int(slots_.size()) - 1; k >= 0; --k)
            if (!occupied[size_t(k)]) free_.push_back(k);
        if (cfg_.policy == ArenaPolicy::Slru) {
            const uint64_t d0 = st_.seg_demotions;
            balance_locked();  // a smaller arena: protected LRU overflow -> probation
            st_.seg_demotions = d0;  // restore bookkeeping, not a runtime demotion
        }
        st_.warm_restored += res.entries;
        res.ok = true;
        res.created_us = created_us;
    }

    // Submit MRU-first (so the 8 IO threads start with the hottest entries).
    for (auto it = jobs.rbegin(); it != jobs.rend(); ++it) {
        const int s = it->s;
        const uint64_t key = it->key;
        const uint64_t off = it->r.off;
        const uint64_t n = it->r.n;
        warm_reader->read_async_prio(off, n, slot_ptr(s),
                                     [this, s, key](bool ok) { complete(s, key, ok); }, IoPrio::Prefetch);
    }
    const uint64_t us = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                                     std::chrono::steady_clock::now() - t0)
                                     .count());
    {
        std::lock_guard<std::mutex> lk(mu_);
        st_.warm_us += us;
    }
    return res;
}

bool ExpertArena::resident(int layer, int expert) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = map_.find(key_of(layer, expert));
    return it != map_.end() && slots_[it->second].st == St::Ready;
}

bool ExpertArena::present(int layer, int expert) const {
    std::lock_guard<std::mutex> lk(mu_);
    return map_.count(key_of(layer, expert)) != 0;
}

bool ExpertArena::loading(int layer, int expert) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = map_.find(key_of(layer, expert));
    return it != map_.end() && slots_[it->second].st == St::Loading;
}

size_t ExpertArena::used_slots() const {
    std::lock_guard<std::mutex> lk(mu_);
    return slots_.size() - free_.size();
}

size_t ExpertArena::pinned_slots() const {
    std::lock_guard<std::mutex> lk(mu_);
    size_t n = 0;
    for (const Slot& s : slots_) n += s.pins > 0;
    return n;
}

ArenaStats ExpertArena::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return st_;
}

std::vector<std::pair<int, int>> ExpertArena::lru_order() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<std::pair<int, int>> out;
    out.reserve(lru_.size() + prot_.size());
    auto put = [&](int s) {
        const uint64_t k = slots_[s].key;
        out.emplace_back(static_cast<int>(k >> 32), static_cast<int>(static_cast<uint32_t>(k)));
    };
    for (auto it = lru_.rbegin(); it != lru_.rend(); ++it) put(*it);
    for (auto it = prot_.rbegin(); it != prot_.rend(); ++it) put(*it);
    return out;
}

int ExpertArena::segment(int layer, int expert) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = map_.find(key_of(layer, expert));
    if (it == map_.end()) return -1;
    return slots_[it->second].seg == kProt ? 1 : 0;
}

size_t ExpertArena::protected_slots() const {
    std::lock_guard<std::mutex> lk(mu_);
    return prot_.size();
}

std::string ExpertArena::check_invariants() const {
    std::lock_guard<std::mutex> lk(mu_);
    if (free_.size() + lru_.size() + prot_.size() != slots_.size()) return "free + lru + protected != slots";
    if (cfg_.policy != ArenaPolicy::Slru && !prot_.empty()) return "protected segment used under Lru";
    if (prot_.size() > prot_cap_ && cfg_.policy == ArenaPolicy::Slru) return "protected over cap";
    std::vector<int> seen(slots_.size(), 0);
    for (int s : free_) {
        if (seen[s]++) return "slot twice in free/lru";
        if (slots_[s].st != St::Empty) return "free slot not Empty";
    }
    size_t loading = 0;
    for (int s : prot_) {
        if (seen[s]++) return "slot twice in free/lru/protected";
        if (slots_[s].seg != kProt) return "protected-list slot not marked protected";
    }
    for (int s : lru_)
        if (slots_[s].seg != kProb) return "lru-list slot marked protected";
    auto mapped = [&](int s) -> const char* {
        const Slot& sl = slots_[s];
        if (sl.st != St::Ready && sl.st != St::Loading) return "lru slot not Ready/Loading";
        if (sl.restoring && sl.st != St::Loading) return "restoring slot not Loading";
        auto it = map_.find(sl.key);
        if (it == map_.end() || it->second != s) return "lru slot missing from map";
        if (sl.st == St::Loading) ++loading;
        return nullptr;
    };
    for (int s : lru_) {
        if (seen[s]++) return "slot twice in free/lru";
        if (const char* e = mapped(s)) return e;
    }
    for (int s : prot_)
        if (const char* e = mapped(s)) return e;
    if (map_.size() != lru_.size() + prot_.size()) return "map size != lru size";
    for (const Slot& sl : slots_)
        if (sl.pins < 0 || sl.waiters < 0) return "negative pin/waiter count";
    if (loading != inflight_) return "Loading slots != in-flight reads";
    if (restore_pending_ > inflight_) return "restore_pending > in-flight reads";
    for (int s : free_) {
        if (slots_[s].prefetched || slots_[s].requested || slots_[s].restoring || slots_[s].used ||
            slots_[s].seg != kProb)
            return "free slot carries prefetched/requested/restoring/used/protected";
        if (slots_[s].st != St::Empty) return "free slot not Empty";
    }
    return "";
}

}  // namespace nemo
