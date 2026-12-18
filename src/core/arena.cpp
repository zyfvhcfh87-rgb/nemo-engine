#include "core/arena.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <stdexcept>

#include <fcntl.h>
#include <unistd.h>

namespace nemo {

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
}

ExpertArena::~ExpertArena() {
    wait_idle();
    std::free(base_);
}

void ExpertArena::wait_idle() {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return inflight_ == 0; });
}

void ExpertArena::touch_locked(int s) {
    lru_.splice(lru_.begin(), lru_, slots_[s].lru);
}

int ExpertArena::victim_locked(uint64_t gen_guard) {
    for (auto it = lru_.rbegin(); it != lru_.rend(); ++it) {
        const Slot& sl = slots_[*it];
        if (sl.st != St::Ready || sl.pins > 0 || sl.waiters > 0) continue;
        if (gen_guard != 0 && sl.gen == gen_guard) continue;  // loaded by this prefetch call
        return *it;
    }
    return -1;
}

int ExpertArena::claim_locked(uint64_t key, uint64_t nbytes, uint64_t gen_guard) {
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
        lru_.erase(v.lru);
        ++st_.evictions;
    }
    Slot& sl = slots_[s];
    sl.key = key;
    sl.st = St::Loading;
    sl.pins = 0;
    sl.waiters = 0;
    sl.prefetched = false;
    sl.requested = false;
    sl.gen = gen_guard;
    sl.nbytes = nbytes;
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
    if (ok) {
        sl.st = St::Ready;
        st_.bytes_read += sl.nbytes;
    } else {
        ++st_.io_errors;
        map_.erase(key);
        lru_.erase(sl.lru);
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
        touch_locked(s);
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
        s = claim_locked(key, r.n, 0);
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
        touch_locked(it->second);
        return slot_ptr(it->second);
    }
    ExpertRange r;
    if (!resolve_(layer, expert, &r) || r.n > slot_bytes_) return nullptr;
    int s = claim_locked(key, r.n, 0);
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
    auto it = map_.find(key_of(layer, expert));
    if (it != map_.end() && slots_[it->second].pins > 0) --slots_[it->second].pins;
}

void ExpertArena::release_all() {
    std::lock_guard<std::mutex> lk(mu_);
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
        ++st_.waves;
        std::vector<int> slot_of(ids.size(), -1);
        // Pass 1: hold the resident / in-flight part of the union and make it MRU, so the
        // misses claimed below (and any prefetch before wave_finish) evict something else.
        for (size_t i = 0; i < ids.size(); ++i) {
            auto it = map_.find(key_of(layer, ids[i]));
            if (it == map_.end()) continue;
            const int s = it->second;
            Slot& sl = slots_[s];
            ++st_.hits;
            if (sl.prefetched) {
                ++st_.prefetch_hits;
                sl.prefetched = false;
            }
            touch_locked(s);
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
            const int s = claim_locked(key, r.n, 0);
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
            int s = claim_locked(key, r.n, gen);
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

size_t ExpertArena::request(int layer, const std::vector<int>& expert_ids) {
    struct Pending { int s; uint64_t key; ExpertRange r; };
    std::vector<Pending> todo;
    std::vector<const uint8_t*> promote;
    {
        std::lock_guard<std::mutex> lk(mu_);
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
            int s = claim_locked(key, r.n, gen);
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
    if (!cfg_.demote_unused_prefetch) return;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = pf_keys_.find(layer);
    if (it == pf_keys_.end()) return;
    for (uint64_t key : it->second) {
        auto m = map_.find(key);
        if (m == map_.end()) continue;  // already evicted (counted then)
        Slot& sl = slots_[m->second];
        if (!sl.prefetched) continue;   // fetched: a prefetch hit
        sl.prefetched = false;
        ++st_.prefetch_wasted;
        lru_.splice(lru_.end(), lru_, sl.lru);  // next victim (once Ready)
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

bool ExpertArena::resident(int layer, int expert) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = map_.find(key_of(layer, expert));
    return it != map_.end() && slots_[it->second].st == St::Ready;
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
    for (auto it = lru_.rbegin(); it != lru_.rend(); ++it) {
        uint64_t k = slots_[*it].key;
        out.emplace_back(static_cast<int>(k >> 32), static_cast<int>(static_cast<uint32_t>(k)));
    }
    return out;
}

std::string ExpertArena::check_invariants() const {
    std::lock_guard<std::mutex> lk(mu_);
    if (free_.size() + lru_.size() != slots_.size()) return "free + lru != slots";
    std::vector<int> seen(slots_.size(), 0);
    for (int s : free_) {
        if (seen[s]++) return "slot twice in free/lru";
        if (slots_[s].st != St::Empty) return "free slot not Empty";
    }
    size_t loading = 0;
    for (int s : lru_) {
        if (seen[s]++) return "slot twice in free/lru";
        const Slot& sl = slots_[s];
        if (sl.st != St::Ready && sl.st != St::Loading) return "lru slot not Ready/Loading";
        auto it = map_.find(sl.key);
        if (it == map_.end() || it->second != s) return "lru slot missing from map";
        if (sl.st == St::Loading) ++loading;
    }
    if (map_.size() != lru_.size()) return "map size != lru size";
    for (const Slot& sl : slots_)
        if (sl.pins < 0 || sl.waiters < 0) return "negative pin/waiter count";
    if (loading != inflight_) return "Loading slots != in-flight reads";
    for (int s : free_)
        if (slots_[s].prefetched || slots_[s].requested) return "free slot carries prefetched/requested";
    return "";
}

}  // namespace nemo
