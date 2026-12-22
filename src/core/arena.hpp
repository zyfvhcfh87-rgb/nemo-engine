// ExpertArena: fixed-budget cache of routed-expert byte spans (experts.bin) with
// LRU (default) or segmented-LRU eviction and next-layer prefetch.
//
// Layout. One page-aligned allocation of `budget_bytes`, cut into equal slots of
// `slot_bytes` (the largest expert span, rounded up to `slot_align`, 16 KiB =
// the Apple Silicon page). All routed experts of this model share one shape
// (w1 [4096,384] U8 + scale [4096,24] + w2 [768,2048] U8 + scale [768,128] ~= 3.3 MB),
// so fixed slots waste nothing and eviction never fragments. Every slot pointer
// is page-aligned, which is what MTLDevice newBufferWithBytesNoCopy and
// F_NOCACHE/direct reads want.
//
// IO. The arena never touches files itself: it talks to an ExpertReader. Readers:
//   - PreadReader          synchronous pread() on an fd (tests, simple engines)
//   - ThreadedPreadReader  pread() on N worker threads (async; overlaps compute)
// A future NVMe/dispatch_io/Metal IO reader only has to implement read_async().
//
// Concurrency. All public methods are thread-safe (one mutex). IO runs outside
// the lock; completions may arrive on any thread. A slot that is Loading or
// pinned is never evicted. A pointer from fetch() stays valid until that slot is
// evicted. Pin it (fetch(..., /*pin=*/true) ... release()) for as long as a
// kernel reads it, e.g. while the next layer is being prefetched.
#pragma once
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "core/weights.hpp"  // ExpertRange {off, n}

namespace nemo {

inline constexpr int kDefaultArenaRestorePct = 50;

// ---- IO backends --------------------------------------------------------------

// Read priority. Demand = a compute thread is (about to be) blocked on these bytes;
// Prefetch = speculative lookahead. A reader with a queue serves Demand first, so a
// layer's misses never wait behind the next layer's guesses.
enum class IoPrio : uint8_t { Demand = 0, Prefetch = 1 };

class ExpertReader {
public:
    using Done = std::function<void(bool ok)>;
    virtual ~ExpertReader() = default;
    // Blocking read of exactly n bytes at file offset off into dst.
    virtual bool read(uint64_t off, uint64_t n, uint8_t* dst) = 0;
    // Asynchronous read. done(ok) is called exactly once, on any thread, possibly
    // inline before read_async returns. Default: synchronous read() then done().
    virtual void read_async(uint64_t off, uint64_t n, uint8_t* dst, Done done) {
        done(read(off, n, dst));
    }
    // Prioritized variant (what the arena calls). Default: ignore the priority.
    virtual void read_async_prio(uint64_t off, uint64_t n, uint8_t* dst, Done done, IoPrio prio) {
        (void)prio;
        read_async(off, n, dst, std::move(done));
    }
    // Raise a still-queued Prefetch read into dst to Demand priority. false if the
    // read is not queued (already running/done, or the reader has no queue).
    virtual bool promote(const uint8_t* dst) {
        (void)dst;
        return false;
    }
};

// pread() loop (handles short reads / EINTR). Owns the fd if opened by path.
class PreadReader : public ExpertReader {
public:
    // no_cache=true sets F_NOCACHE (macOS): bypass the unified buffer cache so
    // streaming 50 GB of experts does not evict the resident set.
    explicit PreadReader(const std::string& path, bool no_cache = false);
    explicit PreadReader(int fd);  // borrowed fd, not closed
    ~PreadReader() override;
    PreadReader(const PreadReader&) = delete;
    PreadReader& operator=(const PreadReader&) = delete;
    bool read(uint64_t off, uint64_t n, uint8_t* dst) override;
    int fd() const { return fd_; }

protected:
    int fd_ = -1;
    bool owns_ = false;
};

// PreadReader + a worker pool. read_async() enqueues and returns immediately.
// Two FIFO queues: workers always drain Demand before Prefetch (plain read_async()
// is Demand). promote() moves a queued Prefetch job to the back of the Demand queue.
class ThreadedPreadReader : public PreadReader {
public:
    ThreadedPreadReader(const std::string& path, int n_threads = 2, bool no_cache = false);
    ~ThreadedPreadReader() override;  // drains the queue, then joins
    void read_async(uint64_t off, uint64_t n, uint8_t* dst, Done done) override;
    void read_async_prio(uint64_t off, uint64_t n, uint8_t* dst, Done done, IoPrio prio) override;
    bool promote(const uint8_t* dst) override;

private:
    struct Job { uint64_t off, n; uint8_t* dst; Done done; };
    void worker();
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Job> q_;    // Demand
    std::deque<Job> pq_;   // Prefetch
    bool stop_ = false;
    std::vector<std::thread> threads_;
};

// ---- arena --------------------------------------------------------------------

// (layer, expert) -> span in experts.bin; false if no such expert.
using SpanResolver = std::function<bool(int layer, int expert, ExpertRange* out)>;

// Adapter for WeightStore (template so arena.o does not link weights.o).
template <class Store>
SpanResolver span_resolver(const Store& s) {
    return [&s](int layer, int expert, ExpertRange* out) {
        const ExpertRange* r = s.expert_range(layer, expert);
        if (!r) return false;
        *out = *r;
        return true;
    };
}

// Replacement policy (pure IO scheduling: which slot a miss evicts; never what a kernel
// reads, so model outputs are bitwise the same under every policy).
//   Lru   one recency list; a miss evicts the least recently used evictable slot.
//   Slru  segmented LRU (scan resistant): a slot enters PROBATION; its second demand use
//         (fetch / try_fetch / wave hit) while resident promotes it to PROTECTED, which
//         holds at most `slru_protected` x slots (overflow: protected LRU tail -> probation
//         MRU). Victims come from the probation tail first, then the protected tail.
//         Prefetch / request() / restore insert without a use; their first fetch is use 1.
// docs/reports/REPORT-perf-arena-slru.md has the design, invariants and simulation results.
enum class ArenaPolicy : uint8_t { Lru = 0, Slru = 1 };
const char* arena_policy_name(ArenaPolicy p);
bool parse_arena_policy(const std::string& s, ArenaPolicy* out);  // "lru" | "slru"

struct ArenaConfig {
    uint64_t budget_bytes = 0;     // hard cap on arena memory
    uint64_t slot_bytes = 0;       // >= the largest expert span
    uint64_t slot_align = 16384;   // slot size/address alignment (power of two)
    // MoE layer ids in execution order (e.g. the 28 routed layers, then 72 for
    // MTP). prefetch_next_layer(L) targets the entry after L. Empty -> L + 1.
    std::vector<int> moe_layers;
    // Eviction: when end_layer(L) runs, slots of L that a prefetch loaded but no fetch
    // used (mispredictions) move to the LRU end, so they are the next victims instead
    // of displacing experts that were actually used. false = plain LRU.
    bool demote_unused_prefetch = false;
    ArenaPolicy policy = ArenaPolicy::Lru;
    // Slru: protected segment cap as a fraction of the slots, in (0, 1).
    double slru_protected = 0.8;
    // Optional access trace (empty = off): every public arena call is appended, in call order,
    // to this file (format: ArenaTrace in arena.hpp). tools/arena_policy_sim replays it through
    // any policy / capacity offline. Debug / measurement only: costs one buffered write per call.
    std::string trace_path;
};

// ---- access trace (ArenaConfig::trace_path) -------------------------------------------------
// File: 32 B header {"NEMOAT01", u32 version=1, u32 n_slots, u64 slot_bytes, u32 policy,
// u32 reserved=0}, then 8 B little-endian records {u8 op, u8 flag, u16 layer, u32 arg}.
// List calls (prefetch / request / wave_begin) are one header record (arg = count) followed
// by `count` Id records (arg = expert). A file cut short (crash) replays up to the last
// complete record.
namespace arena_trace {
enum Op : uint8_t {
    Fetch = 1,       // flag = pin, arg = expert
    TryFetch = 2,    // arg = expert
    Release = 3,     // arg = expert
    ReleaseAll = 4,
    WaveBegin = 5,   // arg = count, then Id records
    WaveFinish = 6,
    WaveAbort = 7,
    Prefetch = 8,    // arg = count, then Id records
    Request = 9,     // arg = count, then Id records
    EndLayer = 10,
    Id = 11,         // arg = expert
    // 12: reserved (tools/arena_trace_replay.hpp phase marks, never in a trace)
    ScanLayer = 13,  // arg = count, then Id records with arg = expert | min(uses, 65535) << 16
    ScanEnd = 14,
};
constexpr size_t kHeaderBytes = 32;
constexpr size_t kRecordBytes = 8;
}  // namespace arena_trace

struct ArenaStats {
    uint64_t hits = 0;              // fetch found the expert Ready (or Loading -> waited)
    uint64_t misses = 0;            // fetch had to start a read
    uint64_t prefetch_hits = 0;     // fetch hit a slot that a prefetch loaded and nobody had used yet
    uint64_t prefetch_issued = 0;   // reads started by prefetch
    uint64_t prefetch_resident = 0; // prefetch target already resident/loading (just touched)
    uint64_t prefetch_skipped = 0;  // prefetch target dropped (no evictable slot / unknown expert)
    uint64_t prefetch_over_budget = 0; // prefetch target not resident, dropped: the call's read budget was spent
    uint64_t evictions = 0;
    uint64_t bytes_read = 0;
    uint64_t io_errors = 0;
    uint64_t exhausted = 0;         // fetch found no evictable slot (all pinned/loading); wave: ids deferred
    uint64_t demand_issued = 0;     // reads started by request() (counted as misses when fetched)
    uint64_t promoted = 0;          // queued prefetch reads raised to demand priority by a fetch
    uint64_t prefetch_wasted = 0;   // prefetched slots demoted/evicted without ever being fetched
    uint64_t wait_us = 0;           // total time fetch() spent blocked on in-flight reads
    uint64_t wait_count = 0;        // fetch() calls that had to block
    uint64_t wait_prefetch_us = 0;  // part of wait_us spent on reads a prefetch started (late prefetch)
    uint64_t waves = 0;             // wave_begin calls (prefill expert-union batching)
    // Warm-start snapshot restore (design docs/research/warm-start-arena-design.md). Kept
    // separate from bytes_read: restored spans are read at load, not on demand.
    uint64_t warm_restored = 0;     // entries restored (submitted) from a snapshot
    uint64_t warm_bytes = 0;        // bytes loaded by restore reads that completed ok
    uint64_t warm_failed = 0;       // restore reads that failed (slot freed; key misses later)
    uint64_t warm_us = 0;           // wall time validating + submitting the restore
    // Slru only (0 under Lru).
    uint64_t seg_promotions = 0;    // probation -> protected (second demand use)
    uint64_t seg_demotions = 0;     // protected overflow -> probation MRU
};

// Result of ExpertArena::restore_snapshot. All-or-nothing: ok=false leaves the arena
// untouched and cold. missing=true is the silent cold start (no snapshot file yet).
struct ArenaRestoreResult {
    bool ok = false;
    bool missing = false;
    uint32_t entries = 0;           // records restored (after capacity truncation)
    uint64_t bytes = 0;             // sum of restored spans (expected warm bytes)
    uint64_t created_us = 0;        // snapshot wall-clock creation stamp
    std::string error;              // rejection reason (empty when ok or missing)
};

// One IO wave over a set of experts of one layer (ExpertArena::wave_begin / wave_finish).
// Filled by wave_begin; the caller only reads ids / deferred / unknown / misses.
struct ExpertWave {
    int layer = -1;
    std::vector<int> ids;        // acquired (held, then pinned by wave_finish), request order
    std::vector<int> deferred;   // not acquired: no evictable slot left -> ask again after a release
    std::vector<int> unknown;    // no such expert (resolver false / span larger than a slot)
    size_t misses = 0;           // reads this wave started
    std::vector<int> slots;      // internal: slot of ids[i]
    bool open = false;           // internal: holds outstanding (wave_finish / wave_abort pending)
};

class ExpertArena {
public:
    ExpertArena(const ArenaConfig& cfg, SpanResolver resolve, std::shared_ptr<ExpertReader> reader);
    ~ExpertArena();  // waits for in-flight reads (they write into the arena)
    ExpertArena(const ExpertArena&) = delete;
    ExpertArena& operator=(const ExpertArena&) = delete;

    // Hit: pointer to the expert's bytes (span.n valid bytes, slot-aligned).
    // Miss: evicts the LRU unpinned slot, reads the span through the reader and
    // blocks until it lands. With pin=true the slot cannot be evicted until
    // release(). nullptr if the expert is unknown, the read failed, or every slot
    // is pinned/loading.
    const uint8_t* fetch(int layer, int expert, bool pin = false);
    // Non-blocking: pointer if Ready, else starts the read (if not already in
    // flight) and returns nullptr. The streaming layer polls this.
    const uint8_t* try_fetch(int layer, int expert);
    void release(int layer, int expert);  // drop one pin
    void release_all();                   // drop every caller pin (blocked fetches keep their hold)

    // ---- wave fetch (prefill expert-union batching) ------------------------------------
    // Acquire many experts of `layer` as ONE IO wave, without blocking:
    //   1. every id already resident or in flight is HELD (like a blocked fetch) and made
    //      MRU first, so neither this wave's own misses nor a prefetch issued before
    //      wave_finish can evict a member of the union;
    //   2. a slot is claimed for every remaining id, in request order, and ALL reads are
    //      submitted before anything waits (an async reader runs them in parallel).
    // An id that finds no evictable slot (all pinned / loading / held) goes to
    // w.deferred: compute this wave, release it, then wave_begin(w.deferred). Unknown ids
    // go to w.unknown (nothing is claimed for them). `ids` must be distinct.
    void wave_begin(int layer, const std::vector<int>& ids, ExpertWave& w);
    // Wait for the wave's reads, then pin every acquired expert (release() each one when
    // the kernels reading it are done); ptrs[i] is the slot of w.ids[i]. If ANY read
    // failed, nothing is pinned, every hold is dropped and the result is false.
    bool wave_finish(ExpertWave& w, std::vector<const uint8_t*>& ptrs);
    // Error path: wait for the wave's reads and drop its holds without pinning. No-op if
    // the wave is not open (already finished / aborted).
    void wave_abort(ExpertWave& w) noexcept;

    // Warm slots for `layer`'s experts without blocking (with an async reader).
    // Returns the number of reads issued. A prefetch never evicts a pinned or
    // loading slot, nor a slot this same call loaded.
    size_t prefetch(int layer, const std::vector<int>& expert_ids);
    // Read-budgeted prefetch (EngineConfig::prefetch_budget, perf2-prefetch-budget round):
    // walks `expert_ids` IN THE GIVEN ORDER (callers pass them by votes, likeliest first, so the
    // reader's FIFO prefetch queue also reads them first) and starts at most `max_reads` reads.
    // Resident / in-flight targets are touched exactly as by prefetch() (no read, no budget);
    // a target that would need a read after the budget is spent is dropped
    // (stats.prefetch_over_budget). `kept` (optional) receives, in call order, every id that was
    // not dropped for budget. The access trace records the kept ids only, so a same-capacity
    // replay matches. Returns the number of reads issued (<= max_reads).
    size_t prefetch(int layer, const std::vector<int>& expert_ids, size_t max_reads, std::vector<int>* kept = nullptr);
    // MacSeek-style lookahead: while `layer` computes, warm next_moe_layer(layer)
    // for the predicted ids (e.g. the next router applied to the current hidden).
    size_t prefetch_next_layer(int layer, const std::vector<int>& selected_ids);
    int next_moe_layer(int layer) const;  // -1 if `layer` is the last MoE layer
    // Demand warm-up: start the reads of every missing expert in `expert_ids` now, at
    // Demand priority, without blocking (queued prefetch reads among them are promoted),
    // so a following run of fetch() calls overlaps its misses instead of serializing
    // them. A slot loaded here counts as a MISS (not a hit) at its first fetch. Never
    // evicts pinned/loading slots or slots this call touched; stops issuing while half
    // the arena is in flight. Returns the number of reads issued.
    size_t request(int layer, const std::vector<int>& expert_ids);
    // `layer` has finished fetching for this forward (see demote_unused_prefetch).
    void end_layer(int layer);

    // ---- block scan (block prefill, EngineConfig::prefill_block) -------------------------------
    // A block prefill visits the MoE layers in order, once per block, so recency is the wrong
    // signal: the layer that just finished is the one needed LAST. Between scan_layer(L, uses) and
    // end_scan(), a miss evicts, first to last: experts of L outside `uses` (this block is past
    // them), the layer before L, the one before that, ... and the layer after L at the very end.
    // Inside a layer the least-used expert goes first (`uses` = (expert, tokens) of this block;
    // earlier blocks count half each time the layer comes round), ties by recency. Pinned / held /
    // loading slots are never victims. When none of these slots is evictable the configured
    // policy picks. Call it after routing L and before its first fetch / request / wave.
    // No-op without ArenaConfig::moe_layers.
    // On long blocks a recently frequent expert gets a bonus above the maximum
    // block length (8192 + tail). Keep it in the replayable 16-bit use score.
    // A score at least this large puts the slot after the regular scan candidates.
    static constexpr uint32_t kRecentBonus = 1u << 14;
    void scan_layer(int layer, const std::vector<std::pair<int, uint32_t>>& uses);
    void end_scan();

    void wait_idle();  // block until no read is in flight

    // ---- warm-start snapshot (v1, little-endian: 96 B header + 16 B/record, LRU->MRU) ----
    // Record byte 13 (reserved in v1, ignored by older readers): 0 under Lru; under Slru
    // 0x80 | protected(0x01) | used(0x02). Restoring under Slru: a 0x80 record goes back to its
    // segment; a legacy (0) record enters probation, counted as used unless prefetched-only.
    // Save the current slot map (only when idle). Atomic tmp+fsync+rename; returns false
    // (never throws) on any error, leaving a previous snapshot intact.
    bool save_snapshot(const std::string& path, uint64_t manifest_hash, uint64_t experts_bytes,
                       std::string* err = nullptr);
    // Validate the snapshot against the current weights/arena and start re-reading the
    // saved spans through warm_reader asynchronously (MRU-first). Any mismatch/corruption
    // rejects the whole file and leaves the arena empty (cold). Wait with wait_restore().
    // Restore floor(saved entries * restore_pct / 100), capped by actual capacity.
    ArenaRestoreResult restore_snapshot(const std::string& path, uint64_t manifest_hash,
                                        uint64_t experts_bytes, std::shared_ptr<ExpertReader> warm_reader,
                                        bool load_prefetched = true, int restore_pct = kDefaultArenaRestorePct);
    void wait_restore();  // block until every restore read has completed

    // Introspection (tests / telemetry).
    bool resident(int layer, int expert) const;  // Ready
    bool loading(int layer, int expert) const;
    bool present(int layer, int expert) const;   // Ready or Loading: a prefetch of it reads nothing
    size_t slot_count() const { return slots_.size(); }
    uint64_t slot_bytes() const { return slot_bytes_; }
    uint64_t capacity_bytes() const { return slot_bytes_ * slots_.size(); }
    // Start of the slot storage (slot_align-aligned, capacity_bytes() long). For GPU
    // backends that bind the arena once and address experts by offset (metal-wiring).
    const uint8_t* base() const { return base_; }
    size_t used_slots() const;
    size_t pinned_slots() const;  // slots holding >= 1 caller pin
    ArenaStats stats() const;
    // Eviction order, first candidate first, as (layer, expert): Lru = least recently used
    // first; Slru = probation LRU->MRU, then protected LRU->MRU.
    std::vector<std::pair<int, int>> lru_order() const;
    ArenaPolicy policy() const { return cfg_.policy; }
    // Slru: -1 not mapped, 0 probation, 1 protected (Lru: 0 for every mapped slot).
    int segment(int layer, int expert) const;
    size_t protected_slots() const;      // slots in the protected segment (0 under Lru)
    size_t protected_cap() const { return prot_cap_; }
    void flush_trace();                  // write the buffered trace records (also on destruction)
    // Structural self-check (map <-> slots <-> LRU <-> free list, counts >= 0).
    // Empty string if consistent, else a description of the first violation.
    std::string check_invariants() const;

private:
    enum class St : uint8_t { Empty, Loading, Ready, Failed };
    enum Seg : uint8_t { kProb = 0, kProt = 1 };
    struct Slot {
        uint64_t key = 0;
        St st = St::Empty;
        int pins = 0;     // caller pins (fetch(..., true) / release)
        int waiters = 0;  // fetch() calls blocked on this slot (internal hold)
        bool prefetched = false;  // loaded by prefetch, not yet fetched
        bool requested = false;   // loaded by request(), not yet fetched (-> a miss)
        bool restoring = false;   // loading from a warm-start snapshot (completes -> Ready)
        uint64_t gen = 0;         // prefetch-call stamp
        uint64_t use = 0;         // touch counter stamp (0 = unknown)
        uint64_t nbytes = 0;
        uint8_t seg = kProb;      // list holding it: lru_ (probation / the Lru list) or prot_
        bool used = false;        // a demand use since it was inserted (Slru promotion state)
        std::list<int>::iterator lru;
    };
    static uint64_t key_of(int layer, int expert) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(layer)) << 32) | static_cast<uint32_t>(expert);
    }
    uint8_t* slot_ptr(int s) const { return base_ + static_cast<uint64_t>(s) * slot_bytes_; }
    // Recency touch without a demand use (prefetch / request of a resident key): MRU within
    // its segment.
    void touch_locked(int s);
    // A demand use (fetch / try_fetch / wave hit): Lru = touch; Slru = touch, or promote a
    // probation slot that was already used.
    void use_locked(int s);
    std::list<int>& list_of(const Slot& sl) { return sl.seg == kProt ? prot_ : lru_; }
    void unlink_locked(int s);              // remove a mapped slot from its list
    void balance_locked();                  // Slru: protected over cap -> probation MRU
    int victim_locked(uint64_t gen_guard);  // -1 if none
    int scan_victim_locked(uint64_t gen_guard);   // the block-scan order; -1 if it has none
    // Claim a slot for `key` (state Loading). -1 if none evictable. used = a demand miss.
    int claim_locked(uint64_t key, uint64_t nbytes, uint64_t gen_guard, bool used);
    // Trace (no-op unless cfg_.trace_path): one record / a list call.
    void trace_locked(uint8_t op, uint8_t flag, int layer, uint32_t arg);
    void trace_list_locked(uint8_t op, int layer, const std::vector<int>& ids);
    void submit(int s, uint64_t key, const ExpertRange& r, IoPrio prio);
    void note_evicted_locked(const Slot& v);
    void complete(int s, uint64_t key, bool ok);
    // Drop one internal hold (waiters) of slot s; frees a Failed slot on its last hold.
    void drop_hold_locked(int s);
    // wave_finish / wave_abort: wait for the reads, drop the holds, pin if `pin` and every
    // read succeeded. Returns whether every read succeeded.
    bool wave_end(ExpertWave& w, bool pin, std::vector<const uint8_t*>* ptrs);

    ArenaConfig cfg_;
    SpanResolver resolve_;
    std::shared_ptr<ExpertReader> reader_;
    uint8_t* base_ = nullptr;
    uint64_t slot_bytes_ = 0;

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::vector<Slot> slots_;
    std::vector<int> free_;
    std::list<int> lru_;   // Lru: the recency list; Slru: probation. front = MRU; Loading/Ready only
    std::list<int> prot_;  // Slru protected segment (front = MRU); always empty under Lru
    size_t prot_cap_ = 0;  // Slru: max protected slots
    std::unordered_map<uint64_t, int> map_;
    size_t inflight_ = 0;
    size_t restore_pending_ = 0;  // restore reads not yet completed
    uint64_t use_seq_ = 0;        // monotonic touch stamp source
    uint64_t gen_ = 0;
    struct ScanCand { int slot; uint64_t key; };
    std::vector<ScanCand> scan_;    // victims of the current scan_layer, first candidate first (empty: no scan)
    size_t scan_head_ = 0;          // candidates before it are gone (evicted since)
    std::vector<std::unordered_map<int, uint32_t>> scan_uses_;   // per moe_layers entry: expert -> decayed uses
    ArenaStats st_;
    std::unordered_map<int, std::vector<uint64_t>> pf_keys_;  // layer -> keys prefetched since its last end_layer
    struct TraceSink;
    std::unique_ptr<TraceSink> trace_;
};

}  // namespace nemo
