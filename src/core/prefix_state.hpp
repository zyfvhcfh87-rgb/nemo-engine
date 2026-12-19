// Prefix-state persistence (perf-prefix-persist, item 7c; docs/reports/REPORT-perf-prefix-persist.md).
//
// One file holds ONE KV slot's cached prefix: the token ids the slot holds, the byte regions of
// the model state behind them (NemoModel::export_slot_state: last hidden, DSA K/V rows, indexer
// rows, GDP live slot, optional GDP rollback snapshot, MTP rows) and an opaque caller blob (serve:
// the slot's reasoning-splice record). `nemo serve` writes it at unload and reads it back after
// the next load, so a conversation that resumes after an idle unload reuses its prefix (paths
// a / b of Generator::start) instead of re-prefilling it.
//
// This module is format + IO only: it never interprets the regions and has no model dependency
// (tests drive it with synthetic regions). Format v1, little-endian, all offsets in bytes:
//
//   header (128 B)
//     0  magic "NEMOPX01"         8  u32 version = 1       12 u32 header_bytes = 128
//     16 u64 manifest FNV-1a 64   24 u64 created_unix_us   32 u32 slot
//     36 u32 flags (bit0: GDP rollback snapshot present: snap_len > 0 + snap logits; other bits 0)
//     40 i64 capacity             48 i64 n_tokens          56 i64 snap_len       64 i64 mtp_len
//     72 u32 vocab                76 u32 dim               80 u32 config_bytes   84 u32 n_regions
//     88 u64 aux_bytes            96 u64 meta_hash (FNV-1a 64 of the meta block)
//     104 u64 state_hash (prefix_hash of the state block)   112 u64 total_bytes (== file size)
//     120 u64 header_hash (FNV-1a 64 of bytes [0, 120))
//   meta block (each part zero-padded to a multiple of 8)
//     config descriptor (config_bytes, text) | region sizes (n_regions x u64) |
//     ids (n_tokens x i32) | snap logits (vocab x f32, flag bit0 only) | aux (aux_bytes)
//   state block: the regions' bytes back to back, in order (no padding)
//
// Reading is two-phase and fails closed: open() validates the header (magic, version, header
// hash, every count bounded, total_bytes == the computed size == the file size) BEFORE any
// allocation, then reads and hashes the meta block. The caller compares config / manifest /
// region sizes with the model it wants to restore into, then read_state() streams the state
// block straight into the destination regions and checks the state hash at the end (a mismatch
// leaves the destination garbage: the caller resets the slot). Writing is atomic:
// <path>.tmp.<pid> (0600, parent dirs 0700), fsync, rename, directory fsync; failure unlinks the
// temp file. Not thread-safe; one engine thread owns a slot's file.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace nemo {

// A run of raw bytes of a slot's state (export: read; import: written).
struct ByteRegion {
    uint8_t* p = nullptr;
    size_t n = 0;
};

constexpr uint32_t kPrefixStateVersion = 1;
constexpr size_t kPrefixHeaderBytes = 128;
// Hard bounds checked before any allocation.
constexpr uint32_t kPrefixMaxConfigBytes = 64u << 10;
constexpr uint32_t kPrefixMaxRegions = 4096;
constexpr uint64_t kPrefixMaxAuxBytes = 64ull << 20;
constexpr uint32_t kPrefixMaxVocab = 1u << 24;
constexpr uint32_t kPrefixMaxDim = 1u << 20;
constexpr int64_t kPrefixMaxTokens = int64_t(1) << 24;

// Everything outside the state regions.
struct PrefixStateMeta {
    uint64_t manifest_hash = 0;
    uint64_t created_unix_us = 0;
    uint32_t slot = 0;
    int64_t capacity = 0;
    int64_t snap_len = 0;               // 0 = no rollback snapshot (then snap_logits empty)
    int64_t mtp_len = 0;
    uint32_t vocab = 0, dim = 0;
    std::string config;                 // canonical descriptor (key=value lines)
    std::vector<uint64_t> region_bytes; // sizes of the state regions, in order
    std::vector<int32_t> ids;           // the slot's cached ids (n_tokens = ids.size())
    std::vector<float> snap_logits;     // vocab floats when snap_len > 0
    std::string aux;                    // opaque caller blob
    int64_t n_tokens() const { return int64_t(ids.size()); }
};

struct PrefixIoStats {
    uint64_t bytes = 0;      // file bytes written / read
    uint64_t state_bytes = 0;
    double us = 0;           // wall time of the whole call
    double hash_us = 0;      // part of it spent hashing
};

// 64-bit checksum of the state block: 4 interleaved FNV-1a-64 lanes over little-endian u64
// words (word i -> lane i % 4), the tail bytes FNV-1a into lane 0, then FNV-1a 64 over the
// four lane values and the total length. Streaming; independent of how the input is split.
// Not cryptographic: it detects torn writes / bit rot / truncation, not tampering.
class PrefixHasher {
public:
    PrefixHasher();
    void update(const uint8_t* p, size_t n);
    uint64_t digest() const;

private:
    void block(const uint8_t* p);
    uint64_t lane_[4];
    uint8_t buf_[32];
    size_t nbuf_ = 0;
    uint64_t total_ = 0;
};
uint64_t prefix_hash(const uint8_t* p, size_t n);
uint64_t fnv1a64(const uint8_t* p, size_t n, uint64_t h = 14695981039346656037ull);

// Atomic write of meta + regions to `path`. meta.region_bytes is set from `regions`. Returns
// false with *err on any failure (no file left behind at `path` but a previous one, untouched).
bool write_prefix_state(const std::string& path, PrefixStateMeta meta, const std::vector<ByteRegion>& regions,
                        std::string* err, PrefixIoStats* st = nullptr);

class PrefixStateReader {
public:
    PrefixStateReader() = default;
    ~PrefixStateReader();
    PrefixStateReader(const PrefixStateReader&) = delete;
    PrefixStateReader& operator=(const PrefixStateReader&) = delete;

    // Phase 1: header + meta (validated, hashed). false: *err (missing() tells a missing file).
    bool open(const std::string& path, std::string* err);
    bool missing() const { return missing_; }
    const PrefixStateMeta& meta() const { return meta_; }
    // Phase 2: the state block into dst (sizes must equal meta().region_bytes). Checks the
    // state hash; false: *err, dst partially written.
    bool read_state(const std::vector<ByteRegion>& dst, std::string* err, PrefixIoStats* st = nullptr);
    uint64_t file_bytes() const { return file_bytes_; }

private:
    int fd_ = -1;
    bool missing_ = false;
    PrefixStateMeta meta_;
    uint64_t state_off_ = 0, state_bytes_ = 0, state_hash_ = 0, file_bytes_ = 0;
};

// Removes `path` (and nothing else). true if it existed and was removed.
bool remove_prefix_state(const std::string& path);
// Removes leftover temp files of `path` (<path>.tmp.<pid>: a writer killed between write and
// rename; they hold the same prompt ids). Returns how many were removed.
int remove_prefix_temps(const std::string& path);

}  // namespace nemo
