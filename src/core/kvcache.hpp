// KV cache manager: DSA fp8 KV, DSA indexer-K cache, GDP recurrent-state slots,
// and the capacity accounting behind the design-notes context ladder.
//
// Synthetic-data only in tests. Nothing here opens weights; nothing here does math
// on cached values. The store is byte-level: fp8 rows go in and come out unchanged.
//
// =================================================================================
// Common storage model (KVCache and IndexerCache)
// =================================================================================
//   * One buffer per (plane, layer). A "plane" is one per-token array: K and V for
//     KVCache; key and scale for IndexerCache.
//   * Buffer layout: [slot][token][row_bytes], so each sequence slot has a
//     contiguous token axis. Row (slot, pos) starts at byte
//         offset(slot, pos) = (slot * capacity + pos) * row_bytes.
//   * Each buffer is an anonymous mmap, so it is page-aligned (16 KiB on Apple
//     Silicon) and its mapped length is a whole number of pages. That is what
//     MTLDevice newBufferWithBytesNoCopy wants, so kernels can bind
//     *_base(layer) directly. Pages are committed when first written: capacity is
//     a virtual reservation, and resident memory grows with the tokens written.
//   * A cursor length(layer, slot) per (layer, slot), shared by the planes of one
//     store. append()/reserve() write rows [length, length+n) and advance it.
//     Layers advance independently inside a forward pass: layer 0 has appended
//     chunk c before layer 1 has. seq_len(slot) is the minimum over layers, which
//     is the number of tokens every layer holds.
//   * truncate(slot, len) clamps every layer's cursor to <= len. This is the only
//     non-append mutation. MTP uses it to drop rejected draft rows (mtp.hpp).
//     Bytes past the cursor are stale and get overwritten by the next append.
//   * Not thread-safe. One orchestrator thread owns the cache. GPU kernels that
//     write through reserve() pointers must finish before the rows are viewed.
//   * Misuse throws: std::out_of_range for a bad layer/slot/range,
//     std::length_error when an append would exceed capacity,
//     std::invalid_argument for a bad config.
//
// Chunked prefill: append(layer, slot, rows, n) takes any n. chunk_ranges() splits
// a T-token prompt into fixed-size chunks. Appending chunk by chunk yields bytes
// identical to one append of all T rows. Tests check this at T = 1, 1024, 8192.
//
// =================================================================================
// DSA main KV contract -- THE single definition. Producers and consumers:
//   CPU reference  src/core/cpu_ops.cpp  ref::kv_plane_encode / kv_plane_decode
//   Metal kernels  kernels/dsa/dsa_kernels.metal  dsa_kv_append, dsa_sparse_mqa{,_mma}
//   numpy oracle   kernels/dsa/dsa_ref.py  kv_plane_encode / kv_planes_decode
// (metal-wiring round: the kernels' former interleaved 528 B [K|V|4 scales] row was
//  removed; they now read/write these planes directly. REPORT-metal-wiring.md section 1.)
// =================================================================================
//   Two planes per DSA layer, K and V, each [slot][token][row_bytes] as above.
//   One plane row (row_bytes = DsaDims::kv_plane_row_bytes() = HD + 4*HD/128):
//       bytes [0, HD)                 fp8 e4m3fn codes, dim order
//       bytes [HD + 4g, HD + 4g + 4)  fp32 little-endian power-of-two scale of
//                                     group g = dims [128g, 128g+128)
//   Real dims (HD = 256): 256 + 2*4 = 264 B per plane row, 528 B/token/layer for K+V
//   (512 B of codes, the design-notes reading, + 16 B of scales).
//   dequant: x[d] = fp8_e4m3_to_f32(row[d]) * scale[d / 128]
//   encode : scale = pow2 round-up of max(amax, floor)/448, codes = RNE(x/scale)
//            saturated to +-448 (fork sparse_mqa_fp8_cache.py; kernels bit-exact).
//   KVCache::Config::head_dim is therefore the plane ROW BYTES, not HD: the store is
//   byte-level and never interprets the row. Row (slot, pos) of plane P of layer l is
//   at P_base(l) + offset(slot, pos); GPU code binds the plane buffer at the slot's
//   byte offset (offset(slot, 0)) and indexes rows from 0 with stride row_bytes.
//   Alignment: 264 is a multiple of 8, so the scale pair is float2-aligned and code
//   words are uint-aligned; buffers themselves are page-aligned.
//   Attention for queries at positions [p0, p0+n) of one forward chunk:
//     1. append the chunk's K/V rows (and indexer keys) for this layer,
//     2. view(layer, slot, {0, p0+n}) and attend causally (query p sees keys <= p).
//
// =================================================================================
// DSA indexer-K contract (consumed by the DSA selection kernel)
// =================================================================================
//   Per DSA layer, per token:
//     key   : k_heads * head_dim fp8_e4m3 bytes, head-major [k_heads][head_dim]
//     scale : k_heads fp32, the dequant scale of each key head (one per 128 block)
//     dequant: key_f32[h][d] = fp8_e4m3_to_f32(key[h*head_dim + d]) * scale[h]
//   The Metal kernels (dsa_indexer_k_append / dsa_indexer_scores) take exactly these
//   two planes as two buffers (codes [N, 128], scales [N]) -- same contract, k_heads=1.
//   Default k_heads = 1, head_dim = 128: one shared indexer key per token. In the
//   DeepSeek-V3.2 DSA reading, "4 indexer heads x 128" (README) means 4 *query*
//   heads. If the checkpoint's indexer wk emits 4 key heads, set k_heads = 4.
//   Nothing else changes. Selection for a query at position p scores keys
//   [0, p] from view(layer, slot, {0, len}) and takes the top 2048 positions.
//   Those positions index the main KVCache rows of the same (layer, slot).
//   The indexer cursor is independent of the KV cursor. The orchestrator appends
//   and truncates both stores together.
//
// =================================================================================
// GDP recurrent-state contract (consumed by kernels/gdp and the layer scheduler)
// =================================================================================
//   Shapes are those of kernels/gdp/gdp_kernels.metal + gdp_ref.py (defaults below:
//   H=24 heads, DK=128, DV=64, NH=3 householder steps, conv kernel 4). This header
//   only fixes *where* the state lives. The math lives in kernels/gdp.
//   Block for one (slot, GDP layer), fp32 throughout, byte offsets:
//     S       [H, DK, DV]               @ 0                       786,432 B
//     conv_q  [KCONV-1, H*DK]           @ off_conv_q()  (3x3072)   36,864 B
//     conv_k  [KCONV-1, NH*H*DK]        @ off_conv_k()  (3x9216)  110,592 B
//     conv_v  [KCONV-1, NH*H*DV]        @ off_conv_v()  (3x4608)   55,296 B
//                                                          total 989,184 B/layer
//   conv_* rows are the previous KCONV-1 conv *inputs*, oldest first. That is the
//   `cs` argument of gdp_conv_silu, and conv_state in gdp_ref.causal_conv1d_silu.
//   conv_k/conv_v channels are in native head-major (h n d) order.
//   Each layer block is padded to 256 B (layer_stride). Slots are page-aligned
//   (slot_stride = round_up(n_layers * layer_stride, 16 KiB)). 32 layers give
//   31,653,888 B = 30.2 MiB per sequence.
//   reset(slot) zeroes the slot, which is the sequence-start state (S = 0, conv = 0).
//   The state is O(1) and cannot be truncated, so speculative rollback works by
//   snapshot: copy(slot, scratch) before the verify pass, then on a partial accept
//   copy(scratch, slot) and re-advance over the accepted inputs (<= 4 tokens). Size
//   n_slots to hold the scratch slots (e.g. 2 x batch).
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace nemo {

// Model cache dimensions, defaulting to docs/design-notes.md + README.
// NOTE: manifest audit + fork cross-check settle 8 DSA layers (ids 5,12,21,30,39,48,
// 57,64); the earlier 40 figure double-counted the 32 GDP layers, whose wk tensors are
// 3x-wide householder projections. dsa_layers is a config value; the scheduler passes
// the manifest-derived count.
struct GdpShape {
    int H = 24, DK = 128, DV = 64, NH = 3, KCONV = 4;

    size_t s_floats() const { return size_t(H) * DK * DV; }
    size_t conv_rows() const { return size_t(KCONV - 1); }
    size_t cq() const { return size_t(H) * DK; }
    size_t ck() const { return size_t(NH) * H * DK; }
    size_t cv() const { return size_t(NH) * H * DV; }
    size_t off_S() const { return 0; }
    size_t off_conv_q() const { return s_floats() * 4; }
    size_t off_conv_k() const { return off_conv_q() + conv_rows() * cq() * 4; }
    size_t off_conv_v() const { return off_conv_k() + conv_rows() * ck() * 4; }
    size_t layer_bytes() const { return off_conv_v() + conv_rows() * cv() * 4; }
};

struct CacheDims {
    int dsa_layers = 8;         // settled: manifest audit + fork cross-check
    int kv_heads = 1;           // main KV: 1 head x 256, fp8, K and V
    int kv_head_dim = 256;
    int indexer_k_heads = 1;    // indexer key: fp8 [k_heads x 128] + fp32 scale per head
    int indexer_head_dim = 128;
    int gdp_layers = 32;
    GdpShape gdp;

    uint64_t kv_bytes_per_token() const {        // all DSA layers, K + V
        return uint64_t(dsa_layers) * 2 * kv_heads * kv_head_dim;
    }
    uint64_t indexer_bytes_per_token() const {   // all DSA layers, key + scale
        return uint64_t(dsa_layers) * indexer_k_heads * (uint64_t(indexer_head_dim) + 4);
    }
    uint64_t gdp_bytes_per_seq() const;          // all GDP layers, slot_stride as allocated
};

struct CacheBudget {
    int64_t ctx_tokens = 0;
    int batch = 0;
    uint64_t kv = 0;       // DSA fp8 K+V           = batch * ctx * kv_bytes_per_token
    uint64_t indexer = 0;  // DSA indexer K + scale = batch * ctx * indexer_bytes_per_token
    uint64_t gdp = 0;      // GDP state             = batch * gdp_bytes_per_seq
    uint64_t total() const { return kv + indexer + gdp; }
};

// Bytes per bucket for `batch` sequences of `ctx_tokens` each. This is exact arithmetic
// on dims, excluding per-buffer page rounding (< 16 KiB per (plane, layer)).
CacheBudget cache_budget(const CacheDims& dims, int64_t ctx_tokens, int batch);

// docs/design-notes.md section 1 context ladder, verbatim (8-DSA-layer revision:
// kv = ctx * 4,096 B/token, indexer adds ~26% of that, arena_left is the remainder
// after dense 13.66 GB + OS ~5 GB + headroom ~5 GB).
struct LadderRung {
    const char* label;
    int64_t ctx_tokens;
    double kv_gb;          // design-notes "KV" column
    double arena_left_gb;  // design-notes "Arena left" column
};
inline constexpr LadderRung kContextLadder[] = {
    {"32K", int64_t(1) << 15, 0.13, 40.0},
    {"128K", int64_t(1) << 17, 0.54, 40.0},
    {"512K", int64_t(1) << 19, 2.15, 38.0},
    {"1M", int64_t(1) << 20, 4.30, 35.0},
};

struct TokenRange {
    int64_t begin = 0, end = 0;  // [begin, end)
    int64_t n() const { return end - begin; }
};

// Split [begin, begin+n) into consecutive chunks of at most `chunk` tokens (chunk > 0).
std::vector<TokenRange> chunk_ranges(int64_t begin, int64_t n, int64_t chunk);

namespace detail {
// Shared engine of KVCache / IndexerCache: P planes x L layers of mmap'd
// [slot][capacity][row_bytes[p]] buffers + one cursor per (layer, slot).
class PlaneStore {
public:
    PlaneStore(int n_layers, int n_slots, int64_t capacity, std::vector<size_t> row_bytes,
               const char* who);
    ~PlaneStore();
    PlaneStore(const PlaneStore&) = delete;
    PlaneStore& operator=(const PlaneStore&) = delete;

    int n_layers() const { return n_layers_; }
    int n_slots() const { return n_slots_; }
    int64_t capacity() const { return capacity_; }
    size_t row_bytes(int plane) const { return row_bytes_[size_t(plane)]; }

    int64_t length(int layer, int slot) const;
    int64_t seq_len(int slot) const;
    // Advance the cursor by n (capacity-checked) and return the first new row
    // position. Rows are written by the caller through row().
    int64_t advance(int layer, int slot, int64_t n);
    // Validates layer/slot and range within the cursor.
    void check_range(int layer, int slot, TokenRange r) const;
    uint8_t* row(int plane, int layer, int slot, int64_t pos) const;
    void truncate(int slot, int64_t len);
    void reset(int slot) { truncate(slot, 0); }

    uint8_t* base(int plane, int layer) const;
    size_t mapped_bytes(int plane) const { return mapped_[size_t(plane)]; }
    size_t offset(int plane, int slot, int64_t pos) const {
        return (size_t(slot) * size_t(capacity_) + size_t(pos)) * row_bytes_[size_t(plane)];
    }
    uint64_t reserved_bytes() const;  // sum of mapped lengths

private:
    void check(int layer, int slot) const;
    const char* who_;
    int n_layers_, n_slots_;
    int64_t capacity_;
    std::vector<size_t> row_bytes_, mapped_;
    std::vector<uint8_t*> maps_;   // [plane * n_layers + layer]
    std::vector<int64_t> len_;     // [layer * n_slots + slot]
};
}  // namespace detail

// ---- DSA main KV (fp8) -----------------------------------------------------------
struct KVView {
    const uint8_t* k = nullptr;  // row i (position begin+i) at k + i*row_bytes
    const uint8_t* v = nullptr;
    int64_t begin = 0, n = 0;
    size_t row_bytes = 0;
};
struct KVSpan {                  // writable rows from reserve(); kernels fill in place
    uint8_t* k = nullptr;
    uint8_t* v = nullptr;
    int64_t begin = 0, n = 0;
    size_t row_bytes = 0;
};

class KVCache {
public:
    struct Config {
        int n_layers = 8;        // DSA layers (settled: 8, see CacheDims)
        int n_slots = 1;         // sequences (batch, plus any spare slots)
        int64_t capacity = 0;    // tokens per slot
        int kv_heads = 1;
        int head_dim = 256;
    };
    explicit KVCache(const Config& c);

    int n_layers() const { return s_.n_layers(); }
    int n_slots() const { return s_.n_slots(); }
    int64_t capacity() const { return s_.capacity(); }
    size_t row_bytes() const { return s_.row_bytes(0); }  // K row == V row bytes

    int64_t length(int layer, int slot) const { return s_.length(layer, slot); }
    int64_t seq_len(int slot) const { return s_.seq_len(slot); }

    // Copy n K rows and n V rows (n * row_bytes each) at the layer cursor.
    void append(int layer, int slot, const uint8_t* k, const uint8_t* v, int64_t n);
    // Advance the cursor by n and return pointers to the new rows, to be filled in place.
    KVSpan reserve(int layer, int slot, int64_t n);
    KVView view(int layer, int slot, TokenRange r) const;
    void truncate(int slot, int64_t len) { s_.truncate(slot, len); }
    void reset(int slot) { s_.reset(slot); }

    // GPU binding: whole-layer buffers + row offset.
    uint8_t* k_base(int layer) const { return s_.base(0, layer); }
    uint8_t* v_base(int layer) const { return s_.base(1, layer); }
    size_t layer_mapped_bytes() const { return s_.mapped_bytes(0); }
    size_t offset(int slot, int64_t pos) const { return s_.offset(0, slot, pos); }
    uint64_t reserved_bytes() const { return s_.reserved_bytes(); }

private:
    detail::PlaneStore s_;
};

// ---- DSA indexer K (fp8 + fp32 scale) ----------------------------------------------
struct IndexerView {
    const uint8_t* key = nullptr;  // row i at key + i*key_row_bytes, [k_heads][head_dim]
    const float* scale = nullptr;  // row i at scale + i*k_heads
    int64_t begin = 0, n = 0;
    size_t key_row_bytes = 0;
    int k_heads = 0;
};
struct IndexerSpan {
    uint8_t* key = nullptr;
    float* scale = nullptr;
    int64_t begin = 0, n = 0;
    size_t key_row_bytes = 0;
    int k_heads = 0;
};

class IndexerCache {
public:
    struct Config {
        int n_layers = 8;        // indexer layers (<= DSA layers; dsa.sharing)
        int n_slots = 1;
        int64_t capacity = 0;
        int k_heads = 1;
        int head_dim = 128;
    };
    explicit IndexerCache(const Config& c);

    int n_layers() const { return s_.n_layers(); }
    int n_slots() const { return s_.n_slots(); }
    int64_t capacity() const { return s_.capacity(); }
    int k_heads() const { return k_heads_; }
    size_t key_row_bytes() const { return s_.row_bytes(0); }

    int64_t length(int layer, int slot) const { return s_.length(layer, slot); }
    int64_t seq_len(int slot) const { return s_.seq_len(slot); }

    // n key rows (n * key_row_bytes bytes) + n * k_heads scales.
    void append(int layer, int slot, const uint8_t* key, const float* scale, int64_t n);
    IndexerSpan reserve(int layer, int slot, int64_t n);
    IndexerView view(int layer, int slot, TokenRange r) const;
    void truncate(int slot, int64_t len) { s_.truncate(slot, len); }
    void reset(int slot) { s_.reset(slot); }

    uint8_t* key_base(int layer) const { return s_.base(0, layer); }
    float* scale_base(int layer) const { return reinterpret_cast<float*>(s_.base(1, layer)); }
    size_t key_mapped_bytes() const { return s_.mapped_bytes(0); }
    size_t scale_mapped_bytes() const { return s_.mapped_bytes(1); }
    size_t key_offset(int slot, int64_t pos) const { return s_.offset(0, slot, pos); }
    size_t scale_offset(int slot, int64_t pos) const { return s_.offset(1, slot, pos); }  // bytes
    uint64_t reserved_bytes() const { return s_.reserved_bytes(); }

private:
    int k_heads_;
    detail::PlaneStore s_;
};

// ---- GDP recurrent state ---------------------------------------------------------
class GdpStateStore {
public:
    struct Config {
        int n_layers = 32;   // GDP layers
        int n_slots = 1;     // sequences + snapshot scratch slots
        GdpShape shape;
    };
    explicit GdpStateStore(const Config& c);
    ~GdpStateStore();
    GdpStateStore(const GdpStateStore&) = delete;
    GdpStateStore& operator=(const GdpStateStore&) = delete;

    static size_t layer_stride(const GdpShape& s);               // layer_bytes rounded to 256
    static size_t slot_stride(const GdpShape& s, int n_layers);  // rounded to 16 KiB

    int n_layers() const { return n_layers_; }
    int n_slots() const { return n_slots_; }
    const GdpShape& shape() const { return shape_; }
    size_t layer_stride() const { return layer_stride_; }
    size_t slot_stride() const { return slot_stride_; }

    uint8_t* block(int slot, int layer) const;  // opaque block of shape().layer_bytes()
    float* S(int slot, int layer) const;
    float* conv_q(int slot, int layer) const;
    float* conv_k(int slot, int layer) const;
    float* conv_v(int slot, int layer) const;

    void reset(int slot);             // zero: sequence start
    void copy(int src, int dst);      // whole-slot snapshot / restore

    uint8_t* base() const { return base_; }
    size_t offset(int slot, int layer) const {
        return size_t(slot) * slot_stride_ + size_t(layer) * layer_stride_;
    }
    uint64_t reserved_bytes() const { return mapped_; }

private:
    void check(int slot, int layer) const;
    int n_layers_, n_slots_;
    GdpShape shape_;
    size_t layer_stride_, slot_stride_, mapped_;
    uint8_t* base_ = nullptr;
};

}  // namespace nemo
