// MetalBackend: dispatches the verified kernels behind the Backend seam (backend.hpp).
//
// Kernel sources are compiled at construction from <source_root>/kernels/... with
// MTLMathModeSafe (same as the kernel harnesses that verified them):
//   kernels/gdp/gdp_kernels.metal       gdp_conv_silu, gdp_gates, gdp_recurrence_f32_c{1,2,4}, gdp_out_gate
//   kernels/dsa/dsa_kernels.metal       dsa_kv_append, dsa_indexer_k_append, dsa_indexer_scores_q{1,8},
//                                       dsa_topk, dsa_sparse_mqa_mma, dsa_mqa_merge (split-K, mqa round),
//                                       dsa_indexer_scores_mma, dsa_topk_mt_{clear,hist0..2,count,emit}
//                                       (perf-dsa-indexer round: same bits, faster routes)
//   kernels/mxfp4/mxfp4_kernels.metal   mxfp4_matvec_f32, mxfp4_matvec_f32_batched
//   kernels/backend/backend_kernels.metal  dense_matvec_{bf16,f32,fp8,i8}, dense_matmul_{bf16,f32,fp8,i8}_t,
//                                       dense_matvec_{bf16,i8,fp8}_wide_t{1,8} (readout-class: lm head,
//                                       int8 / fp8 dense projections), ffn_act
//   kernels/backend/glue_kernels.metal  wide_read_norm, wide_write, rmsnorm_rows, layer_norm_rows,
//                                       vec_add, moe_combine
//   kernels/backend/mma_kernels.metal   dense_mma_{i8,fp8}{,_xs}, dense_mma_bf16_xs, dense_mma_reduce{,4} (prefill projections
//                                       on the tensor units; Metal 4 language, optional: compiled
//                                       only when the device supports it, else never routed to)
//   kernels/mxfp4/mxfp4_mma_kernels.metal  mxfp4_mma_t16{,_xs} (routed experts of prefill-sized forwards on the
//                                       tensor units, perf-expert-mma round; Metal 4, optional, compiled
//                                       only with BackendOptions::mma_experts_min > 0)
//   kernels/vision/vision_kernels.metal vision_rope_pairs, vision_silu_mul, vision_gelu_tanh,
//                                       vision_attn_hd{8,16,32,64,128} (image encoder, vision round)
//
// Memory (unified): register_region() wraps page-aligned host regions (weight mmap, KV /
// indexer planes, GDP state store, expert arena, the model's workspace + load-time FP8
// weights) in no-copy MTLBuffers. An op argument inside a region is bound at its byte
// offset -- the kernels read weights and write KV rows / recurrent state / activations in
// place. register_const() snapshots small immutable host vectors once (norm weights, conv
// taps) into device buffers. Anything else is staged through a bump-allocated shared
// scratch buffer (inputs copied in at encode time, outputs copied back after a wait).
// Intermediates an op owns end to end live in private buffers reused by every call (the
// serial encoder + tracked hazards order the reuse): split-K MMA planes, split-K MQA
// partials, DSA indexer scores + top-k state (scratch_stats() reports all of them).
//
// Execution (batching round, REPORT-batching.md):
//   synchronous (default): every op = encode into the open command buffer, commit, wait --
//     the pre-batching contract, kept for op-level tests and wrappers.
//   deferred (set_deferred(true), what NemoModel asks for): ops are appended to ONE open
//     command buffer (one serial compute encoder: each dispatch sees the previous ones'
//     writes); submit() commits it and returns a ticket, wait(t) blocks until every
//     command buffer up to t completed. Command buffers on the queue execute in commit
//     order; every buffer is hazard-tracked, so a later command buffer never overtakes an
//     earlier one on shared memory. An op with a STAGED output (host memory outside the
//     registered regions) flushes before returning, so its output is visible as before.
//   op timing (set_op_timing(true), kernel events): each op gets its own compute encoder
//     with a start/end-of-encoder timestamp sample (stage-boundary counters; Apple GPUs
//     cannot sample at dispatch boundaries), resolved when its command buffer completes.
//     Costs one encoder switch per op; off by default.
//   command-buffer trace (env NEMO_CB_TRACE=<csv>, experts-gap round): per committed command
//     buffer its op / dispatch / expert-call counts, host commit + completion-seen time and
//     GPUStartTime / GPUEndTime, written at teardown (tools/cb_trace.py summarizes). No encoder
//     changes: measures the decode timeline as it runs with kernel events off.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <mach/mach_time.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/backend.hpp"

#ifndef NEMO_SOURCE_ROOT
#define NEMO_SOURCE_ROOT ""
#endif

namespace nemo {
namespace {

// Parameter blocks: byte-identical to the kernels' structs.
struct DenseParams { uint32_t rows, cols, n, s_rows, s_cols; };
struct ActParams { uint32_t n; float c; };
struct ConvParams { uint32_t T, C; };
struct GateParams { uint32_t T, H, NH, neg_eig, has_lb; float lb; };
struct PrepParams { uint32_t cq, ck, cv, pad; GateParams g; };   // gdp_prep (dense-wide round)
static_assert(sizeof(PrepParams) == 40, "PrepParams layout");
struct RecParams { uint32_t T, H, NH, DV, l2norm; float scale, eps; };
struct OutParams { uint32_t T, D, G, norm_before_gate; float eps; };
struct KVAppendParams { uint32_t T, pos0; float amax_floor; };
struct IKAppendParams { uint32_t T, pos0; float eps, amax_floor; uint32_t bf16, norm; };
struct ScoreParams { uint32_t C, pos0, nkeys, ld; float weights_scale, q_amax_floor; };
struct TopkParams { uint32_t C, pos0, ld, K; };
struct ScoreMmaParams { uint32_t C, pos0, nkeys, ld; float weights_scale, q_amax_floor; uint32_t kpt, pad; };   // == dsa_kernels.metal
struct TopkMtParams { uint32_t C, pos0, ld, K, nseg, seg_len, row_stride, pad; };   // == dsa_kernels.metal
constexpr uint32_t kTmtSlab = 5128, kTmtNT = 256;   // == TMT_SLAB (uints before the slab counts), TMT_NT
constexpr uint32_t kSmQ = 16, kSmKt = 32;           // == SM_Q, SM_KT (dsa_indexer_scores_mma)

// dsa_indexer_scores_mma keys per threadgroup: >= ~1024 threadgroups per call when the keys allow
// (the M5 Max has 40 GPU cores; fewer, longer threadgroups measured slower), 256..512 keys, a
// multiple of the 32-key tile. Small calls (a threadgroup is latency-bound: ~47 us at 256 keys)
// drop the floor to 128 / 64 keys while that keeps >= 128 threadgroups -- e.g. 4K keys x 64 rows
// 54 -> 49 us, 4K x 16 47 -> 22 us (REPORT-perf-dsa-indexer.md §3). Never changes a result.
uint32_t scores_mma_kpt(size_t nkeys, size_t rows) {
    const size_t qb = (rows + kSmQ - 1) / kSmQ, kb = std::max<size_t>(1, 1024 / qb);
    size_t kmin = 256;
    while (kmin > 64 && (nkeys + kmin - 1) / kmin * qb < 128) kmin /= 2;
    const size_t k = std::clamp<size_t>((nkeys + kb - 1) / kb, kmin, 512);
    return uint32_t((k + kSmKt - 1) / kSmKt * kSmKt);
}
struct MQAParams { uint32_t T, pos0, K, nsplit, dense; float sm_scale_log2; uint32_t split_keys, split_min; };
static_assert(sizeof(MQAParams) == 32, "MQAParams must match dsa_kernels.metal");
struct MergeParams { uint32_t T, nsplit; };
struct MatvecParams { uint32_t N, K; };
struct BatchedMatvecParams { uint32_t N, K, n_calls; };
struct MatvecCall { uint64_t w, s, x, y; };
struct GroupedMatvecParams { uint32_t N, K, n_tiles; };
struct GroupTile { uint64_t w, s; uint32_t c0, n; };   // == mxfp4_kernels.metal GroupTile (24 B)
struct CallXY { uint64_t x, y; };
constexpr uint32_t kGroupMax = 8, kGroupSlots = 6;     // == backend_kernels.metal GROUP_MAX / GROUP_SLOTS
struct GroupEntry { DenseParams p; uint32_t dt, tg0, slots; uint64_t w, s, y; };
struct GroupParams { uint32_t n_entries, pad0, pad1, pad2; GroupEntry e[kGroupMax]; };
struct EpParams { uint32_t act; float clamp; uint32_t add, S; float w[16]; float r[16]; };   // == backend_kernels.metal
static_assert(sizeof(GroupEntry) == 56 && sizeof(GroupParams) == 464, "GroupParams must match backend_kernels.metal");
constexpr uint32_t kGroupTile = 8;                     // == MXFP4_GROUP_TILE
constexpr uint32_t kBatchRows = 2;                     // == MXFP4_BATCH_ROWS (wide batched kernel rows/simdgroup)
constexpr uint32_t kDenseTile = 8;                     // == backend_kernels.metal DENSE_TILE
struct MmaParams { uint32_t rows, cols, n, s_rows, s_cols, klen; };   // == mma_kernels.metal
struct MmaReduceParams { uint32_t count, splits; };
constexpr uint32_t kMmaTM = 64, kMmaTN = 64, kMmaK = 32;   // == MMA_TM / MMA_TN / MMA_KC
constexpr uint32_t kMmaSmallTM = 16, kMmaSmallTN = 128;   // the mma_dense_small build of the same file
constexpr const char* kMmaSmallSuffix = "@16x128";
constexpr uint32_t kMmaMaxSplit = 8;
struct ExpMmaParams { uint32_t N, K, n_tiles, act; float clamp; };   // == mxfp4_mma_kernels.metal
constexpr uint32_t kExpMmaTile = 16, kExpMmaRows = 128, kExpMmaK = 32;   // == mxfp4_mma_t16: TM, TN, KC
constexpr uint32_t kMaxS = 16;   // == glue_kernels.metal MAXS
struct ReadNormParams { uint32_t S, D; float eps; float coef[kMaxS]; };
struct WriteParams { uint32_t S, D, n; float w[kMaxS]; float r[kMaxS]; };
struct RowParams { uint32_t D; float eps; uint32_t has_w; };
struct RowStrideParams { uint32_t D; float eps; uint32_t has_w; uint32_t stride; };
struct AddParams { uint32_t count; };
struct CombineParams { uint32_t n, L, n_calls; };
struct CopyParams { uint32_t count; };
struct RopeParams { uint32_t n, heads, pairs, has_k; };   // == vision_kernels.metal
struct EltParams { uint32_t count; };
struct AttnParams { uint32_t nq, nk, heads; float scale; };

[[noreturn]] void fail(const std::string& m, NSError* e = nil) {
    throw std::runtime_error("metal backend: " + m + (e ? std::string(": ") + e.localizedDescription.UTF8String : ""));
}

uint32_t u32(int64_t v) {
    if (v < 0 || v > int64_t(UINT32_MAX)) fail("dimension out of uint32 range");
    return uint32_t(v);
}

// Integer environment override (A/B runs without a rebuild); unset / empty / unparsable: unchanged.
void env_int(const char* name, int& v) {
    const char* s = std::getenv(name);
    if (!s || !*s) return;
    char* end = nullptr;
    const long x = std::strtol(s, &end, 10);
    if (end && *end == 0 && x >= INT32_MIN && x <= INT32_MAX) v = int(x);
}

// Threads per row for the per-token reductions: a multiple of 32, <= 256, >= the row
// width when it is small.
size_t row_threads(int D) { return std::min<size_t>(256, std::max<size_t>(32, (size_t(D) + 31) / 32 * 32)); }

class MetalBackend final : public Backend {
public:
    explicit MetalBackend(const BackendOptions& o) : opt_(o) {
        @autoreleasepool {
            dev_ = MTLCreateSystemDefaultDevice();
            if (!dev_) fail("no Metal device");
            q_ = [dev_ newCommandQueue];
            page_ = size_t(getpagesize());
            calibrate(true);
            if (const char* tp = std::getenv("NEMO_CB_TRACE"); tp && *tp) {
                trace_ = true;
                trace_path_ = tp;
            }
            env_int("NEMO_MQA_SPLIT_KEYS", opt_.mqa_split_keys);
            env_int("NEMO_MQA_SPLIT_MIN", opt_.mqa_split_min);
            env_int("NEMO_DSA_SCORES_MMA", opt_.dsa_scores_mma);
            env_int("NEMO_DSA_TOPK_MT_MIN", opt_.dsa_topk_mt_min);
            env_int("NEMO_DSA_TOPK_MT_SEG", topk_mt_seg_);   // tuning only: segment length (0 = auto)
            std::string root = o.source_root;
            if (root.empty()) root = NEMO_SOURCE_ROOT;
            if (root.empty()) {
                const char* env = std::getenv("NEMO_SOURCE_ROOT");
                if (env) root = env;
            }
            if (root.empty()) fail("no kernel source root (BackendOptions::source_root / NEMO_SOURCE_ROOT)");
            load(root + "/kernels/gdp/gdp_kernels.metal",
                 {"gdp_conv_silu", "gdp_gates", "gdp_prep", "gdp_recurrence_f32_c1", "gdp_recurrence_f32_c2", "gdp_recurrence_f32_c4",
                  "gdp_out_gate"});
            load(root + "/kernels/dsa/dsa_kernels.metal",
                 {"dsa_kv_append", "dsa_indexer_k_append", "dsa_indexer_scores_q1", "dsa_indexer_scores_q8", "dsa_topk",
                  "dsa_sparse_mqa_mma", "dsa_mqa_merge", "dsa_indexer_scores_mma", "dsa_topk_mt_clear", "dsa_topk_mt_hist0",
                  "dsa_topk_mt_hist1", "dsa_topk_mt_hist2", "dsa_topk_mt_count", "dsa_topk_mt_emit"});
            load(root + "/kernels/mxfp4/mxfp4_kernels.metal", {"mxfp4_matvec_f32", "mxfp4_matvec_f32_batched", "mxfp4_matvec_f32_grouped",
                                                               "mxfp4_matvec_f32_grouped_t2", "mxfp4_matvec_f32_grouped_t4"});
            load(root + "/kernels/backend/backend_kernels.metal",
                 {"dense_matvec_bf16", "dense_matvec_f32", "dense_matvec_fp8", "dense_matvec_i8", "dense_matvec_bf16_wide_t1",
                  "dense_matvec_bf16_wide_t8", "dense_matvec_i8_wide_t1", "dense_matvec_i8_wide_t8",
                  "dense_matvec_fp8_wide_t1", "dense_matvec_fp8_wide_t8", "ffn_act", "dense_matmul_bf16_t",
                  "dense_matmul_f32_t", "dense_matmul_fp8_t", "dense_matmul_i8_t", "dense_matmul_bf16_sw1r1",
                  "dense_matmul_bf16_sw2r1", "dense_matmul_bf16_sw4r1", "dense_matmul_fp8_sw1r2", "dense_matmul_fp8_sw2r2",
                  "dense_matmul_fp8_sw4r2", "dense_group_wide_t1", "dense_group_wide_t8", "dense_matvec_i8_wide_ep_t1",
                  "dense_matvec_i8_wide_ep_t8", "dense_matvec_fp8_wide_ep_t1", "dense_matvec_fp8_wide_ep_t8",
                  "dense_matvec_bf16_wide_ep_t1", "dense_matvec_bf16_wide_ep_t8", "dense_matvec_bf16_wide_t2",
                  "dense_matvec_bf16_wide_t4", "dense_matvec_i8_wide_t2", "dense_matvec_i8_wide_t4",
                  "dense_matvec_fp8_wide_t2", "dense_matvec_fp8_wide_t4", "dense_group_wide_t2", "dense_group_wide_t4",
                  "dense_matvec_i8_wide_ep_t2", "dense_matvec_i8_wide_ep_t4", "dense_matvec_fp8_wide_ep_t2",
                  "dense_matvec_fp8_wide_ep_t4", "dense_matvec_bf16_wide_ep_t2", "dense_matvec_bf16_wide_ep_t4"});
            load(root + "/kernels/backend/glue_kernels.metal",
                 {"wide_read_norm", "wide_read_norm2", "wide_write", "rmsnorm_rows", "rmsnorm_rows_strided", "layer_norm_rows", "vec_add", "moe_combine", "moe_combine_indexed", "vec_copy16"});
            load(root + "/kernels/vision/vision_kernels.metal",
                 {"vision_rope_pairs", "vision_silu_mul", "vision_gelu_tanh", "vision_attn_hd8", "vision_attn_hd16",
                  "vision_attn_hd32", "vision_attn_hd64", "vision_attn_hd128"});
            if (opt_.mma_dense_min > 0)
                mma_ok_ = load_metal4(root + "/kernels/backend/mma_kernels.metal",
                                      {"dense_mma_i8", "dense_mma_fp8", "dense_mma_i8_xs", "dense_mma_fp8_xs", "dense_mma_bf16_xs",
                                       "dense_mma_reduce4", "dense_mma_reduce"},
                                      256);
            if (opt_.mma_dense_small > 0)
                mma_small_ok_ = load_metal4(root + "/kernels/backend/mma_kernels.metal",
                                            {"dense_mma_i8_xs", "dense_mma_fp8_xs", "dense_mma_bf16_xs", "dense_mma_reduce4",
                                             "dense_mma_reduce"},
                                            128, @{@"MMA_TM" : @(kMmaSmallTM), @"MMA_TN" : @(kMmaSmallTN)}, kMmaSmallSuffix);
            if (opt_.mma_experts_min > 0)
                mma_exp_ok_ = load_metal4(root + "/kernels/mxfp4/mxfp4_mma_kernels.metal", {"mxfp4_mma_t16", "mxfp4_mma_t16_xs"}, 128);
            if ([dev_ supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary])
                for (id<MTLCounterSet> cs in dev_.counterSets)
                    if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) ts_set_ = cs;
            if (opt_.dsa_scores_mma < 0) {
                scores_probe_ = true;
                scores_mma_ = scores_mma_probe();
            } else {
                scores_mma_ = opt_.dsa_scores_mma > 0;
            }
            calibrate(true);
        }
    }

    ~MetalBackend() override {
        try {
            flush();
        } catch (...) {
            // a failed command buffer at teardown: nothing left to report to
        }
        dump_cb_trace();
    }

    BackendKind kind() const override { return BackendKind::Metal; }
    int expert_batch() const override { return std::max(1, opt_.expert_batch); }

    void check_dims(const ref::GdpDims& g, const ref::DsaDims& d) const override {
        if (g.DK != 128) throw std::invalid_argument("metal backend: GDP kernels are compiled for qk_head_dim 128 (GDP_DK)");
        if (g.KCONV != 4) throw std::invalid_argument("metal backend: gdp_conv_silu is a 4-tap kernel (conv_kernel_size 4)");
        if (d.HQ != 16 || d.HD != 256 || d.group != 128)
            throw std::invalid_argument("metal backend: DSA kernels are compiled for 16 query heads x head_dim 256 (scale group 128)");
        if (d.HI != 4 || d.DI != 128)
            throw std::invalid_argument("metal backend: DSA indexer kernels are compiled for 4 heads x 128");
    }

    void register_region(const void* base, size_t len) override {
        if (!base || !len) return;
        const uintptr_t b = reinterpret_cast<uintptr_t>(base);
        if (b % page_) return;                               // not wrappable: ops stage through scratch
        const size_t rl = (len + page_ - 1) / page_ * page_;
        // Above maxBufferLength (38.88 GiB on the M5 Max) no single no-copy buffer can wrap the
        // range: it stays unbound and every op touching it is staged per call. Recorded
        // (unbound_regions) so NemoModel can fail the load for the expert arena instead of
        // silently degrading (perf-arena-automax).
        if (rl > dev_.maxBufferLength) {
            note_unbound(rl);
            return;
        }
        if (auto it = regions_.find(b); it != regions_.end() && it->second.len == len) {
            ++it->second.refs;                               // the same range again: nest
            return;
        }
        // Inside an existing region (vision round: the encoder's weight ranges inside a
        // whole-mapping dense region): bound through that region's buffer; remembered so the
        // matching unregister_region is a no-op instead of dropping someone else's region.
        if (Arg a; resolve_region(base, len, a)) {
            ++covered_[{b, len}];
            return;
        }
        @autoreleasepool {
            id<MTLBuffer> buf = [dev_ newBufferWithBytesNoCopy:const_cast<void*>(base) length:rl
                                                       options:MTLResourceStorageModeShared deallocator:nil];
            if (!buf) {
                note_unbound(rl);   // newBufferWithBytesNoCopy refused it (e.g. 39 GiB on the M5 Max)
                return;
            }
            regions_[b] = Region{b, len, buf};
        }
        update_outer();
    }

    MemLimits mem_limits() const override {
        return MemLimits{uint64_t(dev_.maxBufferLength), uint64_t(dev_.recommendedMaxWorkingSetSize)};
    }
    bool bound_in_place(const void* p, size_t len) const override {
        Arg a;
        return p && len && resolve_region(p, len, a);
    }
    UnboundRegions unbound_regions() const override { return unbound_; }
    StagingInfo staging_info() const override {
        uint64_t now = stage_buf_ ? uint64_t(stage_buf_.length) : 0;
        for (id<MTLBuffer> r : retired_) now += uint64_t(r.length);
        return StagingInfo{now, std::max(stage_peak_, now)};
    }

    void unregister_region(const void* base, size_t len) override {
        if (!base || !len) return;
        const uintptr_t b = reinterpret_cast<uintptr_t>(base);
        if (auto c = covered_.find({b, len}); c != covered_.end()) {
            if (--c->second == 0) covered_.erase(c);
            return;
        }
        auto it = regions_.find(b);
        if (it == regions_.end() || it->second.len != len) return;
        if (--it->second.refs > 0) return;
        flush();   // queued work may still read / write it; after this nothing references the buffer
        regions_.erase(it);
        update_outer();
    }

    void register_const(const void* p, size_t len) override {
        if (!p || !len) return;
        if (Arg a; resolve_region(p, len, a)) return;   // already bound in place
        const uintptr_t b = reinterpret_cast<uintptr_t>(p);
        const size_t need = (len + 255) / 256 * 256;
        if (!const_buf_ || const_used_ + need > const_buf_.length) {
            const size_t cap = std::max<size_t>(size_t(4) << 20, need);
            const_buf_ = [dev_ newBufferWithLength:cap options:MTLResourceStorageModeShared];
            if (!const_buf_) fail("const buffer allocation failed");
            const_used_ = 0;
        }
        std::memcpy(static_cast<uint8_t*>(const_buf_.contents) + const_used_, p, len);
        consts_[b] = Region{b, len, const_buf_, NSUInteger(const_used_)};
        const_used_ += need;
    }

    std::vector<Residency> make_resident(const void* only = nullptr) override {
        flush();
        std::vector<Region*> rs;
        for (auto& kv : regions_)
            if (!kv.second.resident && (!only || kv.first == reinterpret_cast<uintptr_t>(only))) rs.push_back(&kv.second);
        std::sort(rs.begin(), rs.end(), [](const Region* a, const Region* b) { return a->len > b->len; });
        std::vector<Residency> out;
        const AddParams p{0u};   // count 0: the kernel only bounds-checks; binding the buffer is the point
        for (Region* r : rs) {
            r->resident = true;
            const auto t0 = std::chrono::steady_clock::now();
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [q_ commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
                const Arg a{r->buf, 0};
                dispatch(e, "vec_add", {a, a, a}, &p, sizeof p, MTLSizeMake(1, 1, 1), MTLSizeMake(64, 1, 1));
                [e endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) fail("residency command buffer failed", cb.error);
            }
            out.push_back(Residency{r->len, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count()});
        }
        return out;
    }

    // ------------------------------------------------------------------ batching
    void set_deferred(bool on) override {
        if (!on) flush();
        deferred_ = on;
    }
    bool deferred() const override { return deferred_; }

    uint64_t submit() override {
        if (!cb_) return issued_;
        end_encoder();
        [cb_ commit];
        ++stats_.command_buffers;
        CbTrace tr{};
        if (trace_) {
            tr.commit_s = host_seconds();
            tr.ops = uint32_t(stats_.ops - cb_ops0_);
            tr.dispatches = uint32_t(stats_.dispatches - cb_disp0_);
            tr.expert_calls = cb_expert_calls_;
            tr.experts_ops = cb_experts_ops_;
        }
        cb_ops0_ = stats_.ops;
        cb_disp0_ = stats_.dispatches;
        cb_expert_calls_ = cb_experts_ops_ = 0;
        inflight_.push_back(Inflight{++issued_, cb_, sb_, std::move(sb_seqs_), tr});
        cb_ = nil;
        sb_ = nil;
        sb_seqs_.clear();
        return issued_;
    }

    void wait(uint64_t t) override {
        if (!inflight_.empty() && inflight_.front().ticket <= t) ++stats_.waits;   // one host sync point
        while (!inflight_.empty() && inflight_.front().ticket <= t) {
            Inflight f = std::move(inflight_.front());
            inflight_.pop_front();
            @autoreleasepool {
                [f.cb waitUntilCompleted];
                if (f.cb.status != MTLCommandBufferStatusCompleted) fail("command buffer failed", f.cb.error);
                if (f.sb) collect_times(f);
                if (trace_) {
                    f.tr.ticket = f.ticket;
                    f.tr.gpu_start_s = f.cb.GPUStartTime;
                    f.tr.gpu_end_s = f.cb.GPUEndTime;
                    f.tr.done_s = host_seconds();
                    cb_trace_.push_back(f.tr);
                }
            }
        }
        if (inflight_.empty() && !cb_) {      // nothing references the staging memory any more
            stage_used_ = 0;
            stage_demand_ = 0;
            retired_.clear();
            retired_bytes_ = 0;
        }
    }

    BatchStats batch_stats() const override { return stats_; }

    // ------------------------------------------------------------------ op timing
    bool device_timing() const override { return ts_set_ != nil; }
    void set_op_timing(bool on) override {
        if (on && !ts_set_) return;
        if (on != timing_) flush();
        timing_ = on;
    }
    uint64_t op_seq() const override { return seq_; }
    void take_op_times(std::vector<OpTime>& out) override {
        out.insert(out.end(), times_.begin(), times_.end());
        times_.clear();
    }

    // ------------------------------------------------------------------ ops
    void matmul(const ref::DenseW& W, const float* X, int n, float* Y) override {
        ++seq_;
        if (n <= 0) return;
        const bool i8 = W.dt == ref::WDType::I8, f8 = W.dt == ref::WDType::F8E4M3, scaled = i8 || f8;
        if (scaled && (!W.scale || W.s_rows <= 0 || W.s_cols <= 0 || W.rows % W.s_rows || W.cols % W.s_cols))
            fail("matmul: FP8/I8 weight needs a block scale dividing its shape");
        if (i8 && (W.cols % 16 || (W.cols / W.s_cols) % 16))
            fail("matmul: I8 weight needs cols and the scale block width to be multiples of 16");
        Call c(*this);
        const size_t es = W.dt == ref::WDType::BF16 ? 2 : W.dt == ref::WDType::F32 ? 4 : 1;
        const Arg w = c.in(W.p, size_t(W.rows) * size_t(W.cols) * es);
        const Arg x = c.in(X, size_t(n) * size_t(W.cols) * 4);
        const Arg sc = scaled ? c.in(W.scale, size_t(W.s_rows) * size_t(W.s_cols) * 4) : x;
        const Arg y = c.out(Y, size_t(n) * size_t(W.rows) * 4);
        const DenseParams p{u32(W.rows), u32(W.cols), u32(n), u32(W.s_rows), u32(W.s_cols)};
        // Readout-class ("wide") kernels: several weights per lane per load, TB tokens per pass
        // (lm-head round; dense-quant round for every projection):
        //   I8    always, when W and X are 16-byte aligned (else the per-element i8 kernels);
        //   FP8   when marked `wide`, 16 | cols, 16 | the scale block width, 16-byte aligned;
        //   BF16  when marked `wide`, 4 | cols, W 8-byte / X 16-byte aligned.
        // Otherwise n > 1 (prefill chunks, verify): token-tiled kernel, one weight read per
        // kDenseTile tokens; bitwise the per-token kernel. n == 1 (decode): the per-token kernel.
        // The wide kernels' TB = 8 pass is bitwise their TB = 1 pass (test_metal_equiv), so
        // chunked prefill == token-by-token holds on every route.
        const bool al16 = w.off % 16 == 0 && x.off % 16 == 0;
        // Prefill-sized n (>= mma_dense_min): tensor-unit tiles (mma_kernels.metal) for int8,
        // wide FP8 and wide BF16 (the router gates; x as fp16 hi + lo, ~f32-class products).
        const bool bf = W.dt == ref::WDType::BF16;
        // mma_dense_small <= n below that: the same kernels with 16-token x 128-row tiles.
        const bool small = mma_small_n(n);
        if ((small || mma_full_n(n)) && (i8 || (W.wide && (f8 || bf))) && al16 &&
            W.cols % int(kMmaK) == 0 && (bf || (W.cols / W.s_cols) % 16 == 0)) {
            const bool xs = small || opt_.mma_dense_xs;
            mma_matmul(c, bf ? "dense_mma_bf16_xs" : i8 ? (xs ? "dense_mma_i8_xs" : "dense_mma_i8") : (xs ? "dense_mma_fp8_xs" : "dense_mma_fp8"), w, sc, x, y,
                       bf ? DenseParams{p.rows, p.cols, p.n, 1, 1} : p, small);
            return;
        }
        const bool wide = wide_kind(W, w.off, x.off) >= 0;
        const char* k = nullptr;
        uint32_t NSG = 4, gy = 0, TB = 1;
        if (wide) {
            TB = wide_tb(n);
            NSG = 8;   // probe (REPORT-lmhead.md §2): 8 simdgroups per threadgroup is best or tied at 262144 x 3072
            static const char* const kW[3][4] = {
                {"dense_matvec_i8_wide_t1", "dense_matvec_i8_wide_t2", "dense_matvec_i8_wide_t4", "dense_matvec_i8_wide_t8"},
                {"dense_matvec_fp8_wide_t1", "dense_matvec_fp8_wide_t2", "dense_matvec_fp8_wide_t4", "dense_matvec_fp8_wide_t8"},
                {"dense_matvec_bf16_wide_t1", "dense_matvec_bf16_wide_t2", "dense_matvec_bf16_wide_t4", "dense_matvec_bf16_wide_t8"}};
            k = kW[i8 ? 0 : f8 ? 1 : 2][tb_index(TB)];
            gy = (p.n + TB - 1) / TB;
        } else if (opt_.sw_dense_min > 0 && n >= opt_.sw_dense_min && n <= BackendOptions::kSwDenseMaxN &&
                   (W.dt == ref::WDType::BF16 || W.dt == ref::WDType::F8E4M3) && W.cols % 4 == 0 &&
                   w.off % (W.dt == ref::WDType::BF16 ? 8 : 4) == 0) {
            // Shuffle-wide kernels (spec-decode round): bitwise the per-token kernel, cost ~flat
            // in n up to TB = 4 (probe: tools/dense_sw_probe.mm). BF16 one row per simdgroup,
            // FP8 two (more bytes in flight per lane; probe-best). n > 4: ceil(n / 4) passes.
            TB = n == 1 ? 1 : n == 2 ? 2 : 4;
            static const char* const kBf[] = {"dense_matmul_bf16_sw1r1", "dense_matmul_bf16_sw2r1", "dense_matmul_bf16_sw4r1"};
            static const char* const kF8[] = {"dense_matmul_fp8_sw1r2", "dense_matmul_fp8_sw2r2", "dense_matmul_fp8_sw4r2"};
            const int ti = TB == 1 ? 0 : TB == 2 ? 1 : 2;
            k = bf ? kBf[ti] : kF8[ti];
            const uint32_t R = bf ? 1 : 2;
            gy = (p.n + TB - 1) / TB;
            c.run([&](id<MTLComputeCommandEncoder> e) {
                dispatch(e, k, {w, sc, x, y}, &p, sizeof p, MTLSizeMake((p.rows + NSG * R - 1) / (NSG * R), gy, 1),
                         MTLSizeMake(32 * NSG, 1, 1));
            });
            return;
        } else {
            const bool tiled = opt_.tile_dense && n > 1;
            k = W.dt == ref::WDType::BF16 ? (tiled ? "dense_matmul_bf16_t" : "dense_matvec_bf16")
                : W.dt == ref::WDType::F32 ? (tiled ? "dense_matmul_f32_t" : "dense_matvec_f32")
                : i8                       ? (tiled ? "dense_matmul_i8_t" : "dense_matvec_i8")
                                           : (tiled ? "dense_matmul_fp8_t" : "dense_matvec_fp8");
            gy = tiled ? (p.n + kDenseTile - 1) / kDenseTile : p.n;
        }
        c.run([&](id<MTLComputeCommandEncoder> e) {
            dispatch(e, k, {w, sc, x, y}, &p, sizeof p, MTLSizeMake((p.rows + NSG - 1) / NSG, gy, 1), MTLSizeMake(32 * NSG, 1, 1));
        });
    }

    // Tokens per pass of the wide kernels for an n-token projection: 1 (decode), 8 (n > 1), or
    // with wide_small_tb 2 (n == 2) / 4 (n == 3..4) -- bitwise the same per-token results.
    uint32_t wide_tb(int n) const {
        if (n <= 1) return 1;
        if (opt_.wide_small_tb) return n == 2 ? 2 : n <= 4 ? 4 : 8;
        return 8;
    }
    static int tb_index(uint32_t tb) { return tb == 1 ? 0 : tb == 2 ? 1 : tb == 4 ? 2 : 3; }

    // matmul()'s wide route for W read at byte offset `woff` with X at `xoff`: the grouped
    // kernel's dtype index (0 int8, 1 fp8, 2 bf16), or -1 when matmul() takes another kernel.
    static int wide_kind(const ref::DenseW& W, NSUInteger woff, NSUInteger xoff) {
        const bool al16 = woff % 16 == 0 && xoff % 16 == 0;
        if (W.dt == ref::WDType::I8) return al16 ? 0 : -1;
        if (W.dt == ref::WDType::F8E4M3)
            return W.wide && W.cols % 16 == 0 && (W.cols / W.s_cols) % 16 == 0 && al16 ? 1 : -1;
        if (W.dt == ref::WDType::BF16) return W.wide && W.cols % 4 == 0 && woff % 8 == 0 && xoff % 16 == 0 ? 2 : -1;
        return -1;
    }
    // Prefill-MMA round: does matmul() route this weight, at these bound offsets and n, onto the
    // tensor units? (keep in sync with matmul()'s MMA branch). matmul_group / matmul_ep fall back
    // to the default per-weight matmul() when true, so prefill chunks keep using the MMA route
    // instead of being captured by the grouped / epilogue wide kernels for n >= mma_dense_min
    // (and verify-sized calls in the mma_dense_small range).
    bool mma_full_n(int n) const { return mma_ok_ && opt_.mma_dense_min > 0 && n >= opt_.mma_dense_min; }
    bool mma_small_n(int n) const {
        return mma_small_ok_ && n >= opt_.mma_dense_small && !mma_full_n(n) && n <= BackendOptions::kMmaSmallMaxN;
    }
    bool mma_route(const ref::DenseW& W, NSUInteger woff, NSUInteger xoff, int n) const {
        if (!(mma_full_n(n) || mma_small_n(n)) || !W.p || woff % 16 || xoff % 16) return false;
        const bool i8 = W.dt == ref::WDType::I8, f8 = W.dt == ref::WDType::F8E4M3, bf = W.dt == ref::WDType::BF16;
        if (!(i8 || (W.wide && (f8 || bf)))) return false;
        if (W.cols <= 0 || W.cols % int(kMmaK)) return false;
        if (!bf && (W.s_cols <= 0 || (W.cols / W.s_cols) % 16)) return false;
        return true;
    }
    // Byte offset a pointer will be bound at: its registered region's, else 0 (staged:
    // scratch offsets are 256-aligned, so alignment checks on 0 are exact).
    NSUInteger bound_off(const void* p, size_t bytes, bool input) const {
        Arg a{nil, 0};
        if (resolve_region(p, bytes, a) || (input && resolve_in(consts_, p, bytes, a))) return a.off;
        return 0;
    }

    // Dense-wide round: the whole group in ONE dispatch (dense_group_wide_t{1,8}) when every
    // weight takes matmul()'s wide route with this X (same kernels per row: bitwise the
    // per-matrix dispatches); anything else -- or more than kGroupMax weights -- falls back
    // to one matmul() per weight. W / scale / Y buffers are bound in up to kGroupSlots slots;
    // more distinct buffers than that: the same wide kernels, one dispatch per weight.
    void matmul_group(const ref::DenseW* const* Ws, float* const* Ys, int k, const float* X, int n) override {
        if (k <= 1 || n <= 0 || k > int(kGroupMax) || !X) return Backend::matmul_group(Ws, Ys, k, X, n);
        const int cols = Ws[0]->cols;
        const NSUInteger xoff = bound_off(X, size_t(n) * size_t(cols) * 4, true);
        for (int i = 0; i < k; ++i) {   // prefill-sized n: let per-weight matmul() take the MMA route
            const ref::DenseW& W = *Ws[i];
            const size_t es = W.dt == ref::WDType::BF16 ? 2 : 1;
            if (W.p && W.rows > 0 && mma_route(W, bound_off(W.p, size_t(W.rows) * size_t(W.cols) * es, true), xoff, n))
                return Backend::matmul_group(Ws, Ys, k, X, n);
        }
        for (int i = 0; i < k; ++i) {
            const ref::DenseW& W = *Ws[i];
            const bool scaled = W.dt == ref::WDType::I8 || W.dt == ref::WDType::F8E4M3;
            if (W.cols != cols || !W.p || !Ys[i] || W.rows <= 0 ||
                (scaled && (!W.scale || W.s_rows <= 0 || W.s_cols <= 0 || W.rows % W.s_rows || W.cols % W.s_cols)) ||
                (W.dt == ref::WDType::I8 && (W.cols % 16 || (W.cols / W.s_cols) % 16)))
                return Backend::matmul_group(Ws, Ys, k, X, n);
            const size_t es = W.dt == ref::WDType::BF16 ? 2 : 1;
            if (wide_kind(W, bound_off(W.p, size_t(W.rows) * size_t(W.cols) * es, true), xoff) < 0)
                return Backend::matmul_group(Ws, Ys, k, X, n);
        }
        ++seq_;
        Call c(*this);
        const Arg x = c.in(X, size_t(n) * size_t(cols) * 4);
        constexpr uint32_t NSG = 8;   // == matmul()'s wide grid
        const uint32_t TB = wide_tb(n);
        GroupParams gp{};
        gp.n_entries = uint32_t(k);
        struct One { Arg w, sc, y; DenseParams p; int kind; };
        std::vector<One> ones;
        std::vector<id<MTLBuffer>> slots;
        auto slot_of = [&](id<MTLBuffer> b) {
            for (size_t j = 0; j < slots.size(); ++j)
                if (slots[j] == b) return uint32_t(j);
            slots.push_back(b);
            return uint32_t(slots.size() - 1);
        };
        uint32_t tg = 0;
        for (int i = 0; i < k; ++i) {
            const ref::DenseW& W = *Ws[i];
            const bool scaled = W.dt == ref::WDType::I8 || W.dt == ref::WDType::F8E4M3;
            const size_t es = W.dt == ref::WDType::BF16 ? 2 : 1;
            One o;
            o.w = c.in(W.p, size_t(W.rows) * size_t(W.cols) * es);
            o.sc = scaled ? c.in(W.scale, size_t(W.s_rows) * size_t(W.s_cols) * 4) : x;
            o.y = c.out(Ys[i], size_t(n) * size_t(W.rows) * 4);
            o.p = DenseParams{u32(W.rows), u32(W.cols), u32(n), u32(scaled ? W.s_rows : 0), u32(scaled ? W.s_cols : 0)};
            o.kind = wide_kind(W, o.w.off, x.off);
            if (o.kind < 0) fail("matmul_group: wide route changed after binding");
            GroupEntry& e = gp.e[i];
            e.p = o.p;
            e.dt = uint32_t(o.kind);
            e.tg0 = tg;
            tg += (o.p.rows + NSG - 1) / NSG;
            e.slots = slot_of(o.w.buf) | slot_of(scaled ? o.sc.buf : o.w.buf) << 4 | slot_of(o.y.buf) << 8;   // bf16: no scale
            e.w = o.w.off;
            e.s = scaled ? o.sc.off : o.w.off;
            e.y = o.y.off;
            ones.push_back(o);
        }
        const uint32_t gy = (uint32_t(n) + TB - 1) / TB;
        c.run([&](id<MTLComputeCommandEncoder> e) {
            if (slots.size() <= kGroupSlots) {
                Arg b[kGroupSlots];
                for (size_t j = 0; j < kGroupSlots; ++j) b[j] = Arg{slots[j < slots.size() ? j : 0], 0};
                static const char* const kG[] = {"dense_group_wide_t1", "dense_group_wide_t2", "dense_group_wide_t4",
                                                 "dense_group_wide_t8"};
                dispatch(e, kG[tb_index(TB)], {b[0], b[1], b[2], b[3], b[4], b[5], x},
                         &gp, sizeof gp, MTLSizeMake(tg, gy, 1), MTLSizeMake(32 * NSG, 1, 1));
                return;
            }
            static const char* const kT[4][3] = {
                {"dense_matvec_i8_wide_t1", "dense_matvec_fp8_wide_t1", "dense_matvec_bf16_wide_t1"},
                {"dense_matvec_i8_wide_t2", "dense_matvec_fp8_wide_t2", "dense_matvec_bf16_wide_t2"},
                {"dense_matvec_i8_wide_t4", "dense_matvec_fp8_wide_t4", "dense_matvec_bf16_wide_t4"},
                {"dense_matvec_i8_wide_t8", "dense_matvec_fp8_wide_t8", "dense_matvec_bf16_wide_t8"}};
            for (const One& o : ones)
                dispatch(e, kT[tb_index(TB)][o.kind], {o.w, o.sc, x, o.y}, &o.p, sizeof o.p,
                         MTLSizeMake((o.p.rows + NSG - 1) / NSG, gy, 1), MTLSizeMake(32 * NSG, 1, 1));
        });
    }

    // Dense-wide round: matmul + its elementwise epilogue (ffn_act / add / wide_write) in ONE
    // dispatch (dense_matvec_{i8,fp8,bf16}_wide_ep_t{1,8}) when W takes matmul()'s wide route;
    // the reduction is the wide kernel's and the elementwise math is the glue kernels' (bitwise
    // the op sequence). Anything else: matmul() + the separate ops (Backend default).
    void matmul_ep(const ref::DenseW& W, const float* X, int n, float* Y, const MatmulEpilogue& ep) override {
        const bool scaled = W.dt == ref::WDType::I8 || W.dt == ref::WDType::F8E4M3;
        if (n <= 0 || !X || !W.p || !Y || W.rows <= 0 || W.cols <= 0 || (ep.add && !ep.add_out) ||
            (ep.ww_streams && (ep.ww_S < 1 || ep.ww_S > 16 || !ep.ww_write || !ep.ww_retention)) ||
            (scaled && (!W.scale || W.s_rows <= 0 || W.s_cols <= 0 || W.rows % W.s_rows || W.cols % W.s_cols)) ||
            (W.dt == ref::WDType::I8 && (W.cols % 16 || (W.cols / W.s_cols) % 16)))
            return Backend::matmul_ep(W, X, n, Y, ep);
        const size_t es = W.dt == ref::WDType::BF16 ? 2 : 1;
        const NSUInteger woff = bound_off(W.p, size_t(W.rows) * size_t(W.cols) * es, true);
        const NSUInteger xoff = bound_off(X, size_t(n) * size_t(W.cols) * 4, true);
        if (mma_route(W, woff, xoff, n)) return Backend::matmul_ep(W, X, n, Y, ep);   // matmul() then separate epilogue ops
        const int kind = wide_kind(W, woff, xoff);
        if (kind < 0) return Backend::matmul_ep(W, X, n, Y, ep);
        ++seq_;
        Call c(*this);
        const size_t N = size_t(n), R = size_t(W.rows);
        const Arg w = c.in(W.p, R * size_t(W.cols) * es);
        const Arg x = c.in(X, N * size_t(W.cols) * 4);
        const Arg sc = scaled ? c.in(W.scale, size_t(W.s_rows) * size_t(W.s_cols) * 4) : x;
        const Arg y = c.out(Y, N * R * 4);
        const Arg a = ep.add ? c.in(ep.add, N * R * 4) : y;
        const Arg ao = ep.add ? c.out(ep.add_out, N * R * 4) : y;
        const Arg st = ep.ww_streams ? c.io(ep.ww_streams, N * size_t(ep.ww_S) * R * 4) : y;
        if (wide_kind(W, w.off, x.off) != kind) fail("matmul_ep: wide route changed after binding");
        const DenseParams p{u32(W.rows), u32(W.cols), u32(n), u32(scaled ? W.s_rows : 0), u32(scaled ? W.s_cols : 0)};
        EpParams e{ep.act ? 1u : 0u, ep.act_clamp, ep.add ? 1u : 0u, ep.ww_streams ? u32(ep.ww_S) : 0u, {}, {}};
        for (int s = 0; s < int(e.S); ++s) {   // == wide_write's w, r (ref::wide_write), bit for bit
            e.w[s] = 2.f * ref::sigmoid(ep.ww_write[s]);
            e.r[s] = 1.f - ep.ww_max_forget * ref::sigmoid(-ep.ww_retention[s]);
        }
        constexpr uint32_t NSG = 8;   // == matmul()'s wide grid
        const uint32_t TB = wide_tb(n);
        static const char* const kT[4][3] = {
            {"dense_matvec_i8_wide_ep_t1", "dense_matvec_fp8_wide_ep_t1", "dense_matvec_bf16_wide_ep_t1"},
            {"dense_matvec_i8_wide_ep_t2", "dense_matvec_fp8_wide_ep_t2", "dense_matvec_bf16_wide_ep_t2"},
            {"dense_matvec_i8_wide_ep_t4", "dense_matvec_fp8_wide_ep_t4", "dense_matvec_bf16_wide_ep_t4"},
            {"dense_matvec_i8_wide_ep_t8", "dense_matvec_fp8_wide_ep_t8", "dense_matvec_bf16_wide_ep_t8"}};
        c.run([&](id<MTLComputeCommandEncoder> enc) {
            [enc setBytes:&e length:sizeof e atIndex:5];
            [enc setBuffer:a.buf offset:a.off atIndex:6];
            [enc setBuffer:ao.buf offset:ao.off atIndex:7];
            [enc setBuffer:st.buf offset:st.off atIndex:8];
            dispatch(enc, kT[tb_index(TB)][kind], {w, sc, x, y}, &p, sizeof p,
                     MTLSizeMake((p.rows + NSG - 1) / NSG, (p.n + TB - 1) / TB, 1), MTLSizeMake(32 * NSG, 1, 1));
        });
    }

    void gdp_mixer(const ref::GdpDims& d, const ref::GdpParams& gp, int n, const GdpProj& in, ref::GdpState st,
                   float* y) override {
        ++seq_;
        if (n <= 0) return;
        const size_t N = size_t(n), cq = size_t(d.cq()), ck = size_t(d.ck()), cv = size_t(d.cv()), nb = size_t(d.H * d.NH),
                     H = size_t(d.H), hv = size_t(d.H) * size_t(d.DV), K1 = size_t(d.KCONV - 1);
        Call c(*this);
        const Arg qp = c.in(in.q, N * cq * 4), kp = c.in(in.k, N * ck * 4), vp = c.in(in.v, N * cv * 4);
        const Arg bp = c.in(in.b, N * nb * 4), ap = c.in(in.a, N * H * 4), zp = c.in(in.z, N * hv * 4);
        const Arg wq = c.in(gp.q_conv.data(), cq * 16), wk = c.in(gp.k_conv.data(), ck * 16), wv = c.in(gp.v_conv.data(), cv * 16);
        const Arg alog = c.in(gp.A_log.data(), H * 4), dtb = c.in(gp.dt_bias.data(), H * 4), onw = c.in(gp.o_norm.data(), hv * 4);
        const Arg csq = c.io(st.conv_q, K1 * cq * 4), csk = c.io(st.conv_k, K1 * ck * 4), csv = c.io(st.conv_v, K1 * cv * 4);
        const Arg S = c.io(st.S, H * size_t(d.DK) * size_t(d.DV) * 4);
        // Conv outputs, gates and the recurrence output: dead once this call's out gate ran, so
        // they live in ONE private buffer reused by every GDP call (perf2-budget-exact; the
        // dsa_scores_ pattern: serial encoder + tracked hazards order the reuse). Staged, a
        // deferred prefill chunk held all 32 layers' planes (N x 74 KB each on the real model)
        // until its command buffer completed.
        auto al = [](size_t b) { return (b + 255) / 256 * 256; };
        const size_t oq = 0, ok = oq + al(N * cq * 4), ov = ok + al(N * ck * 4), ob = ov + al(N * cv * 4),
                     og = ob + al(N * nb * 4), oo = og + al(N * H * 4), gtot = oo + al(N * hv * 4);
        grow_private(gdp_scr_, gtot, size_t(1) << 20, "gdp scratch");
        const Arg qc{gdp_scr_, NSUInteger(oq)}, kc{gdp_scr_, NSUInteger(ok)}, vc{gdp_scr_, NSUInteger(ov)};
        const Arg beta{gdp_scr_, NSUInteger(ob)}, g{gdp_scr_, NSUInteger(og)}, o{gdp_scr_, NSUInteger(oo)};
        const Arg out = c.out(y, N * hv * 4);
        const ConvParams pq{u32(n), u32(cq)}, pk{u32(n), u32(ck)}, pv{u32(n), u32(cv)};
        const GateParams pg{u32(n), u32(d.H), u32(d.NH), 0u, gp.has_lower_bound ? 1u : 0u, gp.lower_bound};
        const int cps = d.DV % 4 == 0 ? 2 : d.DV % 2 == 0 ? 2 : 1;
        int sgs = 4;
        while (sgs > 1 && d.DV % (cps * sgs)) sgs /= 2;
        const RecParams pr{u32(n), u32(d.H), u32(d.NH), u32(d.DV), 1u, 1.f / std::sqrt(float(d.DK)), gp.l2_eps};
        const OutParams po{u32(n), u32(hv), u32(d.DV), 0u, gp.norm_eps};
        const char* rec = cps == 1 ? "gdp_recurrence_f32_c1" : cps == 2 ? "gdp_recurrence_f32_c2" : "gdp_recurrence_f32_c4";
        c.run([&](id<MTLComputeCommandEncoder> e) {
            auto conv = [&](const Arg& x, const Arg& w, const Arg& cs, const Arg& yy, const ConvParams& p) {
                dispatch(e, "gdp_conv_silu", {x, w, cs, yy}, &p, sizeof p, MTLSizeMake((p.C + 63) / 64, 1, 1), MTLSizeMake(64, 1, 1));
            };
            if (opt_.gdp_fused_prep) {   // dense-wide round: the 3 convs + gates in one dispatch (bitwise)
                const PrepParams pp{u32(cq), u32(ck), u32(cv), 0u, pg};
                const size_t nth = cq + ck + cv + N * (nb + H);
                dispatch(e, "gdp_prep", {qp, wq, csq, qc, kp, wk, csk, kc, vp, wv, csv, vc, bp, ap, alog, dtb, beta, g}, &pp,
                         sizeof pp, MTLSizeMake((nth + 63) / 64, 1, 1), MTLSizeMake(64, 1, 1));
            } else {
                conv(qp, wq, csq, qc, pq);
                conv(kp, wk, csk, kc, pk);
                conv(vp, wv, csv, vc, pv);
                dispatch(e, "gdp_gates", {bp, ap, alog, dtb, beta, g}, &pg, sizeof pg,
                         MTLSizeMake((nb + H + 31) / 32, N, 1), MTLSizeMake(32, 1, 1));
            }
            dispatch(e, rec, {qc, kc, vc, beta, g, S, o}, &pr, sizeof pr,
                     MTLSizeMake((size_t(d.DV) + size_t(cps * sgs) - 1) / size_t(cps * sgs), H, 1), MTLSizeMake(32 * size_t(sgs), 1, 1));
            const size_t ntg = std::min<size_t>(256, size_t(d.DV));
            dispatch(e, "gdp_out_gate", {o, zp, onw, out}, &po, sizeof po, MTLSizeMake(H, N, 1), MTLSizeMake(ntg, 1, 1));
        });
    }

    void dsa_kv_append(const ref::DsaDims& d, int n, const float* k, const float* v, uint8_t* k_rows, uint8_t* v_rows,
                       size_t rb, float amax_floor) override {
        ++seq_;
        if (n <= 0) return;
        if (rb != size_t(d.kv_plane_row_bytes())) fail("KV plane row bytes != DsaDims::kv_plane_row_bytes()");
        const size_t N = size_t(n);
        Call c(*this);
        const Arg ka = c.in(k, N * size_t(d.HD) * 4), va = c.in(v, N * size_t(d.HD) * 4);
        const Arg kc = c.out(k_rows, N * rb), vc = c.out(v_rows, N * rb);
        const KVAppendParams p{u32(n), 0u, amax_floor};
        c.run([&](id<MTLComputeCommandEncoder> e) {
            dispatch(e, "dsa_kv_append", {ka, va, kc, vc}, &p, sizeof p, MTLSizeMake(N, 1, 1), MTLSizeMake(128, 1, 1));
        });
    }

    void dsa_indexer_k_append(const ref::DsaDims& d, int n, const float* k_raw, const float* ln_w, const float* ln_b,
                              float eps, uint8_t* key_rows, float* key_scales) override {
        ++seq_;
        if (n <= 0) return;
        const size_t N = size_t(n), DI = size_t(d.DI);
        Call c(*this);
        const Arg k = c.in(k_raw, N * DI * 4), w = c.in(ln_w, DI * 4), b = c.in(ln_b, DI * 4);
        const Arg kc = c.out(key_rows, N * DI), ks = c.out(key_scales, N * 4);
        const IKAppendParams p{u32(n), 0u, eps, 0.f, 1u, 1u};
        c.run([&](id<MTLComputeCommandEncoder> e) {
            dispatch(e, "dsa_indexer_k_append", {k, w, b, kc, ks}, &p, sizeof p, MTLSizeMake(N, 1, 1), MTLSizeMake(32, 1, 1));
        });
    }

    // Indexer scores + top-k (perf-dsa-indexer round). The [rows, ld] fp32 scores live in ONE
    // private buffer reused by every call (dsa_scores_): a call's scores are dead once its top-k
    // ran, and the serial encoder + tracked hazards order the reuse (as mqa_part_ / mma_part_).
    // Before this round each call staged them through the shared scratch, so a deferred prefill
    // chunk held all 8 DSA layers' n x keys x 4 B until its command buffer completed (and the
    // staging buffer kept the doubled capacity for the process lifetime). A pass holds at most
    // BackendOptions::dsa_scores_bytes (or one row; 64 MiB = 64 rows x 256K keys, chunk 64 at 1M
    // context = 4 passes), so long contexts run in passes of `rows` queries: every
    // query's scores and selection depend on its own row only, so a pass split is bitwise.
    // Routes (all bitwise the pre-round kernels; BackendOptions::dsa_scores_mma / dsa_topk_mt_min):
    //   scores  rows == 1: dsa_indexer_scores_q1; >= kDsaScoresMmaMinN and the simdgroup-matrix
    //           kernel enabled (init probe): dsa_indexer_scores_mma; else dsa_indexer_scores_q8
    //   top-k   passes of <= kTopkMtMaxRows rows whose last query sees >= dsa_topk_mt_min keys:
    //           dsa_topk_mt_* (segments of seg_len keys); else dsa_topk (one threadgroup per row)
    void dsa_indexer_topk(const ref::DsaDims& d, int n, int64_t p0, const float* q, const float* w,
                          const uint8_t* key_rows, const float* key_scales, int32_t* idx) override {
        ++seq_;
        if (n <= 0) return;
        const size_t N = size_t(n), nkeys = size_t(p0) + N, K = size_t(d.topk), qd = size_t(d.HI * d.DI);
        Call c(*this);
        const Arg qa = c.in(q, N * qd * 4), wa = c.in(w, N * size_t(d.HI) * 4);
        const Arg kc = c.in(key_rows, nkeys * size_t(d.DI)), ks = c.in(key_scales, nkeys * 4);
        const Arg ix = c.out(idx, N * K * 4);
        // == ref::indexer_q_quant's ws, bit for bit
        const float ws = float(std::pow(double(d.DI), -0.5) * std::pow(double(d.HI), -0.5));
        const size_t ld_max = (nkeys + 3) & ~size_t(3);
        size_t rows = std::min(N, std::max<size_t>(1, opt_.dsa_scores_bytes / (ld_max * 4)));
        if (rows < N && rows > kSmQ) rows -= rows % kSmQ;   // full simdgroup-matrix query tiles
        grow_private(dsa_scores_, rows * ld_max * 4, size_t(1) << 20, "dsa scores");
        // > kTopkMtMaxRows rows: one threadgroup per row already fills the GPU (32 rows measured slower
        // below 64K keys, 64 rows at every length; REPORT-perf-dsa-indexer.md §3)
        const bool mt = opt_.dsa_topk_mt_min > 0 && nkeys >= size_t(opt_.dsa_topk_mt_min) && nkeys > K && rows <= kTopkMtMaxRows;
        TopkMtParams mp{};
        if (mt) {
            mp = topk_mt_layout(nkeys);
            grow_private(dsa_topk_, rows * size_t(mp.row_stride) * 4, size_t(1) << 20, "dsa top-k state");
        }
        c.run([&](id<MTLComputeCommandEncoder> e) {
            const Arg sc{dsa_scores_, 0};
            for (size_t r0 = 0; r0 < N; r0 += rows) {
                const size_t m = std::min(rows, N - r0), nk = size_t(p0) + r0 + m, ld = (nk + 3) & ~size_t(3);
                const Arg qr{qa.buf, qa.off + NSUInteger(r0 * qd * 4)}, wr{wa.buf, wa.off + NSUInteger(r0 * size_t(d.HI) * 4)};
                const Arg ir{ix.buf, ix.off + NSUInteger(r0 * K * 4)};
                const uint32_t pos = u32(p0 + int64_t(r0));
                const ScoreParams ps{u32(int64_t(m)), pos, u32(int64_t(nk)), u32(int64_t(ld)), ws, 0.f};
                if (m == 1 || !scores_mma_ || m < size_t(BackendOptions::kDsaScoresMmaMinN)) {
                    const uint32_t qb = m == 1 ? 1 : 8;
                    dispatch(e, qb == 1 ? "dsa_indexer_scores_q1" : "dsa_indexer_scores_q8", {qr, wr, kc, ks, sc}, &ps, sizeof ps,
                             MTLSizeMake((nk + 255) / 256, (m + qb - 1) / qb, 1), MTLSizeMake(256, 1, 1));
                } else {
                    const uint32_t kpt = scores_mma_kpt(nk, m);
                    const ScoreMmaParams pm{ps.C, ps.pos0, ps.nkeys, ps.ld, ps.weights_scale, ps.q_amax_floor, kpt, 0u};
                    dispatch(e, "dsa_indexer_scores_mma", {qr, wr, kc, ks, sc}, &pm, sizeof pm,
                             MTLSizeMake((nk + kpt - 1) / kpt, (m + kSmQ - 1) / kSmQ, 1), MTLSizeMake(128, 1, 1));
                }
                if (!mt) {
                    const TopkParams pt{u32(int64_t(m)), pos, u32(int64_t(ld)), u32(d.topk)};
                    dispatch(e, "dsa_topk", {sc, ir}, &pt, sizeof pt, MTLSizeMake(m, 1, 1), MTLSizeMake(1024, 1, 1));
                    continue;
                }
                TopkMtParams pm = mp;   // the segment layout of the whole call: fixed seg_len / nseg
                pm.C = u32(int64_t(m));
                pm.pos0 = pos;
                pm.ld = u32(int64_t(ld));
                pm.K = u32(d.topk);
                const Arg st{dsa_topk_, 0};
                const MTLSize grid = MTLSizeMake(pm.nseg, m, 1), tg = MTLSizeMake(kTmtNT, 1, 1);
                dispatch(e, "dsa_topk_mt_clear", {st}, &pm, sizeof pm, MTLSizeMake((5120 + kTmtNT - 1) / kTmtNT, m, 1), tg);
                dispatch(e, "dsa_topk_mt_hist0", {sc, st}, &pm, sizeof pm, grid, tg);
                dispatch(e, "dsa_topk_mt_hist1", {sc, st}, &pm, sizeof pm, grid, tg);
                dispatch(e, "dsa_topk_mt_hist2", {sc, st}, &pm, sizeof pm, grid, tg);
                dispatch(e, "dsa_topk_mt_count", {sc, st}, &pm, sizeof pm, grid, tg);
                dispatch(e, "dsa_topk_mt_emit", {sc, ir, st}, &pm, sizeof pm, grid, tg);
            }
        });
    }

    // Multi-threadgroup top-k segment layout for rows of up to `nkeys` keys: seg_len a multiple of
    // 2048 (slabs of seg_len / 8, multiples of 32), ~32 segments per row (decode: 32 threadgroups),
    // at most kTmtMaxSeg; row_stride = histograms + derived state + per-slab counts (uints).
    TopkMtParams topk_mt_layout(size_t nkeys) const {
        size_t seg = topk_mt_seg_ > 0 ? (size_t(topk_mt_seg_) + 2047) / 2048 * 2048 : 0;
        if (!seg) seg = std::max<size_t>(2048, ((nkeys + 63) / 64 + 2047) / 2048 * 2048);
        while ((nkeys + seg - 1) / seg > kTmtMaxSeg) seg *= 2;
        TopkMtParams p{};
        p.nseg = u32(int64_t((nkeys + seg - 1) / seg));
        p.seg_len = u32(int64_t(seg));
        p.row_stride = (kTmtSlab + p.nseg * 16 + 3) & ~3u;
        return p;
    }

    void grow_private(__strong id<MTLBuffer>& b, size_t bytes, size_t min_cap, const char* what) {
        if (b && size_t(b.length) >= bytes) return;
        size_t cap = b ? size_t(b.length) : min_cap;
        while (cap < bytes) cap *= 2;
        b = [dev_ newBufferWithLength:cap options:MTLResourceStorageModePrivate];   // old one: retained by queued work
        if (!b) fail(std::string(what) + " buffer allocation failed");
    }

    // Init probe for dsa_indexer_scores_mma (BackendOptions::dsa_scores_mma = -1): both scores
    // kernels on adversarial synthetic inputs -- every finite e4m3 key code (subnormals, -0, the
    // extremes), query rows spanning 2^-12..2^8 so the per-row fp8 q covers the whole e4m3 range,
    // mixed-sign head weights, a causal edge and partial key / query tiles -- must agree bit for
    // bit over every score. Most of these fp32 sums round (rounding order matters), so a device
    // whose simdgroup-matrix step does not accumulate as a sequential fma chain fails here and
    // keeps the scalar kernels. ~1 ms, synchronous, own buffers.
    bool scores_mma_probe() {
        constexpr uint32_t C = 37, HI = 4, DI = 128, NK = 2 * 256 + 45, P0 = NK - C - 9;   // last 9 keys are future
        uint64_t st = 0x9E3779B97F4A7C15ull;
        auto rnd = [&]() {   // splitmix64
            uint64_t z = (st += 0x9E3779B97F4A7C15ull);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
            return z ^ (z >> 31);
        };
        auto uni = [&]() { return double(rnd() >> 11) * 0x1p-53; };
        std::vector<float> q(size_t(C) * HI * DI), w(size_t(C) * HI), ks(NK);
        std::vector<uint8_t> kc(size_t(NK) * DI);
        for (float& x : q) x = float((rnd() & 1 ? -1.0 : 1.0) * std::ldexp(1.0 + uni(), int(rnd() % 21) - 12));
        for (float& x : w) x = float(uni() * 4.0 - 1.0);
        for (size_t i = 0; i < kc.size(); ++i) {
            uint8_t b = uint8_t(i < 256 ? i : rnd() & 0xFF);
            if ((b & 0x7F) == 0x7F) b ^= 1;   // no NaN codes (the engine's encoder never writes them)
            kc[i] = b;
        }
        for (float& x : ks) x = std::ldexp(1.0f, int(rnd() % 9) - 12);
        const uint32_t ld = (NK + 3) & ~3u;
        const ScoreParams ps{C, P0, NK, ld, float(std::pow(128.0, -0.5) * std::pow(4.0, -0.5)), 0.f};
        @autoreleasepool {
            auto buf = [&](const void* p, size_t bytes) { return [dev_ newBufferWithBytes:p length:bytes options:MTLResourceStorageModeShared]; };
            id<MTLBuffer> bq = buf(q.data(), q.size() * 4), bw = buf(w.data(), w.size() * 4), bk = buf(kc.data(), kc.size()),
                          bs = buf(ks.data(), ks.size() * 4);
            std::vector<uint32_t> poison(size_t(C) * ld, 0x7FC0DEADu);
            id<MTLBuffer> o1 = buf(poison.data(), poison.size() * 4), o2 = buf(poison.data(), poison.size() * 4);
            if (!bq || !bw || !bk || !bs || !o1 || !o2) return false;
            id<MTLCommandBuffer> cb = [q_ commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
            const Arg aq{bq, 0}, aw{bw, 0}, ak{bk, 0}, as{bs, 0};
            dispatch(e, "dsa_indexer_scores_q8", {aq, aw, ak, as, Arg{o1, 0}}, &ps, sizeof ps,
                     MTLSizeMake((NK + 255) / 256, (C + 7) / 8, 1), MTLSizeMake(256, 1, 1));
            const ScoreMmaParams pm{C, P0, NK, ld, ps.weights_scale, 0.f, 256u, 0u};   // 3 key blocks, the last partial
            dispatch(e, "dsa_indexer_scores_mma", {aq, aw, ak, as, Arg{o2, 0}}, &pm, sizeof pm,
                     MTLSizeMake((NK + 255) / 256, (C + kSmQ - 1) / kSmQ, 1), MTLSizeMake(128, 1, 1));
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return false;
            return std::memcmp(o1.contents, o2.contents, poison.size() * 4) == 0;
        }
    }

    // Split-K (mqa round, BackendOptions::mqa_split_keys / mqa_split_min): the split layout
    // comes from topk alone (mqa_split) and, inside the kernel, from each query's own key
    // count (dsa_kernels.metal mqa_chunk) -- never from n or p0, so a token's arithmetic is
    // the same in any chunk. A call whose queries all have <= split_min keys (short context)
    // runs the single-split kernel straight into `out`: bitwise what the split launch + merge
    // would give (split 0 holds every key, the merge of one split is exact), one dispatch.
    // Otherwise grid (nsplit, rows) writes per-split partials into one private buffer reused by
    // every call (serial encoder + tracked hazards order the reuse; at most kMqaPartBytes, so
    // long prefill chunks run in passes of `rows` queries), then dsa_mqa_merge -> out.
    struct MqaSplit { uint32_t nsplit, keys, min; };
    MqaSplit mqa_split(int topk) const {
        if (opt_.mqa_split_keys <= 0 || topk <= 0) return {1u, 0u, 0u};
        const int64_t ns = (int64_t(topk) + opt_.mqa_split_keys - 1) / opt_.mqa_split_keys;
        return {uint32_t(std::clamp<int64_t>(ns, 1, BackendOptions::kMqaMaxSplit)), uint32_t(opt_.mqa_split_keys),
                uint32_t(std::max(0, opt_.mqa_split_min))};
    }

    void dsa_sparse_mqa(const ref::DsaDims& d, int n, int64_t p0, const float* q, const uint8_t* k_rows,
                        const uint8_t* v_rows, size_t rb, const int32_t* idx, float* out) override {
        ++seq_;
        if (n <= 0) return;
        const size_t N = size_t(n), nrows = size_t(p0) + N, qd = size_t(d.HQ) * size_t(d.HD), K = size_t(d.topk);
        Call c(*this);
        const Arg qa = c.in(q, N * qd * 4), kc = c.in(k_rows, nrows * rb), vc = c.in(v_rows, nrows * rb);
        const Arg ix = c.in(idx, N * K * 4);
        const Arg o = c.out(out, N * qd * 4);
        const float sl2 = float(std::pow(double(d.HD), -0.5) * 1.4426950408889634);
        const MqaSplit sp = mqa_split(d.topk);
        const int64_t max_keys = std::min<int64_t>(int64_t(K), p0 + n);   // the last query's key count
        if (sp.nsplit <= 1 || max_keys <= int64_t(sp.min)) {
            // nsplit = 1: the split's normalized output IS the final output (no merge pass).
            const Arg lse = c.scratch(N * size_t(d.HQ) * 4);
            const MQAParams p{u32(n), u32(p0), u32(d.topk), 1u, 0u, sl2, 0u, 0u};
            c.run([&](id<MTLComputeCommandEncoder> e) {
                dispatch(e, "dsa_sparse_mqa_mma", {qa, kc, vc, ix, o, lse}, &p, sizeof p, MTLSizeMake(1, N, 1), MTLSizeMake(128, 1, 1));
            });
            return;
        }
        const size_t ns = sp.nsplit, HQ = size_t(d.HQ);
        const size_t per_q = ns * HQ * (size_t(d.HD) + 1) * 4;   // o_part + lse_part bytes per query
        const size_t rows = std::min(N, std::max<size_t>(1, kMqaPartBytes / per_q));
        const size_t lse_off = (rows * ns * qd * 4 + 255) / 256 * 256, bytes = lse_off + rows * ns * HQ * 4;
        if (!mqa_part_ || mqa_part_.length < bytes) {
            size_t cap = mqa_part_ ? size_t(mqa_part_.length) : size_t(1) << 20;
            while (cap < bytes) cap *= 2;
            mqa_part_ = [dev_ newBufferWithLength:cap options:MTLResourceStorageModePrivate];   // old one: retained by queued work
            if (!mqa_part_) fail("mqa partial buffer allocation failed");
        }
        const Arg op{mqa_part_, 0}, lp{mqa_part_, NSUInteger(lse_off)};
        c.run([&](id<MTLComputeCommandEncoder> e) {
            for (size_t r0 = 0; r0 < N; r0 += rows) {
                const size_t m = std::min(rows, N - r0);
                const Arg qr{qa.buf, qa.off + NSUInteger(r0 * qd * 4)}, ir{ix.buf, ix.off + NSUInteger(r0 * K * 4)};
                const Arg orow{o.buf, o.off + NSUInteger(r0 * qd * 4)};
                const MQAParams p{u32(int64_t(m)), u32(p0 + int64_t(r0)), u32(d.topk), sp.nsplit, 0u, sl2, sp.keys, sp.min};
                const MergeParams mp{u32(int64_t(m)), sp.nsplit};
                dispatch(e, "dsa_sparse_mqa_mma", {qr, kc, vc, ir, op, lp}, &p, sizeof p, MTLSizeMake(ns, m, 1), MTLSizeMake(128, 1, 1));
                dispatch(e, "dsa_mqa_merge", {op, lp, orow}, &mp, sizeof mp, MTLSizeMake(HQ, m, 1), MTLSizeMake(size_t(d.HD), 1, 1));
            }
        });
    }

    // Batched (3 dispatches for any number of calls) when every span lies in one weight
    // buffer (the arena region) and every x / y in one buffer each -- always the case for
    // NemoModel (arena + workspace). Otherwise one w1 / act / w2 triple per call.
    void experts(const ExpertShape& s, const ExpertCall* calls, int n_calls) override {
        ++seq_;
        if (n_calls <= 0) return;
        if (s.latent % 32 || s.hidden % 32) fail("MXFP4 expert dims must be multiples of 32");
        ++cb_experts_ops_;
        cb_expert_calls_ += uint32_t(n_calls);
        const size_t L = size_t(s.latent), H = size_t(s.hidden), NC = size_t(n_calls);
        Call c(*this);
        struct Bound { Arg w1, w1s, w2, w2s, x, y; };
        std::vector<Bound> bs;
        bs.reserve(NC);
        bool one = true;
        for (size_t i = 0; i < NC; ++i) {
            const uint8_t* sp = calls[i].span;
            bs.push_back(Bound{c.in(sp + s.w1, H * L / 2), c.in(sp + s.w1s, H * L / 32), c.in(sp + s.w2, L * H / 2),
                               c.in(sp + s.w2s, L * H / 32), c.in(calls[i].x, L * 4), c.out(calls[i].y, L * 4)});
            const Bound& b = bs.back(), &f = bs.front();
            one = one && b.w1.buf == f.w1.buf && b.w1s.buf == f.w1.buf && b.w2.buf == f.w1.buf && b.w2s.buf == f.w1.buf &&
                  b.x.buf == f.x.buf && b.y.buf == f.y.buf && b.x.off % 4 == 0 && b.y.off % 4 == 0;
        }
        const MatvecParams p1{u32(int64_t(H)), u32(int64_t(L))}, p2{u32(int64_t(L)), u32(int64_t(H))};
        const ActParams pa{u32(int64_t(H * (one ? NC : 1))), s.clamp};
        constexpr size_t NSG = 4;
        // Tensor-unit route (perf-expert-mma round, BackendOptions::mma_experts_min): a forward of
        // >= mma_experts_min tokens puts EVERY call on mxfp4_mma_t16{,_xs} -- tiles of <= 16
        // consecutive calls of one expert x 128 rows, ffn_act fused into the w1 store, 2 dispatches.
        // Every call takes the same kernel whatever its expert's call count, so a call's result
        // depends only on its own x and expert (chunk-size invariant). Needs 16-byte aligned x rows
        // and 8-byte aligned packed weight rows (K % 32 is checked above), and a clamped activation
        // (0 < clamp <= 128: the w2 input relu^2(clamp * tanh) <= clamp^2 stays far inside fp16);
        // otherwise -- and for decode / verify sized forwards -- the SIMD kernels below, bit for
        // bit as before.
        if (one && mma_exp_ok_ && opt_.mma_experts_min > 0 && s.tokens >= opt_.mma_experts_min && L % kExpMmaK == 0 &&
            H % kExpMmaK == 0 && s.clamp > 0.f && s.clamp <= 128.f) {
            bool fits = true;
            for (size_t i = 0; i < NC && fits; ++i) {
                const Bound& b = bs[i];
                fits = b.x.off % 16 == 0 && b.w1.off % 8 == 0 && b.w2.off % 8 == 0;
            }
            if (fits) {
                const Arg h = expert_hidden(NC * H * 4);
                std::vector<GroupTile> g1, g2;
                std::vector<CallXY> xy1(NC), xy2(NC);
                for (size_t i = 0; i < NC; ++i) {
                    xy1[i] = CallXY{bs[i].x.off / 4, h.off / 4 + i * H};
                    xy2[i] = CallXY{h.off / 4 + i * H, bs[i].y.off / 4};
                }
                for (size_t i = 0; i < NC;) {
                    size_t j = i + 1;
                    while (j < NC && j - i < kExpMmaTile && calls[j].span == calls[i].span) ++j;
                    const Bound& b = bs[i];
                    g1.push_back(GroupTile{b.w1.off, b.w1s.off, uint32_t(i), uint32_t(j - i)});
                    g2.push_back(GroupTile{b.w2.off, b.w2s.off, uint32_t(i), uint32_t(j - i)});
                    i = j;
                }
                const size_t NT = g1.size();
                const Arg t1 = c.in(g1.data(), NT * sizeof(GroupTile)), t2 = c.in(g2.data(), NT * sizeof(GroupTile));
                const Arg c1 = c.in(xy1.data(), NC * sizeof(CallXY)), c2 = c.in(xy2.data(), NC * sizeof(CallXY));
                const Arg W{bs[0].w1.buf, 0}, X{bs[0].x.buf, 0}, Y{bs[0].y.buf, 0}, Hb{h.buf, 0};
                const ExpMmaParams q1{p1.N, p1.K, u32(int64_t(NT)), 1u, s.clamp}, q2{p2.N, p2.K, u32(int64_t(NT)), 0u, s.clamp};
                const char* k = opt_.mma_experts_xs ? "mxfp4_mma_t16_xs" : "mxfp4_mma_t16";
                c.run([&](id<MTLComputeCommandEncoder> e) {
                    dispatch(e, k, {W, X, Hb, t1, c1}, &q1, sizeof q1, MTLSizeMake((H + kExpMmaRows - 1) / kExpMmaRows, NT, 1),
                             MTLSizeMake(128, 1, 1));
                    dispatch(e, k, {W, Hb, Y, t2, c2}, &q2, sizeof q2, MTLSizeMake((L + kExpMmaRows - 1) / kExpMmaRows, NT, 1),
                             MTLSizeMake(128, 1, 1));
                });
                return;
            }
        }
        // Calls of one expert are consecutive (NemoModel issues them expert-major): if any
        // expert serves more than one call (prefill chunks), run the grouped kernel, which
        // reads each expert's weights once per tile of <= kGroupTile calls. Decode (one call
        // per expert) keeps the batched kernel. Both are bitwise the per-call kernel.
        size_t max_group = 0;
        if (one && opt_.group_experts)
            for (size_t i = 0, g = 0; i < NC; ++i) {
                g = i > 0 && calls[i].span == calls[i - 1].span ? g + 1 : 1;
                max_group = std::max(max_group, g);
            }
        if (one && max_group > 1) {
            const Arg h = expert_hidden(NC * H * 4);
            std::vector<GroupTile> g1, g2;
            std::vector<CallXY> xy1(NC), xy2(NC);
            for (size_t i = 0; i < NC; ++i) {
                xy1[i] = CallXY{bs[i].x.off / 4, h.off / 4 + i * H};
                xy2[i] = CallXY{h.off / 4 + i * H, bs[i].y.off / 4};
            }
            // Smallest tile >= the largest group (verify forwards: groups of 1-3 calls).
            const size_t tile = max_group <= 2 ? 2 : max_group <= 4 ? 4 : kGroupTile;
            const char* gk = tile == 2 ? "mxfp4_matvec_f32_grouped_t2" : tile == 4 ? "mxfp4_matvec_f32_grouped_t4"
                                                                                 : "mxfp4_matvec_f32_grouped";
            for (size_t i = 0; i < NC;) {
                size_t j = i + 1;
                while (j < NC && j - i < tile && calls[j].span == calls[i].span) ++j;
                const Bound& b = bs[i];
                g1.push_back(GroupTile{b.w1.off, b.w1s.off, uint32_t(i), uint32_t(j - i)});
                g2.push_back(GroupTile{b.w2.off, b.w2s.off, uint32_t(i), uint32_t(j - i)});
                i = j;
            }
            const size_t NT = g1.size();
            const Arg t1 = c.in(g1.data(), NT * sizeof(GroupTile)), t2 = c.in(g2.data(), NT * sizeof(GroupTile));
            const Arg c1 = c.in(xy1.data(), NC * sizeof(CallXY)), c2 = c.in(xy2.data(), NC * sizeof(CallXY));
            const Arg W{bs[0].w1.buf, 0}, X{bs[0].x.buf, 0}, Y{bs[0].y.buf, 0}, Hb{h.buf, 0};
            const GroupedMatvecParams q1{p1.N, p1.K, u32(int64_t(NT))}, q2{p2.N, p2.K, u32(int64_t(NT))};
            c.run([&](id<MTLComputeCommandEncoder> e) {
                dispatch(e, gk, {W, X, Hb, t1, c1}, &q1, sizeof q1, MTLSizeMake((H + NSG - 1) / NSG, NT, 1),
                         MTLSizeMake(32 * NSG, 1, 1));
                dispatch(e, "ffn_act", {h}, &pa, sizeof pa, MTLSizeMake((NC * H + 63) / 64, 1, 1), MTLSizeMake(64, 1, 1));
                dispatch(e, gk, {W, Hb, Y, t2, c2}, &q2, sizeof q2, MTLSizeMake((L + NSG - 1) / NSG, NT, 1),
                         MTLSizeMake(32 * NSG, 1, 1));
            });
            return;
        }
        if (one) {
            const Arg h = expert_hidden(NC * H * 4);
            std::vector<MatvecCall> t1(NC), t2(NC);
            for (size_t i = 0; i < NC; ++i) {
                const Bound& b = bs[i];
                t1[i] = MatvecCall{b.w1.off, b.w1s.off, b.x.off / 4, h.off / 4 + i * H};
                t2[i] = MatvecCall{b.w2.off, b.w2s.off, h.off / 4 + i * H, b.y.off / 4};
            }
            const Arg a1 = c.in(t1.data(), NC * sizeof(MatvecCall)), a2 = c.in(t2.data(), NC * sizeof(MatvecCall));
            const Arg W{bs[0].w1.buf, 0}, X{bs[0].x.buf, 0}, Y{bs[0].y.buf, 0}, Hb{h.buf, 0};
            const BatchedMatvecParams q1{p1.N, p1.K, u32(int64_t(NC))}, q2{p2.N, p2.K, u32(int64_t(NC))};
            c.run([&](id<MTLComputeCommandEncoder> e) {
                dispatch(e, "mxfp4_matvec_f32_batched", {W, X, Hb, a1}, &q1, sizeof q1,
                         MTLSizeMake((H + NSG * kBatchRows - 1) / (NSG * kBatchRows), NC, 1),
                         MTLSizeMake(32 * NSG, 1, 1));
                dispatch(e, "ffn_act", {h}, &pa, sizeof pa, MTLSizeMake((NC * H + 63) / 64, 1, 1), MTLSizeMake(64, 1, 1));
                dispatch(e, "mxfp4_matvec_f32_batched", {W, Hb, Y, a2}, &q2, sizeof q2,
                         MTLSizeMake((L + NSG * kBatchRows - 1) / (NSG * kBatchRows), NC, 1),
                         MTLSizeMake(32 * NSG, 1, 1));
            });
            return;
        }
        std::vector<Arg> hs;
        const size_t hstride = (H * 4 + 255) / 256 * 256;
        const Arg hb = expert_hidden(NC * hstride);
        for (size_t i = 0; i < NC; ++i) hs.push_back(Arg{hb.buf, NSUInteger(i * hstride)});
        c.run([&](id<MTLComputeCommandEncoder> e) {
            for (size_t i = 0; i < NC; ++i) {
                const Bound& b = bs[i];
                dispatch(e, "mxfp4_matvec_f32", {b.w1, b.w1s, b.x, hs[i]}, &p1, sizeof p1, MTLSizeMake((H + NSG - 1) / NSG, 1, 1),
                         MTLSizeMake(32 * NSG, 1, 1));
                dispatch(e, "ffn_act", {hs[i]}, &pa, sizeof pa, MTLSizeMake((H + 63) / 64, 1, 1), MTLSizeMake(64, 1, 1));
                dispatch(e, "mxfp4_matvec_f32", {b.w2, b.w2s, hs[i], b.y}, &p2, sizeof p2, MTLSizeMake((L + NSG - 1) / NSG, 1, 1),
                         MTLSizeMake(32 * NSG, 1, 1));
            }
        });
    }

    // ------------------------------------------------------------------ glue ops
    void wide_read_norm(int n, int S, int D, const float* streams, const float* logit, const float* norm_w, float eps,
                        float* out) override {
        ++seq_;
        if (n <= 0) return;
        if (S < 1 || S > int(kMaxS)) fail("wide_read_norm: unsupported number of residual streams");
        ReadNormParams p{u32(S), u32(D), eps, {}};
        for (int s = 0; s < S; ++s) p.coef[s] = ref::sigmoid(logit[s]);   // == ref::wide_read_norm's f, bit for bit
        const size_t N = size_t(n), SD = size_t(S) * size_t(D);
        Call c(*this);
        const Arg st = c.in(streams, N * SD * 4), w = c.in(norm_w, size_t(D) * 4), o = c.out(out, N * size_t(D) * 4);
        c.run([&](id<MTLComputeCommandEncoder> e) {
            dispatch(e, "wide_read_norm", {st, w, o}, &p, sizeof p, MTLSizeMake(N, 1, 1), MTLSizeMake(row_threads(D), 1, 1));
        });
    }

    void wide_read_norm2(int n, int S, int D, const float* streams, float eps, const float* logit_a, const float* norm_a,
                         float* out_a, const float* logit_b, const float* norm_b, float* out_b) override {
        ++seq_;
        if (n <= 0) return;
        if (S < 1 || S > int(kMaxS)) fail("wide_read_norm: unsupported number of residual streams");
        ReadNormParams pa{u32(S), u32(D), eps, {}}, pb{u32(S), u32(D), eps, {}};
        for (int s = 0; s < S; ++s) {   // == wide_read_norm's coef, bit for bit
            pa.coef[s] = ref::sigmoid(logit_a[s]);
            pb.coef[s] = ref::sigmoid(logit_b[s]);
        }
        const size_t N = size_t(n), SD = size_t(S) * size_t(D);
        Call c(*this);
        const Arg st = c.in(streams, N * SD * 4), wa = c.in(norm_a, size_t(D) * 4), wb = c.in(norm_b, size_t(D) * 4);
        const Arg oa = c.out(out_a, N * size_t(D) * 4), ob = c.out(out_b, N * size_t(D) * 4);
        c.run([&](id<MTLComputeCommandEncoder> e) {
            // dispatch() binds params at index 3 (after st, wa, oa); pb + wb / ob follow.
            [e setBuffer:wb.buf offset:wb.off atIndex:4];
            [e setBuffer:ob.buf offset:ob.off atIndex:5];
            [e setBytes:&pb length:sizeof pb atIndex:6];
            dispatch(e, "wide_read_norm2", {st, wa, oa}, &pa, sizeof pa, MTLSizeMake(N, 2, 1), MTLSizeMake(row_threads(D), 1, 1));
        });
    }

    void wide_write(int n, int S, int D, float* streams, const float* write_logit, const float* retention_logit,
                    float max_forget, const float* u) override {
        ++seq_;
        if (n <= 0) return;
        if (S < 1 || S > int(kMaxS)) fail("wide_write: unsupported number of residual streams");
        WriteParams p{u32(S), u32(D), u32(n), {}, {}};
        for (int s = 0; s < S; ++s) {                          // == ref::wide_write's w, r
            p.w[s] = 2.f * ref::sigmoid(write_logit[s]);
            p.r[s] = 1.f - max_forget * ref::sigmoid(-retention_logit[s]);
        }
        const size_t N = size_t(n);
        Call c(*this);
        const Arg st = c.io(streams, N * size_t(S) * size_t(D) * 4), ua = c.in(u, N * size_t(D) * 4);
        c.run([&](id<MTLComputeCommandEncoder> e) {
            dispatch(e, "wide_write", {st, ua}, &p, sizeof p, MTLSizeMake((size_t(D) + 63) / 64, N, 1), MTLSizeMake(64, 1, 1));
        });
    }

    void rmsnorm(int n, int D, const float* x, const float* w, float eps, float* out) override {
        ++seq_;
        if (n <= 0) return;
        const size_t N = size_t(n);
        Call c(*this);
        const Arg xa = c.in(x, N * size_t(D) * 4), wa = w ? c.in(w, size_t(D) * 4) : xa, o = c.out(out, N * size_t(D) * 4);
        const RowParams p{u32(D), eps, w ? 1u : 0u};
        c.run([&](id<MTLComputeCommandEncoder> e) {
            dispatch(e, "rmsnorm_rows", {xa, wa, o}, &p, sizeof p, MTLSizeMake(N, 1, 1), MTLSizeMake(row_threads(D), 1, 1));
        });
    }

    void rmsnorm_strided(int n, int D, size_t stride, const float* x, const float* w, float eps, float* out) override {
        if (n <= 0) {
            ++seq_;
            return;
        }
        if (stride < size_t(D) || stride > 0xFFFFFFFFull) return Backend::rmsnorm_strided(n, D, stride, x, w, eps, out);
        ++seq_;
        const size_t span = (size_t(n) - 1) * stride + size_t(D);   // floats from the first row start to the last row end
        Call c(*this);
        // out is in/out: a staged copy must carry the gaps between the rows (the other half)
        // back unchanged, so it is copied in too (registered memory binds in place either way).
        const Arg xa = c.in(x, span * 4), wa = w ? c.in(w, size_t(D) * 4) : xa, o = c.io(out, span * 4);
        const RowStrideParams p{u32(D), eps, w ? 1u : 0u, uint32_t(stride)};
        c.run([&](id<MTLComputeCommandEncoder> e) {
            dispatch(e, "rmsnorm_rows_strided", {xa, wa, o}, &p, sizeof p, MTLSizeMake(size_t(n), 1, 1),
                     MTLSizeMake(row_threads(D), 1, 1));
        });
    }

    void layer_norm(int n, int D, const float* x, const float* w, const float* b, float eps, float* out) override {
        ++seq_;
        if (n <= 0) return;
        const size_t N = size_t(n);
        Call c(*this);
        const Arg xa = c.in(x, N * size_t(D) * 4), wa = c.in(w, size_t(D) * 4), ba = c.in(b, size_t(D) * 4);
        const Arg o = c.out(out, N * size_t(D) * 4);
        const RowParams p{u32(D), eps, 1u};
        c.run([&](id<MTLComputeCommandEncoder> e) {
            dispatch(e, "layer_norm_rows", {xa, wa, ba, o}, &p, sizeof p, MTLSizeMake(N, 1, 1), MTLSizeMake(row_threads(D), 1, 1));
        });
    }

    void ffn_act(size_t count, float clamp, float* h) override {
        ++seq_;
        if (count == 0) return;
        Call c(*this);
        const Arg ha = c.io(h, count * 4);
        const ActParams p{u32(int64_t(count)), clamp};
        c.run([&](id<MTLComputeCommandEncoder> e) {
            dispatch(e, "ffn_act", {ha}, &p, sizeof p, MTLSizeMake((count + 63) / 64, 1, 1), MTLSizeMake(64, 1, 1));
        });
    }

    void add(size_t count, const float* a, const float* b, float* out) override {
        ++seq_;
        if (count == 0) return;
        Call c(*this);
        const Arg aa = c.in(a, count * 4), ba = c.in(b, count * 4), o = c.out(out, count * 4);
        const AddParams p{u32(int64_t(count))};
        c.run([&](id<MTLComputeCommandEncoder> e) {
            dispatch(e, "vec_add", {aa, ba, o}, &p, sizeof p, MTLSizeMake((count + 63) / 64, 1, 1), MTLSizeMake(64, 1, 1));
        });
    }

    void moe_combine(int n, int L, int n_calls, const int32_t* tok, const float* wt, const float* ys, float* r) override {
        ++seq_;
        if (n <= 0) return;
        const size_t N = size_t(n), LL = size_t(L), NC = size_t(std::max(0, n_calls));
        Call c(*this);
        // n_calls == 0 (cannot happen in the model: top_k >= 1) still zeroes r: bind r as dummies.
        const Arg o = c.out(r, N * LL * 4);
        // Build the inverse map in original call order. Reuse tok's staging budget.
        // Irregular inputs and small forwards retain the original scan.
        std::vector<int32_t> order;
        if (N >= 8 && NC && NC % N == 0) {
            const size_t width = NC / N;
            order.resize(NC);
            std::vector<size_t> counts(N);
            for (size_t j = 0; j < NC; ++j) {
                const size_t t = size_t(tok[j]);
                if (t >= N || counts[t] == width) {
                    order.clear();
                    break;
                }
                order[t * width + counts[t]++] = int32_t(j);
            }
        }
        const Arg ta = NC ? c.in(order.empty() ? tok : order.data(), NC * 4) : o;
        const Arg wa = NC ? c.in(wt, NC * 4) : o, ya = NC ? c.in(ys, NC * LL * 4) : o;
        const CombineParams p{u32(n), u32(L), u32(int64_t(NC))};
        c.run([&](id<MTLComputeCommandEncoder> e) {
            dispatch(e, order.empty() ? "moe_combine" : "moe_combine_indexed", {ta, wa, ya, o}, &p, sizeof p,
                     MTLSizeMake((LL + 63) / 64, N, 1), MTLSizeMake(64, 1, 1));
        });
    }

    void copy(void* dst, const void* src, size_t bytes) override {
        ++seq_;
        if (!bytes) return;
        Call c(*this);
        const Arg s = c.in(src, bytes), d = c.out(dst, bytes);
        if (bytes % 16 || s.off % 16 || d.off % 16) {   // not the GDP-slot shape: exact host copy, in order
            flush();
            std::memcpy(dst, src, bytes);
            return;
        }
        const CopyParams p{u32(int64_t(bytes / 16))};
        c.run([&](id<MTLComputeCommandEncoder> e) {
            dispatch(e, "vec_copy16", {s, d}, &p, sizeof p, MTLSizeMake((bytes / 16 + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
        });
    }

    // ------------------------------------------------------------------ vision (vision_kernels.metal)
    void rope_pairs(int n, int heads, int head_dim, const float* cs, float* q, float* k) override {
        ++seq_;
        if (n <= 0 || heads <= 0 || head_dim <= 0) return;
        if (head_dim % 2) fail("rope_pairs: odd head_dim");
        const size_t N = size_t(n), ld = size_t(heads) * size_t(head_dim), cols = size_t(heads) * size_t(head_dim / 2);
        Call c(*this);
        const Arg qa = c.io(q, N * ld * 4), ka = k ? c.io(k, N * ld * 4) : qa;
        const Arg ca = c.in(cs, N * size_t(head_dim) * 4);   // [n, head_dim/2, 2]
        const RopeParams p{u32(n), u32(heads), u32(head_dim / 2), k ? 1u : 0u};
        c.run([&](id<MTLComputeCommandEncoder> e) {
            dispatch(e, "vision_rope_pairs", {qa, ka, ca}, &p, sizeof p, MTLSizeMake((cols + 63) / 64, N, 1), MTLSizeMake(64, 1, 1));
        });
    }

    void attention(int nq, int nk, int heads, int head_dim, float scale, const float* q, const float* k, const float* v,
                   float* out) override {
        static const char* const kAttn[] = {"vision_attn_hd8", "vision_attn_hd16", "vision_attn_hd32", "vision_attn_hd64",
                                            "vision_attn_hd128"};
        const int hi = head_dim == 8 ? 0 : head_dim == 16 ? 1 : head_dim == 32 ? 2 : head_dim == 64 ? 3 : head_dim == 128 ? 4 : -1;
        auto al16 = [](const void* p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; };
        if (nq <= 0 || heads <= 0) {
            ++seq_;
            return;
        }
        // Other head dims, no keys, or float4-misaligned rows: the reference (after a flush).
        if (hi < 0 || nk <= 0 || !al16(q) || !al16(k) || !al16(v) || !al16(out)) return Backend::attention(nq, nk, heads, head_dim, scale, q, k, v, out);
        ++seq_;
        const size_t ld = size_t(heads) * size_t(head_dim);
        Call c(*this);
        const Arg qa = c.in(q, size_t(nq) * ld * 4), ka = c.in(k, size_t(nk) * ld * 4), va = c.in(v, size_t(nk) * ld * 4);
        const Arg oa = c.out(out, size_t(nq) * ld * 4);
        const AttnParams p{u32(nq), u32(nk), u32(heads), scale};
        c.run([&](id<MTLComputeCommandEncoder> e) {
            dispatch(e, kAttn[hi], {qa, ka, va, oa}, &p, sizeof p, MTLSizeMake((size_t(nq) + 31) / 32, size_t(heads), 1),
                     MTLSizeMake(128, 1, 1));
        });
    }

    void silu_mul(size_t count, const float* g, const float* u, float* out) override {
        ++seq_;
        if (count == 0) return;
        Call c(*this);
        const Arg ga = c.in(g, count * 4), ua = c.in(u, count * 4), o = c.out(out, count * 4);
        const EltParams p{u32(int64_t(count))};
        c.run([&](id<MTLComputeCommandEncoder> e) {
            dispatch(e, "vision_silu_mul", {ga, ua, o}, &p, sizeof p, MTLSizeMake((count + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
        });
    }

    void gelu_tanh(size_t count, float* x) override {
        ++seq_;
        if (count == 0) return;
        Call c(*this);
        const Arg xa = c.io(x, count * 4);
        const EltParams p{u32(int64_t(count))};
        c.run([&](id<MTLComputeCommandEncoder> e) {
            dispatch(e, "vision_gelu_tanh", {xa}, &p, sizeof p, MTLSizeMake((count + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
        });
    }

    int sw_dense_min() const override { return opt_.sw_dense_min; }
    void set_sw_dense_min(int n) override { opt_.sw_dense_min = std::max(0, n); }
    int mma_dense_min() const override { return mma_ok_ ? opt_.mma_dense_min : 0; }
    int mma_dense_small() const override { return mma_small_ok_ ? opt_.mma_dense_small : 0; }
    int mma_experts_min() const override { return mma_exp_ok_ ? opt_.mma_experts_min : 0; }
    MqaSplitInfo mqa_split_info() const override {
        const MqaSplit s = mqa_split(2048);
        return {s.nsplit > 1 ? int(s.keys) : 0, s.nsplit > 1 ? int(s.min) : 0, int(s.nsplit)};
    }
    DsaIndexerInfo dsa_indexer_info() const override {
        return {scores_mma_, scores_probe_, std::max(0, opt_.dsa_topk_mt_min)};
    }
    ScratchStats scratch_stats() const override {
        ScratchStats s;
        s.stage = stage_buf_ ? size_t(stage_buf_.length) : 0;
        s.stage_retired = retired_bytes_;
        s.stage_peak = stage_peak_;
        s.dsa_scores = dsa_scores_ ? size_t(dsa_scores_.length) : 0;
        s.dsa_topk = dsa_topk_ ? size_t(dsa_topk_.length) : 0;
        s.mqa_part = mqa_part_ ? size_t(mqa_part_.length) : 0;
        s.mma_part = mma_part_ ? size_t(mma_part_.length) : 0;
        s.gdp_scratch = gdp_scr_ ? size_t(gdp_scr_.length) : 0;
        s.expert_h = exp_h_ ? size_t(exp_h_.length) : 0;
        s.stage_demand_peak = stage_demand_peak_;
        s.stage_req_max = stage_req_max_;
        return s;
    }

private:
    struct Region { uintptr_t base; size_t len; id<MTLBuffer> buf; NSUInteger off = 0; bool resident = false; int refs = 1; };
    struct Arg { id<MTLBuffer> buf; NSUInteger off; };
    // The routed-expert hidden h of one experts() call (NC x hidden fp32): dead once the call's
    // w2 ran, so one private buffer serves every call (perf2-budget-exact; was staged: a deferred
    // prefill chunk held every MoE layer's NC x hidden x 4 B, 10.5 MB per layer at chunk 64).
    Arg expert_hidden(size_t bytes) {
        grow_private(exp_h_, bytes, size_t(1) << 20, "expert hidden");
        return Arg{exp_h_, 0};
    }
    // NEMO_CB_TRACE=<file>: one row per committed command buffer (host commit / completion time,
    // GPU start / end time, all in the mach host clock's seconds), written at teardown.
    struct CbTrace {
        uint64_t ticket = 0;
        uint32_t ops = 0, dispatches = 0, expert_calls = 0, experts_ops = 0;
        double commit_s = 0, gpu_start_s = 0, gpu_end_s = 0, done_s = 0;
    };
    struct Inflight {
        uint64_t ticket;
        id<MTLCommandBuffer> cb;
        id<MTLCounterSampleBuffer> sb;
        std::vector<uint64_t> seqs;   // op seq of sample pair i
        CbTrace tr;
    };
    static double host_seconds() {
        static const double k = [] {
            mach_timebase_info_data_t tb{};
            mach_timebase_info(&tb);
            return double(tb.numer) / double(tb.denom) * 1e-9;
        }();
        return double(mach_absolute_time()) * k;
    }
    void dump_cb_trace() {
        if (!trace_ || cb_trace_.empty()) return;
        FILE* f = std::fopen(trace_path_.c_str(), "w");
        if (!f) return;
        std::fprintf(f, "ticket,ops,dispatches,experts_ops,expert_calls,commit_s,gpu_start_s,gpu_end_s,done_s\n");
        for (const CbTrace& r : cb_trace_)
            std::fprintf(f, "%llu,%u,%u,%u,%u,%.9f,%.9f,%.9f,%.9f\n", (unsigned long long)r.ticket, r.ops, r.dispatches,
                         r.experts_ops, r.expert_calls, r.commit_s, r.gpu_start_s, r.gpu_end_s, r.done_s);
        std::fclose(f);
    }

    // One op: arguments (bound in place, from a const snapshot, or staged), then encode into
    // the open command buffer. Flushes when synchronous or when an output was staged.
    class Call {
    public:
        explicit Call(MetalBackend& b) : b_(b) {}
        Arg in(const void* p, size_t bytes) {
            if (!p) fail("null input pointer");
            if (Arg a; b_.resolve_region(p, bytes, a) || resolve_in(b_.consts_, p, bytes, a)) return a;
            Arg a = scratch(bytes);
            std::memcpy(static_cast<uint8_t*>(a.buf.contents) + a.off, p, bytes);
            return a;
        }
        Arg out(void* p, size_t bytes) {
            if (!p) fail("null output pointer");
            if (Arg a; b_.resolve_region(p, bytes, a)) return a;
            Arg a = scratch(bytes);
            backs_.push_back({p, a, bytes});
            return a;
        }
        Arg io(void* p, size_t bytes) {
            if (!p) fail("null in/out pointer");
            if (Arg a; b_.resolve_region(p, bytes, a)) return a;
            Arg a = scratch(bytes);
            std::memcpy(static_cast<uint8_t*>(a.buf.contents) + a.off, p, bytes);
            backs_.push_back({p, a, bytes});
            return a;
        }
        Arg scratch(size_t bytes) { return b_.stage(bytes); }
        void run(const std::function<void(id<MTLComputeCommandEncoder>)>& encode) {
            @autoreleasepool {
                encode(b_.encoder());
                if (b_.timing_) b_.end_encoder();   // the end-of-encoder sample closes this op
            }
            if (backs_.empty() && b_.deferred_) return;
            b_.flush();
            for (const Back& k : backs_)
                std::memcpy(k.host, static_cast<const uint8_t*>(k.a.buf.contents) + k.a.off, k.bytes);
        }

    private:
        struct Back { void* host; Arg a; size_t bytes; };
        MetalBackend& b_;
        std::vector<Back> backs_;
    };

    // Tensor-unit projection (mma_kernels.metal): one 64 x 64 output tile per threadgroup
    // (`small`: 16 tokens x 128 rows, the mma_dense_small build; the same split rule on its tiles).
    // Split K when the row tiles alone would leave the GPU idle (fewer than 128 threadgroups,
    // e.g. 3072 rows = 48 tiles): partial planes + an in-order reduce. The split depends on the
    // weight shape only, never on n, so a token's result is independent of how many tokens
    // share its call (chunk-size invariance within this route). The partial planes live in one
    // private buffer reused by every call (serial encoder + tracked hazards order the reuse),
    // so a deferred prefill chunk does not pile them up in the staging memory.
    void mma_matmul(Call& c, const char* k, const Arg& w, const Arg& sc, const Arg& x, const Arg& y, const DenseParams& p,
                    bool small) {
        const uint32_t TM = small ? kMmaSmallTM : kMmaTM, TN = small ? kMmaSmallTN : kMmaTN;
        const std::string sfx = small ? kMmaSmallSuffix : "", kn = k + sfx;
        const uint32_t tiles = (p.rows + TN - 1) / TN;
        uint32_t splits = 1;
        while (splits < kMmaMaxSplit && tiles * splits < 128 && (p.cols / (2 * splits)) % kMmaK == 0 &&
               p.cols / (2 * splits) >= 2 * kMmaK)
            splits *= 2;
        const MmaParams mp{p.rows, p.cols, p.n, p.s_rows, p.s_cols, p.cols / splits};
        const MTLSize grid = MTLSizeMake(tiles, (p.n + TM - 1) / TM, splits);
        if (splits == 1) {
            c.run([&](id<MTLComputeCommandEncoder> e) { dispatch(e, kn.c_str(), {w, sc, x, y}, &mp, sizeof mp, grid, MTLSizeMake(128, 1, 1)); });
            return;
        }
        const size_t count = size_t(p.n) * size_t(p.rows), bytes = count * splits * 4;
        if (!mma_part_ || mma_part_.length < bytes) {
            size_t cap = mma_part_ ? size_t(mma_part_.length) : size_t(1) << 24;
            while (cap < bytes) cap *= 2;
            mma_part_ = [dev_ newBufferWithLength:cap options:MTLResourceStorageModePrivate];   // old one: retained by queued work
            if (!mma_part_) fail("mma partial buffer allocation failed");
        }
        const Arg part{mma_part_, 0};
        const bool v4 = count % 4 == 0 && y.off % 16 == 0;
        const MmaReduceParams rp{u32(int64_t(v4 ? count / 4 : count)), splits};
        c.run([&](id<MTLComputeCommandEncoder> e) {
            dispatch(e, kn.c_str(), {w, sc, x, part}, &mp, sizeof mp, grid, MTLSizeMake(128, 1, 1));
            dispatch(e, ((v4 ? "dense_mma_reduce4" : "dense_mma_reduce") + sfx).c_str(), {part, y}, &rp, sizeof rp,
                     MTLSizeMake((rp.count + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
        });
    }

    // Compiles optional tensor-unit kernels (Metal 4 language): mma_kernels.metal (dense, prefill-mma
    // round) and mxfp4_mma_kernels.metal (routed experts, perf-expert-mma round). Any failure -- no
    // Metal 4 device, an SDK / OS without MetalPerformancePrimitives, a pipeline over the device's
    // limits -- returns false and leaves that route off (no pipeline of the file is registered).
    // min_threads: the pipelines' maxTotalThreadsPerThreadgroup must reach it (dense: 256, as before
    // this round; experts: 128 = the dispatch). macros / suffix: a second build of a file, its
    // pipelines registered as <kernel><suffix>.
    bool load_metal4(const std::string& path, std::initializer_list<const char*> kernels, NSUInteger min_threads,
                     NSDictionary<NSString*, NSObject*>* macros = nil, const std::string& suffix = "") {
        if (@available(macOS 26.0, *)) {
            if (![dev_ supportsFamily:MTLGPUFamilyMetal4]) return false;
            NSError* err = nil;
            NSString* src = [NSString stringWithContentsOfFile:@(path.c_str()) encoding:NSUTF8StringEncoding error:&err];
            if (!src) return false;
            MTLCompileOptions* opts = [MTLCompileOptions new];
            opts.mathMode = MTLMathModeSafe;
            opts.languageVersion = MTLLanguageVersion4_0;
            if (macros) opts.preprocessorMacros = macros;
            id<MTLLibrary> lib = [dev_ newLibraryWithSource:src options:opts error:&err];
            if (!lib) return false;
            std::unordered_map<std::string, id<MTLComputePipelineState>> ps;
            for (const char* k : kernels) {
                id<MTLFunction> fn = [lib newFunctionWithName:@(k)];
                if (!fn) return false;
                id<MTLComputePipelineState> s = [dev_ newComputePipelineStateWithFunction:fn error:&err];
                if (!s || s.threadExecutionWidth != 32 || s.maxTotalThreadsPerThreadgroup < min_threads) return false;
                ps[k + suffix] = s;
            }
            for (auto& kv : ps) pso_[kv.first] = kv.second;
            return true;
        }
        return false;
    }

    static bool resolve_in(const std::map<uintptr_t, Region>& m, const void* p, size_t bytes, Arg& a) {
        const uintptr_t u = reinterpret_cast<uintptr_t>(p);
        auto it = m.upper_bound(u);
        if (it == m.begin()) return false;
        --it;
        const Region& r = it->second;
        if (u < r.base || u + bytes > r.base + r.len) return false;
        a = Arg{r.buf, NSUInteger(r.off + (u - r.base))};
        return true;
    }
    // resolve_in over the registered regions. The single-predecessor lookup can only miss a
    // containing region when a region NESTED inside it starts between the containing
    // region's base and the pointer; such containing regions are listed in outer_ (normally
    // empty: register_region does not add a range an existing region covers).
    bool resolve_region(const void* p, size_t bytes, Arg& a) const {
        if (resolve_in(regions_, p, bytes, a)) return true;
        const uintptr_t u = reinterpret_cast<uintptr_t>(p);
        for (uintptr_t ob : outer_) {
            const Region& r = regions_.at(ob);
            if (u >= r.base && u + bytes <= r.base + r.len) {
                a = Arg{r.buf, NSUInteger(r.off + (u - r.base))};
                return true;
            }
        }
        return false;
    }
    void update_outer() {
        outer_.clear();
        for (auto it = regions_.begin(); it != regions_.end(); ++it) {
            const uintptr_t end = it->second.base + it->second.len;
            for (auto jt = std::next(it); jt != regions_.end() && jt->first < end; ++jt)
                if (jt->second.base + jt->second.len <= end) {
                    outer_.push_back(it->first);
                    break;
                }
        }
    }

    // The open command buffer's encoder. Timing on: a fresh encoder per op whose start /
    // end-of-encoder samples bracket it.
    id<MTLComputeCommandEncoder> encoder() {
        if (!cb_) cb_ = [q_ commandBuffer];
        ++stats_.ops;
        if (!timing_) {
            if (!enc_) enc_ = [cb_ computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
            return enc_;
        }
        end_encoder();
        if (sb_ && (sb_seqs_.size() + 1) * 2 > kSamples) {   // sample buffer full: close this command buffer
            submit();
            cb_ = [q_ commandBuffer];
        }
        if (!sb_) sb_ = sample_buffer();
        MTLComputePassDescriptor* pd = [MTLComputePassDescriptor computePassDescriptor];
        pd.dispatchType = MTLDispatchTypeSerial;
        MTLComputePassSampleBufferAttachmentDescriptor* at = pd.sampleBufferAttachments[0];
        at.sampleBuffer = sb_;
        at.startOfEncoderSampleIndex = NSUInteger(2 * sb_seqs_.size());
        at.endOfEncoderSampleIndex = NSUInteger(2 * sb_seqs_.size() + 1);
        sb_seqs_.push_back(seq_);
        enc_ = [cb_ computeCommandEncoderWithDescriptor:pd];
        return enc_;
    }
    void end_encoder() {
        if (enc_) [enc_ endEncoding];
        enc_ = nil;
    }

    id<MTLCounterSampleBuffer> sample_buffer() {
        if (!sb_pool_.empty()) {
            id<MTLCounterSampleBuffer> b = sb_pool_.back();
            sb_pool_.pop_back();
            return b;
        }
        MTLCounterSampleBufferDescriptor* d = [MTLCounterSampleBufferDescriptor new];
        d.counterSet = ts_set_;
        d.storageMode = MTLStorageModeShared;
        d.sampleCount = kSamples;
        NSError* err = nil;
        id<MTLCounterSampleBuffer> b = [dev_ newCounterSampleBufferWithDescriptor:d error:&err];
        if (!b) fail("counter sample buffer", err);
        return b;
    }

    // GPU timestamp ticks -> ns: GPU timestamps (sampleTimestamps' gpu side, the same domain as
    // the counter samples) against steady_clock over the same interval. (The CPU side of
    // sampleTimestamps is not used: its unit differs across OS versions -- mach ticks vs ns.)
    // Re-calibrated at most once a second; until 1 ms has elapsed the ratio stays 1 (ns ticks).
    void calibrate(bool force) {
        MTLTimestamp c = 0, g = 0;
        const auto now = std::chrono::steady_clock::now();
        if (!force && now - cal_at_ < std::chrono::seconds(1)) return;
        [dev_ sampleTimestamps:&c gpuTimestamp:&g];
        cal_at_ = now;
        if (cal_gpu0_ == 0) {
            cal_gpu0_ = g;
            cal_t0_ = now;
            return;
        }
        const double ns = std::chrono::duration<double, std::nano>(now - cal_t0_).count();
        if (g > cal_gpu0_ && ns > 1e6) ns_per_tick_ = ns / double(g - cal_gpu0_);
    }

    void collect_times(Inflight& f) {
        calibrate(false);
        const NSUInteger n = NSUInteger(2 * f.seqs.size());
        NSData* d = n ? [f.sb resolveCounterRange:NSMakeRange(0, n)] : nil;
        const MTLCounterResultTimestamp* ts = d ? static_cast<const MTLCounterResultTimestamp*>(d.bytes) : nullptr;
        for (size_t i = 0; i < f.seqs.size(); ++i) {
            double us = 0;
            if (ts && 2 * i + 1 < d.length / sizeof(MTLCounterResultTimestamp)) {
                const uint64_t a = ts[2 * i].timestamp, b = ts[2 * i + 1].timestamp;
                if (a != MTLCounterErrorValue && b != MTLCounterErrorValue && b >= a) us = double(b - a) * ns_per_tick_ * 1e-3;
            }
            times_.push_back(OpTime{f.seqs[i], us});
        }
        sb_pool_.push_back(f.sb);
    }

    Arg stage(size_t bytes) {
        const size_t al = 256, need = (bytes + al - 1) / al * al;
        if (!stage_buf_ || stage_used_ + need > stage_buf_.length) {
            if (stage_buf_ && stage_used_ > 0) {   // still referenced by queued ops
                retired_.push_back(stage_buf_);
                retired_bytes_ += size_t(stage_buf_.length);
            }
            size_t cap = stage_buf_ ? size_t(stage_buf_.length) : size_t(1) << 22;
            while (cap < need) cap *= 2;
            if (stage_buf_ && stage_used_ == 0 && size_t(stage_buf_.length) >= need) cap = stage_buf_.length;
            stage_buf_ = [dev_ newBufferWithLength:cap options:MTLResourceStorageModeShared];
            if (!stage_buf_) fail("scratch allocation failed");
            stage_used_ = 0;
            uint64_t held = uint64_t(stage_buf_.length);
            for (id<MTLBuffer> r : retired_) held += uint64_t(r.length);
            stage_peak_ = std::max(stage_peak_, held);
        }
        Arg a{stage_buf_, NSUInteger(stage_used_)};
        stage_used_ += need;
        stage_demand_ += need;
        stage_demand_peak_ = std::max(stage_demand_peak_, stage_demand_);
        stage_req_max_ = std::max(stage_req_max_, need);
        return a;
    }

    void load(const std::string& path, std::initializer_list<const char*> kernels) {
        NSError* err = nil;
        NSString* src = [NSString stringWithContentsOfFile:@(path.c_str()) encoding:NSUTF8StringEncoding error:&err];
        if (!src) fail("cannot read " + path, err);
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeSafe;
        id<MTLLibrary> lib = [dev_ newLibraryWithSource:src options:opts error:&err];
        if (!lib) fail("compile failed: " + path, err);
        for (const char* k : kernels) {
            id<MTLFunction> fn = [lib newFunctionWithName:@(k)];
            if (!fn) fail(std::string("kernel not found: ") + k);
            id<MTLComputePipelineState> ps = [dev_ newComputePipelineStateWithFunction:fn error:&err];
            if (!ps) fail(std::string("pipeline failed: ") + k, err);
            if (ps.threadExecutionWidth != 32) fail("kernels assume 32-wide SIMD-groups");
            pso_[k] = ps;
        }
    }

    void dispatch(id<MTLComputeCommandEncoder> e, const char* kernel, std::initializer_list<Arg> args, const void* params,
                  size_t pbytes, MTLSize grid, MTLSize tg) {
        auto it = pso_.find(kernel);
        if (it == pso_.end()) fail(std::string("unknown kernel ") + kernel);
        if (tg.width * tg.height * tg.depth > it->second.maxTotalThreadsPerThreadgroup)
            fail(std::string("threadgroup too large for ") + kernel);
        [e setComputePipelineState:it->second];
        NSUInteger i = 0;
        for (const Arg& a : args) [e setBuffer:a.buf offset:a.off atIndex:i++];
        [e setBytes:params length:pbytes atIndex:i];
        [e dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        ++stats_.dispatches;
    }

    static constexpr NSUInteger kSamples = 4096;   // timestamps per sample buffer (2 per op)

    BackendOptions opt_;
    bool mma_ok_ = false;   // mma_kernels.metal compiled (Metal 4 device + MetalPerformancePrimitives)
    bool mma_small_ok_ = false;   // its 16 x 128 build (BackendOptions::mma_dense_small > 0)
    bool mma_exp_ok_ = false;   // mxfp4_mma_kernels.metal compiled (BackendOptions::mma_experts_min > 0)
    id<MTLBuffer> mma_part_ = nil;   // split-K partial planes (mma_matmul)
    id<MTLBuffer> mqa_part_ = nil;   // split-K sparse MQA partials (dsa_sparse_mqa): o_part, lse_part
    static constexpr size_t kMqaPartBytes = size_t(32) << 20;   // one pass's partials at most
    id<MTLBuffer> dsa_scores_ = nil;   // indexer scores [rows, ld] fp32 (dsa_indexer_topk), reused by every call
    id<MTLBuffer> dsa_topk_ = nil;     // multi-threadgroup top-k state (histograms, slab counts), reused
    id<MTLBuffer> gdp_scr_ = nil;      // GDP mixer conv / gate / recurrence planes (gdp_mixer), reused
    id<MTLBuffer> exp_h_ = nil;        // routed-expert hidden NC x hidden (experts), reused
    static constexpr size_t kTmtMaxSeg = 256;   // segments per row (emit sums <= 8 x 256 slab counts)
    static constexpr size_t kTopkMtMaxRows = 16;   // multi-threadgroup top-k only for calls of <= this many rows
    bool scores_mma_ = false;          // dsa_indexer_scores_mma in use
    bool scores_probe_ = false;        // ... decided by the init probe (dsa_scores_mma = -1)
    int topk_mt_seg_ = 0;              // NEMO_DSA_TOPK_MT_SEG (tuning): fixed segment length, 0 = auto
    size_t retired_bytes_ = 0;
    id<MTLDevice> dev_ = nil;
    id<MTLCommandQueue> q_ = nil;
    size_t page_ = 16384;
    std::unordered_map<std::string, id<MTLComputePipelineState>> pso_;
    std::map<uintptr_t, Region> regions_, consts_;
    std::vector<uintptr_t> outer_;                               // regions containing another region (resolve_region)
    std::map<std::pair<uintptr_t, size_t>, int> covered_;        // register_region calls absorbed by a covering region
    id<MTLBuffer> const_buf_ = nil;
    size_t const_used_ = 0;
    id<MTLBuffer> stage_buf_ = nil;
    size_t stage_used_ = 0;
    std::vector<id<MTLBuffer>> retired_;
    uint64_t stage_peak_ = 0;          // stage buffer + retired copies, max over the backend's life
    size_t stage_demand_ = 0;          // bytes staged since the last idle reset (256-B aligned)
    size_t stage_demand_peak_ = 0;     // max of stage_demand_ over the backend's life
    size_t stage_req_max_ = 0;         // largest single staged request
    UnboundRegions unbound_;           // register_region() ranges that could not be bound
    void note_unbound(size_t rl) {
        ++unbound_.count;
        unbound_.largest = std::max<uint64_t>(unbound_.largest, uint64_t(rl));
    }
    // batching
    bool deferred_ = false;
    id<MTLCommandBuffer> cb_ = nil;
    id<MTLComputeCommandEncoder> enc_ = nil;
    uint64_t issued_ = 0;
    std::deque<Inflight> inflight_;
    BatchStats stats_;
    // timing
    uint64_t seq_ = 0;
    bool timing_ = false;
    id<MTLCounterSet> ts_set_ = nil;
    id<MTLCounterSampleBuffer> sb_ = nil;
    std::vector<uint64_t> sb_seqs_;
    std::vector<id<MTLCounterSampleBuffer>> sb_pool_;
    std::vector<OpTime> times_;
    // command-buffer trace (NEMO_CB_TRACE)
    bool trace_ = false;
    std::string trace_path_;
    std::vector<CbTrace> cb_trace_;
    uint64_t cb_ops0_ = 0, cb_disp0_ = 0;
    uint32_t cb_expert_calls_ = 0, cb_experts_ops_ = 0;
    MTLTimestamp cal_gpu0_ = 0;
    std::chrono::steady_clock::time_point cal_at_{}, cal_t0_{};
    double ns_per_tick_ = 1.0;
};

}  // namespace

std::unique_ptr<Backend> make_metal_backend(const BackendOptions& o) { return std::make_unique<MetalBackend>(o); }

}  // namespace nemo
