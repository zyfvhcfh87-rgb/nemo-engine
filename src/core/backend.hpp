// Backend: the compute seam between NemoModel (orchestration, caches, arena, router,
// wide-residual bookkeeping -- all host code) and the per-op math.
//
//   CpuBackend    the C++ reference ops of cpu_ops.hpp, called in exactly the order the
//                 orchestrator used before this seam existed -> bitwise identical to the
//                 reference golden of tests/test_orchestrator.cpp. Always available.
//   MetalBackend  dispatches the verified kernels: kernels/gdp (conv/gates/recurrence/
//                 out-gate), kernels/dsa (KV + indexer append, indexer scores, top-k,
//                 sparse MQA), kernels/mxfp4 (expert matvec), plus kernels/backend
//                 (dense BF16/F32/FP8 matvec, expert activation) and kernels/vision (the
//                 image tower's 2D RoPE, flash attention, silu_mul, gelu_tanh). Built only
//                 with -DNEMO_METAL and src/core/backend_metal.mm (tests/run_metal.sh).
//
// NemoModel picks one at construction (EngineConfig::backend). The model never holds GPU
// objects.
//
// Execution (batching round, REPORT-batching.md):
//   SYNCHRONOUS (default; CPU always): every op returns with its outputs in host memory.
//   DEFERRED (set_deferred(true); Metal): ops are ENQUEUED in issue order into an open
//     command buffer; each op sees every earlier op's writes. An op whose outputs all lie
//     in registered regions may return before it ran: those outputs are host-visible only
//     after wait(t) for a ticket t = submit() issued after the op (flush() = wait(submit())).
//     An op with an output OUTSIDE registered memory (staged) still returns with it
//     written (the op flushes). The owner must not write registered memory that a queued
//     op reads or writes until it has waited (NemoModel: workspace, GDP store, pins).
//   submit() commits the queued ops (GPU starts on them) without waiting; tickets grow
//   monotonically and wait(t) covers every op issued before the submit that returned t.
//   Wrappers that do not forward set_deferred() keep their inner backend synchronous, so
//   the CPU-reference defaults of the glue ops below are always safe for them.
//
// Memory: every pointer argument is a plain host pointer. Apple GPUs share memory with
// the CPU, so the Metal backend binds pointers that fall inside a REGISTERED region
// (register_region: weight mappings, KV / indexer planes, GDP state store, expert arena,
// the model's activation workspace and load-time FP8 weights) in place through one no-copy
// MTLBuffer per region -- the kernels write the KV rows, the recurrent state and every
// activation directly where the host sees them. register_const() marks small immutable
// host data (norm weights, conv taps, connection logits) that the backend may snapshot
// once. Any other pointer is staged through a scratch buffer per call. CPU ignores both.
//
// Shapes / layouts (row-major, fp32 activations):
//   matmul         X [n, cols] -> Y [n, rows]; W per ref::DenseW (BF16 | F32 | FP8+scale |
//                  I8+scale, the load-time int8 lm head); DenseW::wide selects the Metal
//                  readout-class kernel (vectorized loads, several tokens per pass)
//   matmul_group   k weights sharing X: Ys[i] [n, Ws[i].rows] (one dispatch on Metal)
//   matmul_ep      matmul + fused elementwise epilogue (ffn_act / add / wide_write)
//   gdp_mixer      projected rows q [n, H*DK], k [n, H*NH*DK], v [n, H*NH*DV] (native h n d),
//                  b [n, H*NH], a [n, H], z [n, H*DV] -> y [n, H*DV] (pre-wo); advances st
//   dsa_kv_append  k, v [n, HD] -> n plane rows at k_rows / v_rows (kvcache.hpp contract)
//   dsa_indexer_k_append  raw indexer k [n, DI] -> LayerNorm(w, b) -> bf16 -> fp8 rows + scales
//   dsa_indexer_topk      raw q [n, HI*DI], head weights [n, HI], key rows [0, p0+n) ->
//                  idx [n, topk] int32 (ascending, -1 padded), causal: query t sees <= p0+t
//   dsa_sparse_mqa q [n, HQ*HD], plane rows [0, p0+n), idx [n, topk] -> out [n, HQ*HD]
//   experts        per call: y[L] = w2 act(w1 x[L]) on one MXFP4 expert span
//   glue ops (host code before this round; CPU defaults == the cpu_ops reference calls the
//   model made, in the same order -> the CPU golden is unchanged):
//   wide_read_norm out[t] = ref::wide_read_norm(streams[t] (S x D), logit, norm_w)  (wide_read_norm2: two)
//   wide_write     streams[t] = ref::wide_write(streams[t], write/retention logits, u[t])
//   rmsnorm        out[t] = ref::rmsnorm(x[t], w (nullable))      layer_norm: ref::layer_norm
//   ffn_act        h[i] = ref::ffn_act(h[i], clamp), in place      add: out = a + b
//   moe_combine    r[t] = 0 + sum over calls c with tok[c] == t, IN CALL ORDER, of wt[c] * y[c]
//   vision ops     rope_pairs / attention / silu_mul / gelu_tanh (see their declarations)
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/cpu_ops.hpp"

namespace nemo {

enum class BackendKind : uint8_t { Cpu, Metal };
const char* backend_name(BackendKind k);

struct BackendOptions {
    // Directory holding kernels/{gdp,dsa,mxfp4,backend}/*.metal (Metal compiles them at
    // runtime with MTLMathModeSafe, like the kernel harnesses). Empty: NEMO_SOURCE_ROOT
    // (compile definition) or the NEMO_SOURCE_ROOT environment variable.
    std::string source_root;
    int expert_batch = 64;       // Metal, synchronous mode: experts pinned + dispatched per experts() call
                                 // (deferred NemoModel forwards use arena-bounded waves instead)
    bool group_experts = true;   // Metal: grouped MXFP4 kernel when an expert serves > 1 call (prefill)
    bool tile_dense = true;      // Metal: token-tiled dense projections when n > 1 (prefill / verify)
    // Metal: shuffle-wide BF16/FP8 projections (dense_matmul_*_sw*, spec-decode round): bitwise the
    // per-token kernel, one wide load per lane, flat cost for n = 1..4 tokens. Used for
    // sw_dense_min <= n <= kSwDenseMaxN (larger n: the token-tiled kernel). 2 (default) = verify-sized
    // forwards only (speculative verify, short prefill tails, MTP rows); 1 = also n = 1 decode
    // (plain decode gets the faster kernel too -- same bits); 0 = off.
    int sw_dense_min = 2;
    static constexpr int kSwDenseMaxN = 8;
    // Metal: int8 / wide-FP8 / wide-BF16 projections of n >= mma_dense_min tokens (prefill chunks)
    // run on the GPU tensor units (kernels/backend/mma_kernels.metal, prefill-mma round): 64-token
    // x 64-row tiles, W dequantized to fp16 (int8) / bf16 (fp8, bf16: exact), f32 accumulate.
    // X rounded to fp16 for int8 / FP8 (~3e-4 rel-L2 per projection vs the per-token kernels);
    // BF16 (the router gates) always, and int8 / FP8 with mma_dense_xs, carry X as fp16 hi + lo
    // (~f32-class, twice the tensor work). One weight read per 64 tokens instead of per 8. Not
    // bitwise the per-token kernels; a token's result does not depend on the other tokens of
    // its chunk. 0 = off (every n uses the kernels above). Needs Metal 4
    // (MetalPerformancePrimitives); without it the backend silently keeps the kernels above.
    int mma_dense_min = 16;
    bool mma_dense_xs = false;
    // Metal: the same projections for mma_dense_small <= n < mma_dense_min tokens (<= kMmaSmallMaxN
    // when mma_dense_min is 0): speculative-verify forwards of long lookup drafts, short prefill
    // tails. Same kernels compiled with 16-token x 128-row tiles, X always as fp16 hi + lo
    // (REPORT-spec-verify.md). Cheaper than the wide SIMD kernels from ~5 tokens up; not bitwise
    // them, so a verified token can round differently from a plain step's. 0 = off (default).
    int mma_dense_small = 0;
    static constexpr int kMmaSmallMaxN = 16;
    // Metal: routed experts (experts()) of forwards of >= mma_experts_min tokens (ExpertShape::tokens;
    // prefill chunks) run on the GPU tensor units (kernels/mxfp4/mxfp4_mma_kernels.metal,
    // perf-expert-mma round, REPORT-perf-expert-mma.md): tiles of <= 16 calls of one expert x 128
    // rows, MXFP4 dequantized exactly to bf16, X rounded to fp16 (~3e-4 rel-L2 per expert output vs
    // exact math) or, with mma_experts_xs, carried as fp16 hi + lo (~1e-6, f32-class; ~10% slower),
    // f32 accumulation, ffn_act fused into the w1 store. ~3x less expert GPU time on a 64-token
    // chunk (synthetic probe). Not bitwise the SIMD kernels; a call's result does not depend on the
    // other calls of its op (chunk-size invariant within the route). 0 = off (default): every
    // forward keeps the grouped / batched SIMD kernels, bit for bit (so do unaligned x, clamp <= 0
    // or > 128). Needs Metal 4 (MetalPerformancePrimitives); without it the route stays off and
    // Backend::mma_experts_min() (init event "mma_experts_active") reports 0.
    int mma_experts_min = 0;
    bool mma_experts_xs = false;
    // Metal: GDP conv q/k/v + gates in one dispatch (gdp_prep; dense-wide round) -- bitwise the
    // four separate dispatches (test_metal_equiv); false = the four.
    bool gdp_fused_prep = true;
    // Metal: split-K sparse MQA (mqa round, REPORT-mqa.md). Each query gets nsplit =
    // min(kMqaMaxSplit, ceil(topk / mqa_split_keys)) threadgroups; a query with more than
    // mqa_split_min selected keys is cut into splits of max(ceil(keys / nsplit), mqa_split_keys)
    // keys, merged by dsa_mqa_merge (fp32 log-sum-exp). The split layout is a function of topk
    // and the query's own key count only, never of the chunk, so a token's result does not depend
    // on its chunk-mates (bitwise chunk invariance). A query with <= mqa_split_min keys is
    // bitwise the single-threadgroup kernel (the pre-round path); so is everything with
    // mqa_split_keys = 0 (off). Not bitwise the single-threadgroup kernel above mqa_split_min
    // (summation regrouped: ~1e-7 relative). The environment overrides both for A/B runs:
    // NEMO_MQA_SPLIT_KEYS, NEMO_MQA_SPLIT_MIN (integers; NEMO_MQA_SPLIT_KEYS=0 = off).
    // Metal: wide dense kernels (matmul / matmul_group / matmul_ep) pass TB = 2 tokens for n = 2 and
    // TB = 4 for n = 3..4 instead of the TB = 8 pass (perf-verify-gate round: speculative verify
    // forwards are 2..4 tokens). Same per-token reduction code: bitwise the TB = 8 / TB = 1 passes
    // (test_metal_equiv). false (default) = TB 8 for every n > 1 (the pre-round kernels).
    bool wide_small_tb = false;
    int mqa_split_keys = 128;
    int mqa_split_min = 1024;
    static constexpr int kMqaMaxSplit = 64;
    // Metal DSA indexer (perf-dsa-indexer round, REPORT-perf-dsa-indexer.md). Both routes keep
    // the pre-round bits (the same scores, the same selection), so neither changes a token:
    //   dsa_scores_mma   indexer scores of calls with >= kDsaScoresMmaMinN query rows on simdgroup
    //                    matrices (dsa_indexer_scores_mma). Bitwise the scalar kernel only where the
    //                    device accumulates each 8x8x8 step as a sequential fma chain (Apple M5 Max:
    //                    yes), so -1 (default) = auto: on only if the init probe finds it bitwise
    //                    equal to the scalar kernel on adversarial inputs; 0 = off; 1 = on without
    //                    the probe (A/B runs). Env NEMO_DSA_SCORES_MMA.
    //   dsa_topk_mt_min  calls of <= 16 rows (decode, verify, short tails) whose last query sees >= this
    //                    many keys select on the multi-threadgroup top-k (dsa_topk_mt_*: one
    //                    threadgroup per 2048+-key row segment, 6 dispatches; exact by construction --
    //                    the same K-th key, the same tie rule). Larger calls (prefill chunks) keep one
    //                    threadgroup per row (already parallel). 0 = off. Env NEMO_DSA_TOPK_MT_MIN.
    int dsa_scores_mma = -1;
    int dsa_topk_mt_min = 16384;
    static constexpr int kDsaScoresMmaMinN = 16;
    // Metal: the indexer scores of a dsa_indexer_topk call live in one private buffer reused by every
    // call (perf-dsa-indexer round); a call whose [n, keys] fp32 scores exceed this many bytes runs in
    // passes of fewer query rows (bitwise: rows are independent). 64 MiB = chunk 64 up to 256K keys
    // in one pass. Tests lower it to force passes.
    size_t dsa_scores_bytes = size_t(64) << 20;
};

// Projected GDP inputs of n tokens (see layouts above).
struct GdpProj {
    const float *q = nullptr, *k = nullptr, *v = nullptr, *b = nullptr, *a = nullptr, *z = nullptr;
};

// One routed expert span (ExpertArena slot bytes) and the byte offsets of its parts.
struct ExpertShape {
    uint64_t w1 = 0, w1s = 0, w2 = 0, w2s = 0;   // offsets within the span
    int hidden = 0, latent = 0;                  // w1 [hidden, latent], w2 [latent, hidden]
    float clamp = 0.f;                           // squared_relu_tanh_clamp_scale
    int tokens = 0;                              // tokens of the forward (0 = unknown): selects the
                                                 // tensor-unit route (BackendOptions::mma_experts_min)
};
struct ExpertCall {
    const uint8_t* span = nullptr;   // pinned arena slot
    const float* x = nullptr;        // [latent]
    float* y = nullptr;              // [latent]
};

// Elementwise ops that follow a matmul Y [n, rows] = X W^T in the model (dense-wide round),
// in this order (Backend::matmul_ep; the default runs exactly these ops after matmul()):
//   act          Y <- ffn_act(Y, act_clamp)                       (dense / shared FFN w1)
//   add          add_out = Y + add (both [n, rows]); u = add_out  (MoE: routed + shared)
//   ww_streams   wide_write(n, ww_S, rows, ww_streams, ww_write, ww_retention, ww_max_forget,
//                u = add ? add_out : Y)                            (mixer / FFN output)
struct MatmulEpilogue {
    bool act = false;
    float act_clamp = 0.f;
    const float* add = nullptr;
    float* add_out = nullptr;
    float* ww_streams = nullptr;
    int ww_S = 0;
    const float* ww_write = nullptr;
    const float* ww_retention = nullptr;
    float ww_max_forget = 0.f;
};

class Backend {
public:
    virtual ~Backend() = default;
    virtual BackendKind kind() const = 0;
    const char* name() const { return backend_name(kind()); }

    // Host region the backend may bind in place for the lifetime of the backend (or until
    // unregister_region). A range fully inside an already registered region adds no new
    // binding (Metal); registering the same range twice nests (unregister twice).
    virtual void register_region(const void* /*base*/, size_t /*len*/) {}
    // Undo one register_region(base, len) (vision round: the encoder's weights and transient
    // workspace are registered only while an image is encoded). Waits for every queued op
    // first; after it returns the caller may unmap / reuse the memory -- no stale binding
    // survives to alias a later allocation at the same address. No-op for unknown ranges.
    virtual void unregister_region(const void* /*base*/, size_t /*len*/) {}
    // Immutable host data (never written again while the backend lives): may be copied
    // once into device memory instead of being staged per call.
    virtual void register_const(const void* /*p*/, size_t /*len*/) {}
    // Make every registered region device-resident NOW (one tiny timed command buffer per
    // region), instead of inside the first command buffer that binds it. Metal: the first
    // use of a multi-GB no-copy buffer (dense.bin mapping, expert arena) costs ~0.2-1.3 s
    // of driver residency work (live run: it landed in the first MoE router wait). Returns
    // (bytes, wall us) per region, largest first; CPU: nothing to do.
    // `only` != nullptr: just the registered region starting at `only` (empty if none). Each
    // region is made resident at most once; later calls skip it.
    struct Residency { size_t bytes = 0; double us = 0; };
    virtual std::vector<Residency> make_resident(const void* only = nullptr) { (void)only; return {}; }
    // Device memory limits (perf-arena-automax). Metal: MTLDevice.maxBufferLength (largest
    // single no-copy buffer: 38.88 GiB on the M5 Max) and recommendedMaxWorkingSetSize (51.84 GiB
    // at iogpu.wired_limit_mb = 0 on the 64 GB M5 Max). 0 = no such limit (CPU).
    struct MemLimits { uint64_t max_buffer = 0, recommended_working_set = 0; };
    virtual MemLimits mem_limits() const { return {}; }
    // True when [p, p + len) lies inside one registered region, i.e. ops bind it in place.
    // Metal: register_region() refuses ranges above maxBufferLength or that newBufferWithBytesNoCopy
    // rejects (those would be staged per call: a silent, extreme slowdown for the expert arena);
    // NemoModel checks the arena with this and fails the load instead. CPU: always true.
    virtual bool bound_in_place(const void* /*p*/, size_t /*len*/) const { return true; }
    // Regions register_region() could not bind (count, largest bytes). CPU: none.
    struct UnboundRegions { uint64_t count = 0, largest = 0; };
    virtual UnboundRegions unbound_regions() const { return {}; }
    // Per-call staging scratch held now / at most (Metal stage buffer + retired copies; the
    // prefill DSA indexer scores are the large user). CPU: 0.
    struct StagingInfo { uint64_t bytes = 0, peak = 0; };
    virtual StagingInfo staging_info() const { return {}; }

    // ---- batching (see "Execution" above). CPU: synchronous, all no-ops. -------------
    virtual void set_deferred(bool /*on*/) {}
    virtual bool deferred() const { return false; }
    virtual uint64_t submit() { return 0; }
    virtual void wait(uint64_t /*ticket*/) {}
    void flush() { wait(submit()); }
    // Cumulative counters (Metal; benchmarks and tests): ops that encoded work, kernel
    // dispatches, command buffers committed, host sync points (wait() calls that blocked
    // on >= 1 uncompleted-or-unretired command buffer).
    struct BatchStats { uint64_t ops = 0, dispatches = 0, command_buffers = 0, waits = 0; };
    virtual BatchStats batch_stats() const { return {}; }

    // ---- device op timing (kernel events) ---------------------------------------------
    // op_seq(): number of op calls so far (every public op call counts, including empty
    // ones). With timing on, a backend that measures device time reports, for each op that
    // encoded work, (seq, device us) once it completed -- in issue order.
    virtual bool device_timing() const { return false; }
    virtual void set_op_timing(bool /*on*/) {}
    virtual uint64_t op_seq() const { return 0; }
    struct OpTime { uint64_t seq; double us; };
    virtual void take_op_times(std::vector<OpTime>& /*out*/) {}
    // Throws std::invalid_argument when the backend cannot run these dims (the Metal
    // kernels are compiled for the real head dims: DSA HQ 16 x HD 256, HI 4 x DI 128;
    // GDP DK 128, conv kernel 4).
    virtual void check_dims(const ref::GdpDims& /*g*/, const ref::DsaDims& /*d*/) const {}
    // How many experts the caller should pin per experts() call. CPU: 1 (the arena's
    // one-pinned-slot policy); Metal: BackendOptions::expert_batch.
    virtual int expert_batch() const { return 1; }

    virtual void matmul(const ref::DenseW& W, const float* X, int n, float* Y) = 0;
    // k projections of ONE input (dense-wide round): Ys[i][n, Ws[i].rows] = X Ws[i]^T, all
    // Ws[i] with the same cols. Bitwise equal to matmul(*Ws[i], X, n, Ys[i]) for i = 0..k-1
    // (outputs must not alias X or each other). Default: exactly that loop. Metal: one
    // dispatch for the whole group when every weight takes the wide route (each output row
    // computed by the same per-row code), else the loop -- each extra serial dispatch costs
    // ~3-5 us of launch / ramp / drain on the M5 Max (REPORT-densewide.md).
    virtual void matmul_group(const ref::DenseW* const* Ws, float* const* Ys, int k, const float* X, int n) {
        for (int i = 0; i < k; ++i) matmul(*Ws[i], X, n, Ys[i]);
    }
    // matmul() then the epilogue's elementwise ops (see MatmulEpilogue), bitwise that op
    // sequence. Metal: fused into the wide matvec's store (one dispatch instead of up to 4).
    virtual void matmul_ep(const ref::DenseW& W, const float* X, int n, float* Y, const MatmulEpilogue& ep) {
        matmul(W, X, n, Y);
        epilogue_ops(W.rows, n, Y, ep);
    }
    // The epilogue's ops as separate backend ops (the default matmul_ep after its matmul).
    void epilogue_ops(int rows, int n, float* Y, const MatmulEpilogue& ep) {
        const size_t count = size_t(n > 0 ? n : 0) * size_t(rows > 0 ? rows : 0);
        if (ep.act) ffn_act(count, ep.act_clamp, Y);
        const float* u = Y;
        if (ep.add) {
            add(count, Y, ep.add, ep.add_out);
            u = ep.add_out;
        }
        if (ep.ww_streams) wide_write(n, ep.ww_S, rows, ep.ww_streams, ep.ww_write, ep.ww_retention, ep.ww_max_forget, u);
    }
    virtual void gdp_mixer(const ref::GdpDims& d, const ref::GdpParams& p, int n, const GdpProj& in,
                           ref::GdpState st, float* y) = 0;
    virtual void dsa_kv_append(const ref::DsaDims& d, int n, const float* k, const float* v, uint8_t* k_rows,
                               uint8_t* v_rows, size_t row_bytes, float amax_floor) = 0;
    virtual void dsa_indexer_k_append(const ref::DsaDims& d, int n, const float* k_raw, const float* ln_w,
                                      const float* ln_b, float eps, uint8_t* key_rows, float* key_scales) = 0;
    virtual void dsa_indexer_topk(const ref::DsaDims& d, int n, int64_t p0, const float* q, const float* w,
                                  const uint8_t* key_rows, const float* key_scales, int32_t* idx) = 0;
    virtual void dsa_sparse_mqa(const ref::DsaDims& d, int n, int64_t p0, const float* q, const uint8_t* k_rows,
                                const uint8_t* v_rows, size_t row_bytes, const int32_t* idx, float* out) = 0;
    virtual void experts(const ExpertShape& s, const ExpertCall* calls, int n_calls) = 0;

    // ---- glue ops (default: the CPU reference, synchronous) -------------------------
    virtual void wide_read_norm(int n, int S, int D, const float* streams, const float* logit, const float* norm_w,
                                float eps, float* out);
    // Two reads of the same streams (dense-wide round): exactly wide_read_norm(.., logit_a,
    // norm_a, .., out_a) then (.., logit_b, norm_b, .., out_b); Metal: one dispatch.
    virtual void wide_read_norm2(int n, int S, int D, const float* streams, float eps, const float* logit_a,
                                 const float* norm_a, float* out_a, const float* logit_b, const float* norm_b, float* out_b) {
        wide_read_norm(n, S, D, streams, logit_a, norm_a, eps, out_a);
        wide_read_norm(n, S, D, streams, logit_b, norm_b, eps, out_b);
    }
    virtual void wide_write(int n, int S, int D, float* streams, const float* write_logit, const float* retention_logit,
                            float max_forget, const float* u);
    virtual void rmsnorm(int n, int D, const float* x, const float* w, float eps, float* out);
    // n rows of D floats whose starts are `stride` floats apart (stride >= D; out uses the same
    // stride and may alias x): per row exactly rmsnorm(1, D, row, w, eps, out_row) -- the MTP
    // input's [embed ; h] halves (perf-prefetch-mtp round). Default: that loop. Metal: one dispatch.
    virtual void rmsnorm_strided(int n, int D, size_t stride, const float* x, const float* w, float eps, float* out) {
        for (int t = 0; t < n; ++t) rmsnorm(1, D, x + size_t(t) * stride, w, eps, out + size_t(t) * stride);
    }
    virtual void layer_norm(int n, int D, const float* x, const float* w, const float* b, float eps, float* out);
    virtual void ffn_act(size_t count, float clamp, float* h);
    virtual void add(size_t count, const float* a, const float* b, float* out);
    virtual void moe_combine(int n, int L, int n_calls, const int32_t* tok, const float* wt, const float* ys, float* r);
    // dst[0..bytes) = src[0..bytes) (non-overlapping), ordered with the other ops: on a deferred
    // backend it is queued like any op (GDP snapshot / restore for speculative verify without a
    // host memcpy of the whole state). Default: wait for everything queued, then memcpy.
    virtual void copy(void* dst, const void* src, size_t bytes);

    // ---- vision encoder ops (vision round, REPORT-vision.md). Default: the cpu_ops
    // reference after waiting for queued work (safe under any wrapper). --------------------
    //   rope_pairs  q [n, heads*head_dim] (and k, nullable) rotated in place per (token, head)
    //               by consecutive pairs with cs [n, head_dim/2, 2] = (cos, sin)  ref::rope_pairs
    //   attention   full bidirectional softmax attention, all heads: q [nq, heads*hd], k / v
    //               [nk, heads*hd] -> out [nq, heads*hd] (no aliasing). Row (i, h) =
    //               ref::attention_row(q[i,h], k[.,h], v[.,h], scale). Metal: flash-style (online
    //               softmax over key blocks); never materializes the [nq, nk] scores.
    //   silu_mul    out[i] = silu(g[i]) * u[i]  (out may alias g or u)
    //   gelu_tanh   x[i] = ref::gelu_tanh(x[i]) in place
    virtual void rope_pairs(int n, int heads, int head_dim, const float* cs, float* q, float* k);
    virtual void attention(int nq, int nk, int heads, int head_dim, float scale, const float* q, const float* k,
                           const float* v, float* out);
    virtual void silu_mul(size_t count, const float* g, const float* u, float* out);
    virtual void gelu_tanh(size_t count, float* x);
    // Metal shuffle-wide dense kernels (BackendOptions::sw_dense_min): read / override the
    // smallest token count that uses them (0 = off). Default: no such kernels.
    virtual int sw_dense_min() const { return 0; }
    virtual void set_sw_dense_min(int /*n*/) {}
    // Metal split-K sparse MQA in effect (BackendOptions::mqa_split_keys / mqa_split_min after
    // the NEMO_MQA_SPLIT_* environment overrides; mqa round). keys 0 = one threadgroup per query.
    struct MqaSplitInfo { int keys = 0, min = 0, nsplit_at_topk_2048 = 1; };
    virtual MqaSplitInfo mqa_split_info() const { return {}; }
    // Metal DSA indexer routes in effect (perf-dsa-indexer round; BackendOptions::dsa_scores_mma /
    // dsa_topk_mt_min after the NEMO_DSA_* environment overrides): scores_mma = the simdgroup-matrix
    // scores kernel is used (probe = its init probe ran; scores_mma is then the probe's verdict), topk_mt_min = the
    // multi-threadgroup top-k threshold in keys (0 = off).
    struct DsaIndexerInfo { bool scores_mma = false, probe = false; int topk_mt_min = 0; };
    virtual DsaIndexerInfo dsa_indexer_info() const { return {}; }
    // Device scratch the backend holds (Metal; perf-dsa-indexer round), bytes: the shared staging
    // buffer (capacity; it is kept for the backend's lifetime) and its retired copies still
    // referenced by queued work, the peak of their sum, and the private reusable buffers (DSA
    // indexer scores and multi-threadgroup top-k state, split-K MQA partials, split-K MMA planes,
    // GDP mixer planes and the routed-expert hidden, perf2-budget-exact). stage_demand_peak: the
    // most bytes (256-B aligned) staged between two idle points (one deferred forward);
    // stage_req_max: the largest single staged request. prefill_staging_bound() bounds all of it.
    struct ScratchStats {
        size_t stage = 0, stage_retired = 0, stage_peak = 0, dsa_scores = 0, dsa_topk = 0, mqa_part = 0, mma_part = 0;
        size_t gdp_scratch = 0, expert_h = 0, stage_demand_peak = 0, stage_req_max = 0;
    };
    virtual ScratchStats scratch_stats() const { return {}; }
    // Metal tensor-unit prefill projections (BackendOptions::mma_dense_min): the threshold in
    // effect, 0 when the route is off or unavailable (no Metal 4 / MetalPerformancePrimitives).
    virtual int mma_dense_min() const { return 0; }
    // Metal small-batch tensor-unit projections (BackendOptions::mma_dense_small): the threshold
    // in effect, 0 when the route is off or unavailable.
    virtual int mma_dense_small() const { return 0; }
    // Metal tensor-unit routed experts (BackendOptions::mma_experts_min): the threshold in effect,
    // 0 when the route is off or unavailable.
    virtual int mma_experts_min() const { return 0; }
};

std::unique_ptr<Backend> make_cpu_backend();
// Throws std::runtime_error when built without -DNEMO_METAL or when no Metal device exists.
std::unique_ptr<Backend> make_backend(BackendKind k, const BackendOptions& o = {});

}  // namespace nemo
