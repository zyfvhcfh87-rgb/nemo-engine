// Backend: the compute seam between NemoModel (orchestration, caches, arena, router,
// wide-residual bookkeeping -- all host code) and the per-op math.
//
//   CpuBackend    the C++ reference ops of cpu_ops.hpp, called in exactly the order the
//                 orchestrator used before this seam existed -> bitwise identical to the
//                 reference golden of tests/test_orchestrator.cpp. Always available.
//   MetalBackend  dispatches the verified kernels: kernels/gdp (conv/gates/recurrence/
//                 out-gate), kernels/dsa (KV + indexer append, indexer scores, top-k,
//                 sparse MQA), kernels/mxfp4 (expert matvec), plus kernels/backend
//                 (dense BF16/F32/FP8 matvec, expert activation). Built only with
//                 -DNEMO_METAL and src/core/backend_metal.mm (tests/run_metal.sh).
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
//   wide_read_norm out[t] = ref::wide_read_norm(streams[t] (S x D), logit, norm_w)
//   wide_write     streams[t] = ref::wide_write(streams[t], write/retention logits, u[t])
//   rmsnorm        out[t] = ref::rmsnorm(x[t], w (nullable))      layer_norm: ref::layer_norm
//   ffn_act        h[i] = ref::ffn_act(h[i], clamp), in place      add: out = a + b
//   moe_combine    r[t] = 0 + sum over calls c with tok[c] == t, IN CALL ORDER, of wt[c] * y[c]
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
};
struct ExpertCall {
    const uint8_t* span = nullptr;   // pinned arena slot
    const float* x = nullptr;        // [latent]
    float* y = nullptr;              // [latent]
};

class Backend {
public:
    virtual ~Backend() = default;
    virtual BackendKind kind() const = 0;
    const char* name() const { return backend_name(kind()); }

    // Host region the backend may bind in place for the lifetime of the backend.
    virtual void register_region(const void* /*base*/, size_t /*len*/) {}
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
    virtual void wide_write(int n, int S, int D, float* streams, const float* write_logit, const float* retention_logit,
                            float max_forget, const float* u);
    virtual void rmsnorm(int n, int D, const float* x, const float* w, float eps, float* out);
    virtual void layer_norm(int n, int D, const float* x, const float* w, const float* b, float eps, float* out);
    virtual void ffn_act(size_t count, float clamp, float* h);
    virtual void add(size_t count, const float* a, const float* b, float* out);
    virtual void moe_combine(int n, int L, int n_calls, const int32_t* tok, const float* wt, const float* ys, float* r);
    // dst[0..bytes) = src[0..bytes) (non-overlapping), ordered with the other ops: on a deferred
    // backend it is queued like any op (GDP snapshot / restore for speculative verify without a
    // host memcpy of the whole state). Default: wait for everything queued, then memcpy.
    virtual void copy(void* dst, const void* src, size_t bytes);
    // Metal shuffle-wide dense kernels (BackendOptions::sw_dense_min): read / override the
    // smallest token count that uses them (0 = off). Default: no such kernels.
    virtual int sw_dense_min() const { return 0; }
    virtual void set_sw_dense_min(int /*n*/) {}
    // Metal tensor-unit prefill projections (BackendOptions::mma_dense_min): the threshold in
    // effect, 0 when the route is off or unavailable (no Metal 4 / MetalPerformancePrimitives).
    virtual int mma_dense_min() const { return 0; }
};

std::unique_ptr<Backend> make_cpu_backend();
// Throws std::runtime_error when built without -DNEMO_METAL or when no Metal device exists.
std::unique_ptr<Backend> make_backend(BackendKind k, const BackendOptions& o = {});

}  // namespace nemo
