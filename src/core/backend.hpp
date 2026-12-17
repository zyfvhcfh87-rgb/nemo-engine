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
// NemoModel picks one at construction (EngineConfig::backend). Every op is synchronous:
// it returns when its outputs are in host-visible memory (unified memory; Metal waits on
// its command buffer). The model never holds GPU objects.
//
// Memory: every pointer argument is a plain host pointer. Apple GPUs share memory with
// the CPU, so the Metal backend binds pointers that fall inside a REGISTERED region
// (register_region: weight mappings, KV / indexer planes, GDP state store, expert arena)
// in place through one no-copy MTLBuffer per region -- the kernels write the KV rows and
// the recurrent state directly in the caches. Other pointers (small per-call activations)
// are staged through a scratch buffer. CPU ignores registration.
//
// Shapes / layouts (row-major, fp32 activations):
//   matmul         X [n, cols] -> Y [n, rows]; W per ref::DenseW (BF16 | F32 | FP8+scale)
//   gdp_mixer      projected rows q [n, H*DK], k [n, H*NH*DK], v [n, H*NH*DV] (native h n d),
//                  b [n, H*NH], a [n, H], z [n, H*DV] -> y [n, H*DV] (pre-wo); advances st
//   dsa_kv_append  k, v [n, HD] -> n plane rows at k_rows / v_rows (kvcache.hpp contract)
//   dsa_indexer_k_append  raw indexer k [n, DI] -> LayerNorm(w, b) -> bf16 -> fp8 rows + scales
//   dsa_indexer_topk      raw q [n, HI*DI], head weights [n, HI], key rows [0, p0+n) ->
//                  idx [n, topk] int32 (ascending, -1 padded), causal: query t sees <= p0+t
//   dsa_sparse_mqa q [n, HQ*HD], plane rows [0, p0+n), idx [n, topk] -> out [n, HQ*HD]
//   experts        per call: y[L] = w2 act(w1 x[L]) on one MXFP4 expert span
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
    int expert_batch = 64;       // Metal: experts pinned + dispatched per command buffer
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
};

std::unique_ptr<Backend> make_cpu_backend();
// Throws std::runtime_error when built without -DNEMO_METAL or when no Metal device exists.
std::unique_ptr<Backend> make_backend(BackendKind k, const BackendOptions& o = {});

}  // namespace nemo
