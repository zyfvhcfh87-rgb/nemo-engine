// Tracer: ForwardObserver that turns NemoModel's forward/layer callbacks into "forward"
// and "layer" events (diag/log.hpp schema), and TimedBackend: a Backend decorator that
// times every backend op and emits "kernel" events tagged with the layer the Tracer is
// currently inside. Neither touches numerics: TimedBackend forwards every call unchanged.
//
// Phase. The driver (src/main.cpp) names what the model is doing right now
// (prefill | decode | draft | verify | commit); every forward/layer/kernel event carries it,
// so the summary can split prefill-chunk latency from per-token latency.
#pragma once
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <vector>
#include <stdexcept>
#include <string>

#include "core/backend.hpp"
#include "core/model.hpp"
#include "diag/log.hpp"

namespace nemo {
namespace diag {

// Thrown from a forward boundary when the stop predicate fires (SIGINT/SIGTERM/SIGHUP), so a
// long prefill can be interrupted and still end with the normal summary path.
struct Interrupted : std::runtime_error {
    Interrupted() : std::runtime_error("interrupted by signal") {}
};

// Running per-kind totals for /stats (cheap; always on, independent of the log level).
struct LayerTotals {
    double us[6] = {};
    uint64_t calls[6] = {};
};

class Tracer final : public ForwardObserver {
public:
    explicit Tracer(EventLog& log) : log_(log) {}
    // Checked at every forward_end; true -> throw Interrupted (after the forward completed,
    // so the caches are consistent).
    void set_stop(bool (*should_stop)()) { stop_ = should_stop; }
    // Optional: called at every forward_end (before the stop check) with the slot and the
    // position after the forward (p0 + n). Pure observation (nemo serve: prefill progress).
    void set_progress(std::function<void(int, int64_t)> f) { progress_ = std::move(f); }
    void set_phase(const char* p) { phase_ = p; }
    const char* phase() const { return phase_; }
    uint64_t fwd() const { return fwd_; }               // forwards begun so far
    int cur_layer() const { return cur_id_; }
    const char* cur_kind() const { return cur_kind_; }
    // Last layer BEGUN in the current forward (survives exception unwinding: error context).
    int last_layer() const { return last_id_; }
    const char* last_kind() const { return last_kind_; }
    const LayerTotals& totals() const { return tot_; }

    void forward_begin(int slot, int64_t p0, int n) override;
    void forward_end(int slot, int64_t p0, int n, double us) override;
    void layer_begin(int block, int layer_id, LayerKind k, int n) override;
    void layer_end(int block, int layer_id, LayerKind k, int n, double us) override;
    void attribute_begin(int layer_id, LayerKind k) override;
    void attribute_end() override;
    void moe_wave(const MoeWaveInfo& info) override;

private:
    MoeWaveInfo wave_;                    // attached to the next moe layer event
    bool wave_set_ = false;
    EventLog& log_;
    const char* phase_ = "init";
    uint64_t fwd_ = 0;
    int cur_id_ = -1;
    const char* cur_kind_ = "none";
    int last_id_ = -1;
    const char* last_kind_ = "none";
    int saved_id_ = -1;
    const char* saved_kind_ = "none";
    bool (*stop_)() = nullptr;
    std::function<void(int, int64_t)> progress_;
    LayerTotals tot_;
};

// Wraps a backend; emits one "kernel" event per op call when `enabled` (debug level).
//   Host clock (CPU backend, or a backend without device timing): wall time around the
//     synchronous op, emitted right after it ("clock":"host").
//   GPU clock (Metal, batched): the inner backend measures each op's device time between
//     start/end-of-encoder timestamps; the event is emitted when that op's command buffer
//     has completed (at the next wait -- always before forward_end, since every forward ends
//     with one), carrying the fwd / phase / layer captured when the op was ISSUED
//     ("clock":"gpu"). Ops that encoded no work (n == 0) produce no event.
class TimedBackend final : public Backend {
public:
    TimedBackend(std::unique_ptr<Backend> inner, EventLog& log, const Tracer& tr, bool enabled);
    ~TimedBackend() override;
    Backend& inner() { return *in_; }

    BackendKind kind() const override { return in_->kind(); }
    void register_region(const void* base, size_t len) override { in_->register_region(base, len); }
    void unregister_region(const void* base, size_t len) override { in_->unregister_region(base, len); }
    void register_const(const void* p, size_t len) override { in_->register_const(p, len); }
    void check_dims(const ref::GdpDims& g, const ref::DsaDims& d) const override { in_->check_dims(g, d); }
    std::vector<Residency> make_resident(const void* only = nullptr) override { return in_->make_resident(only); }
    MemLimits mem_limits() const override { return in_->mem_limits(); }
    bool bound_in_place(const void* p, size_t len) const override { return in_->bound_in_place(p, len); }
    UnboundRegions unbound_regions() const override { return in_->unbound_regions(); }
    StagingInfo staging_info() const override { return in_->staging_info(); }
    int expert_batch() const override { return in_->expert_batch(); }
    void set_deferred(bool on) override { in_->set_deferred(on); }
    bool deferred() const override { return in_->deferred(); }
    uint64_t submit() override { return in_->submit(); }
    void wait(uint64_t t) override;
    BatchStats batch_stats() const override { return in_->batch_stats(); }

    void matmul(const ref::DenseW& W, const float* X, int n, float* Y) override;
    // One "matmul_group" event: r = total rows, c = cols, k = weights, r0 = first weight's rows,
    // wb = weight + scale bytes.
    void matmul_group(const ref::DenseW* const* Ws, float* const* Ys, int k, const float* X, int n) override;
    // Timed under the matmul's own name (matmul_i8 / _fp8 / _bf16): the fused elementwise ops are tiny.
    void matmul_ep(const ref::DenseW& W, const float* X, int n, float* Y, const MatmulEpilogue& ep) override;
    void gdp_mixer(const ref::GdpDims& d, const ref::GdpParams& p, int n, const GdpProj& in, ref::GdpState st,
                   float* y) override;
    void dsa_kv_append(const ref::DsaDims& d, int n, const float* k, const float* v, uint8_t* k_rows, uint8_t* v_rows,
                       size_t row_bytes, float amax_floor) override;
    void dsa_indexer_k_append(const ref::DsaDims& d, int n, const float* k_raw, const float* ln_w, const float* ln_b,
                              float eps, uint8_t* key_rows, float* key_scales) override;
    void dsa_indexer_topk(const ref::DsaDims& d, int n, int64_t p0, const float* q, const float* w,
                          const uint8_t* key_rows, const float* key_scales, int32_t* idx) override;
    void dsa_sparse_mqa(const ref::DsaDims& d, int n, int64_t p0, const float* q, const uint8_t* k_rows,
                        const uint8_t* v_rows, size_t row_bytes, const int32_t* idx, float* out) override;
    void experts(const ExpertShape& s, const ExpertCall* calls, int n_calls) override;
    void wide_read_norm(int n, int S, int D, const float* streams, const float* logit, const float* norm_w, float eps,
                        float* out) override;
    void wide_read_norm2(int n, int S, int D, const float* streams, float eps, const float* logit_a, const float* norm_a,
                         float* out_a, const float* logit_b, const float* norm_b, float* out_b) override;
    void wide_write(int n, int S, int D, float* streams, const float* write_logit, const float* retention_logit,
                    float max_forget, const float* u) override;
    void rmsnorm(int n, int D, const float* x, const float* w, float eps, float* out) override;
    void rmsnorm_strided(int n, int D, size_t stride, const float* x, const float* w, float eps, float* out) override;
    void layer_norm(int n, int D, const float* x, const float* w, const float* b, float eps, float* out) override;
    void ffn_act(size_t count, float clamp, float* h) override;
    void add(size_t count, const float* a, const float* b, float* out) override;
    void moe_combine(int n, int L, int n_calls, const int32_t* tok, const float* wt, const float* ys, float* r) override;
    void copy(void* dst, const void* src, size_t bytes) override;
    void rope_pairs(int n, int heads, int head_dim, const float* cs, float* q, float* k) override;
    void attention(int nq, int nk, int heads, int head_dim, float scale, const float* q, const float* k, const float* v,
                   float* out) override;
    void silu_mul(size_t count, const float* g, const float* u, float* out) override;
    void gelu_tanh(size_t count, float* x) override;
    int sw_dense_min() const override { return in_->sw_dense_min(); }
    void set_sw_dense_min(int n) override { in_->set_sw_dense_min(n); }
    int mma_dense_min() const override { return in_->mma_dense_min(); }
    int mma_dense_small() const override { return in_->mma_dense_small(); }
    int mma_experts_min() const override { return in_->mma_experts_min(); }
    MqaSplitInfo mqa_split_info() const override { return in_->mqa_split_info(); }
    DsaIndexerInfo dsa_indexer_info() const override { return in_->dsa_indexer_info(); }
    ScratchStats scratch_stats() const override { return in_->scratch_stats(); }

private:
    struct Meta {
        uint64_t seq, fwd;
        const char *phase, *kind, *name;
        int id, n, r, c;
        int k = 0, r0 = -1;   // matmul_group only (+ weight / scale bytes read)
        int64_t wb = -1;
    };
    // Run `op` on the inner backend and account it under `name` (n tokens / calls; r, c for matmul).
    template <class F>
    void timed(const char* name, int n, F&& op, int r = -1, int c = -1, int k = 0, int r0 = -1, int64_t wb = -1);
    void drain();
    void emit(const Meta& m, double us, bool gpu);
    std::unique_ptr<Backend> in_;
    EventLog& log_;
    const Tracer& tr_;
    bool on_;
    bool dev_ = false;                 // device (GPU) clock
    std::deque<Meta> pend_;            // issued, device time not yet known
    std::vector<OpTime> times_;
};

}  // namespace diag
}  // namespace nemo
