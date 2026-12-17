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
#include <memory>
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

private:
    EventLog& log_;
    const char* phase_ = "init";
    uint64_t fwd_ = 0;
    int cur_id_ = -1;
    const char* cur_kind_ = "none";
    int last_id_ = -1;
    const char* last_kind_ = "none";
    bool (*stop_)() = nullptr;
    LayerTotals tot_;
};

// Wraps a backend; emits one "kernel" event per op call when `enabled` (debug level).
class TimedBackend final : public Backend {
public:
    TimedBackend(std::unique_ptr<Backend> inner, EventLog& log, const Tracer& tr, bool enabled)
        : in_(std::move(inner)), log_(log), tr_(tr), on_(enabled) {}
    Backend& inner() { return *in_; }

    BackendKind kind() const override { return in_->kind(); }
    void register_region(const void* base, size_t len) override { in_->register_region(base, len); }
    void check_dims(const ref::GdpDims& g, const ref::DsaDims& d) const override { in_->check_dims(g, d); }
    int expert_batch() const override { return in_->expert_batch(); }

    void matmul(const ref::DenseW& W, const float* X, int n, float* Y) override;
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

private:
    void emit(const char* name, int n, double us, int r = -1, int c = -1);
    std::unique_ptr<Backend> in_;
    EventLog& log_;
    const Tracer& tr_;
    bool on_;
};

}  // namespace diag
}  // namespace nemo
