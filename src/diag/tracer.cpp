#include "diag/tracer.hpp"

#include <chrono>
#include <exception>

namespace nemo {
namespace diag {

namespace {
using Clock = std::chrono::steady_clock;
double since(Clock::time_point t0) { return std::chrono::duration<double, std::micro>(Clock::now() - t0).count(); }
int64_t rnd(double us) { return int64_t(us + 0.5); }
}  // namespace

// ---- Tracer -----------------------------------------------------------------------
void Tracer::forward_begin(int, int64_t, int) {
    ++fwd_;
    cur_id_ = last_id_ = -1;
    cur_kind_ = last_kind_ = "none";
}

void Tracer::forward_end(int slot, int64_t p0, int n, double us) {
    if (log_.enabled(Level::Debug)) {
        Json j;
        j.u64("fwd", fwd_).str("phase", phase_).i64("slot", slot).i64("p0", p0).i64("n", n).i64("us", rnd(us));
        log_.emit(Level::Debug, "forward", j);
        log_.maybe_flush(size_t(4) << 20);   // bounds memory in long prefills; decode steps flush per token
    }
    if (stop_ && stop_()) throw Interrupted();
}

void Tracer::layer_begin(int, int layer_id, LayerKind k, int) {
    cur_id_ = last_id_ = layer_id;
    cur_kind_ = last_kind_ = layer_kind_name(k);
}

// Called from a destructor (model.cpp ProfScope): must not throw, and emits nothing while
// an exception unwinds (the error event carries last_layer instead).
void Tracer::layer_end(int block, int layer_id, LayerKind k, int n, double us) {
    const int ki = int(k);
    tot_.us[ki] += us;
    ++tot_.calls[ki];
    cur_id_ = -1;
    cur_kind_ = "none";
    if (!log_.enabled(Level::Debug) || std::uncaught_exceptions() > 0) return;
    try {
        Json j;
        j.u64("fwd", fwd_).str("phase", phase_).i64("blk", block).i64("id", layer_id).str("kind", layer_kind_name(k))
            .i64("n", n).i64("us", rnd(us));
        log_.emit(Level::Debug, "layer", j);
    } catch (...) {
        // out of memory while logging: drop the event rather than terminate
    }
}

// ---- TimedBackend -----------------------------------------------------------------
void TimedBackend::emit(const char* name, int n, double us, int r, int c) {
    if (!log_.enabled(Level::Debug)) return;
    Json j;
    j.u64("fwd", tr_.fwd()).str("phase", tr_.phase()).i64("id", tr_.cur_layer()).str("kind", tr_.cur_kind())
        .str("name", name).i64("n", n).i64("us", rnd(us));
    if (r >= 0) j.i64("r", r).i64("c", c);
    log_.emit(Level::Debug, "kernel", j);
}

void TimedBackend::matmul(const ref::DenseW& W, const float* X, int n, float* Y) {
    if (!on_) return in_->matmul(W, X, n, Y);
    const Clock::time_point t0 = Clock::now();
    in_->matmul(W, X, n, Y);
    const char* nm = W.dt == ref::WDType::BF16 ? "matmul_bf16" : W.dt == ref::WDType::F32 ? "matmul_f32" : "matmul_fp8";
    emit(nm, n, since(t0), W.rows, W.cols);
}

void TimedBackend::gdp_mixer(const ref::GdpDims& d, const ref::GdpParams& p, int n, const GdpProj& in,
                             ref::GdpState st, float* y) {
    if (!on_) return in_->gdp_mixer(d, p, n, in, st, y);
    const Clock::time_point t0 = Clock::now();
    in_->gdp_mixer(d, p, n, in, st, y);
    emit("gdp_mixer", n, since(t0));
}

void TimedBackend::dsa_kv_append(const ref::DsaDims& d, int n, const float* k, const float* v, uint8_t* k_rows,
                                 uint8_t* v_rows, size_t row_bytes, float amax_floor) {
    if (!on_) return in_->dsa_kv_append(d, n, k, v, k_rows, v_rows, row_bytes, amax_floor);
    const Clock::time_point t0 = Clock::now();
    in_->dsa_kv_append(d, n, k, v, k_rows, v_rows, row_bytes, amax_floor);
    emit("dsa_kv_append", n, since(t0));
}

void TimedBackend::dsa_indexer_k_append(const ref::DsaDims& d, int n, const float* k_raw, const float* ln_w,
                                        const float* ln_b, float eps, uint8_t* key_rows, float* key_scales) {
    if (!on_) return in_->dsa_indexer_k_append(d, n, k_raw, ln_w, ln_b, eps, key_rows, key_scales);
    const Clock::time_point t0 = Clock::now();
    in_->dsa_indexer_k_append(d, n, k_raw, ln_w, ln_b, eps, key_rows, key_scales);
    emit("dsa_indexer_k_append", n, since(t0));
}

void TimedBackend::dsa_indexer_topk(const ref::DsaDims& d, int n, int64_t p0, const float* q, const float* w,
                                    const uint8_t* key_rows, const float* key_scales, int32_t* idx) {
    if (!on_) return in_->dsa_indexer_topk(d, n, p0, q, w, key_rows, key_scales, idx);
    const Clock::time_point t0 = Clock::now();
    in_->dsa_indexer_topk(d, n, p0, q, w, key_rows, key_scales, idx);
    emit("dsa_indexer_topk", n, since(t0));
}

void TimedBackend::dsa_sparse_mqa(const ref::DsaDims& d, int n, int64_t p0, const float* q, const uint8_t* k_rows,
                                  const uint8_t* v_rows, size_t row_bytes, const int32_t* idx, float* out) {
    if (!on_) return in_->dsa_sparse_mqa(d, n, p0, q, k_rows, v_rows, row_bytes, idx, out);
    const Clock::time_point t0 = Clock::now();
    in_->dsa_sparse_mqa(d, n, p0, q, k_rows, v_rows, row_bytes, idx, out);
    emit("dsa_sparse_mqa", n, since(t0));
}

void TimedBackend::experts(const ExpertShape& s, const ExpertCall* calls, int n_calls) {
    if (!on_) return in_->experts(s, calls, n_calls);
    const Clock::time_point t0 = Clock::now();
    in_->experts(s, calls, n_calls);
    emit("experts", n_calls, since(t0));
}

}  // namespace diag
}  // namespace nemo
