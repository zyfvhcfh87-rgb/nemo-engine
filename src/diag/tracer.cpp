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
    if (progress_) progress_(slot, p0 + n);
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
    const bool wave = wave_set_ && k == LayerKind::Moe;
    wave_set_ = false;
    if (!log_.enabled(Level::Debug) || std::uncaught_exceptions() > 0) return;
    try {
        Json j;
        j.u64("fwd", fwd_).str("phase", phase_).i64("blk", block).i64("id", layer_id).str("kind", layer_kind_name(k))
            .i64("n", n).i64("us", rnd(us));
        if (wave) {
            j.i64("union", wave_.n_union).i64("calls", wave_.n_calls).i64("miss", wave_.misses).i64("waves", wave_.waves)
                .i64("pred", wave_.n_pred).i64("pred_hit", wave_.n_pred_hit)
                .i64("route_us", rnd(wave_.route_wait_us)).i64("io_us", rnd(wave_.io_wait_us));
            if (wave_.n_cand > 0)   // prefetch vote replay (tools/prefetch_vote_replay.py)
                j.i64("cand", wave_.n_cand).i64("cand_hit", wave_.n_cand_hit)
                    .ints("vote_all", std::vector<int32_t>(wave_.vote_all.begin(), wave_.vote_all.end()))
                    .ints("vote_hit", std::vector<int32_t>(wave_.vote_hit.begin(), wave_.vote_hit.end()))
                    .ints("vote_res", std::vector<int32_t>(wave_.vote_res.begin(), wave_.vote_res.end()))
                    .ints("vote_res_hit", std::vector<int32_t>(wave_.vote_res_hit.begin(), wave_.vote_res_hit.end()));
        }
        log_.emit(Level::Debug, "layer", j);
    } catch (...) {
        // out of memory while logging: drop the event rather than terminate
    }
}

void Tracer::moe_wave(const MoeWaveInfo& info) {
    wave_ = info;
    wave_set_ = true;
}

void Tracer::attribute_begin(int layer_id, LayerKind k) {
    saved_id_ = cur_id_;
    saved_kind_ = cur_kind_;
    cur_id_ = last_id_ = layer_id;
    cur_kind_ = last_kind_ = layer_kind_name(k);
}

void Tracer::attribute_end() {
    cur_id_ = saved_id_;
    cur_kind_ = saved_kind_;
}

// ---- TimedBackend -----------------------------------------------------------------
TimedBackend::TimedBackend(std::unique_ptr<Backend> inner, EventLog& log, const Tracer& tr, bool enabled)
    : in_(std::move(inner)), log_(log), tr_(tr), on_(enabled) {
    if (on_ && in_->device_timing()) {
        in_->set_op_timing(true);
        dev_ = true;
    }
}

TimedBackend::~TimedBackend() = default;

void TimedBackend::emit(const Meta& m, double us, bool gpu) {
    if (!log_.enabled(Level::Debug)) return;
    Json j;
    j.u64("fwd", m.fwd).str("phase", m.phase).i64("id", m.id).str("kind", m.kind).str("name", m.name).i64("n", m.n)
        .i64("us", rnd(us)).str("clock", gpu ? "gpu" : "host");
    if (m.r >= 0) j.i64("r", m.r).i64("c", m.c);
    if (m.k > 0) j.i64("k", m.k).i64("r0", m.r0).i64("wb", m.wb);
    log_.emit(Level::Debug, "kernel", j);
}

template <class F>
void TimedBackend::timed(const char* name, int n, F&& op, int r, int c, int k, int r0, int64_t wb) {
    if (!on_) return op();
    const Meta m{0, tr_.fwd(), tr_.phase(), tr_.cur_kind(), name, tr_.cur_layer(), n, r, c, k, r0, wb};
    if (!dev_) {
        const Clock::time_point t0 = Clock::now();
        op();
        emit(m, since(t0), false);
        return;
    }
    op();
    pend_.push_back(m);
    pend_.back().seq = in_->op_seq();   // the seq the inner backend gave this call
    drain();                            // the op may have flushed (host output)
}

// Match completed device times (issue order) to the pending metadata by op seq; metadata
// of ops that encoded nothing (no time ever comes back) is dropped on the way.
void TimedBackend::drain() {
    if (!dev_) return;
    times_.clear();
    in_->take_op_times(times_);
    for (const OpTime& t : times_) {
        while (!pend_.empty() && pend_.front().seq < t.seq) pend_.pop_front();
        if (pend_.empty() || pend_.front().seq != t.seq) continue;
        emit(pend_.front(), t.us, true);
        pend_.pop_front();
    }
}

void TimedBackend::wait(uint64_t t) {
    in_->wait(t);
    drain();
}

void TimedBackend::matmul(const ref::DenseW& W, const float* X, int n, float* Y) {
    const char* nm = W.dt == ref::WDType::BF16 ? "matmul_bf16" : W.dt == ref::WDType::F32 ? "matmul_f32"
                   : W.dt == ref::WDType::I8 ? "matmul_i8" : "matmul_fp8";
    timed(nm, n, [&] { in_->matmul(W, X, n, Y); }, W.rows, W.cols);
}

void TimedBackend::matmul_ep(const ref::DenseW& W, const float* X, int n, float* Y, const MatmulEpilogue& ep) {
    const char* nm = W.dt == ref::WDType::BF16 ? "matmul_bf16" : W.dt == ref::WDType::F32 ? "matmul_f32"
                   : W.dt == ref::WDType::I8 ? "matmul_i8" : "matmul_fp8";
    timed(nm, n, [&] { in_->matmul_ep(W, X, n, Y, ep); }, W.rows, W.cols);
}

void TimedBackend::matmul_group(const ref::DenseW* const* Ws, float* const* Ys, int k, const float* X, int n) {
    int rows = 0;
    int64_t wb = 0;
    for (int i = 0; i < k; ++i) {
        const ref::DenseW& W = *Ws[i];
        const int64_t es = W.dt == ref::WDType::BF16 ? 2 : W.dt == ref::WDType::F32 ? 4 : 1;
        const bool scaled = W.dt == ref::WDType::I8 || W.dt == ref::WDType::F8E4M3;
        rows += W.rows;
        wb += int64_t(W.rows) * W.cols * es + (scaled ? int64_t(W.s_rows) * W.s_cols * 4 : 0);
    }
    timed("matmul_group", n, [&] { in_->matmul_group(Ws, Ys, k, X, n); }, rows, k > 0 ? Ws[0]->cols : 0, k,
          k > 0 ? Ws[0]->rows : -1, wb);
}

void TimedBackend::gdp_mixer(const ref::GdpDims& d, const ref::GdpParams& p, int n, const GdpProj& in,
                             ref::GdpState st, float* y) {
    timed("gdp_mixer", n, [&] { in_->gdp_mixer(d, p, n, in, st, y); });
}

void TimedBackend::dsa_kv_append(const ref::DsaDims& d, int n, const float* k, const float* v, uint8_t* k_rows,
                                 uint8_t* v_rows, size_t row_bytes, float amax_floor) {
    timed("dsa_kv_append", n, [&] { in_->dsa_kv_append(d, n, k, v, k_rows, v_rows, row_bytes, amax_floor); });
}

void TimedBackend::dsa_indexer_k_append(const ref::DsaDims& d, int n, const float* k_raw, const float* ln_w,
                                        const float* ln_b, float eps, uint8_t* key_rows, float* key_scales) {
    timed("dsa_indexer_k_append", n, [&] { in_->dsa_indexer_k_append(d, n, k_raw, ln_w, ln_b, eps, key_rows, key_scales); });
}

void TimedBackend::dsa_indexer_topk(const ref::DsaDims& d, int n, int64_t p0, const float* q, const float* w,
                                    const uint8_t* key_rows, const float* key_scales, int32_t* idx) {
    timed("dsa_indexer_topk", n, [&] { in_->dsa_indexer_topk(d, n, p0, q, w, key_rows, key_scales, idx); });
}

void TimedBackend::dsa_sparse_mqa(const ref::DsaDims& d, int n, int64_t p0, const float* q, const uint8_t* k_rows,
                                  const uint8_t* v_rows, size_t row_bytes, const int32_t* idx, float* out) {
    timed("dsa_sparse_mqa", n, [&] { in_->dsa_sparse_mqa(d, n, p0, q, k_rows, v_rows, row_bytes, idx, out); });
}

void TimedBackend::experts(const ExpertShape& s, const ExpertCall* calls, int n_calls) {
    timed("experts", n_calls, [&] { in_->experts(s, calls, n_calls); });
}

void TimedBackend::wide_read_norm(int n, int S, int D, const float* streams, const float* logit, const float* norm_w,
                                  float eps, float* out) {
    timed("wide_read_norm", n, [&] { in_->wide_read_norm(n, S, D, streams, logit, norm_w, eps, out); });
}

void TimedBackend::wide_read_norm2(int n, int S, int D, const float* streams, float eps, const float* logit_a,
                                   const float* norm_a, float* out_a, const float* logit_b, const float* norm_b, float* out_b) {
    timed("wide_read_norm", n, [&] { in_->wide_read_norm2(n, S, D, streams, eps, logit_a, norm_a, out_a, logit_b, norm_b, out_b); });
}

void TimedBackend::wide_write(int n, int S, int D, float* streams, const float* write_logit, const float* retention_logit,
                              float max_forget, const float* u) {
    timed("wide_write", n, [&] { in_->wide_write(n, S, D, streams, write_logit, retention_logit, max_forget, u); });
}

void TimedBackend::rmsnorm(int n, int D, const float* x, const float* w, float eps, float* out) {
    timed("rmsnorm", n, [&] { in_->rmsnorm(n, D, x, w, eps, out); });
}

void TimedBackend::rmsnorm_strided(int n, int D, size_t stride, const float* x, const float* w, float eps, float* out) {
    timed("rmsnorm", n, [&] { in_->rmsnorm_strided(n, D, stride, x, w, eps, out); });
}

void TimedBackend::layer_norm(int n, int D, const float* x, const float* w, const float* b, float eps, float* out) {
    timed("layer_norm", n, [&] { in_->layer_norm(n, D, x, w, b, eps, out); });
}

void TimedBackend::ffn_act(size_t count, float clamp, float* h) {
    timed("ffn_act", int(count), [&] { in_->ffn_act(count, clamp, h); });
}

void TimedBackend::add(size_t count, const float* a, const float* b, float* out) {
    timed("add", int(count), [&] { in_->add(count, a, b, out); });
}

void TimedBackend::copy(void* dst, const void* src, size_t bytes) {
    timed("copy", int(std::min<size_t>(bytes, size_t(INT32_MAX))), [&] { in_->copy(dst, src, bytes); });
}

void TimedBackend::rope_pairs(int n, int heads, int head_dim, const float* cs, float* q, float* k) {
    timed("rope_pairs", n, [&] { in_->rope_pairs(n, heads, head_dim, cs, q, k); });
}

void TimedBackend::attention(int nq, int nk, int heads, int head_dim, float scale, const float* q, const float* k,
                             const float* v, float* out) {
    timed("attention", nq, [&] { in_->attention(nq, nk, heads, head_dim, scale, q, k, v, out); }, nk, heads * head_dim);
}

void TimedBackend::silu_mul(size_t count, const float* g, const float* u, float* out) {
    timed("silu_mul", int(std::min<size_t>(count, size_t(INT32_MAX))), [&] { in_->silu_mul(count, g, u, out); });
}

void TimedBackend::gelu_tanh(size_t count, float* x) {
    timed("gelu_tanh", int(std::min<size_t>(count, size_t(INT32_MAX))), [&] { in_->gelu_tanh(count, x); });
}

void TimedBackend::moe_combine(int n, int L, int n_calls, const int32_t* tok, const float* wt, const float* ys, float* r) {
    timed("moe_combine", n, [&] { in_->moe_combine(n, L, n_calls, tok, wt, ys, r); });
}

}  // namespace diag
}  // namespace nemo
