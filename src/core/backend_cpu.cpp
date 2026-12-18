// CpuBackend: the reference ops of cpu_ops.hpp behind the Backend seam. Each method is
// the exact per-token loop NemoModel ran before the seam existed (same calls, same
// order), so the CPU path stays bitwise identical to the reference golden.
#include <cstring>
#include <algorithm>
#include <stdexcept>

#include "core/backend.hpp"

namespace nemo {

const char* backend_name(BackendKind k) { return k == BackendKind::Metal ? "metal" : "cpu"; }

// ---- glue op defaults: exactly the host loops NemoModel ran before the batching round
// (same ref calls, same order, same per-element arithmetic), so the CPU golden is unchanged.
void Backend::wide_read_norm(int n, int S, int D, const float* streams, const float* logit, const float* norm_w,
                             float eps, float* out) {
    for (int t = 0; t < n; ++t)
        ref::wide_read_norm(streams + size_t(t) * size_t(S) * size_t(D), logit, S, D, norm_w, eps, out + size_t(t) * size_t(D));
}

void Backend::wide_write(int n, int S, int D, float* streams, const float* write_logit, const float* retention_logit,
                         float max_forget, const float* u) {
    for (int t = 0; t < n; ++t)
        ref::wide_write(streams + size_t(t) * size_t(S) * size_t(D), write_logit, retention_logit, S, D, max_forget,
                        u + size_t(t) * size_t(D));
}

void Backend::rmsnorm(int n, int D, const float* x, const float* w, float eps, float* out) {
    for (int t = 0; t < n; ++t) ref::rmsnorm(x + size_t(t) * size_t(D), w, D, eps, out + size_t(t) * size_t(D));
}

void Backend::layer_norm(int n, int D, const float* x, const float* w, const float* b, float eps, float* out) {
    for (int t = 0; t < n; ++t) ref::layer_norm(x + size_t(t) * size_t(D), w, b, D, eps, out + size_t(t) * size_t(D));
}

void Backend::ffn_act(size_t count, float clamp, float* h) {
    for (size_t i = 0; i < count; ++i) h[i] = ref::ffn_act(h[i], clamp);
}

void Backend::copy(void* dst, const void* src, size_t bytes) {
    if (!bytes) return;
    wait(submit());   // a wrapper that does not forward copy() may still sit on a deferred backend
    std::memcpy(dst, src, bytes);
}

void Backend::add(size_t count, const float* a, const float* b, float* out) {
    for (size_t i = 0; i < count; ++i) out[i] = a[i] + b[i];
}

// ---- vision ops: the cpu_ops references, after everything queued has completed (a wrapper
// that forwards set_deferred but not these ops may sit on a deferred backend).
void Backend::rope_pairs(int n, int heads, int head_dim, const float* cs, float* q, float* k) {
    if (n <= 0 || heads <= 0 || head_dim <= 0) return;
    wait(submit());
    const int pairs = head_dim / 2;
    const size_t ld = size_t(heads) * size_t(head_dim);
    for (int t = 0; t < n; ++t)
        for (int h = 0; h < heads; ++h) {
            const float* c = cs + size_t(t) * size_t(pairs) * 2;
            ref::rope_pairs(c, pairs, q + size_t(t) * ld + size_t(h) * size_t(head_dim));
            if (k) ref::rope_pairs(c, pairs, k + size_t(t) * ld + size_t(h) * size_t(head_dim));
        }
}

void Backend::attention(int nq, int nk, int heads, int head_dim, float scale, const float* q, const float* k,
                        const float* v, float* out) {
    if (nq <= 0 || heads <= 0 || head_dim <= 0) return;
    wait(submit());
    const size_t ld = size_t(heads) * size_t(head_dim);
    for (int i = 0; i < nq; ++i)
        for (int h = 0; h < heads; ++h) {
            const size_t o = size_t(h) * size_t(head_dim);
            ref::attention_row(q + size_t(i) * ld + o, k + o, v + o, nk, head_dim, ld, scale, out + size_t(i) * ld + o);
        }
}

void Backend::silu_mul(size_t count, const float* g, const float* u, float* out) {
    if (!count) return;
    wait(submit());
    for (size_t i = 0; i < count; ++i) out[i] = ref::silu(g[i]) * u[i];
}

void Backend::gelu_tanh(size_t count, float* x) {
    if (!count) return;
    wait(submit());
    for (size_t i = 0; i < count; ++i) x[i] = ref::gelu_tanh(x[i]);
}

void Backend::moe_combine(int n, int L, int n_calls, const int32_t* tok, const float* wt, const float* ys, float* r) {
    std::fill(r, r + size_t(n) * size_t(L), 0.f);
    for (int c = 0; c < n_calls; ++c) {
        const float cw = wt[c];
        float* rt = r + size_t(tok[c]) * size_t(L);
        const float* y = ys + size_t(c) * size_t(L);
        for (int i = 0; i < L; ++i) rt[i] += cw * y[i];
    }
}

namespace {

class CpuBackend final : public Backend {
public:
    BackendKind kind() const override { return BackendKind::Cpu; }

    void matmul(const ref::DenseW& W, const float* X, int n, float* Y) override {
        for (int t = 0; t < n; ++t) ref::matvec(W, X + size_t(t) * size_t(W.cols), Y + size_t(t) * size_t(W.rows));
    }

    void gdp_mixer(const ref::GdpDims& d, const ref::GdpParams& p, int n, const GdpProj& in, ref::GdpState st,
                   float* y) override {
        const size_t cq = size_t(d.cq()), ck = size_t(d.ck()), cv = size_t(d.cv()), nb = size_t(d.H * d.NH),
                     H = size_t(d.H), hv = size_t(d.H * d.DV);
        for (int t = 0; t < n; ++t)
            ref::gdp_core_token(d, p, in.q + t * cq, in.k + t * ck, in.v + t * cv, in.b + t * nb, in.a + t * H,
                                in.z + t * hv, st, y + t * hv);
    }

    void dsa_kv_append(const ref::DsaDims& d, int n, const float* k, const float* v, uint8_t* k_rows, uint8_t* v_rows,
                       size_t rb, float amax_floor) override {
        for (int t = 0; t < n; ++t) {
            ref::kv_plane_encode(d, k + size_t(t) * size_t(d.HD), k_rows + size_t(t) * rb, amax_floor);
            ref::kv_plane_encode(d, v + size_t(t) * size_t(d.HD), v_rows + size_t(t) * rb, amax_floor);
        }
    }

    void dsa_indexer_k_append(const ref::DsaDims& d, int n, const float* k_raw, const float* ln_w, const float* ln_b,
                              float eps, uint8_t* key_rows, float* key_scales) override {
        for (int t = 0; t < n; ++t)
            ref::indexer_k_encode(d, k_raw + size_t(t) * size_t(d.DI), ln_w, ln_b, eps, key_rows + size_t(t) * size_t(d.DI),
                                  key_scales + t);
    }

    void dsa_indexer_topk(const ref::DsaDims& d, int n, int64_t p0, const float* q, const float* w,
                          const uint8_t* key_rows, const float* key_scales, int32_t* idx) override {
        std::vector<float> q8(size_t(d.HI) * size_t(d.DI)), wp(static_cast<size_t>(d.HI));
        std::vector<double> scores;
        std::vector<int32_t> sel;
        for (int t = 0; t < n; ++t) {
            ref::indexer_q_quant(d, q + size_t(t) * size_t(d.HI * d.DI), w + size_t(t) * size_t(d.HI), q8.data(), wp.data());
            ref::indexer_scores(d, q8.data(), wp.data(), key_rows, key_scales, p0 + t, scores);
            ref::topk_select(scores, p0 + t + 1, d.topk, sel);
            std::copy(sel.begin(), sel.end(), idx + size_t(t) * size_t(d.topk));
        }
    }

    void dsa_sparse_mqa(const ref::DsaDims& d, int n, int64_t p0, const float* q, const uint8_t* k_rows,
                        const uint8_t* v_rows, size_t rb, const int32_t* idx, float* out) override {
        const size_t qd = size_t(d.HQ) * size_t(d.HD);
        std::vector<int32_t> sel(static_cast<size_t>(d.topk));
        for (int t = 0; t < n; ++t) {
            std::copy(idx + size_t(t) * size_t(d.topk), idx + size_t(t + 1) * size_t(d.topk), sel.begin());
            ref::sparse_mqa(d, q + size_t(t) * qd, k_rows, v_rows, rb, sel, p0 + t, out + size_t(t) * qd);
        }
    }

    void experts(const ExpertShape& s, const ExpertCall* calls, int n_calls) override {
        for (int i = 0; i < n_calls; ++i) {
            const uint8_t* sp = calls[i].span;
            ref::expert_mxfp4(sp + s.w1, sp + s.w1s, sp + s.w2, sp + s.w2s, s.hidden, s.latent, s.clamp, calls[i].x,
                              calls[i].y);
        }
    }
};

}  // namespace

std::unique_ptr<Backend> make_cpu_backend() { return std::make_unique<CpuBackend>(); }

#ifdef NEMO_METAL
std::unique_ptr<Backend> make_metal_backend(const BackendOptions& o);  // backend_metal.mm
#endif

std::unique_ptr<Backend> make_backend(BackendKind k, const BackendOptions& o) {
    if (k == BackendKind::Cpu) return make_cpu_backend();
#ifdef NEMO_METAL
    return make_metal_backend(o);
#else
    (void)o;
    throw std::runtime_error("backend: built without -DNEMO_METAL (compile src/core/backend_metal.mm; tests/run_metal.sh)");
#endif
}

}  // namespace nemo
