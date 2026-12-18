// The independent CPU reference model of tests/test_orchestrator.cpp (moved here verbatim so
// tests/test_longctx.cpp can run the same oracle on long prompts). SYNTHETIC models only.
#pragma once
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/cpu_ops.hpp"
#include "core/model.hpp"
#include "core/router.hpp"
#include "core/schedule.hpp"
#include "core/weights.hpp"

namespace nemo {
namespace testref {

// =====================================================================================
// Reference: the per-op components called directly over a whole sequence. No KVCache,
// no IndexerCache, no GdpStateStore, no arena, no chunking, no slots: local vectors,
// expert bytes straight from the WeightStore mapping, tensor names re-derived here.
// =====================================================================================
struct RefModel {
    const WeightStore& ws;
    const ModelParams& p;
    const LayerSchedule& s;

    std::vector<float> F(const std::string& n) const {
        const TensorMeta* t = ws.tensor(n);
        if (!t) throw std::runtime_error("ref: missing " + n);
        return ref::to_f32(ws.data(*t), t->n / ref::dtype_size(t->dt), t->dt);
    }
    struct M { const uint8_t* p; std::string dt; int rows, cols; };
    M W(const std::string& n) const {
        const TensorMeta* t = ws.tensor(n);
        if (!t) throw std::runtime_error("ref: missing " + n);
        int64_t c = 1;
        for (size_t i = 1; i < t->shape.size(); ++i) c *= t->shape[i];
        return M{ws.data(*t), t->dt, int(t->shape[0]), int(c)};
    }
    void mv(const M& m, const float* x, float* y) const { ref::matvec(m.p, m.dt, m.rows, m.cols, x, y); }

    // logits [T*V]; hid (optional) [T*D] post-final-norm hiddens (the MTP head's input)
    std::vector<float> run(const std::vector<int32_t>& tok, std::vector<float>* hid = nullptr) const {
        const int T = int(tok.size()), D = p.dim, S = p.n_residuals, V = p.vocab_size;
        std::vector<float> st(size_t(T) * S * D);
        const M emb = W("tok_embeddings.weight");
        for (int t = 0; t < T; ++t) {
            std::vector<float> e = ref::to_f32(emb.p + size_t(tok[size_t(t)]) * D * 2, size_t(D), emb.dt);
            for (int s2 = 0; s2 < S; ++s2) std::copy(e.begin(), e.end(), st.begin() + (size_t(t) * S + s2) * D);
        }
        std::vector<std::vector<int32_t>> topk_buf(static_cast<size_t>(T));
        std::vector<float> xin(size_t(T) * D), sc(size_t(T) * D), out(size_t(T) * D);
        for (const Block& b : s.blocks) {
            const std::string m = "layers." + std::to_string(b.mixer_id) + ".";
            const std::vector<float> an = F(m + "attention_norm.weight"), ar = F(m + "attention_connection.reader.read_logit"),
                                     aw = F(m + "attention_connection.writer.write_logit"),
                                     ak = F(m + "attention_connection.writer.discount.retention_logit");
            for (int t = 0; t < T; ++t) ref::wide_read_norm(&st[size_t(t) * S * D], ar.data(), S, D, an.data(), p.norm_eps, &xin[size_t(t) * D]);
            if (b.ffn == FfnKind::Moe) {
                const std::vector<float> sr = F(m + "shortcut_moe_reader.read_logit"), sn = F(m + "shortcut_moe_pre_norm.weight");
                for (int t = 0; t < T; ++t) ref::wide_read_norm(&st[size_t(t) * S * D], sr.data(), S, D, sn.data(), p.norm_eps, &sc[size_t(t) * D]);
            }
            const std::string a = m + "attention.";
            if (b.mixer == MixerKind::Gdp) {
                const ref::GdpDims& g = p.gdp;
                ref::GdpParams gp;
                gp.q_conv = F(a + "q_conv1d.weight"); gp.k_conv = F(a + "k_conv1d.weight"); gp.v_conv = F(a + "v_conv1d.weight");
                gp.A_log = F(a + "decay.A_log"); gp.dt_bias = F(a + "decay.dt_bias"); gp.o_norm = F(a + "o_norm.weight");
                gp.norm_eps = p.norm_eps;
                std::vector<float> Sx(size_t(g.H) * g.DK * g.DV, 0.f), cq(size_t(g.KCONV - 1) * g.cq(), 0.f),
                    ck(size_t(g.KCONV - 1) * g.ck(), 0.f), cv(size_t(g.KCONV - 1) * g.cv(), 0.f);
                std::vector<float> qp(size_t(g.cq())), kp(size_t(g.ck())), vp(size_t(g.cv())), bp(size_t(g.H * g.NH)), ap(size_t(g.H)),
                    zp(size_t(g.H * g.DV)), y(size_t(g.H * g.DV));
                const M wq = W(a + "wq.weight"), wk = W(a + "wk.weight"), wv = W(a + "wv.weight"), wb = W(a + "w_beta.weight"),
                        wd = W(a + "w_decay.weight"), wg = W(a + "wo_gate.weight"), wo = W(a + "wo.weight");
                for (int t = 0; t < T; ++t) {
                    const float* x = &xin[size_t(t) * D];
                    mv(wq, x, qp.data()); mv(wk, x, kp.data()); mv(wv, x, vp.data()); mv(wb, x, bp.data()); mv(wd, x, ap.data()); mv(wg, x, zp.data());
                    ref::gdp_core_token(g, gp, qp.data(), kp.data(), vp.data(), bp.data(), ap.data(), zp.data(),
                                        ref::GdpState{Sx.data(), cq.data(), ck.data(), cv.data()}, y.data());
                    mv(wo, y.data(), &out[size_t(t) * D]);
                }
            } else {
                const ref::DsaDims& d = p.dsa;
                const size_t rb = size_t(d.kv_plane_row_bytes());
                std::vector<uint8_t> krows(size_t(T) * rb), vrows(size_t(T) * rb);
                std::vector<float> q(size_t(T) * d.HQ * d.HD), k(size_t(d.HD)), v(size_t(d.HD)), att(size_t(d.HQ) * d.HD);
                const M wq = W(a + "wq.weight"), wk = W(a + "wk.weight"), wv = W(a + "wv.weight"), wo = W(a + "wo.weight");
                for (int t = 0; t < T; ++t) {
                    mv(wq, &xin[size_t(t) * D], &q[size_t(t) * d.HQ * d.HD]);
                    mv(wk, &xin[size_t(t) * D], k.data());
                    mv(wv, &xin[size_t(t) * D], v.data());
                    ref::kv_plane_encode(d, k.data(), &krows[size_t(t) * rb], 448.f * p.kv_scale_floor);
                    ref::kv_plane_encode(d, v.data(), &vrows[size_t(t) * rb], 448.f * p.kv_scale_floor);
                }
                if (b.sharing == "full") {  // own indexer; others reuse the last indexer's top-k
                    const std::string ix = a + "indexer.";
                    const std::vector<float> knw = F(ix + "k_norm.weight"), knb = F(ix + "k_norm.bias"), qnw = F(ix + "q_input_norm.weight"),
                                             qnb = F(ix + "q_input_norm.bias");
                    const M iwk = W(ix + "wk.weight"), iwq = W(ix + "wq_b.weight"), iwp = W(ix + "weights_proj.weight");
                    std::vector<uint8_t> kc(size_t(T) * d.DI);
                    std::vector<float> ks(static_cast<size_t>(T)), kraw(size_t(d.DI)), qn(static_cast<size_t>(D)), qi(size_t(d.HI) * d.DI), wi(size_t(d.HI)),
                        q8(size_t(d.HI) * d.DI), wp(size_t(d.HI));
                    for (int t = 0; t < T; ++t) {
                        mv(iwk, &xin[size_t(t) * D], kraw.data());
                        ref::indexer_k_encode(d, kraw.data(), knw.data(), knb.data(), p.dsa_norm_eps, &kc[size_t(t) * d.DI], &ks[size_t(t)]);
                    }
                    std::vector<double> sco;
                    for (int t = 0; t < T; ++t) {
                        ref::layer_norm(&xin[size_t(t) * D], qnw.data(), qnb.data(), D, p.dsa_norm_eps, qn.data());
                        mv(iwq, qn.data(), qi.data());
                        mv(iwp, &xin[size_t(t) * D], wi.data());
                        ref::indexer_q_quant(d, qi.data(), wi.data(), q8.data(), wp.data());
                        ref::indexer_scores(d, q8.data(), wp.data(), kc.data(), ks.data(), t, sco);
                        ref::topk_select(sco, t + 1, d.topk, topk_buf[size_t(t)]);
                    }
                }
                for (int t = 0; t < T; ++t) {
                    ref::sparse_mqa(d, &q[size_t(t) * d.HQ * d.HD], krows.data(), vrows.data(), rb, topk_buf[size_t(t)], t, att.data());
                    mv(wo, att.data(), &out[size_t(t) * D]);
                }
            }
            for (int t = 0; t < T; ++t) ref::wide_write(&st[size_t(t) * S * D], aw.data(), ak.data(), S, D, p.max_forget, &out[size_t(t) * D]);
            if (b.ffn == FfnKind::None) continue;
            const std::string f = "layers." + std::to_string(b.ffn_tensor_id) + ".";
            const std::vector<float> fn = F(f + "ffn_norm.weight"), fr = F(f + "ffn_connection.reader.read_logit"),
                                     fw = F(f + "ffn_connection.writer.write_logit"),
                                     fk = F(f + "ffn_connection.writer.discount.retention_logit");
            std::vector<float> xf(static_cast<size_t>(D)), u(size_t(T) * D);
            for (int t = 0; t < T; ++t) {
                ref::wide_read_norm(&st[size_t(t) * S * D], fr.data(), S, D, fn.data(), p.norm_eps, xf.data());
                if (b.ffn == FfnKind::Dense) {
                    const M w1 = W(f + "ffn.ffn.w1.weight"), w2 = W(f + "ffn.ffn.w2.weight");
                    ref::ffn_dense(w1.p, w2.p, w1.dt, D, w1.rows, D, p.clamp_scale, xf.data(), &u[size_t(t) * D]);
                    continue;
                }
                const int E = p.n_experts, L = p.expert_latent, Hd = p.expert_hidden;
                std::vector<float> lg(static_cast<size_t>(E)), lat(static_cast<size_t>(L)), r(size_t(L), 0.f), y(static_cast<size_t>(L)), rn(static_cast<size_t>(L)), routed(static_cast<size_t>(D)), shared(static_cast<size_t>(D));
                const M gate = W(f + "gate.weight");
                const std::vector<float> bias = F(f + "router_biases"), ln = F(f + "routed_expert_norm.weight");
                router::router_logits(gate.p, &sc[size_t(t) * D], size_t(E), size_t(D), lg.data());
                router::Selection sel = router::select_experts_f32(lg.data(), bias.data(), size_t(E), p.top_k, p.bias_space);
                std::sort(sel.begin(), sel.end());  // combine order contract: ascending expert id
                mv(W(f + "routed_expert_down_proj.weight"), &sc[size_t(t) * D], lat.data());
                for (const auto& [e, wt] : sel) {
                    const std::string ep = f + "experts." + std::to_string(e) + ".";
                    ref::expert_mxfp4(ws.data(ep + "w1.weight"), ws.data(ep + "w1.weight_scale"), ws.data(ep + "w2.weight"),
                                      ws.data(ep + "w2.weight_scale"), Hd, L, p.clamp_scale, lat.data(), y.data());
                    const float c = wt * p.routed_scale;
                    for (int i = 0; i < L; ++i) r[size_t(i)] += c * y[size_t(i)];
                }
                ref::rmsnorm(r.data(), ln.data(), L, p.norm_eps, rn.data());
                mv(W(f + "routed_expert_up_proj.weight"), rn.data(), routed.data());
                const M s1 = W(f + "shared_experts.w1.weight"), s2 = W(f + "shared_experts.w2.weight");
                ref::ffn_dense(s1.p, s2.p, s1.dt, D, s1.rows, D, p.clamp_scale, xf.data(), shared.data());
                for (int dd = 0; dd < D; ++dd) u[size_t(t) * D + dd] = routed[size_t(dd)] + shared[size_t(dd)];
            }
            for (int t = 0; t < T; ++t) ref::wide_write(&st[size_t(t) * S * D], fw.data(), fk.data(), S, D, p.max_forget, &u[size_t(t) * D]);
        }
        const std::vector<float> ro = F("wide_residual_readout.read_logit"), nw = F("norm.weight");
        const M outw = W("output.weight");
        std::vector<float> logits(size_t(T) * V), h(static_cast<size_t>(D));
        if (hid) hid->assign(size_t(T) * D, 0.f);
        for (int t = 0; t < T; ++t) {
            ref::wide_read_norm(&st[size_t(t) * S * D], ro.data(), S, D, nw.data(), p.norm_eps, h.data());
            mv(outw, h.data(), &logits[size_t(t) * V]);
            if (hid) std::copy(h.begin(), h.end(), hid->begin() + std::ptrdiff_t(size_t(t) * D));
        }
        return logits;
    }

    // Independent MTP head (fork mistral_large5/nvidia/mtp.py), rows appended in order to a
    // local KV. Row inputs (h, token): e = embed(token); megatron: e = norm_e(e), h = norm_h(h)
    // (:283-286); x = mtp_linear([e ; h]) (:107-117, 288); single residual stream (:167-192):
    // shortcut_in = x (BEFORE attention), a = attn_norm(x), x += wo(attn(a)), f = ffn_norm(x),
    // routed experts on shortcut_norm(shortcut_in) (router AND down-proj), shared on f;
    // out = mtp_norm(x + routed + shared) (:293-297) = the logit input AND the next depth's h.
    // Attention over <= topk rows selects every row, so the indexer is not needed here.
    struct MtpRef {
        const RefModel& r;
        std::vector<uint8_t> krows, vrows;
        int rows = 0;
        void row(const float* h_in, int32_t token, float* logits, float* h_out) {
            const ModelParams& pp = r.p;
            const int D = pp.dim, E = pp.n_experts, L = pp.expert_latent, Hd = pp.expert_hidden;
            const ref::DsaDims& d = pp.mtp_dsa;
            const size_t rb = size_t(d.kv_plane_row_bytes());
            if (rows + 1 > d.topk) throw std::logic_error("MtpRef: more rows than topk (indexer would be needed)");
            const std::string l = "mtp_layers.0.", a = l + "attention.";
            const M emb = r.W("tok_embeddings.weight");
            std::vector<float> e = ref::to_f32(emb.p + size_t(token) * D * 2, size_t(D), emb.dt), h(h_in, h_in + D);
            std::vector<float> cat(size_t(2 * D)), x(static_cast<size_t>(D)), t1(static_cast<size_t>(D));
            if (r.ws.tensor("mtp_norm_e.weight")) {
                ref::rmsnorm(e.data(), r.F("mtp_norm_e.weight").data(), D, pp.norm_eps, t1.data()); e = t1;
                ref::rmsnorm(h.data(), r.F("mtp_norm_h.weight").data(), D, pp.norm_eps, t1.data()); h = t1;
            }
            std::copy(e.begin(), e.end(), cat.begin());
            std::copy(h.begin(), h.end(), cat.begin() + D);
            r.mv(r.W("mtp_linear.weight"), cat.data(), x.data());
            std::vector<float> sc(x);                       // shortcut input: pre-attention residual
            const bool shortcut = r.ws.tensor(l + "shortcut_moe_pre_norm.weight") != nullptr;
            if (shortcut) ref::rmsnorm(x.data(), r.F(l + "shortcut_moe_pre_norm.weight").data(), D, pp.norm_eps, sc.data());
            std::vector<float> an(static_cast<size_t>(D)), q(size_t(d.HQ) * d.HD), k(size_t(d.HD)), v(size_t(d.HD)),
                att(size_t(d.HQ) * d.HD), o(static_cast<size_t>(D));
            ref::rmsnorm(x.data(), r.F(l + "attention_norm.weight").data(), D, pp.norm_eps, an.data());
            r.mv(r.W(a + "wq.weight"), an.data(), q.data());
            r.mv(r.W(a + "wk.weight"), an.data(), k.data());
            r.mv(r.W(a + "wv.weight"), an.data(), v.data());
            krows.resize(size_t(rows + 1) * rb);
            vrows.resize(size_t(rows + 1) * rb);
            ref::kv_plane_encode(d, k.data(), &krows[size_t(rows) * rb], 448.f * pp.kv_scale_floor);
            ref::kv_plane_encode(d, v.data(), &vrows[size_t(rows) * rb], 448.f * pp.kv_scale_floor);
            std::vector<int32_t> sel(static_cast<size_t>(rows + 1));
            for (int i = 0; i <= rows; ++i) sel[size_t(i)] = i;
            ref::sparse_mqa(d, q.data(), krows.data(), vrows.data(), rb, sel, rows, att.data());
            r.mv(r.W(a + "wo.weight"), att.data(), o.data());
            for (int i = 0; i < D; ++i) x[size_t(i)] += o[size_t(i)];
            std::vector<float> f(static_cast<size_t>(D));
            ref::rmsnorm(x.data(), r.F(l + "ffn_norm.weight").data(), D, pp.norm_eps, f.data());
            if (!shortcut) sc = f;
            std::vector<float> lg(static_cast<size_t>(E)), lat(static_cast<size_t>(L)), rr(size_t(L), 0.f), y(static_cast<size_t>(L)),
                rn(static_cast<size_t>(L)), routed(static_cast<size_t>(D)), shared(static_cast<size_t>(D));
            const M gate = r.W(l + "gate.weight");
            router::router_logits(gate.p, sc.data(), size_t(E), size_t(D), lg.data());
            router::Selection sel_e = router::select_experts_f32(lg.data(), r.F(l + "router_biases").data(), size_t(E), pp.top_k, pp.bias_space);
            std::sort(sel_e.begin(), sel_e.end());
            r.mv(r.W(l + "routed_expert_down_proj.weight"), sc.data(), lat.data());
            for (const auto& [ex, wt] : sel_e) {
                const std::string ep = l + "experts." + std::to_string(ex) + ".";
                ref::expert_mxfp4(r.ws.data(ep + "w1.weight"), r.ws.data(ep + "w1.weight_scale"), r.ws.data(ep + "w2.weight"),
                                  r.ws.data(ep + "w2.weight_scale"), Hd, L, pp.clamp_scale, lat.data(), y.data());
                for (int i = 0; i < L; ++i) rr[size_t(i)] += wt * pp.routed_scale * y[size_t(i)];
            }
            ref::rmsnorm(rr.data(), r.F(l + "routed_expert_norm.weight").data(), L, pp.norm_eps, rn.data());
            r.mv(r.W(l + "routed_expert_up_proj.weight"), rn.data(), routed.data());
            const M s1 = r.W(l + "shared_experts.w1.weight"), s2 = r.W(l + "shared_experts.w2.weight");
            ref::ffn_dense(s1.p, s2.p, s1.dt, D, s1.rows, D, pp.clamp_scale, f.data(), shared.data());
            for (int i = 0; i < D; ++i) x[size_t(i)] += routed[size_t(i)] + shared[size_t(i)];
            ref::rmsnorm(x.data(), r.F("mtp_norm.weight").data(), D, pp.norm_eps, h_out);
            r.mv(r.W("output.weight"), h_out, logits);
            ++rows;
        }
    };
};

}  // namespace testref
}  // namespace nemo
