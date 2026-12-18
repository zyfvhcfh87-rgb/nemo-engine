// idx_k int8 drift study at long context (issue #2; docs/research/longctx-quant-study.md).
//
// Question: under the default `--dense int8`, the DSA indexer's key projection (wk) and head
// weights (weights_proj) -- dense class idx_k -- are quantized at load to int8 with one f32
// scale per (row, 128 columns) (ref::quantize_i8_rows, REPORT-dense-quant.md section 2).
// Below 2,048 keys the indexer selects every key, so idx_k cannot change anything. Past it,
// how far does int8 move the indexer scores, the top-2048 set, and the attention output?
//
// SYNTHETIC weights and activations only (no checkpoint is opened); the statistics are
// assumptions, calibrated against the two real-weight numbers REPORT-dense-quant.md measured
// for idx_k (weight rel-L2 6.99e-3, output rel-L2 mean 2.23e-3). Everything downstream of the
// projections is the engine's own CPU reference code (src/core/cpu_ops.cpp):
//   key   k_raw = W x -> ref::indexer_k_encode (LayerNorm w/b, bf16, fp8 e4m3 + pow2 scale)
//   query q = Wq_b LayerNorm(x) (FP8 e4m3 block-32 weights, NOT touched by --dense int8),
//         w = Wp x -> ref::indexer_q_quant
//   score ref::indexer_scores (fp64), selection ref::topk_select (top-2048, ties -> lower)
//   attn  16 heads x 256 over fp8 KV planes (ref::kv_plane_encode / decode), two regimes:
//         diffuse = the engine's sparse MQA q.k/16 (cross-checked against ref::sparse_mqa),
//         aligned = logits kappa_h z(R's indexer score) + noise (what DSA trains for)
//
// Variants per scenario (R is the reference = `--dense-skip router,idx_k`):
//   R  BF16 wk / weights_proj (exact as stored)
//   Q  int8, group 128 (the engine default)
//   X  R + 4 (Q - R): the int8 error amplified 4x (~2 bits fewer), a margin / sensitivity probe
//   F  BF16 weights and an fp32 indexer (no fp8 keys / queries): how much the fp8 indexer
//      that the model ships with already moves the selection (the accepted noise floor)
// Scenarios (activations x = the indexer input, RMS-normalized hidden state, D = 3072):
//   iso      isotropic Gaussian x + topic structure, Gaussian weights   (conservative)
//   matched  + 4 massive activation channels (|x| 40 before RMSNorm) whose weight columns are
//            3x wider, tuned (--calib) so the weight / output rel-L2 match the real idx_k
//            measurement (real activations put output error ~3x below weight error)
//
// usage: longctx_quant_study [--quick] [--queries Q] [--seed S] [--threads T] [--scenario iso|matched|all]
//        calibration: --calib [--n-massive N --massive-x X --massive-w W --tail-p P --tail-s S]
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#include "core/cpu_ops.hpp"
#include "core/sampler.hpp"

using namespace nemo;

namespace {

constexpr int D = 3072;       // model dim: REPORT-dense-quant.md idx_k 18 tensors / 3.6 M params = 9 x (128+4) x 3072
constexpr int DI = 128, HI = 4, TOPK = 2048, HQ = 16, HD = 256, NQB = HI * DI;
int g_threads = 0;

struct Gauss {
    Rng r;
    explicit Gauss(uint64_t s) : r(s) {}
    float operator()() {
        double u1 = r.uniform(), u2 = r.uniform();
        if (u1 < 1e-300) u1 = 1e-300;
        return float(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
    }
};

void parallel_for(int64_t n, const std::function<void(int64_t, int64_t)>& f, int64_t grain = 64) {
    const int nt = int(std::max<int64_t>(1, std::min<int64_t>(g_threads, (n + grain - 1) / grain)));
    if (nt == 1) return f(0, n);
    std::vector<std::thread> ts;
    std::atomic<int64_t> next{0};
    const int64_t blk = std::max<int64_t>(1, std::min<int64_t>(256, n / (int64_t(nt) * 4) + 1));
    for (int i = 0; i < nt; ++i)
        ts.emplace_back([&] {
            for (;;) {
                const int64_t b = next.fetch_add(blk);
                if (b >= n) return;
                f(b, std::min(n, b + blk));
            }
        });
    for (auto& t : ts) t.join();
}

// y[r] = sum_c W[r, c] x[c], fixed 8-way split accumulation (deterministic; vectorizes)
void matvec(const float* W, int rows, const float* x, float* y) {
    for (int r = 0; r < rows; ++r) {
        const float* w = W + size_t(r) * D;
        float a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int c = 0; c < D; c += 8)
            for (int j = 0; j < 8; ++j) a[j] += w[c + j] * x[c + j];
        y[r] = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
    }
}

struct Scenario {
    std::string name;
    bool massive = false;     // massive activation channels (+ optional heavy-tailed weights: tail_p)
    // knobs (see make_weights / make_x)
    int n_massive = 4;
    float massive_x = 40.f;   // |x| of a massive channel before RMSNorm (bulk channels ~1)
    float massive_w = 3.f;    // weight scale of the massive channels' columns (x sigma)
    float tail_p = 0.f, tail_s = 4.f;     // weight mixture: w.p. tail_p an entry is tail_s x wider
    // defaults = the calibration (--calib sweep): wk weight rel-L2 6.8e-3 / output 2.3e-3 vs real 6.99e-3 / 2.23e-3
};

struct Weights {
    std::vector<uint16_t> wk, wp;              // BF16 bits [DI, D], [HI, D]
    std::vector<float> wk_f[3], wp_f[3];       // R (bf16), Q (int8 g128, dequantized), X (R + 4 (Q - R))
    std::vector<float> wq;                     // FP8-dequantized Wq_b [NQB, D] (same in every variant)
    std::vector<float> knw, knb, qnw, qnb;     // indexer k_norm and q_input_norm LayerNorm (weight, bias)
    std::vector<int> massive_ch;
    std::vector<float> gamma;                  // attention_norm weight [D]
    double wrel[3] = {0, 0, 0};                // weight rel-L2 of wk per variant (R = 0)
};

// "Trained-like" indexer: wk and every wq_b head share a projection P (q and k live in an
// aligned 128-d space, so same-topic tokens score high), plus independent noise.
Weights make_weights(const Scenario& sc, uint64_t seed) {
    Gauss g(seed);
    Weights w;
    const float sd = 1.f / std::sqrt(float(D));
    std::vector<int> mch;
    {
        Rng r(seed ^ 0x55);
        while (int(mch.size()) < (sc.massive ? sc.n_massive : 0)) {
            const int c = int(r.next() % uint64_t(D));
            if (std::find(mch.begin(), mch.end(), c) == mch.end()) mch.push_back(c);
        }
    }
    w.massive_ch = mch;
    auto entry = [&](int c) {
        float z = g();
        if (sc.massive && g.r.uniform() < sc.tail_p) z *= sc.tail_s;
        if (std::find(mch.begin(), mch.end(), c) != mch.end()) z *= sc.massive_w;
        return z * sd;
    };
    std::vector<float> P(size_t(DI) * D);
    for (int r = 0; r < DI; ++r)
        for (int c = 0; c < D; ++c) P[size_t(r) * D + size_t(c)] = entry(c);
    auto bf = [&](float f) { return ref::f32_to_bf16(f); };
    w.wk.resize(size_t(DI) * D);
    for (int r = 0; r < DI; ++r) {
        const float rs = std::exp(0.2f * g());   // per-row scale spread
        for (int c = 0; c < D; ++c) w.wk[size_t(r) * D + size_t(c)] = bf(rs * (P[size_t(r) * D + size_t(c)] + 0.5f * entry(c)));
    }
    w.wp.resize(size_t(HI) * D);
    for (int r = 0; r < HI; ++r)
        for (int c = 0; c < D; ++c) w.wp[size_t(r) * D + size_t(c)] = bf(entry(c) + (c % 7 == 0 ? 0.3f * sd : 0.f));
    // Wq_b: head h = s_h P + noise, encoded like the checkpoint's FP8 projections (e4m3 codes,
    // pow2 scale per 32-column block), then dequantized
    w.wq.resize(size_t(NQB) * D);
    for (int h = 0; h < HI; ++h) {
        const float s = 0.8f + 0.1f * float(h);
        for (int r = 0; r < DI; ++r) {
            float blk[32];
            uint8_t codes[32];
            for (int b = 0; b < D / 32; ++b) {
                for (int j = 0; j < 32; ++j) blk[j] = s * P[size_t(r) * D + size_t(b * 32 + j)] + 0.5f * entry(b * 32 + j);
                const float scl = ref::quantize_group(blk, 32, codes);
                for (int j = 0; j < 32; ++j) w.wq[(size_t(h) * DI + size_t(r)) * D + size_t(b * 32 + j)] = ref::fp8_e4m3_decode(codes[j]) * scl;
            }
        }
    }
    for (int i = 0; i < DI; ++i) { w.knw.push_back(1.f + 0.1f * g()); w.knb.push_back(0.05f * g()); }
    for (int i = 0; i < D; ++i) { w.qnw.push_back(1.f + 0.1f * g()); w.qnb.push_back(0.05f * g()); }
    for (int i = 0; i < D; ++i) w.gamma.push_back(std::exp(0.2f * g()));
    // variants
    auto deq = [&](const std::vector<uint16_t>& src, int rows, int group, std::vector<float>& out) {
        std::vector<int8_t> codes(src.size());
        std::vector<float> scl(size_t(rows) * size_t(D / group));
        ref::quantize_i8_rows(reinterpret_cast<const uint8_t*>(src.data()), rows, D, group, codes.data(), scl.data(), 1);
        out.resize(src.size());
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < D; ++c)
                out[size_t(r) * D + size_t(c)] = float(codes[size_t(r) * D + size_t(c)]) * scl[size_t(r) * size_t(D / group) + size_t(c / group)];
    };
    for (auto [src, rows, dst] : {std::tuple{&w.wk, DI, w.wk_f}, {&w.wp, HI, w.wp_f}}) {
        dst[0].resize(src->size());
        for (size_t i = 0; i < src->size(); ++i) dst[0][i] = ref::bf16_to_f32((*src)[i]);
        deq(*src, rows, 128, dst[1]);
        dst[2].resize(src->size());
        for (size_t i = 0; i < src->size(); ++i) dst[2][i] = dst[0][i] + 4.f * (dst[1][i] - dst[0][i]);
    }
    for (int v = 1; v < 3; ++v) {
        double dd = 0, rr = 0;
        for (size_t i = 0; i < w.wk_f[0].size(); ++i) {
            const double a = w.wk_f[v][i] - w.wk_f[0][i];
            dd += a * a;
            rr += double(w.wk_f[0][i]) * w.wk_f[0][i];
        }
        w.wrel[v] = std::sqrt(dd / rr);
    }
    return w;
}

// Indexer input of position t: RMSNorm(z + topic + massive) * gamma. Segments of 256 tokens
// share one of 32 topics; topic direction weight ~ the bulk noise.
struct XGen {
    const Scenario& sc;
    const Weights& w;
    uint64_t seed;
    std::vector<float> topics;   // [32, D]
    XGen(const Scenario& s, const Weights& ww, uint64_t sd) : sc(s), w(ww), seed(sd) {
        Gauss g(sd ^ 0x7070);
        topics.resize(size_t(32) * D);
        for (float& v : topics) v = g();
    }
    int topic(int64_t t) const { return int((((uint64_t(t / 256) + 3) * 0x9E3779B97F4A7C15ull) >> 35) % 32u); }
    void x(int64_t t, float* out) const {
        Gauss g(seed * 0x100000001B3ull ^ (uint64_t(t) * 0xD6E8FEB86659FD93ull + 11));
        const float* tp = &topics[size_t(topic(t)) * D];
        for (int c = 0; c < D; ++c) out[c] = g() + 0.8f * tp[c];
        for (size_t m = 0; m < w.massive_ch.size(); ++m) out[w.massive_ch[m]] = (m % 2 ? -1.f : 1.f) * sc.massive_x * (1.f + 0.05f * g());
        ref::rmsnorm(out, w.gamma.data(), D, 1e-5f, out);
    }
};


}  // namespace

int main(int argc, char** argv) {
    bool quick = false;
    int nq = 24;
    uint64_t seed = 2026;
    std::string which = "all";
    bool calib = false;
    Scenario mk{"matched"};
    mk.massive = true;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&] { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
        if (a == "--quick") quick = true;
        else if (a == "--queries") nq = std::stoi(val());
        else if (a == "--seed") seed = std::stoull(val());
        else if (a == "--threads") g_threads = std::stoi(val());
        else if (a == "--scenario") which = val();
        else if (a == "--calib") calib = true;   // calibration lines only (4,096 tokens)
        else if (a == "--n-massive") mk.n_massive = std::stoi(val());
        else if (a == "--massive-x") mk.massive_x = std::stof(val());
        else if (a == "--massive-w") mk.massive_w = std::stof(val());
        else if (a == "--tail-p") mk.tail_p = std::stof(val());
        else if (a == "--tail-s") mk.tail_s = std::stof(val());
        else { std::fprintf(stderr, "usage: longctx_quant_study [--quick] [--queries Q] [--seed S] [--threads T] [--scenario iso|matched|all]\n"); return 2; }
    }
    if (g_threads <= 0) g_threads = int(std::max(1u, std::thread::hardware_concurrency()));
    const std::vector<int64_t> Ns = quick ? std::vector<int64_t>{2048, 4096, 8192} : std::vector<int64_t>{2048, 4096, 8192, 32768, 131072};
    const int64_t NMAX = calib ? 4096 : Ns.back();
    std::vector<Scenario> scs;
    if (which == "all" || which == "iso") scs.push_back(Scenario{"iso"});
    if (which == "all" || which == "matched") scs.push_back(mk);
    ref::DsaDims d;   // real: indexer 4 x 128, top-k 2048, main 16 x 256, group 128
    const size_t rb = size_t(d.kv_plane_row_bytes());
    const auto T0 = std::chrono::steady_clock::now();
    std::printf("# idx_k int8 drift study (variants vs R = bf16 idx_k, i.e. --dense-skip router,idx_k): D %d, indexer %d x %d, top-k %d, %d queries per N (the last positions), seed %llu, %d threads\n",
                D, HI, DI, TOPK, nq, (unsigned long long)seed, g_threads);
    for (const Scenario& sc : scs) {
        const Weights w = make_weights(sc, seed);
        const XGen xg(sc, w, seed + 1);
        // ---- keys for every position (variants R, Q, X; F = fp32 indexer keys) + main KV
        std::vector<uint8_t> codes[3];
        std::vector<float> kscale[3], kf;
        for (int v = 0; v < 3; ++v) { codes[v].resize(size_t(NMAX) * DI); kscale[v].resize(size_t(NMAX)); }
        kf.resize(size_t(NMAX) * DI);
        std::vector<uint8_t> kp(size_t(NMAX) * rb), vp(size_t(NMAX) * rb);
        std::vector<double> orel(static_cast<size_t>(NMAX)), orel_s(static_cast<size_t>(NMAX));
        parallel_for(NMAX, [&](int64_t b, int64_t e) {
            std::vector<float> x(D), kr(DI), kq(DI), kmain(HD), vmain(HD), tmp(DI), kb(DI);
            for (int64_t t = b; t < e; ++t) {
                xg.x(t, x.data());
                for (int v = 0; v < 3; ++v) {
                    matvec(w.wk_f[v].data(), DI, x.data(), v == 0 ? kr.data() : kq.data());
                    if (v) {
                        double dd = 0, rr = 0;
                        for (int i = 0; i < DI; ++i) { dd += double(kq[i] - kr[i]) * (kq[i] - kr[i]); rr += double(kr[i]) * kr[i]; }
                        (v == 1 ? orel : orel_s)[size_t(t)] = std::sqrt(dd / rr);
                    }
                    ref::indexer_k_encode(d, v == 0 ? kr.data() : kq.data(), w.knw.data(), w.knb.data(), 1e-6f,
                                          &codes[v][size_t(t) * DI], &kscale[v][size_t(t)]);
                }
                {   // the fp32 indexer: LayerNorm + bf16 (the activation dtype), no fp8
                    ref::layer_norm(kr.data(), w.knw.data(), w.knb.data(), DI, 1e-6f, tmp.data());
                    for (int i = 0; i < DI; ++i) kf[size_t(t) * DI + size_t(i)] = ref::bf16_round(tmp[size_t(i)]);
                }
                // main attention K: [token-varying part of k_raw (R) | noise], V noise. The aligned half
                // drops the massive channels (a near-constant offset shared by every key that does
                // not rank keys); the main K/V projections are FP8 in the engine, so R-only.
                for (int c : w.massive_ch) x[size_t(c)] = 0.f;
                matvec(w.wk_f[0].data(), DI, x.data(), kb.data());
                Gauss g(seed * 0xA24BAED4963EE407ull ^ (uint64_t(t) + 99));
                for (int i = 0; i < DI; ++i) kmain[size_t(i)] = kb[size_t(i)];
                for (int i = DI; i < HD; ++i) kmain[size_t(i)] = g();
                for (int i = 0; i < HD; ++i) vmain[size_t(i)] = g();
                ref::kv_plane_encode(d, kmain.data(), &kp[size_t(t) * rb]);
                ref::kv_plane_encode(d, vmain.data(), &vp[size_t(t) * rb]);
            }
        });
        double om = 0, om_s = 0;
        for (int64_t t = 0; t < NMAX; ++t) { om += orel[size_t(t)]; om_s += orel_s[size_t(t)]; }
        std::printf("\n## scenario %s%s\n", sc.name.c_str(), sc.massive ? " (massive activation channels, calibrated to the real idx_k error)" : " (isotropic)");
        std::printf("wk weight rel-L2: int8 g128 %.2e, 4x %.2e | k projection output rel-L2 mean: g128 %.2e, 4x %.2e"
                    " (real idx_k, REPORT-dense-quant: weight 6.99e-03, output 2.23e-03)\n",
                    w.wrel[1], w.wrel[2], om / double(NMAX), om_s / double(NMAX));
        if (calib) {
            std::sort(orel.begin(), orel.end());
            std::printf("calib: n_massive %d massive_x %g massive_w %g tail_p %g tail_s %g | g128 output rel-L2 p50 %.2e p99 %.2e max %.2e\n",
                        sc.n_massive, double(sc.massive_x), double(sc.massive_w), double(sc.tail_p), double(sc.tail_s),
                        orel[orel.size() / 2], orel[orel.size() * 99 / 100], orel.back());
            continue;
        }
        // two attention regimes for the main MQA over a selection (fp8-decoded K/V planes):
        //   diffuse: the engine's sparse MQA, q.k/sqrt(HD), main q weakly aligned with the indexer
        //            query: logits spread ~1, near-uniform over the 2048 keys (pessimistic: a boundary
        //            key weighs as much as the top key)
        //   aligned: logits_h(s) = kappa_h z(s) + N(0,1), z = R's indexer score standardized over the
        //            visible keys, kappa_h 1..4 -- what DSA trains for (the indexer is distilled from
        //            the main attention), so boundary keys carry little mass (optimistic)
        std::string tsel, tatt;
        for (int64_t N : Ns) {
            const int nv = 4;   // 0 R, 1 Q, 2 X, 3 F
            // per (query, variant): score rel, overlap vs R, displaced, overlap vs F, mass d, out d, mass p, out p
            std::vector<std::vector<double>> per(size_t(nq) * size_t(nv));
            std::vector<double> neff(size_t(nq) * 2);   // R's effective attended keys (1/sum p^2, head mean), diffuse / aligned
            parallel_for(nq, [&](int64_t b, int64_t e) {
                std::vector<float> x(D), qn(D), qi(NQB), wv(HI), q8(NQB), wp(HI);
                std::vector<float> qm(size_t(HQ) * HD);
                for (int64_t qq = b; qq < e; ++qq) {
                    const int64_t t = N - nq + qq;
                    xg.x(t, x.data());
                    ref::layer_norm(x.data(), w.qnw.data(), w.qnb.data(), D, 1e-6f, qn.data());
                    matvec(w.wq.data(), NQB, qn.data(), qi.data());
                    std::vector<double> sv[4];
                    std::vector<int32_t> sel[4];
                    std::vector<float> wR(HI);
                    for (int v = 0; v < nv; ++v) {
                        matvec(w.wp_f[v == 3 ? 0 : v].data(), HI, x.data(), wv.data());
                        if (v == 0) wR = wv;
                        if (v < 3) {
                            ref::indexer_q_quant(d, qi.data(), wv.data(), q8.data(), wp.data());
                            ref::indexer_scores(d, q8.data(), wp.data(), codes[v].data(), kscale[v].data(), t, sv[v]);
                        } else {   // fp32 indexer: same logit definition, no fp8 on q or k
                            const double ws = std::pow(double(DI), -0.5) * std::pow(double(HI), -0.5);
                            sv[v].assign(size_t(t + 1), 0.0);
                            for (int64_t s = 0; s <= t; ++s) {
                                double l = 0;
                                for (int h = 0; h < HI; ++h) {
                                    double dot = 0;
                                    for (int i = 0; i < DI; ++i) dot += double(qi[size_t(h * DI + i)]) * kf[size_t(s) * DI + size_t(i)];
                                    l += std::max(dot, 0.0) * double(wv[size_t(h)]) * ws;
                                }
                                sv[v][size_t(s)] = l;
                            }
                        }
                        ref::topk_select(sv[v], t + 1, TOPK, sel[v]);
                    }
                    // main q per head (diffuse regime): [beta_h * sqrt(DI) * unit(indexer-weighted query) | noise]
                    {
                        std::vector<double> qc(DI, 0.0);
                        for (int h = 0; h < HI; ++h)
                            for (int i = 0; i < DI; ++i) qc[size_t(i)] += std::max(0.f, wR[size_t(h)]) * qi[size_t(h * DI + i)];
                        double nrm = 0;
                        for (double v : qc) nrm += v * v;
                        nrm = std::sqrt(nrm) + 1e-30;
                        Gauss g(seed * 0x2545F4914F6CDD1Dull ^ (uint64_t(t) + 7));
                        for (int h = 0; h < HQ; ++h) {
                            const double beta = 0.15 + 0.02 * h;
                            for (int i = 0; i < DI; ++i) qm[size_t(h) * HD + size_t(i)] = float(beta * std::sqrt(double(DI)) * qc[size_t(i)] / nrm);
                            for (int i = DI; i < HD; ++i) qm[size_t(h) * HD + size_t(i)] = g();
                        }
                    }
                    // aligned regime: z = R's indexer score standardized over the visible keys
                    double zmu = 0, zsd = 0;
                    for (int64_t s = 0; s <= t; ++s) zmu += sv[0][size_t(s)];
                    zmu /= double(t + 1);
                    for (int64_t s = 0; s <= t; ++s) zsd += (sv[0][size_t(s)] - zmu) * (sv[0][size_t(s)] - zmu);
                    zsd = std::sqrt(zsd / double(t + 1)) + 1e-300;
                    // attention of regime a over key set `set`: out [HQ*HD]; p (optional) per head over set
                    auto attend = [&](int a, const std::vector<int32_t>& set, float* out, std::vector<std::vector<double>>* p) {
                        const size_t n = set.size();
                        std::vector<float> kd(n * HD), vd(n * HD);
                        for (size_t j = 0; j < n; ++j) {
                            if (a == 0) ref::kv_plane_decode(d, &kp[size_t(set[j]) * rb], &kd[j * HD]);
                            ref::kv_plane_decode(d, &vp[size_t(set[j]) * rb], &vd[j * HD]);
                        }
                        if (p) p->assign(HQ, std::vector<double>(n));
                        std::vector<double> lg(n), acc(HD);
                        for (int h = 0; h < HQ; ++h) {
                            double mx = -INFINITY;
                            for (size_t j = 0; j < n; ++j) {
                                if (a == 0) {
                                    double dt = 0;
                                    for (int i = 0; i < HD; ++i) dt += double(qm[size_t(h) * HD + size_t(i)]) * kd[j * HD + size_t(i)];
                                    lg[j] = dt / std::sqrt(double(HD));
                                } else {
                                    Gauss g(seed * 0x9E3779B97F4A7C15ull ^ (uint64_t(set[j]) * 64 + uint64_t(h) + 0x1234567ull));
                                    lg[j] = (1.0 + 3.0 * h / (HQ - 1)) * (sv[0][size_t(set[j])] - zmu) / zsd + g();
                                }
                                mx = std::max(mx, lg[j]);
                            }
                            double den = 0;
                            for (size_t j = 0; j < n; ++j) den += (lg[j] = std::exp(lg[j] - mx));
                            std::fill(acc.begin(), acc.end(), 0.0);
                            for (size_t j = 0; j < n; ++j) {
                                lg[j] /= den;
                                for (int i = 0; i < HD; ++i) acc[size_t(i)] += lg[j] * vd[j * HD + size_t(i)];
                            }
                            for (int i = 0; i < HD; ++i) out[size_t(h) * HD + size_t(i)] = float(acc[size_t(i)]);
                            if (p) (*p)[size_t(h)] = lg;
                        }
                    };
                    std::vector<int32_t> s0, sF;
                    for (int32_t i : sel[0]) if (i >= 0) s0.push_back(i);
                    for (int32_t i : sel[3]) if (i >= 0) sF.push_back(i);
                    std::vector<std::vector<double>> pr[2];
                    std::vector<float> oR[2] = {std::vector<float>(size_t(HQ) * HD), std::vector<float>(size_t(HQ) * HD)};
                    for (int a = 0; a < 2; ++a) {
                        attend(a, s0, oR[a].data(), &pr[a]);
                        double ne = 0;
                        for (const auto& ph : pr[a]) {
                            double p2 = 0;
                            for (double v : ph) p2 += v * v;
                            ne += 1.0 / p2;
                        }
                        neff[size_t(qq) * 2 + size_t(a)] = ne / HQ;
                    }
                    {   // the diffuse regime is the engine's sparse MQA: cross-check against ref::sparse_mqa
                        std::vector<float> o(size_t(HQ) * HD);
                        ref::sparse_mqa(d, qm.data(), kp.data(), vp.data(), rb, sel[0], t, o.data());
                        double dd = 0, rr = 0;
                        for (size_t i = 0; i < o.size(); ++i) { dd += double(o[i] - oR[0][i]) * (o[i] - oR[0][i]); rr += double(o[i]) * o[i]; }
                        if (!(std::sqrt(dd / rr) < 1e-5)) { std::fprintf(stderr, "attend() != ref::sparse_mqa (rel %.2e)\n", std::sqrt(dd / rr)); std::abort(); }
                    }
                    std::vector<float> oV(size_t(HQ) * HD);
                    for (int v = 0; v < nv; ++v) {
                        double dd = 0, rr = 0;
                        for (int64_t s = 0; s <= t; ++s) {
                            const double a = sv[v][size_t(s)] - sv[0][size_t(s)];
                            dd += a * a;
                            rr += sv[0][size_t(s)] * sv[0][size_t(s)];
                        }
                        std::vector<int32_t> av, inter, interF;
                        for (int32_t i : sel[v]) if (i >= 0) av.push_back(i);
                        std::set_intersection(s0.begin(), s0.end(), av.begin(), av.end(), std::back_inserter(inter));
                        std::set_intersection(sF.begin(), sF.end(), av.begin(), av.end(), std::back_inserter(interF));
                        std::vector<double> rec = {std::sqrt(dd / rr), double(inter.size()) / double(s0.size()), double(s0.size() - inter.size()),
                                                   double(interF.size()) / double(sF.size())};
                        std::vector<char> kept(s0.size(), 0);
                        for (size_t j = 0, p = 0; j < s0.size(); ++j) {
                            while (p < inter.size() && inter[p] < s0[j]) ++p;
                            kept[j] = p < inter.size() && inter[p] == s0[j];
                        }
                        for (int a = 0; a < 2; ++a) {
                            double mass = 0;
                            for (int h = 0; h < HQ; ++h)
                                for (size_t j = 0; j < s0.size(); ++j) if (!kept[j]) mass += pr[a][size_t(h)][j];
                            attend(a, av, oV.data(), nullptr);
                            double od = 0, orr = 0;
                            for (size_t i = 0; i < oV.size(); ++i) { od += double(oV[i] - oR[a][i]) * (oV[i] - oR[a][i]); orr += double(oR[a][i]) * oR[a][i]; }
                            rec.push_back(mass / HQ);
                            rec.push_back(std::sqrt(od / orr));
                        }
                        per[size_t(qq) * size_t(nv) + size_t(v)] = rec;
                    }
                }
            }, 1);
            static const char* vn[] = {"bf16 idx_k (R)", "int8 g128 (default)", "4x int8 error (stress)", "fp32 indexer (exact)"};
            char buf[512];
            double ne[2] = {0, 0};
            for (int qq = 0; qq < nq; ++qq) { ne[0] += neff[size_t(qq) * 2] / nq; ne[1] += neff[size_t(qq) * 2 + 1] / nq; }
            for (int v = 0; v < nv; ++v) {
                double mean[8] = {0}, mx[8] = {0}, mn[8], rows = 0;
                std::fill(mn, mn + 8, 1e300);
                for (int qq = 0; qq < nq; ++qq) {
                    const std::vector<double>& r = per[size_t(qq) * size_t(nv) + size_t(v)];
                    for (int k = 0; k < 8; ++k) { mean[k] += r[size_t(k)] / nq; mx[k] = std::max(mx[k], r[size_t(k)]); mn[k] = std::min(mn[k], r[size_t(k)]); }
                    rows += r[2] > 0 ? 1.0 / nq : 0.0;
                }
                if (v == 0) {   // R vs itself is trivial except its distance from the exact selection
                    std::snprintf(buf, sizeof buf, "| %lld | %s | - | - | - | - | %.4f / %.4f |\n", (long long)N, vn[v], mean[3], mn[3]);
                    tsel += buf;
                    continue;
                }
                std::snprintf(buf, sizeof buf, "| %lld | %s | %.2e | %.4f / %.4f | %.2f | %.1f / %.0f | %.4f / %.4f |\n", (long long)N, vn[v],
                              mean[0], mean[1], mn[1], rows, mean[2], mx[2], mean[3], mn[3]);
                tsel += buf;
                std::snprintf(buf, sizeof buf, "| %lld | %s | %.0f | %.1e / %.1e | %.1e / %.1e | %.0f | %.1e / %.1e | %.1e / %.1e |\n", (long long)N, vn[v],
                              ne[0], mean[4], mx[4], mean[5], mx[5], ne[1], mean[6], mx[6], mean[7], mx[7]);
                tatt += buf;
            }
            std::fprintf(stderr, "  [%s] N %lld done (%.1f s)\n", sc.name.c_str(), (long long)N,
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count());
        }
        std::printf("\nselection (vs R = bf16 idx_k, the --dense-skip router,idx_k reference; last column vs the exact fp32 indexer):\n\n"
                    "| N | variant | score rel-L2 | top-2048 overlap mean / min | P(row has a displaced key) | displaced keys / row mean / max"
                    " | overlap with exact selection mean / min |\n|---|---|---|---|---|---|---|\n%s", tsel.c_str());
        std::printf("\nattention (main MQA over the selected keys, fp8 KV, output vs R's; mass = R's attention mass on the displaced keys):\n\n"
                    "| N | variant | diffuse: eff. keys | mass mean / max | out rel-L2 mean / max | aligned: eff. keys | mass mean / max"
                    " | out rel-L2 mean / max |\n|---|---|---|---|---|---|---|---|\n%s", tatt.c_str());
        std::fflush(stdout);
    }
    std::printf("\n# done in %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count());
    return 0;
}
