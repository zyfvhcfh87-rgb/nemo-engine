// Metal backend == CPU reference backend, on SYNTHETIC data only (tests/orch_synth.hpp).
// Never opens real weights, manifest, params.json or tekken.json. Largest buffer: one
// metal-shaped mini model's dense.bin (17.4 MB, mmapped; 7 variants under build/metal/).
// NEMO_DIAG=1: also prints an op-by-op CPU-vs-Metal drift trace (each backend free-running).
//
// usage: test_metal_equiv <scratch dir>        (tests/run_metal.sh passes build/metal)
//
// The Metal kernels are compiled for the REAL head dims (DSA 16 x 256 query heads, 4 x 128
// indexer, GDP DK 128, conv 4), so the mini model here keeps those per-head dims and
// shrinks everything else (dim 64, 2 GDP heads, DV 16, vocab 2048, 16 experts of 32x64).
//
// Error metric (same as tests/test_gdp.py rel()): elementwise
//     err_i = |metal_i - cpu_i| / max(|cpu_i|, 1e-2 * max_j |cpu_j|)
// reported as max_i err_i (also printed: rel-L2 = |metal - cpu|_2 / |cpu|_2 per vector).
// Tolerances (REPORT-metal-wiring.md section 4):
//     exact     byte-identical where the op is a pure codec on identical inputs (KV append,
//               indexer append, top-k selections, FP8 vs BF16 weight decode, Metal chunk 1
//               vs chunk 64, Metal rollback caches vs a fresh Metal prefill)
//     kTolOp    5e-4  every op on identical inputs, incl. the logits readout (lockstep).
//               fp32 reassociation only (simd_sum / fma vs the CPU's sequential sum; GDP
//               norms f32 vs f64); worst observed 1.1e-4 (K = 4096 wo, near-zero output)
//     kTolE2E   1e-3  free-running end-to-end logits, conditioned model, asserted on the
//               base model: the deterministic no-flip witness (observed 1.4e-5)
//     kFlip*    end-to-end envelope for the variant models: the model rounds activations
//               at bf16 / e4m3 quantizers (wide-residual reads, KV and indexer codes), so a
//               1e-5 backend difference can flip one rounding by one ulp; one flip at the
//               readout read moves the logits ~5e-2 elementwise / ~1e-3 rel-L2. The CPU
//               against ITSELF with 1e-6 noise shows the same envelope (printed control).
#include <sys/mman.h>
#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

#include "core/backend.hpp"
#include "core/cpu_ops.hpp"
#include "core/kvcache.hpp"
#include "core/model.hpp"
#include "core/mtp.hpp"
#include "core/sampler.hpp"
#include "core/weights.hpp"
#include "orch_synth.hpp"

using namespace nemo;

static int g_checks = 0, g_failed = 0;
#define CHECK(c)                                                                                                    \
    do {                                                                                                            \
        ++g_checks;                                                                                                 \
        if (!(c)) { ++g_failed; std::fprintf(stderr, "    CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #c); }     \
    } while (0)

constexpr double kTolE2E = 1e-3, kTolOp = 5e-4, kFlipElem = 0.25, kFlipL2 = 5e-3;

static std::string g_dir;
static std::string dir_of(const char* name) { return g_dir + "/" + name; }

struct Err {
    double max_abs = 0, max_rel = 0, ref_max = 0, l2 = 0;   // l2: max over merged vectors of |a-b|_2 / |b|_2
    void merge(const Err& o) {
        max_abs = std::max(max_abs, o.max_abs);
        max_rel = std::max(max_rel, o.max_rel);
        ref_max = std::max(ref_max, o.ref_max);
        l2 = std::max(l2, o.l2);
    }
};
static Err cmp(const float* a, const float* ref, size_t n) {
    Err e;
    for (size_t i = 0; i < n; ++i) e.ref_max = std::max(e.ref_max, std::fabs(double(ref[i])));
    const double floor = 1e-2 * e.ref_max;
    double dd = 0, rr = 0;
    for (size_t i = 0; i < n; ++i) {
        dd += (double(a[i]) - double(ref[i])) * (double(a[i]) - double(ref[i]));
        rr += double(ref[i]) * double(ref[i]);
    }
    e.l2 = rr > 0 ? std::sqrt(dd / rr) : std::sqrt(dd);
    for (size_t i = 0; i < n; ++i) {
        const double d = std::fabs(double(a[i]) - double(ref[i]));
        if (!std::isfinite(d)) { e.max_abs = e.max_rel = std::numeric_limits<double>::infinity(); return e; }
        e.max_abs = std::max(e.max_abs, d);
        e.max_rel = std::max(e.max_rel, d / std::max(std::fabs(double(ref[i])), floor > 0 ? floor : 1e-30));
    }
    return e;
}
static Err cmp(const std::vector<float>& a, const std::vector<float>& b) { return cmp(a.data(), b.data(), std::min(a.size(), b.size())); }
static bool same_bits(const void* a, const void* b, size_t bytes) { return std::memcmp(a, b, bytes) == 0; }
static int argmax(const float* x, int n) {
    int b = 0;
    for (int i = 1; i < n; ++i) if (x[i] > x[b]) b = i;
    return b;
}
static double top2_margin(const float* x, int n) {
    float a = -INFINITY, b = -INFINITY;
    for (int i = 0; i < n; ++i) {
        if (x[i] > a) { b = a; a = x[i]; } else if (x[i] > b) b = x[i];
    }
    return double(a) - double(b);
}
static std::vector<int32_t> make_prompt(int n, uint64_t seed, int V) {
    Rng r(seed);
    std::vector<int32_t> p;
    for (int i = 0; i < n; ++i) p.push_back(int32_t(1000 + r.next() % uint64_t(V - 1000)));
    return p;
}

struct Gauss {
    Rng r;
    explicit Gauss(uint64_t s) : r(s) {}
    float operator()() {
        double u1 = r.uniform(), u2 = r.uniform();
        if (u1 < 1e-300) u1 = 1e-300;
        return float(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
    }
    std::vector<float> vec(size_t n, float s = 1.f) {
        std::vector<float> v(n);
        for (float& x : v) x = (*this)() * s;
        return v;
    }
};

static BackendOptions metal_opts() { return BackendOptions{}; }   // NEMO_SOURCE_ROOT from the build

// Page-aligned anonymous mapping (like the caches), so the Metal backend binds it in place.
struct Pages {
    uint8_t* p = nullptr;
    size_t n = 0;
    explicit Pages(size_t bytes) : n((bytes + 16383) / 16384 * 16384) {
        void* m = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (m == MAP_FAILED) throw std::bad_alloc();
        p = static_cast<uint8_t*>(m);
    }
    ~Pages() { munmap(p, n); }
    Pages(const Pages&) = delete;
    Pages& operator=(const Pages&) = delete;
};

// metal-shaped mini models: real per-head dims, small everything else.
//   conditioned (build/metal/model*, cross-backend comparisons): out_gain 0.01, max_forget 0,
//     DSA top-k 64 >= every context used here (selection = all keys, ascending). The plain
//     random model is CHAOTIC -- the CPU model against itself with 1e-6 relative noise on
//     each matmul output already differs O(1) in the logits after 40 layers (printed by
//     test_end_to_end as the noise control) -- because three discontinuities turn fp32
//     reassociation noise into quantum-sized jumps: bf16 rounding of every wide-residual read
//     (one ulp = 2^-8), DSA top-8 selection near-ties, and the e4m3 KV/indexer codes; with
//     unit-gain residual updates + max_forget 0.25 each such jump is amplified ~3-5x/layer.
//     The conditioned model keeps every block a small update on a persistent residual (as
//     in a trained network), so cross-backend logits are comparable at all.
//   selective (build/metal/model_sel): the raw random model with top-8 selection -- used where
//     the comparison is per op (lockstep) or within the Metal backend (rollback, chunking).
static synth::MiniDims metal_dims(bool conditioned = true) {
    synth::MiniDims d;
    d.D = 64; d.V = 2048; d.hidden_dim = 96; d.S = 3;
    d.gH = 2; d.gDK = 128; d.gDV = 16; d.gNH = 3; d.gK = 4;
    d.HQ = 16; d.HD = 256; d.HI = 4; d.DI = 128; d.topk = 8;
    d.E = 16; d.topk_e = 4; d.latent = 32; d.ehidden = 64;
    if (conditioned) {
        d.topk = 64;
        d.out_gain = 0.01f;
        d.max_forget = 0.f;
    }
    return d;
}

// CPU backend + uniform relative noise (+-1e-6) on every matmul output: the control that
// measures how far fp32-reassociation-sized noise alone moves the logits of a model.
struct NoisyCpu final : Backend {
    std::unique_ptr<Backend> c = make_cpu_backend();
    Rng r{5};
    BackendKind kind() const override { return BackendKind::Cpu; }
    void matmul(const ref::DenseW& W, const float* X, int n, float* Y) override {
        c->matmul(W, X, n, Y);
        for (size_t i = 0; i < size_t(n) * size_t(W.rows); ++i) Y[i] *= 1.f + 2e-6f * float(r.uniform() - 0.5);
    }
    void gdp_mixer(const ref::GdpDims& d, const ref::GdpParams& p, int n, const GdpProj& in, ref::GdpState s, float* y) override {
        c->gdp_mixer(d, p, n, in, s, y);
    }
    void dsa_kv_append(const ref::DsaDims& d, int n, const float* k, const float* v, uint8_t* kr, uint8_t* vr, size_t rb,
                       float f) override {
        c->dsa_kv_append(d, n, k, v, kr, vr, rb, f);
    }
    void dsa_indexer_k_append(const ref::DsaDims& d, int n, const float* kr, const float* w, const float* b, float e,
                              uint8_t* k, float* sc) override {
        c->dsa_indexer_k_append(d, n, kr, w, b, e, k, sc);
    }
    void dsa_indexer_topk(const ref::DsaDims& d, int n, int64_t p0, const float* q, const float* w, const uint8_t* k,
                          const float* sc, int32_t* idx) override {
        c->dsa_indexer_topk(d, n, p0, q, w, k, sc, idx);
    }
    void dsa_sparse_mqa(const ref::DsaDims& d, int n, int64_t p0, const float* q, const uint8_t* k, const uint8_t* v,
                        size_t rb, const int32_t* idx, float* o) override {
        c->dsa_sparse_mqa(d, n, p0, q, k, v, rb, idx, o);
    }
    void experts(const ExpertShape& sh, const ExpertCall* cl, int nc) override { c->experts(sh, cl, nc); }
};

static EngineConfig cfg_of(BackendKind k, int chunk) {
    EngineConfig c;
    c.n_slots = 2;
    c.capacity = 256;
    c.prefill_chunk = chunk;
    c.arena_budget = 48ull * 16384;   // 48 slots for 464 experts: evictions on both backends
    c.backend = k;
    c.backend_opts = metal_opts();
    return c;
}

// =====================================================================================
// 1. op level: each Backend op, identical inputs, Metal vs CPU
// =====================================================================================
static void test_ops() {
    auto cpu = make_cpu_backend();
    auto mtl = make_backend(BackendKind::Metal, metal_opts());
    Gauss G(42);

    // ---- matmul: BF16 / F32 / FP8 (block (1,32), per-row, per-tensor) ----------------
    {
        const int R = 200, C = 96, n = 5;
        const std::vector<float> X = G.vec(size_t(n) * C);
        std::vector<uint8_t> w16(size_t(R) * C * 2), w32(size_t(R) * C * 4), codes(size_t(R) * C), wdq(size_t(R) * C * 2);
        std::vector<float> sc(size_t(R) * (C / 32));
        for (size_t i = 0; i < size_t(R) * C; ++i) {
            const uint16_t h = ref::f32_to_bf16(G() * 0.1f);
            std::memcpy(&w16[2 * i], &h, 2);
            const float f = G() * 0.1f;
            std::memcpy(&w32[4 * i], &f, 4);
        }
        float blk[32];
        for (int r = 0; r < R; ++r)
            for (int b = 0; b < C / 32; ++b) {
                for (float& x : blk) x = G() * 0.1f;
                sc[size_t(r * (C / 32) + b)] = ref::quantize_group(blk, 32, codes.data() + r * C + b * 32);
            }
        for (size_t i = 0; i < size_t(R) * C; ++i) {
            const uint16_t h = ref::f32_to_bf16(ref::fp8_e4m3_decode(codes[i]) * sc[i / C * (C / 32) + (i % C) / 32]);
            std::memcpy(&wdq[2 * i], &h, 2);
        }
        auto run = [&](Backend& be, const ref::DenseW& W) {
            std::vector<float> Y(size_t(n) * size_t(W.rows));
            be.matmul(W, X.data(), n, Y.data());
            return Y;
        };
        const ref::DenseW Wb{w16.data(), ref::WDType::BF16, R, C, nullptr, 1, 1};
        const ref::DenseW Wf{w32.data(), ref::WDType::F32, R, C, nullptr, 1, 1};
        const ref::DenseW W8{codes.data(), ref::WDType::F8E4M3, R, C, sc.data(), R, C / 32};
        const ref::DenseW Wd{wdq.data(), ref::WDType::BF16, R, C, nullptr, 1, 1};
        const Err eb = cmp(run(*mtl, Wb), run(*cpu, Wb)), ef = cmp(run(*mtl, Wf), run(*cpu, Wf)),
                  e8 = cmp(run(*mtl, W8), run(*cpu, W8));
        CHECK(eb.max_rel < kTolOp && ef.max_rel < kTolOp && e8.max_rel < kTolOp);
        const bool cpu88 = run(*cpu, W8) == run(*cpu, Wd), mtl88 = run(*mtl, W8) == run(*mtl, Wd);
        CHECK(cpu88 && mtl88);
        // per-row and per-tensor FP8 scales (pow2 -> still exact dequant)
        std::vector<float> srow(static_cast<size_t>(R)), sten{0.0078125f};
        for (int r = 0; r < R; ++r) srow[size_t(r)] = std::ldexp(1.f, -8 + r % 5);
        const ref::DenseW Wr{codes.data(), ref::WDType::F8E4M3, R, C, srow.data(), R, 1};
        const ref::DenseW Wt{codes.data(), ref::WDType::F8E4M3, R, C, sten.data(), 1, 1};
        const Err er = cmp(run(*mtl, Wr), run(*cpu, Wr)), et = cmp(run(*mtl, Wt), run(*cpu, Wt));
        CHECK(er.max_rel < kTolOp && et.max_rel < kTolOp);
        std::printf("    matmul [%d x %d] x %d tok: rel err bf16 %.1e  f32 %.1e  fp8(1x32) %.1e  fp8(row) %.1e  fp8(tensor) %.1e (tol %.0e)\n",
                    R, C, n, eb.max_rel, ef.max_rel, e8.max_rel, er.max_rel, et.max_rel, kTolOp);
        std::printf("    FP8 codes*scale vs BF16 of the same values: bitwise equal on cpu %s, on metal %s\n",
                    cpu88 ? "yes" : "NO", mtl88 ? "yes" : "NO");
    }

    ref::DsaDims d;   // real dims: 16 x 256, indexer 4 x 128, group 128
    d.topk = 8;
    const size_t rb = size_t(d.kv_plane_row_bytes());
    // ---- KV append: bit-exact, both into heap (staged) and into a registered region ---
    {
        const int n = 7;
        std::vector<float> k = G.vec(size_t(n) * d.HD, 3.f), v = G.vec(size_t(n) * d.HD, 0.02f);
        for (int i = 0; i < 128; ++i) k[size_t(i)] = 0.f;                 // an all-zero group (scale 0)
        k[300] = 1e4f;                                                    // saturating amax
        std::vector<uint8_t> kc(size_t(n) * rb), vc(size_t(n) * rb), km(size_t(n) * rb, 0xAB), vm(size_t(n) * rb, 0xAB);
        cpu->dsa_kv_append(d, n, k.data(), v.data(), kc.data(), vc.data(), rb, 0.f);
        mtl->dsa_kv_append(d, n, k.data(), v.data(), km.data(), vm.data(), rb, 0.f);
        const bool heap_ok = km == kc && vm == vc;
        Pages pk(n * rb), pv(n * rb);
        mtl->register_region(pk.p, pk.n);
        mtl->register_region(pv.p, pv.n);
        mtl->dsa_kv_append(d, n, k.data(), v.data(), pk.p, pv.p, rb, 0.f);
        const bool reg_ok = same_bits(pk.p, kc.data(), kc.size()) && same_bits(pv.p, vc.data(), vc.size());
        // scale floor
        cpu->dsa_kv_append(d, n, k.data(), v.data(), kc.data(), vc.data(), rb, 448.f * 0.5f);
        mtl->dsa_kv_append(d, n, k.data(), v.data(), km.data(), vm.data(), rb, 448.f * 0.5f);
        const bool floor_ok = km == kc && vm == vc;
        CHECK(heap_ok && reg_ok && floor_ok);
        std::printf("    dsa_kv_append: %d rows x 2 planes x %zu B bit-exact: staged %s, in-place region %s, scale floor %s\n",
                    n, rb, heap_ok ? "yes" : "NO", reg_ok ? "yes" : "NO", floor_ok ? "yes" : "NO");
    }
    // ---- indexer K append (LayerNorm f32 vs double -> rare 1-code flips allowed) --------
    std::vector<uint8_t> ikeys;
    std::vector<float> iscales;
    const int64_t p0 = 50;
    {
        const int n = int(p0) + 6;
        const std::vector<float> kraw = G.vec(size_t(n) * d.DI, 2.f), lw = G.vec(size_t(d.DI), 0.1f), lb = G.vec(size_t(d.DI), 0.05f);
        std::vector<float> lw1(lw);
        for (float& x : lw1) x += 1.f;
        ikeys.assign(size_t(n) * d.DI, 0);
        iscales.assign(size_t(n), 0.f);
        std::vector<uint8_t> km(ikeys.size());
        std::vector<float> sm(iscales.size());
        cpu->dsa_indexer_k_append(d, n, kraw.data(), lw1.data(), lb.data(), 1e-6f, ikeys.data(), iscales.data());
        mtl->dsa_indexer_k_append(d, n, kraw.data(), lw1.data(), lb.data(), 1e-6f, km.data(), sm.data());
        size_t diff = 0, far = 0;
        for (size_t i = 0; i < km.size(); ++i) {
            if (km[i] == ikeys[i]) continue;
            ++diff;
            const float a = ref::fp8_e4m3_decode(km[i]), b = ref::fp8_e4m3_decode(ikeys[i]);
            if (std::fabs(a - b) > 0.125f * std::fabs(b) + 1e-6f) ++far;   // more than one e4m3 step
        }
        const bool scales_eq = sm == iscales;
        CHECK(far == 0 && diff * 1000 <= km.size() && scales_eq);
        std::printf("    dsa_indexer_k_append: %zu codes, %zu differ by one e4m3 step (LayerNorm stats f32 vs f64), 0 further; scales %s\n",
                    km.size(), diff, scales_eq ? "identical" : "DIFFER");
    }
    // ---- indexer scores + top-k on identical keys: identical selections ----------------
    std::vector<int32_t> idx_c;
    {
        const int n = 6;
        const std::vector<float> q = G.vec(size_t(n) * d.HI * d.DI), w = G.vec(size_t(n) * d.HI);
        idx_c.assign(size_t(n) * d.topk, 0);
        std::vector<int32_t> im(idx_c.size());
        cpu->dsa_indexer_topk(d, n, p0, q.data(), w.data(), ikeys.data(), iscales.data(), idx_c.data());
        mtl->dsa_indexer_topk(d, n, p0, q.data(), w.data(), ikeys.data(), iscales.data(), im.data());
        // short prefix (n <= topk path)
        std::vector<int32_t> sc(size_t(3) * d.topk), sm(sc.size());
        cpu->dsa_indexer_topk(d, 3, 2, q.data(), w.data(), ikeys.data(), iscales.data(), sc.data());
        mtl->dsa_indexer_topk(d, 3, 2, q.data(), w.data(), ikeys.data(), iscales.data(), sm.data());
        CHECK(im == idx_c && sm == sc);
        std::printf("    dsa_indexer_topk: %d queries @ pos %lld..%lld, top-%d: selections identical %s; short prefix (all + -1 pad) %s\n",
                    n, (long long)p0, (long long)p0 + n - 1, d.topk, im == idx_c ? "yes" : "NO", sm == sc ? "yes" : "NO");
    }
    // ---- sparse MQA on identical rows + selections -----------------------------------
    {
        const int n = 6;
        const int64_t nrows = p0 + n;
        const std::vector<float> kf = G.vec(size_t(nrows) * d.HD, 2.f), vf = G.vec(size_t(nrows) * d.HD);
        std::vector<uint8_t> kr(size_t(nrows) * rb), vr(size_t(nrows) * rb);
        cpu->dsa_kv_append(d, int(nrows), kf.data(), vf.data(), kr.data(), vr.data(), rb, 0.f);
        const std::vector<float> q = G.vec(size_t(n) * d.HQ * d.HD, 0.5f);
        std::vector<float> oc(q.size()), om(q.size());
        cpu->dsa_sparse_mqa(d, n, p0, q.data(), kr.data(), vr.data(), rb, idx_c.data(), oc.data());
        mtl->dsa_sparse_mqa(d, n, p0, q.data(), kr.data(), vr.data(), rb, idx_c.data(), om.data());
        const Err e = cmp(om, oc);
        CHECK(e.max_rel < kTolOp);
        std::printf("    dsa_sparse_mqa (MMA kernel, fp16 tiles of exact e4m3/256): rel err %.1e\n", e.max_rel);
    }
    // ---- GDP mixer: 2 chunks (state carried), with and without the decay lower bound ----
    for (int lbcase = 0; lbcase < 2; ++lbcase) {
        ref::GdpDims gd;
        gd.H = 2; gd.DK = 128; gd.DV = 16; gd.NH = 3; gd.KCONV = 4;
        ref::GdpParams gp;
        gp.q_conv = G.vec(size_t(gd.cq()) * 4, 0.5f);
        gp.k_conv = G.vec(size_t(gd.ck()) * 4, 0.5f);
        gp.v_conv = G.vec(size_t(gd.cv()) * 4, 0.5f);
        gp.A_log = {std::log(2.f), std::log(9.f)};
        gp.dt_bias = {-2.5f, -3.2f};
        gp.o_norm = G.vec(size_t(gd.H * gd.DV), 0.1f);
        for (float& x : gp.o_norm) x += 1.f;
        gp.has_lower_bound = lbcase == 1;
        gp.lower_bound = -0.15f;
        GdpShape gs{gd.H, gd.DK, gd.DV, gd.NH, gd.KCONV};
        Pages rc(gs.layer_bytes()), rm(gs.layer_bytes());   // zero state; metal's in a registered region
        mtl->register_region(rm.p, rm.n);
        auto state = [&](uint8_t* b) {
            return ref::GdpState{reinterpret_cast<float*>(b + gs.off_S()), reinterpret_cast<float*>(b + gs.off_conv_q()),
                                 reinterpret_cast<float*>(b + gs.off_conv_k()), reinterpret_cast<float*>(b + gs.off_conv_v())};
        };
        Err ey;
        for (int chunk = 0; chunk < 2; ++chunk) {
            const int n = chunk == 0 ? 9 : 1;
            const std::vector<float> q = G.vec(size_t(n) * gd.cq()), k = G.vec(size_t(n) * gd.ck()), v = G.vec(size_t(n) * gd.cv()),
                                     b = G.vec(size_t(n) * gd.H * gd.NH), a = G.vec(size_t(n) * gd.H), z = G.vec(size_t(n) * gd.H * gd.DV);
            const GdpProj in{q.data(), k.data(), v.data(), b.data(), a.data(), z.data()};
            std::vector<float> yc(size_t(n) * gd.H * gd.DV), ym(yc.size());
            cpu->gdp_mixer(gd, gp, n, in, state(rc.p), yc.data());
            mtl->gdp_mixer(gd, gp, n, in, state(rm.p), ym.data());
            ey.merge(cmp(ym, yc));
        }
        const Err es = cmp(reinterpret_cast<const float*>(rm.p), reinterpret_cast<const float*>(rc.p), gs.layer_bytes() / 4);
        CHECK(ey.max_rel < kTolOp && es.max_rel < kTolOp);
        std::printf("    gdp_mixer H2 DK128 DV16 NH3, chunks 9+1, lower_bound %s: y rel err %.1e, state (S+conv, in place) %.1e\n",
                    lbcase ? "-0.15" : "null ", ey.max_rel, es.max_rel);
    }
    // ---- MXFP4 experts -----------------------------------------------------------------
    {
        const int H = 64, L = 32;
        ExpertShape es;
        es.hidden = H; es.latent = L; es.clamp = 16.f;
        es.w1 = 0; es.w1s = es.w1 + uint64_t(H * L / 2); es.w2 = 1024 + es.w1s; es.w2s = es.w2 + uint64_t(L * H / 2);
        const size_t span = size_t(es.w2s) + size_t(L * H / 32);
        Rng r(7);
        std::vector<uint8_t> sp0(span), sp1(span);
        for (auto* sp : {&sp0, &sp1})
            for (size_t i = 0; i < span; ++i) (*sp)[i] = uint8_t(r.next());
        for (auto* sp : {&sp0, &sp1}) {   // sane ue8m0 scales 2^-5..2^-2
            for (int i = 0; i < H * L / 32; ++i) (*sp)[size_t(es.w1s) + size_t(i)] = uint8_t(122 + r.next() % 4);
            for (int i = 0; i < L * H / 32; ++i) (*sp)[size_t(es.w2s) + size_t(i)] = uint8_t(122 + r.next() % 4);
        }
        const std::vector<float> x = G.vec(size_t(6) * L);
        std::vector<float> yc(size_t(6) * L), ym(yc.size());
        std::vector<ExpertCall> cc, cm;
        for (int i = 0; i < 6; ++i) {
            const uint8_t* sp = (i % 2 ? sp1 : sp0).data();
            cc.push_back({sp, x.data() + size_t(i) * L, yc.data() + size_t(i) * L});
            cm.push_back({sp, x.data() + size_t(i) * L, ym.data() + size_t(i) * L});
        }
        cpu->experts(es, cc.data(), 6);
        mtl->experts(es, cm.data(), 6);
        const Err e = cmp(ym, yc);
        CHECK(e.max_rel < kTolOp);
        std::printf("    experts: 6 calls (2 spans, H %d x L %d, MXFP4 + ClampedReLU2): rel err %.1e\n", H, L, e.max_rel);
    }
    CHECK(mtl->kind() == BackendKind::Metal && std::string(mtl->name()) == "metal");
    bool threw = false;
    try {
        ref::GdpDims bad;
        bad.DK = 16;
        mtl->check_dims(bad, ref::DsaDims{});
    } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
}

struct Trace {
    std::vector<std::vector<float>> logits;   // [0] = after prefill, then one per decode step
    std::vector<int32_t> tokens;              // fed tokens (teacher-forced)
};
// Prefill `prompt`, then decode `steps` tokens; the fed token is `force[i]` when given
// (teacher forcing), else this model's argmax.
static Trace run_trace(NemoModel& m, int slot, const std::vector<int32_t>& prompt, int steps,
                       const std::vector<int32_t>* force = nullptr) {
    Trace t;
    m.reset(slot);
    t.logits.push_back(m.prefill(prompt, slot));
    const int V = m.vocab();
    for (int i = 0; i < steps; ++i) {
        const int32_t tok = force ? (*force)[size_t(i)] : argmax(t.logits.back().data(), V);
        t.tokens.push_back(tok);
        t.logits.push_back(m.decode_step(slot, tok));
    }
    return t;
}

// =====================================================================================
// 1b. lockstep: every op call a real forward makes, run on both backends with identical
//     inputs (the CPU result is kept, so no error accumulates); per-op-kind max error.
// =====================================================================================
class LockstepBackend final : public Backend {
public:
    enum Op { Matmul, Gdp, GdpState, KvAppend, IdxAppend, Topk, Mqa, Experts, kOps };
    static const char* op_name(int o) {
        static const char* n[kOps] = {"matmul", "gdp_mixer y", "gdp_mixer state", "dsa_kv_append", "dsa_indexer_k_append",
                                      "dsa_indexer_topk", "dsa_sparse_mqa", "experts"};
        return n[o];
    }
    struct Stat { size_t calls = 0, mismatched_calls = 0, bytes_diff = 0, bytes = 0; double max_rel = 0; long first_bad = -1; };
    Stat st[kOps];
    std::unique_ptr<Backend> cpu = make_cpu_backend(), mtl = make_backend(BackendKind::Metal, metal_opts());
    long call_no = 0;
    bool keep_cpu = true;   // false: propagate the Metal results (error accumulates)
    std::vector<std::pair<int, double>> trail;   // (op, rel err) per call, keep_cpu == false

    BackendKind kind() const override { return BackendKind::Metal; }
    void register_region(const void* b, size_t l) override { mtl->register_region(b, l); }
    void check_dims(const ref::GdpDims& g, const ref::DsaDims& d) const override { mtl->check_dims(g, d); }
    int expert_batch() const override { return mtl->expert_batch(); }

    void matmul(const ref::DenseW& W, const float* X, int n, float* Y) override {
        std::vector<float> yc(size_t(n) * size_t(W.rows));
        cpu->matmul(W, X, n, yc.data());
        mtl->matmul(W, X, n, Y);
        keep(Matmul, Y, yc);
    }
    void gdp_mixer(const ref::GdpDims& d, const ref::GdpParams& p, int n, const GdpProj& in, ref::GdpState s,
                   float* y) override {
        const size_t sS = size_t(d.H) * size_t(d.DK) * size_t(d.DV), K1 = size_t(d.KCONV - 1);
        const size_t sq = K1 * size_t(d.cq()), sk = K1 * size_t(d.ck()), sv = K1 * size_t(d.cv());
        std::vector<float> S(s.S, s.S + sS), cq(s.conv_q, s.conv_q + sq), ck(s.conv_k, s.conv_k + sk), cv(s.conv_v, s.conv_v + sv);
        std::vector<float> yc(size_t(n) * size_t(d.H) * size_t(d.DV));
        cpu->gdp_mixer(d, p, n, in, ref::GdpState{S.data(), cq.data(), ck.data(), cv.data()}, yc.data());
        mtl->gdp_mixer(d, p, n, in, s, y);
        keep(Gdp, y, yc);
        std::vector<float> all_m, all_c;
        for (auto [m, c, k] : {std::tuple{s.S, &S, sS}, {s.conv_q, &cq, sq}, {s.conv_k, &ck, sk}, {s.conv_v, &cv, sv}}) {
            all_m.insert(all_m.end(), m, m + k);
            all_c.insert(all_c.end(), c->begin(), c->end());
            if (keep_cpu) std::memcpy(m, c->data(), k * 4);
        }
        record(GdpState, cmp(all_m, all_c).max_rel);
    }
    void dsa_kv_append(const ref::DsaDims& d, int n, const float* k, const float* v, uint8_t* kr, uint8_t* vr, size_t rb,
                       float fl) override {
        std::vector<uint8_t> kc(size_t(n) * rb), vc(kc.size());
        cpu->dsa_kv_append(d, n, k, v, kc.data(), vc.data(), rb, fl);
        mtl->dsa_kv_append(d, n, k, v, kr, vr, rb, fl);
        keep_bytes(KvAppend, kr, kc);
        keep_bytes(KvAppend, vr, vc);
    }
    void dsa_indexer_k_append(const ref::DsaDims& d, int n, const float* kraw, const float* w, const float* b, float eps,
                              uint8_t* kr, float* ks) override {
        std::vector<uint8_t> kc(size_t(n) * size_t(d.DI));
        std::vector<float> sc(static_cast<size_t>(n));
        cpu->dsa_indexer_k_append(d, n, kraw, w, b, eps, kc.data(), sc.data());
        mtl->dsa_indexer_k_append(d, n, kraw, w, b, eps, kr, ks);
        keep_bytes(IdxAppend, kr, kc);
        keep_bytes(IdxAppend, reinterpret_cast<uint8_t*>(ks),
                   std::vector<uint8_t>(reinterpret_cast<uint8_t*>(sc.data()), reinterpret_cast<uint8_t*>(sc.data() + n)));
    }
    void dsa_indexer_topk(const ref::DsaDims& d, int n, int64_t p0, const float* q, const float* w, const uint8_t* kr,
                          const float* ks, int32_t* idx) override {
        std::vector<int32_t> ic(size_t(n) * size_t(d.topk));
        cpu->dsa_indexer_topk(d, n, p0, q, w, kr, ks, ic.data());
        mtl->dsa_indexer_topk(d, n, p0, q, w, kr, ks, idx);
        // compare as sets per query (order is ascending on both, but be robust)
        keep_bytes(Topk, reinterpret_cast<uint8_t*>(idx),
                   std::vector<uint8_t>(reinterpret_cast<uint8_t*>(ic.data()), reinterpret_cast<uint8_t*>(ic.data() + ic.size())));
    }
    void dsa_sparse_mqa(const ref::DsaDims& d, int n, int64_t p0, const float* q, const uint8_t* kr, const uint8_t* vr,
                        size_t rb, const int32_t* idx, float* out) override {
        std::vector<float> oc(size_t(n) * size_t(d.HQ) * size_t(d.HD));
        cpu->dsa_sparse_mqa(d, n, p0, q, kr, vr, rb, idx, oc.data());
        mtl->dsa_sparse_mqa(d, n, p0, q, kr, vr, rb, idx, out);
        keep(Mqa, out, oc);
    }
    void experts(const ExpertShape& s, const ExpertCall* calls, int nc) override {
        std::vector<std::vector<float>> yc(size_t(nc), std::vector<float>(size_t(s.latent)));
        std::vector<ExpertCall> cc(calls, calls + nc);
        for (int i = 0; i < nc; ++i) cc[size_t(i)].y = yc[size_t(i)].data();
        cpu->experts(s, cc.data(), nc);
        mtl->experts(s, calls, nc);
        double worst = 0;
        for (int i = 0; i < nc; ++i) {
            worst = std::max(worst, cmp(calls[i].y, yc[size_t(i)].data(), size_t(s.latent)).max_rel);
            if (keep_cpu) std::memcpy(calls[i].y, yc[size_t(i)].data(), size_t(s.latent) * 4);
        }
        record(Experts, worst);
    }

private:
    void record(int op, double rel) {
        trail.emplace_back(op, rel);
        Stat& s = st[op];
        ++s.calls;
        s.max_rel = std::max(s.max_rel, rel);
        if (!(rel < kTolOp)) {
            ++s.mismatched_calls;
            if (s.first_bad < 0) s.first_bad = call_no;
        }
        ++call_no;
    }
    void keep(int op, float* m, const std::vector<float>& c) {
        record(op, cmp(m, c.data(), c.size()).max_rel);
        if (keep_cpu) std::memcpy(m, c.data(), c.size() * 4);
    }
    void keep_bytes(int op, uint8_t* m, const std::vector<uint8_t>& c) {
        Stat& s = st[op];
        size_t diff = 0;
        for (size_t i = 0; i < c.size(); ++i) diff += m[i] != c[i];
        s.bytes += c.size();
        s.bytes_diff += diff;
        ++s.calls;
        if (diff) {
            ++s.mismatched_calls;
            if (s.first_bad < 0) s.first_bad = call_no;
        }
        trail.emplace_back(op, double(diff));
        ++call_no;
        if (keep_cpu) std::memcpy(m, c.data(), c.size());
    }
};


// Records every op's output (as floats; bytes widened) for drift tracing (NEMO_DIAG=1).
class TapBackend final : public Backend {
public:
    using Trail = std::vector<std::pair<int, std::vector<float>>>;
    TapBackend(int metal, Trail& t) : be(metal ? make_backend(BackendKind::Metal, metal_opts()) : make_cpu_backend()), tr(t) {}
    std::unique_ptr<Backend> be;
    Trail& tr;
    BackendKind kind() const override { return be->kind(); }
    void register_region(const void* b, size_t l) override { be->register_region(b, l); }
    int expert_batch() const override { return 1; }
    void rec(int op, const float* p, size_t n) { tr.emplace_back(op, std::vector<float>(p, p + n)); }
    void recb(int op, const uint8_t* p, size_t n) { tr.emplace_back(op, std::vector<float>(p, p + n)); }
    void matmul(const ref::DenseW& W, const float* X, int n, float* Y) override {
        be->matmul(W, X, n, Y);
        rec(0, Y, size_t(n) * size_t(W.rows));
    }
    void gdp_mixer(const ref::GdpDims& d, const ref::GdpParams& p, int n, const GdpProj& in, ref::GdpState s, float* y) override {
        be->gdp_mixer(d, p, n, in, s, y);
        rec(1, y, size_t(n) * size_t(d.H * d.DV));
        rec(2, s.S, size_t(d.H) * size_t(d.DK) * size_t(d.DV));
    }
    void dsa_kv_append(const ref::DsaDims& d, int n, const float* k, const float* v, uint8_t* kr, uint8_t* vr, size_t rb, float f) override {
        be->dsa_kv_append(d, n, k, v, kr, vr, rb, f);
        recb(3, kr, size_t(n) * rb);
    }
    void dsa_indexer_k_append(const ref::DsaDims& d, int n, const float* kr, const float* w, const float* b, float e, uint8_t* k, float* s) override {
        be->dsa_indexer_k_append(d, n, kr, w, b, e, k, s);
        rec(4, s, size_t(n));
    }
    void dsa_indexer_topk(const ref::DsaDims& d, int n, int64_t p0, const float* q, const float* w, const uint8_t* k, const float* s, int32_t* idx) override {
        be->dsa_indexer_topk(d, n, p0, q, w, k, s, idx);
        std::vector<float> f(idx, idx + size_t(n) * size_t(d.topk));
        tr.emplace_back(5, f);
    }
    void dsa_sparse_mqa(const ref::DsaDims& d, int n, int64_t p0, const float* q, const uint8_t* k, const uint8_t* v, size_t rb, const int32_t* idx, float* o) override {
        be->dsa_sparse_mqa(d, n, p0, q, k, v, rb, idx, o);
        rec(6, o, size_t(n) * size_t(d.HQ * d.HD));
    }
    void experts(const ExpertShape& s, const ExpertCall* c, int nc) override {
        be->experts(s, c, nc);
        for (int i = 0; i < nc; ++i) rec(7, c[i].y, size_t(s.latent));
    }
};

static void test_lockstep(const char* model) {
    const std::string dir = dir_of(model);
    std::printf("    [%s]\n", model);
    WeightStore ws(dir);
    const ModelParams p = ModelParams::load(dir + "/params.json");
    LockstepBackend* ls = nullptr;
    EngineConfig cfg = cfg_of(BackendKind::Metal, 64);
    cfg.backend_factory = [&ls]() {
        auto b = std::make_unique<LockstepBackend>();
        ls = b.get();
        return std::unique_ptr<Backend>(std::move(b));
    };
    NemoModel m(ws, dir, p, cfg);
    NemoModel c(ws, dir, p, cfg_of(BackendKind::Cpu, 64));
    const std::vector<int32_t> prompt = make_prompt(40, 77, p.vocab_size);
    const Trace tm = run_trace(m, 0, prompt, 4), tcpu = run_trace(c, 0, prompt, 4);
    bool same = true;
    for (size_t i = 0; i < tm.logits.size(); ++i) same &= tm.logits[i] == tcpu.logits[i];
    CHECK(same);   // CPU results kept at every op -> exactly the CPU model
    std::printf("    lockstep model (both backends per op, CPU result kept) logits == CPU model: %s; %ld op calls\n",
                same ? "yes (bitwise)" : "NO", ls->call_no);
    for (int o = 0; o < LockstepBackend::kOps; ++o) {
        const auto& s = ls->st[o];
        if (o == LockstepBackend::KvAppend || o == LockstepBackend::IdxAppend || o == LockstepBackend::Topk)
            std::printf("      %-22s %5zu calls, %zu/%zu bytes differ, %zu calls not bit-exact (first at call %ld)\n",
                        LockstepBackend::op_name(o), s.calls, s.bytes_diff, s.bytes, s.mismatched_calls, s.first_bad);
        else
            std::printf("      %-22s %5zu calls, max rel err %.2e, %zu calls >= %.0e (first at call %ld)\n",
                        LockstepBackend::op_name(o), s.calls, s.max_rel, s.mismatched_calls, kTolOp, s.first_bad);
    }
    for (int o : {LockstepBackend::Matmul, LockstepBackend::Gdp, LockstepBackend::GdpState, LockstepBackend::Mqa,
                  LockstepBackend::Experts})
        CHECK(ls->st[o].mismatched_calls == 0);
    CHECK(ls->st[LockstepBackend::KvAppend].bytes_diff == 0 && ls->st[LockstepBackend::Topk].bytes_diff == 0);
    if (std::getenv("NEMO_DIAG")) {   // drift trace: op-by-op CPU vs Metal outputs, each backend on its own
        std::vector<std::pair<int, std::vector<float>>> tr[2];
        for (int b = 0; b < 2; ++b) {
            EngineConfig c2 = cfg_of(b ? BackendKind::Metal : BackendKind::Cpu, 64);
            c2.backend_factory = [&tr, b]() { return std::unique_ptr<Backend>(new TapBackend(b, tr[b])); };
            NemoModel m2(ws, dir, p, c2);
            m2.prefill(prompt, 0);
        }
        for (size_t i = 0; i < std::min(tr[0].size(), tr[1].size()); ++i)
            std::printf("DIAG %4zu %-22s n=%zu %.3e\n", i, LockstepBackend::op_name(tr[0][i].first), tr[0][i].second.size(),
                        cmp(tr[1][i].second, tr[0][i].second).max_rel);
    }
}

// =====================================================================================
// 2. end to end: Metal model vs CPU model (prefill chunks {1, 64}, decode)
// =====================================================================================
static void test_end_to_end() {
    const std::string dir = dir_of("model");
    WeightStore ws(dir);
    const ModelParams p = ModelParams::load(dir + "/params.json");
    const int V = p.vocab_size, STEPS = 12;
    const std::vector<int32_t> prompt = make_prompt(40, 77, V);
    NemoModel cpu(ws, dir, p, cfg_of(BackendKind::Cpu, 64));
    NemoModel m64(ws, dir, p, cfg_of(BackendKind::Metal, 64));
    NemoModel m1(ws, dir, p, cfg_of(BackendKind::Metal, 1));
    CHECK(std::string(m64.backend().name()) == "metal" && std::string(cpu.backend().name()) == "cpu");
    const Trace tc = run_trace(cpu, 0, prompt, STEPS);
    const Trace t64 = run_trace(m64, 0, prompt, STEPS, &tc.tokens);
    const Trace t1 = run_trace(m1, 0, prompt, STEPS, &tc.tokens);
    Err e;
    int agree = 0;
    double min_margin = 1e30;
    for (size_t i = 0; i < tc.logits.size(); ++i) {
        e.merge(cmp(t64.logits[i], tc.logits[i]));
        agree += argmax(t64.logits[i].data(), V) == argmax(tc.logits[i].data(), V);
        min_margin = std::min(min_margin, top2_margin(tc.logits[i].data(), V));
    }
    bool chunk_bitwise = true;
    for (size_t i = 0; i < tc.logits.size(); ++i) chunk_bitwise &= t1.logits[i] == t64.logits[i];
    CHECK(e.max_rel < kTolE2E);
    CHECK(agree == int(tc.logits.size()));
    CHECK(chunk_bitwise);
    std::printf("    prompt %zu tok + %d decode steps (teacher-forced on the CPU transcript), %zu logit vectors x %d:\n",
                prompt.size(), STEPS, tc.logits.size(), V);
    std::printf("      metal(chunk 64) vs cpu: max elementwise rel err %.2e (tol %.0e), rel-L2 %.2e, max abs %.2e of |logit| <= %.2f\n",
                e.max_rel, kTolE2E, e.l2, e.max_abs, e.ref_max);
    std::printf("      greedy argmax agrees at %d/%zu positions (min cpu top1-top2 margin %.3f)\n", agree, tc.logits.size(), min_margin);
    std::printf("      metal chunk 1 == metal chunk 64: %s (every logit, bitwise)\n", chunk_bitwise ? "yes" : "NO");
    for (const char* mdl : {"model", "model_sel"}) {   // noise control (not asserted; context for the tolerance)
        const std::string d2 = dir_of(mdl);
        WeightStore w2(d2);
        const ModelParams p2 = ModelParams::load(d2 + "/params.json");
        EngineConfig cn = cfg_of(BackendKind::Cpu, 64);
        cn.backend_factory = [] { return std::unique_ptr<Backend>(new NoisyCpu); };
        NemoModel noisy(w2, d2, p2, cn), clean(w2, d2, p2, cfg_of(BackendKind::Cpu, 64));
        Err en;
        const Trace a = run_trace(noisy, 0, prompt, STEPS, &tc.tokens), b = run_trace(clean, 0, prompt, STEPS, &tc.tokens);
        for (size_t i = 0; i < a.logits.size(); ++i) en.merge(cmp(a.logits[i], b.logits[i]));
        std::printf("      control, %s model: cpu vs cpu with +-1e-6 relative noise on every matmul: logits rel err %.2e, rel-L2 %.2e\n",
                    std::string(mdl) == "model" ? "conditioned" : "raw selective", en.max_rel, en.l2);
    }
    // free-running greedy transcripts (no forcing): identical tokens
    const Trace fc = run_trace(cpu, 1, prompt, STEPS), fm = run_trace(m64, 1, prompt, STEPS);
    CHECK(fc.tokens == fm.tokens);
    std::printf("      free-running greedy transcript: metal %s cpu (%d tokens)\n", fc.tokens == fm.tokens ? "==" : "!=", STEPS);
    // caches after the same prefill: KV / indexer bytes and GDP state
    size_t kv_same = 0, kv_tot = 0;
    const int64_t L = cpu.pos(0);
    for (int l = 0; l < cpu.kv().n_layers(); ++l) {
        const KVView a = cpu.kv().view(l, 0, {0, L}), b = m64.kv().view(l, 0, {0, L});
        for (size_t i = 0; i < size_t(L) * a.row_bytes; ++i) {
            kv_same += (a.k[i] == b.k[i]) + (a.v[i] == b.v[i]);
            kv_tot += 2;
        }
    }
    Err eg;
    for (int l = 0; l < cpu.gdp_state().n_layers(); ++l)
        eg.merge(cmp(m64.gdp_state().S(0, l), cpu.gdp_state().S(0, l), cpu.gdp_state().shape().s_floats()));
    CHECK(eg.max_rel < kTolE2E && kv_same * 100 >= kv_tot * 99);
    std::printf("      caches after %lld positions: KV bytes identical %.4f%%, GDP state S rel err %.2e\n", (long long)L,
                100.0 * double(kv_same) / double(kv_tot), eg.max_rel);
}

// =====================================================================================
// 3. golden-transcript properties on the Metal path
// =====================================================================================
struct OracleDraft : DraftProvider {
    const std::vector<int32_t>& gold;
    int V, steps = 0;
    std::vector<std::vector<float>> q;
    OracleDraft(const std::vector<int32_t>& g, int v) : gold(g), V(v) {}
    void propose(const std::vector<int32_t>& seq, int max_n, DraftProposal& out) override {
        q.assign(size_t(max_n), std::vector<float>(size_t(V), 0.f));
        out.n = 0;
        for (int i = 0; i < max_n && seq.size() + size_t(i) < gold.size(); ++i) {
            int32_t t = gold[seq.size() + size_t(i)];
            if (steps % 3 == 2 && i == 1) t = (t + 1) % V;
            q[size_t(i)][size_t(t)] = 1.f;
            out.tokens[i] = t;
            out.q[i] = q[size_t(i)].data();
            out.n = i + 1;
        }
        ++steps;
    }
};

static bool caches_equal(const NemoModel& m, int a, int b, int64_t len) {
    const KVCache& kv = m.kv();
    for (int l = 0; l < kv.n_layers(); ++l) {
        const KVView x = kv.view(l, a, {0, len}), y = kv.view(l, b, {0, len});
        if (!same_bits(x.k, y.k, size_t(len) * x.row_bytes) || !same_bits(x.v, y.v, size_t(len) * x.row_bytes)) return false;
    }
    const IndexerCache& ic = m.indexer();
    for (int l = 0; l < ic.n_layers(); ++l) {
        const IndexerView x = ic.view(l, a, {0, len}), y = ic.view(l, b, {0, len});
        if (!same_bits(x.key, y.key, size_t(len) * x.key_row_bytes) || !same_bits(x.scale, y.scale, size_t(len) * 4)) return false;
    }
    const GdpStateStore& g = m.gdp_state();
    for (int l = 0; l < g.n_layers(); ++l)
        if (!same_bits(g.block(a, l), g.block(b, l), g.shape().layer_bytes())) return false;
    return true;
}

// cross: also compare against the CPU backend (conditioned model only -- see metal_dims).
static void test_metal_properties(const char* model, bool cross) {
    const std::string dir = dir_of(model);
    std::printf("    [%s model]\n", cross ? "conditioned" : "raw selective top-8");
    WeightStore ws(dir);
    const ModelParams p = ModelParams::load(dir + "/params.json");
    const int V = p.vocab_size;
    const std::vector<int32_t> prompt = make_prompt(15, 31, V);
    EngineConfig mc = cfg_of(BackendKind::Metal, 8);
    mc.record_events = true;
    NemoModel m(ws, dir, p, mc);
    NemoModel c(ws, dir, p, cfg_of(BackendKind::Cpu, 8));
    // target-only greedy transcript on each backend
    auto greedy = [&](NemoModel& mm, int n) {
        std::vector<int32_t> seq = prompt;
        mm.reset(0);
        const std::vector<float>* lg = &mm.prefill(prompt, 0);
        for (int i = 0; i < n; ++i) {
            seq.push_back(argmax(lg->data(), V));
            if (i + 1 < n) lg = &mm.decode_step(0, seq.back());
        }
        return seq;
    };
    const std::vector<int32_t> gm = greedy(m, 14), gc = cross ? greedy(c, 14) : gm;
    CHECK(gm == gc);
    // (a) prefetch(N+1) strictly before fetch(N+1) in a Metal forward
    {
        m.reset(0);
        m.clear_events();
        m.prefill(prompt, 0);
        const std::vector<int>& ids = m.schedule().moe_tensor_ids;
        const std::vector<ArenaEvent>& ev = m.events();
        int ordered = 0;
        for (size_t k = 1; k < ids.size(); ++k) {
            long pf = -1, f = -1;
            for (size_t e = 0; e < ev.size() && (pf < 0 || f < 0); ++e) {
                if (ev[e].layer != ids[k]) continue;
                if (ev[e].kind == ArenaEvent::Prefetch && pf < 0) pf = long(e);
                if (ev[e].kind == ArenaEvent::Fetch && f < 0) f = long(e);
            }
            ordered += pf >= 0 && f > pf;
        }
        CHECK(ordered == int(ids.size()) - 1);
        CHECK(m.arena().check_invariants().empty() && m.arena().stats().exhausted == 0);
        std::printf("    metal forward: prefetch(N+1) before fetch(N+1) for %d/%zu successor MoE layers; arena invariants clean\n",
                    ordered, ids.size() - 1);
    }
    // (b) greedy MTP self-speculation == target greedy (same backend), and == CPU's
    {
        const SamplerParams g0{0.f, 1.f, 0.f};
        MtpSession sm(m, 0, g0, 7), sc(c, 0, g0, 7);
        Sampler f1(g0, 1), f2(g0, 1);
        std::vector<int32_t> a = sm.start(prompt, f1), b = sc.start(prompt, f2);
        MtpDecoder dm(sm, V, 99, 3), dc(sc, V, 99, 3);
        while (a.size() < gm.size()) dm.step(a);
        if (cross) while (b.size() < gc.size()) dc.step(b);
        a.resize(gm.size());
        b.resize(gc.size());
        CHECK(a == gm && (!cross || (b == gc && a == b)));
        std::printf("    greedy MTP on metal: transcript %s metal target-greedy%s; %llu re-forwards\n", a == gm ? "==" : "!=",
                    cross ? (a == b ? "; == cpu MTP transcript" : "; != CPU MTP TRANSCRIPT") : "",
                    (unsigned long long)sm.reforwards());
    }
    // (c) oracle drafts (all-accept + partial) -> caches == fresh metal prefill, bitwise
    {
        const SamplerParams g0{0.f, 1.f, 0.f};
        MtpSession sm(m, 0, g0, 7);
        Sampler f1(g0, 1);
        std::vector<int32_t> seq = sm.start(prompt, f1);
        OracleDraft od(gm, V);
        MtpDecoder dec(od, static_cast<TargetVerifier&>(sm), V, 5, 3);
        while (seq.size() + 1 < gm.size()) dec.step(seq);
        const size_t ov = std::min(seq.size(), gm.size());
        CHECK(std::equal(seq.begin(), seq.begin() + long(ov), gm.begin()));
        const MtpStats& st = dec.stats();
        const int64_t L = m.pos(0);
        m.reset(1);
        m.prefill(std::vector<int32_t>(seq.begin(), seq.begin() + L), 1);
        const bool eq = caches_equal(m, 0, 1, L);
        CHECK(st.all_accept_steps > 0 && sm.reforwards() > 0 && eq);
        std::printf("    oracle drafts on metal: k-hist [%llu %llu %llu %llu], %llu re-forwards; caches == fresh metal prefill of %lld: %s\n",
                    (unsigned long long)st.accept_len_hist[0], (unsigned long long)st.accept_len_hist[1],
                    (unsigned long long)st.accept_len_hist[2], (unsigned long long)st.accept_len_hist[3],
                    (unsigned long long)sm.reforwards(), (long long)L, eq ? "yes (bitwise)" : "NO");
    }
    // (d) sampled MTP on metal: deterministic per seed, rollback caches == fresh prefill
    {
        auto run = [&](uint64_t ds, uint64_t vs) {
            const SamplerParams sp;
            MtpSession s(m, 0, sp, ds);
            Sampler f(sp, 3);
            std::vector<int32_t> seq = s.start(prompt, f);
            MtpDecoder dec(s, V, vs, 3);
            while (seq.size() < prompt.size() + 20) dec.step(seq);
            const int64_t L = m.pos(0);
            m.reset(1);
            m.prefill(std::vector<int32_t>(seq.begin(), seq.begin() + L), 1);
            CHECK(caches_equal(m, 0, 1, L));
            return seq;
        };
        const std::vector<int32_t> a = run(41, 42), b = run(41, 42), d = run(41, 43);
        CHECK(a == b && a != d);
        std::printf("    sampled MTP on metal: seed (41,42) twice identical (%zu tok), (41,43) differs; rollback caches == fresh prefill\n",
                    a.size());
    }
}

// =====================================================================================
// 4. FP8 projections
// =====================================================================================
static void test_fp8() {
    const char* modes[3] = {"model_f8", "model_bf16q", "model_bf16"};
    std::vector<Trace> tr[2];
    const int STEPS = 6;
    std::vector<int32_t> prompt;
    for (int mi = 0; mi < 3; ++mi) {
        const std::string dir = dir_of(modes[mi]);
        WeightStore ws(dir);
        const ModelParams p = ModelParams::load(dir + "/params.json");
        if (prompt.empty()) prompt = make_prompt(20, 5, p.vocab_size);
        for (int b = 0; b < 2; ++b) {
            NemoModel m(ws, dir, p, cfg_of(b ? BackendKind::Metal : BackendKind::Cpu, 64));
            CHECK(m.unconsumed_tensors().empty());
            if (mi == 0 && b == 0) {
                const TensorMeta* t = ws.tensor("layers.5.attention.wq.weight");
                CHECK(t && t->dt == "F8_E4M3" && ws.tensor("layers.5.attention.wq.qscale_weight"));
            }
            tr[b].push_back(run_trace(m, 0, prompt, STEPS, nullptr));
        }
    }
    bool same[2] = {true, true};
    for (int b = 0; b < 2; ++b)
        for (int mi = 1; mi < 3; ++mi)
            for (size_t i = 0; i < tr[b][0].logits.size(); ++i) same[b] &= tr[b][mi].logits[i] == tr[b][0].logits[i];
    Err e;
    for (size_t i = 0; i < tr[0][0].logits.size(); ++i) e.merge(cmp(tr[1][0].logits[i], tr[0][0].logits[i]));
    CHECK(same[0] && same[1]);
    CHECK(e.max_rel < kFlipElem && e.l2 < kFlipL2 && tr[0][0].tokens == tr[1][0].tokens);
    std::printf("    DSA wq/wk/wv/wo as F8_E4M3 + qscale_weight [rows, cols/32] (in-kernel decode), BF16+qscale quantized at\n"
                "    load, and plain BF16 of the dequantized values: logits bitwise identical across the three on cpu %s, on metal %s\n",
                same[0] ? "yes" : "NO", same[1] ? "yes" : "NO");
    std::printf("    fp8 model metal vs cpu, free-running: rel err %.2e rel-L2 %.2e (envelope %.2f / %.0e), greedy transcript %s\n",
                e.max_rel, e.l2, kFlipElem, kFlipL2,
                tr[0][0].tokens == tr[1][0].tokens ? "identical" : "DIFFERS");
}

// =====================================================================================
// 5. GDP decay lower bound
// =====================================================================================
static void test_lower_bound() {
    // reference op: clamp on the log decay
    ref::GdpParams gp;
    gp.A_log = {std::log(8.f)};
    gp.dt_bias = {0.f};
    const float g_free = ref::gdp_log_decay(gp, 0, 0.5f);
    gp.has_lower_bound = true;
    gp.lower_bound = -1.f;
    const float g_cl = ref::gdp_log_decay(gp, 0, 0.5f);
    gp.lower_bound = -1e9f;
    const float g_noop = ref::gdp_log_decay(gp, 0, 0.5f);
    CHECK(g_free < -1.f && g_cl == -1.f && g_noop == g_free);
    std::printf("    ref: g = -exp(A_log) softplus(a + dt_bias) = %.4f -> clamp(-1) = %.4f; bound -1e9 is a no-op\n", g_free, g_cl);

    std::vector<Trace> t;   // [null cpu, null metal, lb cpu, lb metal, far cpu, far metal]
    ModelParams plb;
    for (const char* name : {"model", "model_lb", "model_lbfar"}) {
        const std::string dir = dir_of(name);
        WeightStore ws(dir);
        const ModelParams p = ModelParams::load(dir + "/params.json");
        if (std::string(name) == "model_lb") plb = p;
        const std::vector<int32_t> prompt = make_prompt(18, 9, p.vocab_size);
        for (int b = 0; b < 2; ++b) {
            NemoModel m(ws, dir, p, cfg_of(b ? BackendKind::Metal : BackendKind::Cpu, 64));
            CHECK(m.schedule().notes.empty() || m.schedule().notes[0].find("lower_bound") == std::string::npos);
            t.push_back(run_trace(m, 0, prompt, 4, nullptr));
        }
    }
    CHECK(plb.gdp_has_lower_bound && plb.gdp_decay_lower_bound < 0.f);
    auto all_eq = [](const Trace& a, const Trace& b) {
        for (size_t i = 0; i < a.logits.size(); ++i) if (a.logits[i] != b.logits[i]) return false;
        return true;
    };
    const bool changes = !all_eq(t[0], t[2]), far_cpu = all_eq(t[0], t[4]), far_mtl = all_eq(t[1], t[5]);
    Err e;
    for (size_t i = 0; i < t[2].logits.size(); ++i) e.merge(cmp(t[3].logits[i], t[2].logits[i]));
    CHECK(changes && far_cpu && far_mtl && e.max_rel < kFlipElem && e.l2 < kFlipL2 && t[2].tokens == t[3].tokens);
    std::printf("    model with gdp.decay.lower_bound %.3f: logits change vs null %s; bound -1e9 bitwise == null on cpu %s, metal %s;\n"
                "    metal vs cpu with the bound, free-running: rel err %.2e rel-L2 %.2e (envelope %.2f / %.0e), greedy transcript %s\n",
                plb.gdp_decay_lower_bound, changes ? "yes" : "NO", far_cpu ? "yes" : "NO", far_mtl ? "yes" : "NO", e.max_rel, e.l2,
                kFlipElem, kFlipL2, t[2].tokens == t[3].tokens ? "identical" : "DIFFERS");
}

// =====================================================================================
// 6. timing table (synthetic model; wall clock incl. host glue + per-op command buffers)
// =====================================================================================
static void test_timing() {
    const std::string dir = dir_of("model");
    WeightStore ws(dir);
    const ModelParams p = ModelParams::load(dir + "/params.json");
    const std::vector<int32_t> prompt = make_prompt(64, 3, p.vocab_size);
    OpProfile pre[2], dec[2];
    double fwd_pre[2] = {}, fwd_dec[2] = {};
    const int DEC = 16;
    for (int b = 0; b < 2; ++b) {
        EngineConfig cfg = cfg_of(b ? BackendKind::Metal : BackendKind::Cpu, 64);
        cfg.profile = true;
        cfg.arena_budget = 512ull * 16384;   // all experts resident after warm-up: time compute, not pread
        NemoModel m(ws, dir, p, cfg);
        m.prefill(prompt, 0);                 // warm-up (pipelines, page faults, arena)
        m.reset(0);
        m.clear_profile();
        auto t0 = std::chrono::steady_clock::now();
        const std::vector<float>* lg = &m.prefill(prompt, 0);
        fwd_pre[b] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        pre[b] = m.profile();
        m.clear_profile();
        t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < DEC; ++i) lg = &m.decode_step(0, argmax(lg->data(), p.vocab_size));
        fwd_dec[b] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / DEC;
        dec[b] = m.profile();
    }
    std::printf("    us per layer-call (one layer over one forward chunk), wall clock, M-series GPU via per-op command buffers:\n");
    std::printf("    %-10s | %14s %14s | %12s %12s\n", "op class", "prefill64 cpu", "prefill64 mtl", "decode cpu", "decode mtl");
    for (int k = 0; k < OpProfile::kN; ++k) {
        if (k == OpProfile::MtpHead) continue;
        auto per = [&](const OpProfile& o) { return o.calls[k] ? o.us[k] / double(o.calls[k]) : 0.0; };
        std::printf("    %-10s | %14.1f %14.1f | %12.1f %12.1f\n", OpProfile::name(k), per(pre[0]), per(pre[1]), per(dec[0]),
                    per(dec[1]));
    }
    std::printf("    %-10s | %14.0f %14.0f | %12.0f %12.0f   (us per forward)\n", "forward", fwd_pre[0], fwd_pre[1], fwd_dec[0],
                fwd_dec[1]);
    CHECK(pre[1].calls[OpProfile::GdpMixer] == 32 && pre[1].calls[OpProfile::DsaMixer] == 8 && pre[1].calls[OpProfile::MoeFfn] == 28);
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: test_metal_equiv <scratch dir>\n"); return 2; }
    g_dir = argv[1];
    mkdir(g_dir.c_str(), 0755);
    struct Variant { const char* name; std::function<void(synth::MiniDims&)> edit; };
    const std::vector<Variant> variants = {
        {"model", [](synth::MiniDims&) {}},
        {"model_sel", [](synth::MiniDims& d) { d = metal_dims(false); }},
        {"model_f8", [](synth::MiniDims& d) { d.fp8 = "f8"; }},
        {"model_bf16q", [](synth::MiniDims& d) { d.fp8 = "bf16q"; }},
        {"model_bf16", [](synth::MiniDims& d) { d.fp8 = "bf16"; }},
        {"model_lb", [](synth::MiniDims& d) { d.gdp_lb = true; d.gdp_lower_bound = -0.35f; }},
        {"model_lbfar", [](synth::MiniDims& d) { d.gdp_lb = true; d.gdp_lower_bound = -1e9f; }},
    };
    for (const Variant& v : variants) {
        synth::MiniDims d = metal_dims();
        v.edit(d);
        const std::string dir = dir_of(v.name);
        mkdir(dir.c_str(), 0755);
        const size_t nt = synth::write_synth_model(dir, d, 4321);
        if (std::string(v.name) == "model") {
            struct stat sb {};
            stat((dir + "/dense.bin").c_str(), &sb);
            std::printf("metal-shaped synthetic model: %zu tensors, dense.bin %.1f MB (dim 64, DSA 16x256 / idx 4x128, GDP 2x128x16 NH3, "
                        "vocab 2048, 16 experts)\n", nt, double(sb.st_size) / 1e6);
        }
    }
    const std::vector<std::pair<const char*, std::function<void()>>> tests = {
        {"ops: Metal vs CPU on identical inputs", test_ops},
        {"lockstep (raw top-8 model): every forward op, both backends", [] { test_lockstep("model_sel"); }},
        {"lockstep (FP8 DSA projections, GDP lower bound)", [] { test_lockstep("model_f8"); test_lockstep("model_lb"); }},
        {"end to end: metal vs cpu logits, prefill chunk {1,64} + decode", test_end_to_end},
        {"metal path, raw model: arena order, MTP greedy/oracle/sampled rollback", [] { test_metal_properties("model_sel", false); }},
        {"metal path, conditioned model: + MTP transcripts == cpu", [] { test_metal_properties("model", true); }},
        {"FP8 projections (F8 / BF16+qscale / BF16) on both backends", test_fp8},
        {"GDP decay lower bound on both backends", test_lower_bound},
        {"timing: us/layer by op class, both backends", test_timing},
    };
    int passed = 0;
    for (const auto& [name, fn] : tests) {
        const int before = g_failed;
        const auto t0 = std::chrono::steady_clock::now();
        try {
            fn();
        } catch (const std::exception& e) {
            ++g_failed;
            std::fprintf(stderr, "    EXCEPTION: %s\n", e.what());
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const bool ok = g_failed == before;
        passed += ok;
        std::printf("[%s] %-64s %9.1f ms\n", ok ? "PASS" : "FAIL", name, ms);
    }
    std::printf("%d/%zu tests passed, %d checks, %d failed\n", passed, tests.size(), g_checks, g_failed);
    return g_failed ? 1 : 0;
}
